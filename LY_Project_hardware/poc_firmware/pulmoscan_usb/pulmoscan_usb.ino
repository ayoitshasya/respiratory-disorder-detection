/*
 * PulmoScan - proof of concept, USB-cable version (Arduino IDE)
 * Hardware: ESP32 (NodeMCU-32S / DevKit V1) + MAX30102 breakout (I2C) + ICS-43434 I2S MEMS microphone.
 *
 * No Wi-Fi. The ESP32 streams its sensor data over the USB cable to the laptop, where the dashboard backend
 * (respiratory-dashboard/backend/device_api.py) reads the COM port, draws the live view and runs the CNN.
 *
 *   1. Upload this sketch.
 *   2. CLOSE the Arduino Serial Monitor / Serial Plotter (only one program can hold the COM port).
 *   3. Start the dashboard backend and open the "Live device" tab, pick the COM port.
 *
 * Serial Monitor (optional, for wiring checks): set it to 921600 baud.  While no dashboard is connected the sketch
 * prints a readable status line every 2 s.  Once the dashboard connects it switches to binary frames (see below).
 *
 * Requirements: Arduino IDE 2.x, "esp32 by Espressif Systems" core 3.0.0 or newer. No extra libraries.
 *
 * Wiring (classic ESP32):
 *   Mic ICS-43434: SCK->GPIO26  WS->GPIO25  SD->GPIO33  L/R->GND  VDD->3V3  GND->GND
 *   MAX30102:      SDA->GPIO21  SCL->GPIO22 VIN->3V3  GND->GND
 *   (ESP32-S3 boards use the project's Rev A.1 pins automatically.)
 *
 * ---------------------------------------------------------------- wire protocol (921600 baud, 8N1)
 * Device -> host, binary frames:   A5 5A | type | len (u16 LE) | payload | crc8
 *   crc8 = CRC-8 (poly 0x07, init 0) over  type, len, payload.   All integers little-endian.
 *   type 1 PPG        n x { red u24, ir u24 }                           100 samples/s
 *   type 2 LEVEL      n x { rms_dBFS x10 i16, peak_dBFS x10 i16 }       50 values/s (one per 20 ms)
 *   type 3 STATUS     hr x10 i16, spo2 x10 i16, level x10 i16, flags u8, uptime_ms u32, reset_reason u8    1 per second
 *                     flags: bit0 finger, bit1 MAX30102 present, bit2 mic has data, bit3 clip recording
 *   type 4 CLIP_START clip_id u8, samples u32, rate u16
 *   type 5 AUDIO      clip_id u8, offset u32 (in samples), int16 samples...
 *   type 6 CLIP_END   clip_id u8, status u8 (0 ok, 1 mic no data, 2 timeout, 3 busy/aborted), sent u32, dropped u32
 * Host -> device, text lines:
 *   "H\n"       keep-alive; streaming runs while one arrives at least every 3 s
 *   "CLIP n\n"  record n samples (8000..176000) from the microphone and stream them as type 5 frames
 *   "STOP\n"    abort a running clip
 *
 * Research prototype - not a medical device.
 */

#include <Wire.h>
#include <math.h>
#include "esp_system.h"
#include "driver/i2s_std.h"

#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR < 3
#error "Needs the esp32 Arduino core 3.x (Boards Manager > esp32 by Espressif Systems >= 3.0.0)"
#endif

/* ------------------------------------------------------------------ pins */
#if CONFIG_IDF_TARGET_ESP32S3
  #define PIN_I2S_BCLK 4
  #define PIN_I2S_WS   5
  #define PIN_I2S_DIN  6
  #define PIN_I2C_SDA  8
  #define PIN_I2C_SCL  9
#else  /* classic ESP32 */
  #define PIN_I2S_BCLK 26
  #define PIN_I2S_WS   25
  #define PIN_I2S_DIN  33
  #define PIN_I2C_SDA  21
  #define PIN_I2C_SCL  22
#endif

/* ------------------------------------------------------------------ settings */
#define SERIAL_BAUD     921600     // must match PULMOSCAN_BAUD in the backend (default 921600)
#define MIC_FS          16000      // Hz (BCLK = 16000 x 64 = 1.024 MHz), as in the project firmware
#define MIC_SLOT_LEFT   false       // mic L/R pin on GND -> left slot.  If the dashboard says "NO DATA", try false.
#define MIC_CHUNK       256        // frames per I2S read
#define AUD_BLOCK       320        // samples per level value = 20 ms  -> 50 values/s
#define AUD_RING        500        // 10 s of level history (also the send queue)

#define MAX_ADDR        0x57
#define PPG_FS          100        // samples per second (set by the SPO2 config register)
#define PPG_N           (6 * PPG_FS)   // 6 s analysis window
#define PPG_RING        600        // send queue for PPG samples
#define LED_CURRENT     0x24       // ~7 mA (project value). Raise to 0x3F (~12 mA) if the IR signal is weak.
#define FINGER_IR_MIN   20000      // IR DC level below this = no finger (same threshold as pulmo_logic.c)

#define CLIP_MIN        8000       // samples
#define CLIP_MAX        176000     // 11 s (project maximum is 10.75 s)
#define HOST_TIMEOUT_MS 3000       // stop streaming when the host has been silent this long

/* ------------------------------------------------------------------ framing */
// ==== PROTOCOL BEGIN (this block is compiled by a host-side test against the Python parser - keep it self-contained)
enum { T_PPG = 1, T_LEVEL = 2, T_STATUS = 3, T_CLIP_START = 4, T_AUDIO = 5, T_CLIP_END = 6 };

static uint8_t crc8(const uint8_t *d, size_t n)
{
  uint8_t c = 0;
  for (size_t i = 0; i < n; i++) {
    c ^= d[i];
    for (int k = 0; k < 8; k++) c = (c & 0x80) ? (uint8_t)((c << 1) ^ 0x07) : (uint8_t)(c << 1);
  }
  return c;
}

static void put16(uint8_t *p, uint16_t v) { p[0] = v & 0xFF; p[1] = v >> 8; }
static void put24(uint8_t *p, uint32_t v) { p[0] = v & 0xFF; p[1] = (v >> 8) & 0xFF; p[2] = (v >> 16) & 0xFF; }
static void put32(uint8_t *p, uint32_t v) { put16(p, v & 0xFFFF); put16(p + 2, v >> 16); }

static void sendFrame(uint8_t type, const uint8_t *payload, uint16_t len)
{
  static uint8_t buf[6 + 640];
  buf[0] = 0xA5; buf[1] = 0x5A; buf[2] = type; put16(buf + 3, len);
  memcpy(buf + 5, payload, len);
  buf[5 + len] = crc8(buf + 2, 3 + len);
  Serial.write(buf, 6 + len);
}
// ==== PROTOCOL END

/* ------------------------------------------------------------------ audio */
static i2s_chan_handle_t g_rx;
static portMUX_TYPE      g_mux = portMUX_INITIALIZER_UNLOCKED;
static float             g_aud_rms[AUD_RING], g_aud_pk[AUD_RING];   // dBFS per 20 ms block (ring)
static volatile uint32_t g_aud_total = 0;                           // blocks produced since boot
static volatile float    g_rms_avg   = -120.0f;                     // ~200 ms smoothed level
static volatile bool     g_mic_ok    = false;                       // false while the data line is constant

/* Clip capture: audioTask copies int16 samples into this ring while g_cap_left > 0; loop() sends them out. */
#define CAP_RING 16384                                              // 1 s of audio = 32 kB
static int16_t           g_cap_buf[CAP_RING];
static volatile uint32_t g_cap_head = 0, g_cap_tail = 0;           // head: audioTask writes, tail: loop reads
static volatile uint32_t g_cap_left = 0;                           // samples still to capture (0 = idle)
static volatile uint32_t g_cap_drop = 0;                           // samples lost because the ring was full

static bool micBegin()
{
  i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  cc.dma_desc_num  = 8;
  cc.dma_frame_num = MIC_CHUNK;
  if (i2s_new_channel(&cc, NULL, &g_rx) != ESP_OK) return false;

  i2s_std_config_t sc = {
    .clk_cfg  = I2S_STD_CLK_DEFAULT_CONFIG(MIC_FS),
    .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
    .gpio_cfg = {
      .mclk = I2S_GPIO_UNUSED,
      .bclk = (gpio_num_t)PIN_I2S_BCLK,
      .ws   = (gpio_num_t)PIN_I2S_WS,
      .dout = I2S_GPIO_UNUSED,
      .din  = (gpio_num_t)PIN_I2S_DIN,
      .invert_flags = { .mclk_inv = false, .bclk_inv = false, .ws_inv = false },
    },
  };
  sc.slot_cfg.slot_mask = MIC_SLOT_LEFT ? I2S_STD_SLOT_LEFT : I2S_STD_SLOT_RIGHT;
  if (i2s_channel_init_std_mode(g_rx, &sc) != ESP_OK) return false;
  return i2s_channel_enable(g_rx) == ESP_OK;
}

static void audioTask(void *)
{
  static int32_t raw[MIC_CHUNK];
  uint32_t skip = MIC_FS / 10;               // discard first 100 ms: mic start-up settling
  uint32_t n = 0;
  int64_t  sum = 0;
  double   sumsq = 0, avg_pw = 0;
  int32_t  mn = INT32_MAX, mx = INT32_MIN;
  const double FS24 = 8388608.0;             // 2^23

  for (;;) {
    size_t bytes = 0;
    if (i2s_channel_read(g_rx, raw, sizeof(raw), &bytes, 200) != ESP_OK) continue;
    for (size_t i = 0; i < bytes / sizeof(int32_t); i++) {
      if (skip) { skip--; continue; }
      if (g_cap_left) {                      // same int16 conversion as hal_audio.c: keep the top 16 of the 24 bits
        uint32_t h = g_cap_head;
        if (h - g_cap_tail < CAP_RING) { g_cap_buf[h % CAP_RING] = (int16_t)(raw[i] >> 16); g_cap_head = h + 1; g_cap_left = g_cap_left - 1; }
        else g_cap_drop = g_cap_drop + 1;
      }
      int32_t s = raw[i] >> 8;               // 24-bit signed sample (MSB-aligned in the 32-bit slot)
      sum += s; sumsq += (double)s * s;
      if (s < mn) mn = s;
      if (s > mx) mx = s;
      if (++n == AUD_BLOCK) {
        double mean = (double)sum / n;
        double var  = sumsq / n - mean * mean;                       // DC removed
        if (var < 0) var = 0;
        double rms  = sqrt(var), pk = (mx - mn) * 0.5;
        float rdb = 20.0f * log10f((float)(rms / FS24) + 1e-9f);
        float pdb = 20.0f * log10f((float)(pk / FS24) + 1e-9f);
        avg_pw = 0.9 * avg_pw + 0.1 * (var / (FS24 * FS24));
        portENTER_CRITICAL(&g_mux);
        g_aud_rms[g_aud_total % AUD_RING] = rdb;
        g_aud_pk [g_aud_total % AUD_RING] = pdb;
        g_aud_total = g_aud_total + 1;
        portEXIT_CRITICAL(&g_mux);
        g_rms_avg = 10.0f * log10f((float)avg_pw + 1e-18f);
        g_mic_ok  = (mx != mn);
        n = 0; sum = 0; sumsq = 0; mn = INT32_MAX; mx = INT32_MIN;
      }
    }
  }
}

/* ------------------------------------------------------------------ MAX30102 */
static uint32_t g_red[PPG_N], g_ir[PPG_N];            // analysis window (oldest first)
static size_t   g_ppg_n = 0;
static uint32_t g_r_ir[PPG_RING], g_r_red[PPG_RING];  // send queue
static uint32_t g_ppg_total = 0;                      // samples read since boot
static bool     g_have_ppg = false;
static uint32_t g_last_red = 0, g_last_ir = 0;

static bool maxRead(uint8_t reg, uint8_t *buf, size_t n)
{
  Wire.beginTransmission(MAX_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)MAX_ADDR, (int)n) != (int)n) return false;
  for (size_t i = 0; i < n; i++) buf[i] = Wire.read();
  return true;
}

static bool maxWrite(uint8_t reg, uint8_t val)
{
  Wire.beginTransmission(MAX_ADDR);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

static bool maxBegin()
{
  uint8_t id = 0;
  if (!maxRead(0xFF, &id, 1)) { Serial.println("MAX30102: no ACK at 0x57 - check SDA/SCL/3V3/GND"); return false; }
  if (id != 0x15) { Serial.printf("MAX30102: unexpected part ID 0x%02X (expected 0x15)\n", id); return false; }
  maxWrite(0x09, 0x40); delay(10);                 // soft reset
  maxWrite(0x08, 0x10);                            // FIFO: no averaging, rollover enabled
  maxWrite(0x09, 0x03);                            // SpO2 mode (RED + IR)
  maxWrite(0x0A, 0x27);                            // ADC 4096 nA, 100 sps, 411 us pulse (18 bit)
  maxWrite(0x0C, LED_CURRENT);                     // LED1 (RED)
  maxWrite(0x0D, LED_CURRENT);                     // LED2 (IR)
  maxWrite(0x04, 0); maxWrite(0x05, 0); maxWrite(0x06, 0);   // clear FIFO pointers
  return true;
}

static void ppgPoll()
{
  uint8_t wp, rp;
  if (!maxRead(0x04, &wp, 1) || !maxRead(0x06, &rp, 1)) return;
  int avail = (wp - rp) & 0x1F;                    // 5-bit pointers, 32-deep FIFO
  while (avail-- > 0) {
    uint8_t d[6];
    if (!maxRead(0x07, d, 6)) break;
    uint32_t red = (((uint32_t)d[0] << 16) | (d[1] << 8) | d[2]) & 0x3FFFF;
    uint32_t ir  = (((uint32_t)d[3] << 16) | (d[4] << 8) | d[5]) & 0x3FFFF;
    memmove(g_red, g_red + 1, (PPG_N - 1) * sizeof(uint32_t));
    memmove(g_ir,  g_ir  + 1, (PPG_N - 1) * sizeof(uint32_t));
    g_red[PPG_N - 1] = red; g_ir[PPG_N - 1] = ir;
    if (g_ppg_n < PPG_N) g_ppg_n++;
    g_r_ir [g_ppg_total % PPG_RING] = ir;
    g_r_red[g_ppg_total % PPG_RING] = red;
    g_ppg_total++;
    g_last_red = red; g_last_ir = ir;
  }
}

// ==== HR BEGIN (self-contained: compiled by a host-side test against synthetic pulse signals)
/* Heart rate from the periodicity of the IR signal (autocorrelation). The project's peak counter takes every local
 * maximum more than 0.33 s after the last one, so the dicrotic notch and any noise ripple are counted as beats and
 * a resting 88 BPM reads ~140.  Returns BPM, or -1 when there is no clear rhythm (finger moving, poor contact). */
static float hrAutocorr(const uint32_t *ir, size_t n, float fs)
{
  static float x[PPG_N], r[PPG_N];
  const size_t w = (size_t)fs | 1u;                         // 1 s moving average = baseline removal
  size_t m = 0;
  for (size_t i = w; i + w < n; i++) {
    double mean = 0;
    for (size_t j = i - w / 2; j <= i + w / 2; j++) mean += ir[j];
    x[m++] = (float)((double)ir[i] - mean / w);
  }
  if (m < 8) return -1;
  for (size_t i = 0; i + 4 < m; i++) x[i] = (x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4]) * 0.2f;   // 50 ms smoothing
  m -= 4;

  const size_t lmin = (size_t)(fs * 60.0f / 180.0f), lmax = (size_t)(fs * 60.0f / 40.0f);   // 40..180 BPM
  if (m < lmax + 100) return -1;
  float rmax = 0;
  for (size_t lag = lmin - 1; lag <= lmax + 1; lag++) {
    double num = 0, e1 = 0, e2 = 0;
    for (size_t i = 0; i + lag < m; i++) { num += (double)x[i] * x[i + lag]; e1 += (double)x[i] * x[i]; e2 += (double)x[i + lag] * x[i + lag]; }
    r[lag] = (float)(num / sqrt(e1 * e2 + 1e-9));
    if (lag >= lmin && lag <= lmax && r[lag] > rmax) rmax = r[lag];
  }
  if (rmax < 0.4f) return -1;                               // not periodic enough to trust
  for (size_t lag = lmin; lag <= lmax; lag++) {             // shortest strong local maximum (avoids picking 2x the period)
    if (r[lag] >= 0.85f * rmax && r[lag] >= r[lag - 1] && r[lag] >= r[lag + 1]) {
      float a = r[lag - 1], b = r[lag], c = r[lag + 1], den = a - 2 * b + c;
      float off = (den < -1e-9f) ? 0.5f * (a - c) / den : 0.0f;            // parabolic refinement
      return 60.0f * fs / ((float)lag + off);
    }
  }
  return -1;
}
// ==== HR END

/* Port of pulmo_ppg_analyse() from the project (pulmo_logic.c); heart rate uses hrAutocorr() above. Returns 0 on success. */
static int ppgAnalyse(float *spo2, float *hr)
{
  *spo2 = -1; *hr = -1;
  const size_t n = g_ppg_n;
  const float fs = PPG_FS;
  if (n < PPG_N) return -1;                        // need a full 6 s window
  double dcr = 0, dci = 0;
  for (size_t i = 0; i < PPG_N; i++) { dcr += g_red[i]; dci += g_ir[i]; }
  dcr /= PPG_N; dci /= PPG_N;
  if (dci < FINGER_IR_MIN) return -2;              // no finger

  const size_t w = (size_t)fs | 1u;
  double acr = 0, aci = 0;
  size_t cnt = 0;
  for (size_t i = w; i + w < PPG_N; i++) {
    double mr = 0, mi = 0;
    for (size_t j = i - w / 2; j <= i + w / 2; j++) { mr += g_red[j]; mi += g_ir[j]; }
    mr /= w; mi /= w;
    double dr = (double)g_red[i] - mr, di = (double)g_ir[i] - mi;
    acr += dr * dr; aci += di * di; cnt++;
  }
  if (cnt == 0) return -1;
  acr = sqrt(acr / cnt); aci = sqrt(aci / cnt);
  if (aci <= 0 || acr <= 0) return -3;
  double R = (acr / dcr) / (aci / dci);
  double s = 110.0 - 25.0 * R;                     // empirical, UNCALIBRATED
  *spo2 = (float)constrain(s, 70.0, 100.0);
  *hr = hrAutocorr(g_ir, PPG_N, fs);
  return 0;
}

/* ------------------------------------------------------------------ streaming to the host */
static float    g_hr = -1, g_spo2 = -1;
static int      g_ana_rc = -1;
/* Median of the last 5 heart-rate results (one per second): an occasional bad window does not reach the display. */
static float hrMedian(float hr)
{
  static float h[5];
  static int n = 0;
  if (hr <= 0) { n = 0; return -1; }               // no finger / no rhythm: start over
  if (n < 5) h[n++] = hr; else { memmove(h, h + 1, 4 * sizeof(float)); h[4] = hr; }
  float s[5];
  memcpy(s, h, n * sizeof(float));
  for (int i = 1; i < n; i++) for (int j = i; j > 0 && s[j - 1] > s[j]; j--) { float t = s[j]; s[j] = s[j - 1]; s[j - 1] = t; }
  return s[n / 2];
}
static bool     g_host_seen = false;
static uint32_t g_host_ms = 0;                 // time of the last line received from the host
static uint32_t g_ppg_sent = 0, g_aud_sent = 0;

static bool hostActive() { return g_host_seen && millis() - g_host_ms < HOST_TIMEOUT_MS; }

static int16_t tenths(float v)
{
  float t = v * 10.0f;
  if (t > 32767.0f) t = 32767.0f;
  if (t < -32768.0f) t = -32768.0f;
  return (int16_t)lroundf(t);
}

static void streamPpg()
{
  uint32_t tot = g_ppg_total;
  if (tot - g_ppg_sent > PPG_RING) g_ppg_sent = tot - PPG_RING;       // fell behind: skip the oldest
  while (tot - g_ppg_sent >= 10) {                                    // batches of >= 100 ms
    uint32_t n = tot - g_ppg_sent;
    if (n > 40) n = 40;
    uint8_t p[40 * 6];
    for (uint32_t i = 0; i < n; i++) {
      put24(p + i * 6,     g_r_red[(g_ppg_sent + i) % PPG_RING]);
      put24(p + i * 6 + 3, g_r_ir [(g_ppg_sent + i) % PPG_RING]);
    }
    sendFrame(T_PPG, p, n * 6);
    g_ppg_sent += n;
  }
}

static void streamLevel()
{
  float r[50], k[50];
  uint32_t n, a0;
  portENTER_CRITICAL(&g_mux);
  uint32_t tot = g_aud_total;
  if (tot - g_aud_sent > AUD_RING) g_aud_sent = tot - AUD_RING;
  a0 = g_aud_sent;
  n = tot - a0;
  if (n > 50) n = 50;
  for (uint32_t i = 0; i < n; i++) { r[i] = g_aud_rms[(a0 + i) % AUD_RING]; k[i] = g_aud_pk[(a0 + i) % AUD_RING]; }
  portEXIT_CRITICAL(&g_mux);
  if (n < 5) return;                                                  // batches of >= 100 ms
  uint8_t p[50 * 4];
  for (uint32_t i = 0; i < n; i++) { put16(p + i * 4, (uint16_t)tenths(r[i])); put16(p + i * 4 + 2, (uint16_t)tenths(k[i])); }
  sendFrame(T_LEVEL, p, n * 4);
  g_aud_sent = a0 + n;
}

/* clip recording state machine (driven from loop(), never blocks) */
static bool     g_clip_active = false;
static uint8_t  g_clip_id = 0;
static uint32_t g_clip_n = 0, g_clip_sent = 0, g_clip_t0 = 0;

static void clipEnd(uint8_t status)
{
  uint8_t p[10];
  p[0] = g_clip_id; p[1] = status; put32(p + 2, g_clip_sent); put32(p + 6, g_cap_drop);
  sendFrame(T_CLIP_END, p, 10);
  g_cap_left = 0;
  g_clip_active = false;
}

static void clipStart(uint32_t n)
{
  if (n < CLIP_MIN) n = CLIP_MIN;
  if (n > CLIP_MAX) n = CLIP_MAX;
  if (g_clip_active) { uint8_t p[10] = { g_clip_id, 3, 0, 0, 0, 0, 0, 0, 0, 0 }; sendFrame(T_CLIP_END, p, 10); return; }
  g_clip_id++;
  g_clip_n = n; g_clip_sent = 0; g_clip_t0 = millis();
  if (!g_mic_ok) { clipEnd(1); return; }
  uint8_t p[7];
  p[0] = g_clip_id; put32(p + 1, n); put16(p + 5, MIC_FS);
  sendFrame(T_CLIP_START, p, 7);
  g_cap_tail = g_cap_head;
  g_cap_drop = 0;
  g_clip_active = true;
  g_cap_left = n;
}

static void clipPump()
{
  if (!g_clip_active) return;
  for (;;) {
    uint32_t avail = g_cap_head - g_cap_tail;
    uint32_t remaining = g_clip_n - g_clip_sent;
    if (avail > remaining) avail = remaining;
    if (avail == 0) break;
    if (avail < 256 && avail < remaining) break;                      // wait for a full 512-byte frame, except the tail
    if (avail > 256) avail = 256;
    uint8_t p[5 + 512];
    p[0] = g_clip_id; put32(p + 1, g_clip_sent);
    for (uint32_t i = 0; i < avail; i++) put16(p + 5 + i * 2, (uint16_t)g_cap_buf[(g_cap_tail + i) % CAP_RING]);
    sendFrame(T_AUDIO, p, 5 + avail * 2);
    g_cap_tail = g_cap_tail + avail;
    g_clip_sent += avail;
  }
  if (g_clip_sent >= g_clip_n) clipEnd(0);
  else if (millis() - g_clip_t0 > g_clip_n / (MIC_FS / 1000) + 3000) clipEnd(2);
}

static void handleLine(const char *line)
{
  g_host_seen = true;
  g_host_ms = millis();
  if (!strncmp(line, "CLIP ", 5)) clipStart((uint32_t)atol(line + 5));
  else if (!strcmp(line, "STOP") && g_clip_active) clipEnd(3);
}

static void pollHost()
{
  static char line[32];
  static uint8_t n = 0;
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') { if (n) { line[n] = 0; handleLine(line); n = 0; } }
    else if (n < sizeof(line) - 1) line[n++] = c;
    else n = 0;                                                       // overlong line: drop it
  }
}

static void sendStatus()
{
  uint8_t p[14];
  bool finger = g_have_ppg && g_last_ir >= FINGER_IR_MIN;
  put16(p,     (uint16_t)tenths(g_ana_rc == 0 ? g_hr : -1.0f));
  put16(p + 2, (uint16_t)tenths(g_ana_rc == 0 ? g_spo2 : -1.0f));
  put16(p + 4, (uint16_t)tenths(g_rms_avg));
  p[6] = (finger ? 1 : 0) | (g_have_ppg ? 2 : 0) | (g_mic_ok ? 4 : 0) | (g_clip_active ? 8 : 0);
  put32(p + 7, millis());
  p[11] = (uint8_t)esp_reset_reason();
  sendFrame(T_STATUS, p, 12);
}

static const char *resetReason()
{
  switch (esp_reset_reason()) {
    case ESP_RST_POWERON:  return "power-on (normal)";
    case ESP_RST_SW:       return "software reset";
    case ESP_RST_BROWNOUT: return "BROWNOUT - supply voltage dipped, use a better USB cable/port";
    case ESP_RST_PANIC:    return "PANIC - the program crashed";
    case ESP_RST_TASK_WDT: case ESP_RST_INT_WDT: case ESP_RST_WDT: return "WATCHDOG - the program hung";
    case ESP_RST_EXT:      return "EN button / external reset";
    default:               return "other";
  }
}

/* ------------------------------------------------------------------ main */
void setup()
{
  Serial.setTxBufferSize(2048);
  Serial.begin(SERIAL_BAUD);
  delay(500);
  Serial.println("\n=== PulmoScan PoC (USB stream): ESP32 + MAX30102 + ICS-43434 ===");
  Serial.printf("Serial %d baud. Reset reason: %s\n", SERIAL_BAUD, resetReason());

  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL, 400000);
  Serial.println("I2C scan:");
  int found = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) { Serial.printf("  device at 0x%02X\n", a); found++; }
  }
  if (!found) Serial.println("  nothing found - check wiring");

  g_have_ppg = maxBegin();
  Serial.printf("MAX30102: %s\n", g_have_ppg ? "OK" : "NOT FOUND");

  if (micBegin()) {
    xTaskCreatePinnedToCore(audioTask, "audio", 4096, NULL, 5, NULL, 1);
    Serial.println("Mic I2S: started (16 kHz)");
  } else {
    Serial.println("Mic I2S: FAILED to start");
  }
  Serial.println("Waiting for the dashboard (close the Arduino Serial Monitor before starting it).");
}

void loop()
{
  static uint32_t t_text = 0, t_ana = 0, t_stat = 0;
  static bool was_active = false;

  pollHost();
  if (g_have_ppg) ppgPoll();

  uint32_t now = millis();
  if (g_have_ppg && now - t_ana >= 1000) {
    t_ana = now;
    g_ana_rc = ppgAnalyse(&g_spo2, &g_hr);
    g_hr = hrMedian(g_ana_rc == 0 ? g_hr : -1);
  }

  bool active = hostActive();
  if (active && !was_active) {                 // host just (re)connected: start from "now", don't flush old data
    g_ppg_sent = g_ppg_total;
    portENTER_CRITICAL(&g_mux);
    g_aud_sent = g_aud_total;
    portEXIT_CRITICAL(&g_mux);
    t_stat = 0;
  }
  if (!active && was_active && g_clip_active) { g_cap_left = 0; g_clip_active = false; }   // host went away mid-clip
  was_active = active;

  if (active) {
    streamPpg();
    streamLevel();
    clipPump();
    if (now - t_stat >= 1000) { t_stat = now; sendStatus(); }
  } else if (now - t_text >= 2000) {           // readable status for the Arduino Serial Monitor
    t_text = now;
    Serial.printf("[%5lus] mic %s %.1f dBFS | IR %lu finger %s | HR %.0f SpO2 %.0f\n", now / 1000,
                  g_mic_ok ? "ok" : "NO DATA", (float)g_rms_avg, (unsigned long)g_last_ir,
                  g_last_ir >= FINGER_IR_MIN ? "yes" : "no",
                  g_ana_rc == 0 ? g_hr : -1.0f, g_ana_rc == 0 ? g_spo2 : -1.0f);
  }
  delay(2);
}
