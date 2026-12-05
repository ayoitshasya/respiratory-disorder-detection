/*
 * PulmoScan - proof-of-concept bring-up sketch (Arduino IDE)
 * Hardware: ESP32 dev board + MAX30102 breakout (I2C) + ICS-43434 I2S MEMS microphone breakout.
 *
 * What it does
 *   - Mic:  I2S RX, 16 kHz, 24-bit data in 32-bit slots (same as the project firmware hal_audio.c).
 *           Prints RMS level and peak in dBFS, and warns if the data line is dead.
 *   - PPG:  MAX30102 in SpO2 mode (RED + IR, 100 sps, 18 bit), same registers as hal_sensors.c.
 *           Prints raw IR/RED, finger-present flag, heart rate and SpO2 (SpO2 is UNCALIBRATED - demo only).
 *
 * Requirements
 *   - Arduino IDE 2.x, board package "esp32 by Espressif Systems" version 3.0.0 or newer (uses driver/i2s_std.h).
 *   - No extra libraries.
 *   - Serial Monitor at 115200 baud.  Send 'p' to toggle Serial-Plotter output (Tools > Serial Plotter).
 *
 * Board selection: Tools > Board > "ESP32 Dev Module" (classic ESP32) or "ESP32S3 Dev Module".
 * Pins are chosen automatically from the selected board - see the table below.
 *
 *                      classic ESP32     ESP32-S3 (project Rev A.1 map)
 *   I2S BCLK  -> mic SCK     GPIO26            GPIO4
 *   I2S WS    -> mic WS      GPIO25            GPIO5
 *   I2S DIN   <- mic SD      GPIO33            GPIO6
 *   I2C SDA   -> MAX30102    GPIO21            GPIO8
 *   I2C SCL   -> MAX30102    GPIO22            GPIO9
 */

#include <Wire.h>
#include <math.h>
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
#else  /* classic ESP32 DevKit */
  #define PIN_I2S_BCLK 26
  #define PIN_I2S_WS   25
  #define PIN_I2S_DIN  33
  #define PIN_I2C_SDA  21
  #define PIN_I2C_SCL  22
#endif

/* ------------------------------------------------------------------ settings */
#define MIC_FS          16000      // Hz, as in the project (BCLK = 16000 x 64 = 1.024 MHz)
#define MIC_SLOT_LEFT   true       // mic L/R pin on GND -> left slot.  If the level reads "NO DATA", try false.
#define MIC_CHUNK       256        // frames per I2S read
#define MIC_BLOCK       1600       // 100 ms of samples per level measurement

#define MAX_ADDR        0x57
#define PPG_FS          100        // samples per second (set by SPO2_CONFIG below)
#define PPG_N           (6 * PPG_FS)   // 6 s history
#define LED_CURRENT     0x24       // ~7 mA (project value). Raise to 0x3F (~12 mA) if the IR signal is weak.
#define FINGER_IR_MIN   20000      // IR DC level below this = no finger (same threshold as pulmo_logic.c)

/* ------------------------------------------------------------------ audio */
static i2s_chan_handle_t g_rx;
static volatile float    g_rms_dbfs = -120.0f;   // last 100 ms block
static volatile float    g_pk_dbfs  = -120.0f;   // loudest block since last print
static volatile bool     g_mic_ok   = false;     // false while the data line is constant (floating / unwired)
static volatile uint32_t g_blocks   = 0;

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
  double   sumsq = 0;
  int32_t  mn = INT32_MAX, mx = INT32_MIN;

  for (;;) {
    size_t bytes = 0;
    if (i2s_channel_read(g_rx, raw, sizeof(raw), &bytes, 200) != ESP_OK) continue;
    for (size_t i = 0; i < bytes / sizeof(int32_t); i++) {
      if (skip) { skip--; continue; }
      int32_t s = raw[i] >> 8;               // 24-bit signed sample (MSB-aligned in the 32-bit slot)
      sum += s; sumsq += (double)s * s;
      if (s < mn) mn = s;
      if (s > mx) mx = s;
      if (++n == MIC_BLOCK) {
        double mean = (double)sum / n;
        double var  = sumsq / n - mean * mean;                       // DC removed
        double rms  = sqrt(var > 0 ? var : 0);
        double pk   = (mx - mn) * 0.5;
        const double FS24 = 8388608.0;                                // 2^23
        float rdb = 20.0f * log10f((float)(rms / FS24) + 1e-9f);
        float pdb = 20.0f * log10f((float)(pk / FS24) + 1e-9f);
        g_rms_dbfs = rdb;
        if (pdb > g_pk_dbfs) g_pk_dbfs = pdb;
        g_mic_ok = (mx != mn);
        g_blocks++;
        n = 0; sum = 0; sumsq = 0; mn = INT32_MAX; mx = INT32_MIN;
      }
    }
  }
}

/* ------------------------------------------------------------------ MAX30102 */
static uint32_t g_red[PPG_N], g_ir[PPG_N];
static size_t   g_ppg_n = 0;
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
    g_last_red = red; g_last_ir = ir;
  }
}

/* Port of pulmo_ppg_analyse() from the project (pulmo_logic.c). Returns 0 on success. */
static int ppgAnalyse(float *spo2, float *hr)
{
  *spo2 = -1; *hr = -1;
  const size_t n = g_ppg_n;
  const float fs = PPG_FS;
  if (n < PPG_N) return -1;                        // need a full 6 s window
  double dcr = 0, dci = 0;
  for (size_t i = PPG_N - n; i < PPG_N; i++) { dcr += g_red[i]; dci += g_ir[i]; }
  dcr /= n; dci /= n;
  if (dci < FINGER_IR_MIN) return -2;              // no finger

  const size_t w = (size_t)fs | 1u;
  double acr = 0, aci = 0, prev2 = 0, prev1 = 0;
  size_t cnt = 0, npk = 0, peak[64];
  for (size_t i = w; i + w < PPG_N; i++) {
    double mr = 0, mi = 0;
    for (size_t j = i - w / 2; j <= i + w / 2; j++) { mr += g_red[j]; mi += g_ir[j]; }
    mr /= w; mi /= w;
    double dr = (double)g_red[i] - mr, di = (double)g_ir[i] - mi;
    acr += dr * dr; aci += di * di; cnt++;
    if (prev1 > prev2 && prev1 >= di && prev1 > 0.0) {                 // local maximum of detrended IR
      size_t pk = i - 1;
      if (npk == 0 || (double)(pk - peak[npk - 1]) > 0.33 * fs) { if (npk < 64) peak[npk++] = pk; }
    }
    prev2 = prev1; prev1 = di;
  }
  if (cnt == 0) return -1;
  acr = sqrt(acr / cnt); aci = sqrt(aci / cnt);
  if (aci <= 0 || acr <= 0) return -3;
  double R = (acr / dcr) / (aci / dci);
  double s = 110.0 - 25.0 * R;                     // empirical, UNCALIBRATED
  *spo2 = (float)constrain(s, 70.0, 100.0);
  if (npk >= 3) {
    double sum = 0;
    for (size_t k = 1; k < npk; k++) sum += (double)(peak[k] - peak[k - 1]);
    double bpm = 60.0 / (sum / (npk - 1) / fs);
    if (bpm >= 40.0 && bpm <= 180.0) *hr = (float)bpm;
  }
  return 0;
}

/* ------------------------------------------------------------------ main */
static bool g_plotter = false;

void setup()
{
  Serial.begin(115200);
  delay(500);
  Serial.println("\n=== PulmoScan PoC: ESP32 + MAX30102 + ICS-43434 ===");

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
  Serial.println("Place a fingertip on the MAX30102 and make a sound near the mic. 'p' = toggle plotter output.\n");
}

void loop()
{
  static uint32_t t_print = 0, t_ana = 0;
  static float spo2 = -1, hr = -1;
  static int ana_rc = -1;

  while (Serial.available()) { if (Serial.read() == 'p') g_plotter = !g_plotter; }

  if (g_have_ppg) ppgPoll();

  uint32_t now = millis();
  if (g_have_ppg && now - t_ana >= 1000) {
    t_ana = now;
    ana_rc = ppgAnalyse(&spo2, &hr);
  }

  if (now - t_print >= (g_plotter ? 100 : 1000)) {
    t_print = now;
    float rms = g_rms_dbfs, pk = g_pk_dbfs;
    g_pk_dbfs = -120.0f;
    bool finger = g_last_ir >= FINGER_IR_MIN;

    if (g_plotter) {
      Serial.printf("mic_rms_dBFS:%.1f,mic_peak_dBFS:%.1f,IR_k:%.1f,RED_k:%.1f\n",
                    rms, pk, g_last_ir / 1000.0f, g_last_red / 1000.0f);
    } else {
      Serial.printf("[%6lus] MIC ", now / 1000);
      if (!g_mic_ok) Serial.print("NO DATA (check wiring / L-R pin / MIC_SLOT_LEFT)");
      else           Serial.printf("rms %6.1f dBFS  peak %6.1f dBFS", rms, pk);
      Serial.print("  |  PPG ");
      if (!g_have_ppg)  Serial.print("sensor not found");
      else {
        Serial.printf("IR %6lu RED %6lu  finger %s", (unsigned long)g_last_ir, (unsigned long)g_last_red, finger ? "YES" : "no ");
        if (ana_rc == 0 && hr > 0) Serial.printf("  HR %5.1f bpm  SpO2 %5.1f %%", hr, spo2);
        else if (ana_rc == 0)      Serial.printf("  HR --       SpO2 %5.1f %%", spo2);
        else if (ana_rc == -1)     Serial.printf("  (filling 6 s buffer %u%%)", (unsigned)(100 * g_ppg_n / PPG_N));
        else                       Serial.print("  HR --       SpO2 --");
      }
      Serial.println();
    }
  }
  delay(20);   // MAX30102 FIFO holds 32 samples = 320 ms at 100 sps, so 20 ms polling is ample
}
