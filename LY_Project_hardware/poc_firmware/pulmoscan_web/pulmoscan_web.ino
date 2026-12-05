/*
 * PulmoScan - proof-of-concept with LIVE WEB DASHBOARD (Arduino IDE)
 * Hardware: ESP32 (NodeMCU-32S / DevKit V1) + MAX30102 breakout (I2C) + ICS-43434 I2S MEMS microphone.
 *
 * The ESP32 creates its own Wi-Fi hotspot and serves a dashboard page:
 *   1. Upload, open Serial Monitor (115200) to see the address.
 *   2. On your phone/laptop join Wi-Fi  "PulmoScan-PoC"  (password  pulmoscan1).
 *   3. Open  http://192.168.4.1   in a browser.
 * To use your own router instead, fill WIFI_STA_SSID / WIFI_STA_PASS below (falls back to the hotspot if it fails;
 * then also try http://pulmoscan.local).
 *
 * Page shows live: IR/RED PPG waveform, heart rate, SpO2 (UNCALIBRATED), finger detect,
 * microphone RMS/peak level (dBFS) over the last 10 s.  A Record button saves a CSV from the browser.
 *
 * Requirements: Arduino IDE 2.x, "esp32 by Espressif Systems" core 3.0.0 or newer. No extra libraries.
 *
 * Wiring (classic ESP32):
 *   Mic ICS-43434: SCK->GPIO26  WS->GPIO25  SD->GPIO33  L/R->GND  VDD->3V3  GND->GND
 *   MAX30102:      SDA->GPIO21  SCL->GPIO22 VIN->3V3  GND->GND
 *   (ESP32-S3 boards use the project's Rev A.1 pins automatically - see below.)
 *
 * Research prototype - not a medical device.
 */

#include <Wire.h>
#include <math.h>
#include <WiFi.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include "esp_system.h"
#include "driver/i2s_std.h"

#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR < 3
#error "Needs the esp32 Arduino core 3.x (Boards Manager > esp32 by Espressif Systems >= 3.0.0)"
#endif

/* ------------------------------------------------------------------ Wi-Fi */
#define WIFI_STA_SSID   ""               // optional: your router's name (leave "" for hotspot only)
#define WIFI_STA_PASS   ""
#define AP_SSID         "PulmoScan-PoC"  // hotspot created by the ESP32
#define AP_PASS         "pulmoscan1"     // at least 8 characters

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
#define MIC_FS          16000      // Hz (BCLK = 16000 x 64 = 1.024 MHz), as in the project firmware
#define MIC_SLOT_LEFT   true       // mic L/R pin on GND -> left slot.  If the page says "NO DATA", try false.
#define MIC_CHUNK       256        // frames per I2S read
#define AUD_BLOCK       320        // samples per level value = 20 ms  -> 50 values/s
#define AUD_RING        500        // 10 s of level history
#define AUD_HZ          50

#define MAX_ADDR        0x57
#define PPG_FS          100        // samples per second (set by the SPO2 config register)
#define PPG_N           (6 * PPG_FS)   // 6 s analysis window
#define PPG_RING        600        // 6 s of waveform history for the page
#define LED_CURRENT     0x24       // ~7 mA (project value). Raise to 0x3F (~12 mA) if the IR signal is weak.
#define FINGER_IR_MIN   20000      // IR DC level below this = no finger (same threshold as pulmo_logic.c)

/* ------------------------------------------------------------------ audio */
static i2s_chan_handle_t g_rx;
static portMUX_TYPE      g_mux = portMUX_INITIALIZER_UNLOCKED;
static float             g_aud_rms[AUD_RING], g_aud_pk[AUD_RING];   // dBFS per 20 ms block (ring)
static volatile uint32_t g_aud_total = 0;                           // blocks produced since boot
static volatile float    g_rms_avg   = -120.0f;                     // ~200 ms smoothed level for the serial line
static volatile bool     g_mic_ok    = false;                       // false while the data line is constant

/* Clip capture: audioTask copies int16 samples into this ring while g_cap_left > 0; handleClip() streams them out. */
#define CAP_RING 16384                                              // 1 s of audio = 32 kB
static int16_t           g_cap_buf[CAP_RING];
static volatile uint32_t g_cap_head = 0, g_cap_tail = 0;           // head: audioTask writes, tail: handleClip reads
static volatile uint32_t g_cap_left = 0;                           // samples still to capture (0 = idle)
static volatile uint32_t g_cap_drop = 0;                           // samples lost because the client was too slow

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
static uint32_t g_r_ir[PPG_RING], g_r_red[PPG_RING];  // waveform ring for the page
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

/* Port of pulmo_ppg_analyse() from the project (pulmo_logic.c). Returns 0 on success. */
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

/* ------------------------------------------------------------------ web page */
static const char PAGE[] PROGMEM = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PulmoScan Live</title>
<style>
:root{--bg:#f4f6f8;--card:#fff;--ink:#16202a;--mute:#5d6b78;--line:#dde3e8;--ir:#c0392b;--red:#2f6fce;--aud:#0b8f8f;--pk:#d98a00;--ok:#1e8e4e;--bad:#c0392b}
@media(prefers-color-scheme:dark){:root{--bg:#10161c;--card:#1a232c;--ink:#e8eef3;--mute:#93a3b1;--line:#2c3844;--ir:#ff7a6b;--red:#6fa6ee;--aud:#35d0c4;--pk:#f0b429;--ok:#4cd08a;--bad:#ff7a6b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.4 system-ui,Segoe UI,Roboto,sans-serif}
main{max-width:980px;margin:0 auto;padding:16px}
header{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:12px}
h1{font-size:20px;margin:0}.sub{color:var(--mute);font-size:13px}
.pill{padding:3px 10px;border-radius:99px;font-size:12px;border:1px solid var(--line);background:var(--card)}
.pill.ok{color:var(--ok);border-color:var(--ok)}.pill.bad{color:var(--bad);border-color:var(--bad)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:12px}
.tile,.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}
.tile .k{color:var(--mute);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.tile .v{font-size:28px;font-weight:650;font-variant-numeric:tabular-nums}.tile .u{font-size:13px;color:var(--mute);font-weight:400}
.card{margin-bottom:12px}.card h2{font-size:14px;margin:0 0 6px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}
.lg{font-weight:400;font-size:12px;color:var(--mute)}.lg i{display:inline-block;width:10px;height:3px;margin:0 4px 2px 10px;vertical-align:middle}
canvas{width:100%;height:170px;display:block}
button{font:inherit;padding:6px 14px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
button.on{border-color:var(--bad);color:var(--bad)}
footer{color:var(--mute);font-size:12px;margin-top:8px}
</style></head><body><main>
<header><div><h1>PulmoScan live <span class="sub">proof of concept</span></h1>
<div class="sub">ESP32 + MAX30102 + ICS-43434</div></div>
<div><span id="conn" class="pill bad">connecting&hellip;</span>
<button id="rec">Record</button> <button id="dl" disabled>Download CSV</button></div></header>
<section class="tiles">
<div class="tile"><div class="k">Heart rate</div><div class="v"><span id="hr">--</span> <span class="u">bpm</span></div></div>
<div class="tile"><div class="k">SpO&#8322; (uncalibrated)</div><div class="v"><span id="spo2">--</span> <span class="u">%</span></div></div>
<div class="tile"><div class="k">Finger</div><div class="v" id="finger">--</div></div>
<div class="tile"><div class="k">Mic level</div><div class="v"><span id="lvl">--</span> <span class="u">dBFS</span></div></div>
<div class="tile"><div class="k">Mic status</div><div class="v" id="mic">--</div></div>
</section>
<div class="card"><h2>PPG waveform (last 6 s) <span class="lg"><i style="background:var(--ir)"></i>IR<i style="background:var(--red)"></i>RED &middot; each auto-scaled</span></h2><canvas id="cPpg"></canvas></div>
<div class="card"><h2>Microphone level (last 10 s) <span class="lg"><i style="background:var(--aud)"></i>RMS<i style="background:var(--pk)"></i>peak</span></h2><canvas id="cAud"></canvas></div>
<footer>Research prototype &mdash; not a medical device. SpO&#8322; is an uncalibrated estimate. Keep your finger still and covering the sensor window.</footer>
</main>
<script>
const $=id=>document.getElementById(id), PPG_MAX=600, AUD_MAX=500, PPG_HZ=100, AUD_HZ=50;
let sp=0, sa=0, ir=[], red=[], rms=[], pk=[], recOn=false, rec=[], seqP=0, seqA=0;
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function push(a,b,max){for(const v of b)a.push(v);if(a.length>max)a.splice(0,a.length-max)}
function prep(cv){const d=devicePixelRatio||1,w=cv.clientWidth,h=cv.clientHeight;
 if(cv.width!==Math.round(w*d)){cv.width=Math.round(w*d);cv.height=Math.round(h*d)}
 const c=cv.getContext('2d');c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,w,h);return[c,w,h]}
function trace(c,data,n,w,h,lo,hi,col,padL){
 if(data.length<2)return;c.strokeStyle=col;c.lineWidth=1.6;c.beginPath();
 for(let i=0;i<data.length;i++){const x=padL+(w-padL-4)*(i+(n-data.length))/(n-1);
  const y=h-6-(h-12)*(data[i]-lo)/(hi-lo||1);i?c.lineTo(x,y):c.moveTo(x,y)}c.stroke()}
function drawPpg(){const[c,w,h]=prep($('cPpg'));
 c.strokeStyle=css('--line');c.lineWidth=1;for(let i=1;i<6;i++){const x=w*i/6;c.beginPath();c.moveTo(x,0);c.lineTo(x,h);c.stroke()}
 for(const[d,col]of[[red,css('--red')],[ir,css('--ir')]]){
  if(!d.length)continue;let lo=Math.min(...d),hi=Math.max(...d);if(hi-lo<50){const m=(hi+lo)/2;lo=m-25;hi=m+25}
  trace(c,d,PPG_MAX,w,h,lo,hi,col,4)}}
function drawAud(){const[c,w,h]=prep($('cAud')),L=34;c.font='11px system-ui';c.textBaseline='middle';
 for(let db=0;db>=-100;db-=20){const y=h-6-(h-12)*(db+100)/100;c.strokeStyle=css('--line');c.lineWidth=1;
  c.beginPath();c.moveTo(L,y);c.lineTo(w,y);c.stroke();c.fillStyle=css('--mute');c.fillText(db,2,y)}
 trace(c,pk,AUD_MAX,w,h,-100,0,css('--pk'),L);trace(c,rms,AUD_MAX,w,h,-100,0,css('--aud'),L)}
function conn(ok){const e=$('conn');e.textContent=ok?'live':'disconnected';e.className='pill '+(ok?'ok':'bad')}
async function tick(){
 try{
  const d=await(await fetch('/data?p='+sp+'&a='+sa,{cache:'no-store'})).json();
  if(recOn){d.ir.forEach((v,i)=>rec.push(['ppg',((d.p0+i)/PPG_HZ).toFixed(2),v,d.red[i]]));
            d.rms.forEach((v,i)=>rec.push(['mic',((d.a0+i)/AUD_HZ).toFixed(2),v,d.pk[i]]))}
  push(ir,d.ir,PPG_MAX);push(red,d.red,PPG_MAX);push(rms,d.rms,AUD_MAX);push(pk,d.pk,AUD_MAX);sp=d.pn;sa=d.an;
  $('hr').textContent=d.hr>0?d.hr.toFixed(0):'--';
  $('spo2').textContent=d.spo2>0?d.spo2.toFixed(0):'--';
  const f=$('finger');f.textContent=!d.ppg?'no sensor':d.finger?'detected':'none';f.style.color=d.finger?css('--ok'):css('--mute');
  $('lvl').textContent=d.lvl>-119?d.lvl.toFixed(1):'--';
  const m=$('mic');m.textContent=d.mic?'OK':'NO DATA';m.style.color=d.mic?css('--ok'):css('--bad');
  drawPpg();drawAud();conn(true);
 }catch(e){conn(false)}
 setTimeout(tick,250)}
$('rec').onclick=()=>{recOn=!recOn;$('rec').textContent=recOn?'Stop':'Record';$('rec').className=recOn?'on':'';
 if(recOn){rec=[];$('dl').disabled=true}else $('dl').disabled=!rec.length};
$('dl').onclick=()=>{const t='type,time_s,v1,v2\n'+rec.map(r=>r.join(',')).join('\n')+'\n',
 a=document.createElement('a');a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));
 a.download='pulmoscan_'+new Date().toISOString().replace(/[:.]/g,'-')+'.csv';a.click()};
addEventListener('resize',()=>{drawPpg();drawAud()});
tick();
</script></body></html>
)HTML";

static WebServer server(80);
static float g_hr = -1, g_spo2 = -1;
static int   g_ana_rc = -1;

/* GET /clip?sec=6  ->  16 kHz mono int16 WAV, streamed while it is being recorded (no big RAM buffer needed).
 * This is what the laptop dashboard feeds to the model (same format as the project's SD-card recordings). */
static void wavHeader(uint8_t *h, uint32_t n)
{
  const uint32_t data = n * 2, rate = MIC_FS, byterate = MIC_FS * 2, riff = 36 + data;
  memcpy(h, "RIFF", 4);  memcpy(h + 4, &riff, 4);  memcpy(h + 8, "WAVEfmt ", 8);
  const uint32_t fmt_len = 16; memcpy(h + 16, &fmt_len, 4);
  const uint16_t pcm = 1, ch = 1, align = 2, bits = 16;
  memcpy(h + 20, &pcm, 2); memcpy(h + 22, &ch, 2); memcpy(h + 24, &rate, 4);
  memcpy(h + 28, &byterate, 4); memcpy(h + 32, &align, 2); memcpy(h + 34, &bits, 2);
  memcpy(h + 36, "data", 4); memcpy(h + 40, &data, 4);              // ESP32 is little-endian
}

static void handleClip()
{
  server.sendHeader("Access-Control-Allow-Origin", "*");
  if (!g_mic_ok) { server.send(503, "application/json", "{\"error\":\"mic_no_data\"}"); return; }
  float sec = server.hasArg("sec") ? server.arg("sec").toFloat() : 6.0f;
  if (!(sec >= 1.0f)) sec = 1.0f;
  if (sec > 11.0f) sec = 11.0f;                                    // project maximum is 10.75 s
  const uint32_t n = (uint32_t)(sec * MIC_FS);

  uint8_t hdr[44];
  wavHeader(hdr, n);
  g_cap_tail = g_cap_head;
  g_cap_drop = 0;
  server.setContentLength(44 + n * 2);
  server.send(200, "audio/wav", "");                               // sends the HTTP headers only
  server.sendContent((const char *)hdr, 44);
  g_cap_left = n;

  static int16_t tmp[512];
  uint32_t sent = 0;
  const uint32_t t0 = millis(), limit = (uint32_t)(sec * 1000) + 3000;
  while (sent < n && millis() - t0 < limit) {
    if (g_have_ppg) ppgPoll();                                     // keep the PPG FIFO drained during the clip
    uint32_t avail = g_cap_head - g_cap_tail;
    if (avail == 0) { delay(2); continue; }
    if (avail > 512) avail = 512;
    for (uint32_t k = 0; k < avail; k++) tmp[k] = g_cap_buf[(g_cap_tail + k) % CAP_RING];
    server.sendContent((const char *)tmp, avail * 2);
    g_cap_tail = g_cap_tail + avail;
    sent += avail;
  }
  g_cap_left = 0;
  Serial.printf("clip: %u/%u samples sent, %u dropped\n", (unsigned)sent, (unsigned)n, (unsigned)g_cap_drop);
}

static void handleData()
{
  uint32_t sp = server.arg("p").toInt();
  uint32_t sa = server.arg("a").toInt();

  /* PPG: ring is written only by loop(), which is also where handlers run - no locking needed */
  uint32_t ptot = g_ppg_total;
  uint32_t p0 = (ptot > PPG_RING && sp < ptot - PPG_RING) ? ptot - PPG_RING : sp;
  if (p0 > ptot) p0 = ptot;                          // client ahead (device rebooted): resync
  uint32_t pcnt = ptot - p0; if (pcnt > 200) pcnt = 200;

  /* audio: written by audioTask, so copy under the spinlock */
  static float rms[100], pkv[100];
  uint32_t a0, acnt;
  portENTER_CRITICAL(&g_mux);
  uint32_t atot = g_aud_total;
  a0 = (atot > AUD_RING && sa < atot - AUD_RING) ? atot - AUD_RING : sa;
  if (a0 > atot) a0 = atot;
  acnt = atot - a0; if (acnt > 100) acnt = 100;
  for (uint32_t i = 0; i < acnt; i++) { rms[i] = g_aud_rms[(a0 + i) % AUD_RING]; pkv[i] = g_aud_pk[(a0 + i) % AUD_RING]; }
  portEXIT_CRITICAL(&g_mux);

  String j;
  j.reserve(4096);
  j += "{\"p0\":"; j += p0; j += ",\"pn\":"; j += p0 + pcnt;
  j += ",\"a0\":"; j += a0; j += ",\"an\":"; j += a0 + acnt;
  j += ",\"ir\":[";
  for (uint32_t i = 0; i < pcnt; i++) { if (i) j += ','; j += g_r_ir[(p0 + i) % PPG_RING]; }
  j += "],\"red\":[";
  for (uint32_t i = 0; i < pcnt; i++) { if (i) j += ','; j += g_r_red[(p0 + i) % PPG_RING]; }
  j += "],\"rms\":[";
  for (uint32_t i = 0; i < acnt; i++) { if (i) j += ','; j += String(rms[i], 1); }
  j += "],\"pk\":[";
  for (uint32_t i = 0; i < acnt; i++) { if (i) j += ','; j += String(pkv[i], 1); }
  j += "],\"hr\":"; j += String(g_ana_rc == 0 ? g_hr : -1.0f, 1);
  j += ",\"spo2\":"; j += String(g_ana_rc == 0 ? g_spo2 : -1.0f, 1);
  j += ",\"finger\":"; j += (g_have_ppg && g_last_ir >= FINGER_IR_MIN) ? "true" : "false";
  j += ",\"ppg\":"; j += g_have_ppg ? "true" : "false";
  j += ",\"mic\":"; j += g_mic_ok ? "true" : "false";
  j += ",\"lvl\":"; j += String((float)g_rms_avg, 1);
  j += "}";
  server.sendHeader("Cache-Control", "no-store");
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.send(200, "application/json", j);
}

static void wifiBegin()
{
  if (strlen(WIFI_STA_SSID)) {
    Serial.printf("Wi-Fi: joining \"%s\" ...", WIFI_STA_SSID);
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_STA_SSID, WIFI_STA_PASS);
    for (int i = 0; i < 30 && WiFi.status() != WL_CONNECTED; i++) { delay(500); Serial.print('.'); }
    Serial.println();
    if (WiFi.status() == WL_CONNECTED) {
      MDNS.begin("pulmoscan");
      Serial.printf("Open  http://%s   (or http://pulmoscan.local)\n", WiFi.localIP().toString().c_str());
      return;
    }
    Serial.println("Wi-Fi: router join failed, starting hotspot instead");
  }
  WiFi.persistent(false);                       // don't write Wi-Fi settings to flash
  WiFi.mode(WIFI_AP);
  bool ok = WiFi.softAP(AP_SSID, AP_PASS, 1, 0, 4);   // channel 1, visible, up to 4 clients
  WiFi.setTxPower(WIFI_POWER_11dBm);            // 1-2 m range is plenty; lowers the current spikes that cause brownouts
  Serial.printf("Hotspot %s: SSID \"%s\", password \"%s\"\nOpen  http://%s\n", ok ? "STARTED" : "FAILED TO START",
                AP_SSID, AP_PASS, WiFi.softAPIP().toString().c_str());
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
  Serial.begin(115200);
  delay(500);
  Serial.println("\n=== PulmoScan PoC (web dashboard): ESP32 + MAX30102 + ICS-43434 ===");
  Serial.printf("Reset reason: %s\n", resetReason());

  /* Wi-Fi first: the hotspot then exists even if a sensor is missing or miswired */
  wifiBegin();
  server.on("/", []() { server.send_P(200, "text/html", PAGE); });
  server.on("/data", handleData);
  server.on("/clip", handleClip);
  server.begin();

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
  Serial.println("Setup complete.");
}

void loop()
{
  static uint32_t t_print = 0, t_ana = 0;

  server.handleClient();
  if (g_have_ppg) ppgPoll();

  uint32_t now = millis();
  if (g_have_ppg && now - t_ana >= 1000) {
    t_ana = now;
    g_ana_rc = ppgAnalyse(&g_spo2, &g_hr);
  }

  if (now - t_print >= 2000) {
    t_print = now;
    Serial.printf("[%5lus] mic %s %.1f dBFS | IR %lu finger %s | HR %.0f SpO2 %.0f | clients %d\n", now / 1000,
                  g_mic_ok ? "ok" : "NO DATA", (float)g_rms_avg, (unsigned long)g_last_ir,
                  g_last_ir >= FINGER_IR_MIN ? "yes" : "no",
                  g_ana_rc == 0 ? g_hr : -1.0f, g_ana_rc == 0 ? g_spo2 : -1.0f, WiFi.softAPgetStationNum());
  }
  delay(5);   // MAX30102 FIFO holds 32 samples = 320 ms at 100 sps, so this polling rate is ample
}
