/*
 * main.c - PulmoScan firmware entry point (ESP32-S3, ESP-IDF).
 *
 * app_main() is the "main function" of the device: it initialises the hardware, runs the self-test of Fig. 12-1a,
 * then loops in the top-level state machine of Fig. 12-3 (pulmo_fsm_step):
 *
 *   BOOT -> IDLE -(CAP)-> CAPTURE/ANALYSE (pulmo_run_session) -> RESULT -> IDLE ... SYNC, SLEEP, FAULT
 *
 * All decisions live in the portable pulmo_core component (host-tested, see ../host); this file only wires
 * events (buttons, timers, BLE) to the state machine and shows the state on the LED.
 */
#include <stdio.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "hal_esp32.h"
#include "pulmo_core.h"

static const char *TAG = "pulmo";

#define IDLE_SLEEP_MS     60000     /* idle > 60 s -> deep sleep */
#define RESULT_HOLD_MS     5000     /* hold result 5 s or until CAP */
#define SYNC_TIMEOUT_MS   30000
#define FAULT_SLEEP_MS    10000

static pulmo_hal_t g_hal;
static pulmo_cfg_t g_cfg;
static pulmo_dsp_ws_t g_ws;
static int8_t *g_mel_q;
static pulmo_session_t g_sess;

static float *psram_floats(size_t n) { return heap_caps_calloc(n, sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT); }

static void alloc_workspace(void)
{
    g_ws.sig = psram_floats(PULMO_WS_SIG_FLOATS);
    g_ws.mel = psram_floats(PULMO_WS_MEL_FLOATS);
    g_ws.scratch = heap_caps_calloc(PULMO_WS_SCRATCH_FLOATS, sizeof(float), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);   /* FFT: internal RAM, fast */
    g_mel_q = heap_caps_malloc(PULMO_N_MELS * PULMO_FRAMES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!g_ws.sig || !g_ws.mel || !g_ws.scratch || !g_mel_q) { ESP_LOGE(TAG, "workspace allocation failed"); abort(); }
}

void app_main(void)
{
    pulmo_fsm_t fsm;
    pulmo_fsm_init(&fsm);
    pulmo_dsp_init();
    alloc_workspace();
    int init_rc = hal_init(&g_hal, &g_cfg);
    ESP_LOGI(TAG, "PulmoScan fw %s hw %s  (init %d)  input scale %.5f zp %d", FW_VERSION, HW_REV, init_rc, g_cfg.in_scale, g_cfg.in_zp);

    int64_t state_since = esp_timer_get_time() / 1000;
    int last_state = -1;

    for (;;) {
        const int now_ms = (int)(esp_timer_get_time() / 1000);
        if (fsm.state != last_state) {
            ESP_LOGI(TAG, "state -> %s", pulmo_state_name(fsm.state));
            hal_ui_state(NULL, fsm.state, 0);
            last_state = fsm.state;
            state_since = now_ms;
        }
        const float soc = hal_soc_pct();
        const bool usb = hal_usb_present();

        switch (fsm.state) {
        case PS_BOOT: {
            int e = hal_selftest();                                   /* mic level, MAX30102 ID, MAX17048, SD mount */
            pulmo_fsm_step(&fsm, e == 0 ? PEV_SELFTEST_OK : PEV_SELFTEST_FAIL, soc, usb);
            if (e) vTaskDelay(pdMS_TO_TICKS(500));                    /* retry init after a short pause */
            break;
        }
        case PS_IDLE: {
            hal_button_t b = hal_button_wait(100);
            if (b == BTN_CAP) {
                if (soc >= 0 && soc < 10.0f && !usb) hal_ui_state(NULL, PS_IDLE, PH_LOW_BATTERY);
                pulmo_fsm_step(&fsm, PEV_CAP, soc < 0 ? 100.0f : soc, usb);          /* unknown SoC (gauge absent) does not block */
            } else if (b == BTN_MODE) pulmo_fsm_step(&fsm, PEV_MODE, soc, usb);
            else if (now_ms - state_since > IDLE_SLEEP_MS) pulmo_fsm_step(&fsm, PEV_IDLE_TIMEOUT, soc, usb);
            if (fsm.state == PS_SLEEP) hal_deep_sleep();
            break;
        }
        case PS_CAPTURE: {
            hal_next_session(&g_sess);
            int rc = pulmo_run_session(&g_hal, &g_cfg, &g_ws, g_mel_q, &g_sess);   /* Fig. 12-1b + 12-1c */
            ESP_LOGI(TAG, "%s: status %d class %s conf %.2f windows %d/%d", g_sess.session, g_sess.status,
                     pulmo_class_name(g_sess.result.cls), g_sess.result.conf, g_sess.n_valid, g_sess.n_windows);
            hal_ble_notify_result(&g_sess);
            pulmo_fsm_step(&fsm, rc != PE_OK ? PEV_SESSION_FAULT : (g_sess.status == PSS_VALID ? PEV_SESSION_VALID : PEV_SESSION_INVALID), soc, usb);
            break;
        }
        case PS_RESULT: {
            hal_button_t b = hal_button_wait(100);
            if (b == BTN_CAP || now_ms - state_since > RESULT_HOLD_MS) pulmo_fsm_step(&fsm, PEV_RESULT_DONE, soc, usb);
            break;
        }
        case PS_SYNC: {
            /* BLE is already advertising/connected; SD import is done by the PC tool. Leave on timeout or MODE. */
            hal_button_t b = hal_button_wait(100);
            if (b == BTN_MODE || now_ms - state_since > SYNC_TIMEOUT_MS) pulmo_fsm_step(&fsm, PEV_SYNC_DONE, soc, usb);
            break;
        }
        case PS_FAULT: {
            hal_button_t b = hal_button_wait(100);
            if (b == BTN_CAP_LONG) pulmo_fsm_step(&fsm, PEV_REBOOT_HOLD, soc, usb);
            else if (now_ms - state_since > FAULT_SLEEP_MS) { pulmo_fsm_step(&fsm, PEV_FAULT_TIMEOUT, soc, usb); hal_deep_sleep(); }
            break;
        }
        case PS_SLEEP:
        default:
            hal_deep_sleep();                                            /* returns only via reset on wake */
            break;
        }
    }
}
