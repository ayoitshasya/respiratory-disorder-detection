/*
 * hal_esp32.c - glue: fills pulmo_hal_t, buttons, battery/charger, NVS counters, self-test, deep sleep.
 */
#include <stdio.h>
#include <string.h>
#include <time.h>
#include "driver/gpio.h"
#include "esp_log.h"
#include "esp_sleep.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "nvs.h"
#include "nvs_flash.h"
#include "hal_internal.h"

static const char *TAG = "hal";
QueueHandle_t g_cmd_queue;                 /* hal_button_t events (GPIO ISR + BLE) */
static char s_subject[24] = "SUBJ-000";
static uint32_t s_cap_down_ms;

static uint32_t hal_millis(void *ctx) { (void)ctx; return (uint32_t)(esp_timer_get_time() / 1000); }

static void IRAM_ATTR btn_isr(void *arg)
{
    int pin = (int)(intptr_t)arg;
    int level = gpio_get_level(pin);
    uint32_t now = (uint32_t)(esp_timer_get_time() / 1000);
    BaseType_t hp = pdFALSE;
    int ev = BTN_NONE;
    if (pin == PIN_BTN_CAP) {                                  /* active low */
        if (!level) s_cap_down_ms = now;
        else if (s_cap_down_ms) { ev = (now - s_cap_down_ms >= 3000) ? BTN_CAP_LONG : ((now - s_cap_down_ms >= 30) ? BTN_CAP : BTN_NONE); s_cap_down_ms = 0; }   /* 30 ms debounce */
    } else if (pin == PIN_BTN_MODE && !level) ev = BTN_MODE;
    if (ev != BTN_NONE) xQueueSendFromISR(g_cmd_queue, &ev, &hp);
    if (hp) portYIELD_FROM_ISR();
}

int hal_init(pulmo_hal_t *h, pulmo_cfg_t *cfg)
{
    esp_err_t e = nvs_flash_init();
    if (e == ESP_ERR_NVS_NO_FREE_PAGES || e == ESP_ERR_NVS_NEW_VERSION_FOUND) { nvs_flash_erase(); nvs_flash_init(); }
    g_cmd_queue = xQueueCreate(8, sizeof(int));

    hal_ui_init();

    gpio_config_t io = { .pin_bit_mask = (1ULL << PIN_BTN_CAP) | (1ULL << PIN_BTN_MODE), .mode = GPIO_MODE_INPUT, .intr_type = GPIO_INTR_ANYEDGE };
    gpio_config(&io);                                          /* external 10 k pull-ups (R15, R16) */
    gpio_config_t ci = { .pin_bit_mask = (1ULL << PIN_CHG_STAT) | (1ULL << PIN_CHG_PG), .mode = GPIO_MODE_INPUT };
    gpio_config(&ci);
    gpio_install_isr_service(0);
    gpio_isr_handler_add(PIN_BTN_CAP, btn_isr, (void *)(intptr_t)PIN_BTN_CAP);
    gpio_isr_handler_add(PIN_BTN_MODE, btn_isr, (void *)(intptr_t)PIN_BTN_MODE);

    ESP_ERROR_CHECK(hal_audio_init());
    hal_sensors_init();
    hal_storage_init();                                        /* a missing card is reported by the self-test, not fatal */

    pulmo_cfg_default(cfg);
    int rc = hal_infer_init(&cfg->in_scale, &cfg->in_zp);
    if (rc != 0) ESP_LOGE(TAG, "inference init failed (%d): sessions will fault with E-INF until a model is flashed", rc);

    nvs_handle_t n;
    if (nvs_open("pulmo", NVS_READONLY, &n) == ESP_OK) { size_t l = sizeof s_subject; nvs_get_str(n, "subject", s_subject, &l); nvs_close(n); }

    memset(h, 0, sizeof *h);
    h->audio_start = hal_audio_start;
    h->audio_stop  = hal_audio_stop;
    h->audio_wait  = hal_audio_wait;
    h->audio_buf   = hal_audio_buf;
    h->infer       = hal_infer_run;
    h->vitals      = hal_sensors_vitals;
    h->ui_state    = hal_ui_state;
    h->ui_result   = hal_ui_result;
    h->store       = hal_storage_save;
    h->millis      = hal_millis;
    hal_ble_init();
    return rc;
}

int hal_selftest(void)
{
    int e = 0;
    if (hal_audio_selftest() != 0) e |= SELFTEST_E_MIC;
    int s = hal_sensors_selftest();
    if (s & 1) e |= SELFTEST_E_PPG;
    if (s & 2) e |= SELFTEST_E_GAUGE;
    if (!hal_storage_mounted()) e |= SELFTEST_E_SD;
    ESP_LOGI(TAG, "self-test result 0x%02x", e);
    return e;
}

hal_button_t hal_button_wait(uint32_t timeout_ms)
{
    int ev = BTN_NONE;
    if (xQueueReceive(g_cmd_queue, &ev, pdMS_TO_TICKS(timeout_ms)) != pdTRUE) return BTN_NONE;
    return (hal_button_t)ev;
}

float hal_soc_pct(void)     { return hal_sensors_soc(); }
bool  hal_usb_present(void) { return gpio_get_level(PIN_CHG_PG) == 0; }     /* BQ24074 /PGOOD is active low */

void hal_set_subject(const char *code)
{
    strlcpy(s_subject, code, sizeof s_subject);
    nvs_handle_t n;
    if (nvs_open("pulmo", NVS_READWRITE, &n) == ESP_OK) { nvs_set_str(n, "subject", s_subject); nvs_commit(n); nvs_close(n); }
}

void hal_next_session(pulmo_session_t *s)
{
    uint32_t no = 0;
    nvs_handle_t n;
    if (nvs_open("pulmo", NVS_READWRITE, &n) == ESP_OK) {
        nvs_get_u32(n, "sess_no", &no);
        no++;
        nvs_set_u32(n, "sess_no", no);
        nvs_commit(n);
        nvs_close(n);
    }
    snprintf(s->session, sizeof s->session, "S%04u", (unsigned)(no % 10000));
    strlcpy(s->device_id, DEVICE_ID, sizeof s->device_id);
    strlcpy(s->hw_rev, HW_REV, sizeof s->hw_rev);
    strlcpy(s->fw, FW_VERSION, sizeof s->fw);
    strlcpy(s->model, "L1-0.1", sizeof s->model);
    strlcpy(s->subject_code, s_subject, sizeof s->subject_code);
    time_t t = time(NULL);
    struct tm tm;
    gmtime_r(&t, &tm);
    strftime(s->ts, sizeof s->ts, "%Y-%m-%dT%H:%M:%SZ", &tm);
}

void hal_deep_sleep(void)
{
    hal_ui_state(NULL, PS_SLEEP, 0);
    /* wake on CAP (IO1) or MODE (IO2), both RTC-capable, active low */
    esp_sleep_enable_ext1_wakeup((1ULL << PIN_BTN_CAP) | (1ULL << PIN_BTN_MODE), ESP_EXT1_WAKEUP_ANY_LOW);
    esp_deep_sleep_start();
}
