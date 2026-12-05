/*
 * hal_ui.c - status RGB LED (WS2812B on IO48, RMT) and alert buzzer (LEDC 2.7 kHz on IO14 -> Q1 AO3400A).
 * Colours follow Task 12 Fig. 12-1c: green Normal, amber Crackle/Wheeze, red Both, white INVALID,
 * blue blink = "press firmly, keep still", amber = low battery, red = fault, yellow flash = SD error.
 */
#include "driver/ledc.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "led_strip.h"
#include "hal_internal.h"

static led_strip_handle_t s_strip;

static void led(uint8_t r, uint8_t g, uint8_t b)
{
    if (!s_strip) return;
    led_strip_set_pixel(s_strip, 0, r, g, b);
    led_strip_refresh(s_strip);
}

static void buzz(uint32_t on_ms)
{
    ledc_set_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0, 512);       /* 50 % duty of 10 bit */
    ledc_update_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0);
    vTaskDelay(pdMS_TO_TICKS(on_ms));
    ledc_set_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0, 0);
    ledc_update_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0);
}

static void beeps(int n, uint32_t on_ms, uint32_t off_ms)
{
    for (int i = 0; i < n; i++) { buzz(on_ms); vTaskDelay(pdMS_TO_TICKS(off_ms)); }
}

void hal_ui_init(void)
{
    led_strip_config_t sc = { .strip_gpio_num = PIN_RGB, .max_leds = 1, .led_model = LED_MODEL_WS2812,
                              .color_component_format = LED_STRIP_COLOR_COMPONENT_FMT_GRB };
    led_strip_rmt_config_t rc = { .clk_src = RMT_CLK_SRC_DEFAULT, .resolution_hz = 10 * 1000 * 1000 };
    if (led_strip_new_rmt_device(&sc, &rc, &s_strip) != ESP_OK) s_strip = NULL;

    ledc_timer_config_t t = { .speed_mode = LEDC_LOW_SPEED_MODE, .duty_resolution = LEDC_TIMER_10_BIT,
                              .timer_num = LEDC_TIMER_0, .freq_hz = 2700, .clk_cfg = LEDC_AUTO_CLK };
    ledc_timer_config(&t);
    ledc_channel_config_t c = { .gpio_num = PIN_BUZ, .speed_mode = LEDC_LOW_SPEED_MODE, .channel = LEDC_CHANNEL_0,
                                .timer_sel = LEDC_TIMER_0, .duty = 0, .hpoint = 0 };
    ledc_channel_config(&c);
    led(0, 0, 0);
}

void hal_ui_state(void *ctx, int state, int hint)
{
    (void)ctx;
    switch (state) {
    case PS_BOOT:    led(0, 0, 20); break;
    case PS_IDLE:    led(0, 20, 0); break;                         /* green (breathing effect: see ui timer in main) */
    case PS_CAPTURE:
        if (hint == PH_PRESS_FIRMLY) { led(0, 0, 60); vTaskDelay(pdMS_TO_TICKS(150)); led(0, 0, 0); vTaskDelay(pdMS_TO_TICKS(150)); }
        led(0, 40, 40);                                            /* cyan: recording */
        break;
    case PS_ANALYSE: led(40, 0, 40); break;                        /* magenta: computing */
    case PS_RESULT:
        if (hint == PH_SD_FAIL) { led(40, 40, 0); vTaskDelay(pdMS_TO_TICKS(200)); }
        break;
    case PS_SYNC:    led(0, 0, 60); break;
    case PS_SLEEP:   led(0, 0, 0); break;
    case PS_FAULT:   led(80, 0, 0); beeps(3, 150, 150); break;
    }
    if (hint == PH_LOW_BATTERY) led(60, 30, 0);
}

void hal_ui_result(void *ctx, const pulmo_session_t *s)
{
    (void)ctx;
    switch (s->result.cls) {
    case 0:  led(0, 80, 0); break;                                 /* Normal: green */
    case 1:
    case 2:  led(80, 40, 0); break;                                /* Crackle / Wheeze: amber */
    case 3:  led(80, 0, 0); break;                                 /* Both: red */
    default: led(60, 60, 60); beeps(2, 80, 100); return;           /* INVALID: white + 2 short beeps */
    }
    if (s->result.cls > 0) beeps(3, 200, 200);                     /* abnormal: 3 x 0.2 s */
}
