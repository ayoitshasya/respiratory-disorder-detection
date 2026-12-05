/*
 * hal_audio.c - I2S capture of the ICS-43434 (I2S0 RX, 16 kHz, 24-bit data in 32-bit slots, left slot, L/R = GND).
 * A background task converts to int16 and appends to a session buffer in PSRAM (10.75 s max); pulmo_run_session()
 * waits on that buffer, so capture never pauses while a window is being analysed.
 * BCLK = 16 kHz x 2 slots x 32 bit = 1.024 MHz (Task 13 pin map).
 */
#include "driver/i2s_std.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "hal_internal.h"

static const char *TAG = "audio";
static i2s_chan_handle_t s_rx;
static int16_t *s_buf;
static volatile size_t s_n;
static volatile bool s_run;
static SemaphoreHandle_t s_done;

#define CHUNK_FRAMES   1024
#define WARMUP_SAMPLES (PULMO_FS_HZ / 10)   /* discard the first 100 ms: microphone start-up settling */

esp_err_t hal_audio_init(void)
{
    s_buf = heap_caps_malloc(PULMO_MAX_SAMPLES * sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    s_done = xSemaphoreCreateBinary();
    if (!s_buf || !s_done) return ESP_ERR_NO_MEM;

    i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    cc.dma_desc_num = 6;                       /* 6 x 1024 frames of DMA buffering = 384 ms */
    cc.dma_frame_num = CHUNK_FRAMES;
    ESP_ERROR_CHECK(i2s_new_channel(&cc, NULL, &s_rx));

    i2s_std_config_t sc = {
        .clk_cfg  = I2S_STD_CLK_DEFAULT_CONFIG(PULMO_FS_HZ),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = { .mclk = I2S_GPIO_UNUSED, .bclk = PIN_I2S_BCLK, .ws = PIN_I2S_WS, .dout = I2S_GPIO_UNUSED, .din = PIN_I2S_DIN },
    };
    sc.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;  /* L/R pin tied to GND -> data in the left slot */
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(s_rx, &sc));
    return ESP_OK;
}

static void capture_task(void *arg)
{
    int32_t *raw = heap_caps_malloc(CHUNK_FRAMES * sizeof(int32_t), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    size_t skip = WARMUP_SAMPLES;
    while (s_run && raw) {
        size_t bytes = 0;
        if (i2s_channel_read(s_rx, raw, CHUNK_FRAMES * sizeof(int32_t), &bytes, 200) != ESP_OK) continue;
        size_t n = bytes / sizeof(int32_t);
        for (size_t i = 0; i < n && s_n < PULMO_MAX_SAMPLES; i++) {
            if (skip) { skip--; continue; }
            s_buf[s_n++] = (int16_t)(raw[i] >> 16);   /* 24-bit sample is MSB-aligned in 32 bits: keep the top 16 bits */
        }
    }
    free(raw);
    xSemaphoreGive(s_done);
    vTaskDelete(NULL);
}

int hal_audio_start(void *ctx)
{
    (void)ctx;
    s_n = 0;
    s_run = true;
    if (i2s_channel_enable(s_rx) != ESP_OK) return -1;
    xSemaphoreTake(s_done, 0);
    if (xTaskCreatePinnedToCore(capture_task, "capture", 4096, NULL, 20, NULL, 1) != pdPASS) return -1;
    return 0;
}

void hal_audio_stop(void *ctx)
{
    (void)ctx;
    s_run = false;
    xSemaphoreTake(s_done, pdMS_TO_TICKS(500));
    i2s_channel_disable(s_rx);
}

size_t hal_audio_wait(void *ctx, size_t min_samples, uint32_t timeout_ms)
{
    (void)ctx;
    TickType_t t0 = xTaskGetTickCount();
    while (s_n < min_samples && (xTaskGetTickCount() - t0) < pdMS_TO_TICKS(timeout_ms)) vTaskDelay(pdMS_TO_TICKS(10));
    return s_n;
}

const int16_t *hal_audio_buf(void *ctx) { (void)ctx; return s_buf; }

/* Self-test: run the channel for ~150 ms and check that the microphone delivers a non-constant stream. */
int hal_audio_selftest(void)
{
    if (hal_audio_start(NULL) != 0) return -1;
    hal_audio_wait(NULL, 2400, 1000);
    size_t n = s_n;
    hal_audio_stop(NULL);
    if (n < 2400) return -2;
    int16_t mn = 32767, mx = -32768;
    for (size_t i = 0; i < n; i++) { if (s_buf[i] < mn) mn = s_buf[i]; if (s_buf[i] > mx) mx = s_buf[i]; }
    ESP_LOGI(TAG, "self-test: %u samples, min %d max %d", (unsigned)n, mn, mx);
    return (mx - mn) > 0 ? 0 : -3;     /* a floating / dead data line is constant */
}
