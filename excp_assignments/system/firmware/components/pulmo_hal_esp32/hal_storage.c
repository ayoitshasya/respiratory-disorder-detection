/*
 * hal_storage.c - microSD over SPI2 (FATFS). One folder per session:
 *   /sdcard/S0001/rec.wav    16 kHz mono int16 (the whole captured stream)
 *   /sdcard/S0001/meta.json  schema 1 (pulmo_json.c / design_files/sd_meta_example.json)
 *   /sdcard/sync.idx         one line per session not yet imported by the backend
 */
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include "driver/sdspi_host.h"
#include "driver/spi_common.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_vfs_fat.h"
#include "sdmmc_cmd.h"
#include "hal_internal.h"

static const char *TAG = "sd";
static sdmmc_card_t *s_card;
static bool s_mounted;

int hal_storage_init(void)
{
    sdmmc_host_t host = SDSPI_HOST_DEFAULT();
    host.slot = SPI2_HOST;
    spi_bus_config_t bus = { .mosi_io_num = PIN_SD_MOSI, .miso_io_num = PIN_SD_MISO, .sclk_io_num = PIN_SD_SCK,
                             .quadwp_io_num = -1, .quadhd_io_num = -1, .max_transfer_sz = 16 * 1024 };
    if (spi_bus_initialize(host.slot, &bus, SDSPI_DEFAULT_DMA) != ESP_OK) return -1;
    sdspi_device_config_t slot = SDSPI_DEVICE_CONFIG_DEFAULT();
    slot.gpio_cs = PIN_SD_CS;
    slot.host_id = host.slot;
    esp_vfs_fat_sdmmc_mount_config_t mc = { .format_if_mount_failed = false, .max_files = 4, .allocation_unit_size = 16 * 1024 };
    esp_err_t e = esp_vfs_fat_sdspi_mount("/sdcard", &host, &slot, &mc, &s_card);
    s_mounted = (e == ESP_OK);
    if (!s_mounted) ESP_LOGW(TAG, "mount failed: %s", esp_err_to_name(e));
    return s_mounted ? 0 : -2;
}

bool hal_storage_mounted(void) { return s_mounted; }

int hal_storage_save(void *ctx, const pulmo_session_t *s, const int16_t *pcm, size_t n)
{
    (void)ctx;
    if (!s_mounted) return -1;
    char dir[40], path[64];
    snprintf(dir, sizeof dir, "/sdcard/%s", s->session);
    mkdir(dir, 0775);

    snprintf(path, sizeof path, "%s/rec.wav", dir);
    FILE *f = fopen(path, "wb");
    if (!f) return -2;
    uint8_t hdr[44];
    pulmo_wav_header(hdr, (uint32_t)n, PULMO_FS_HZ);
    int ok = fwrite(hdr, 1, 44, f) == 44;
    for (size_t off = 0; ok && off < n; off += 4096) {                 /* 8 kB blocks */
        size_t m = (n - off) < 4096 ? (n - off) : 4096;
        ok = fwrite(pcm + off, sizeof(int16_t), m, f) == m;
    }
    ok = (fclose(f) == 0) && ok;
    if (!ok) return -3;

    char *js = heap_caps_malloc(4096, MALLOC_CAP_8BIT);
    if (!js) return -4;
    int len = pulmo_session_json(s, js, 4096);
    int rc = -5;
    if (len > 0) {
        snprintf(path, sizeof path, "%s/meta.json", dir);
        f = fopen(path, "wb");
        if (f) { rc = (fwrite(js, 1, (size_t)len, f) == (size_t)len) ? 0 : -6; fclose(f); }
    }
    free(js);
    if (rc == 0) {
        f = fopen("/sdcard/sync.idx", "ab");
        if (f) { fprintf(f, "%s\n", s->session); fclose(f); }
    }
    return rc;
}
