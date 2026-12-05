/* hal_esp32.h - ESP32-S3 implementation of the pulmo_hal_t table (PulmoScan Rev A.1 pin map, Task 13). */
#ifndef HAL_ESP32_H
#define HAL_ESP32_H

#include <stdbool.h>
#include "pulmo_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Rev A.1 pin map (design_files/pinmap_esp32s3.csv) ---- */
#define PIN_I2S_BCLK   4
#define PIN_I2S_WS     5
#define PIN_I2S_DIN    6
#define PIN_PPG_INT    7
#define PIN_IMU_INT    15
#define PIN_I2C_SDA    8
#define PIN_I2C_SCL    9
#define PIN_SD_CS      10
#define PIN_SD_MOSI    11
#define PIN_SD_SCK     12
#define PIN_SD_MISO    13
#define PIN_BUZ        14
#define PIN_RGB        48
#define PIN_BTN_CAP    1
#define PIN_BTN_MODE   2
#define PIN_CHG_STAT   38
#define PIN_CHG_PG     39

#define HW_REV         "A.1"
#define FW_VERSION     "0.1.0"
#define DEVICE_ID      "PS-0001"

typedef enum { BTN_NONE = 0, BTN_CAP, BTN_CAP_LONG, BTN_MODE } hal_button_t;

/* Initialise all peripherals; fills the table and the configuration (model quantisation read from the .tflite). */
int  hal_init(pulmo_hal_t *h, pulmo_cfg_t *cfg);
/* Self-test of Fig. 12-1a: mic level, MAX30102 ID, MAX17048, SD mount. Returns 0 on success, else error bits. */
int  hal_selftest(void);
/* Blocks up to timeout_ms for a button event (30 ms debounce; CAP held >= 3 s -> BTN_CAP_LONG). */
hal_button_t hal_button_wait(uint32_t timeout_ms);
float hal_soc_pct(void);
bool  hal_usb_present(void);
/* Identity fields for the next session (increments the session counter kept in NVS). */
void  hal_next_session(pulmo_session_t *s);
void  hal_set_subject(const char *code);          /* written by BLE control point */
void  hal_deep_sleep(void);

/* UI: state / result presentation (Fig. 12-1c). */
void hal_ui_init(void);
void hal_ui_state(void *ctx, int state, int hint);
void hal_ui_result(void *ctx, const pulmo_session_t *s);

/* BLE: advertising + result notification. */
void hal_ble_init(void);
void hal_ble_notify_result(const pulmo_session_t *s);
bool hal_ble_connected(void);

/* error bits of hal_selftest() */
#define SELFTEST_E_MIC    0x01
#define SELFTEST_E_PPG    0x02
#define SELFTEST_E_GAUGE  0x04
#define SELFTEST_E_SD     0x08

#ifdef __cplusplus
}
#endif
#endif
