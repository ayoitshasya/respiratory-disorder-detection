/*
 * hal_sensors.c - I2C0 (SDA IO8, SCL IO9, 100 kHz, external 4.7 k pull-ups): MAX30102 PPG (0x57),
 * LSM6DSO IMU (0x6A), MAX17048 fuel gauge (0x36).  A 25 Hz task keeps a 6 s PPG history and a 1 s accelerometer
 * history so that vitals() at the start of a capture only has to run the portable maths in pulmo_logic.c.
 */
#include <string.h>
#include "driver/i2c_master.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "hal_internal.h"

static const char *TAG = "sensors";
#define PPG_FS    100
#define PPG_N     (6 * PPG_FS)
#define IMU_N     100

static i2c_master_bus_handle_t s_bus;
static i2c_master_dev_handle_t s_ppg, s_imu, s_gauge;
static uint32_t s_red[PPG_N], s_ir[PPG_N];
static float s_ax[IMU_N], s_ay[IMU_N], s_az[IMU_N];
static volatile size_t s_ppg_n;           /* samples currently in the history (<= PPG_N) */
static volatile size_t s_imu_n;
static portMUX_TYPE s_mux = portMUX_INITIALIZER_UNLOCKED;
static bool s_have_ppg, s_have_imu, s_have_gauge;

static esp_err_t rd(i2c_master_dev_handle_t d, uint8_t reg, uint8_t *buf, size_t n)
{
    return i2c_master_transmit_receive(d, &reg, 1, buf, n, 50);
}

static esp_err_t wr(i2c_master_dev_handle_t d, uint8_t reg, uint8_t val)
{
    uint8_t b[2] = { reg, val };
    return i2c_master_transmit(d, b, 2, 50);
}

static i2c_master_dev_handle_t add_dev(uint8_t addr)
{
    i2c_device_config_t dc = { .dev_addr_length = I2C_ADDR_BIT_LEN_7, .device_address = addr, .scl_speed_hz = 100000 };
    i2c_master_dev_handle_t h = NULL;
    i2c_master_bus_add_device(s_bus, &dc, &h);
    return h;
}

static void sensor_task(void *arg)
{
    TickType_t last = xTaskGetTickCount();
    for (;;) {
        vTaskDelayUntil(&last, pdMS_TO_TICKS(40));                       /* 25 Hz */
        if (s_have_ppg) {
            uint8_t wp, rp;
            if (rd(s_ppg, 0x04, &wp, 1) == ESP_OK && rd(s_ppg, 0x06, &rp, 1) == ESP_OK) {
                int avail = (wp - rp) & 0x1F;                           /* 5-bit pointers, 32-deep FIFO */
                while (avail-- > 0) {
                    uint8_t d[6];
                    if (rd(s_ppg, 0x07, d, 6) != ESP_OK) break;
                    uint32_t red = (((uint32_t)d[0] << 16) | (d[1] << 8) | d[2]) & 0x3FFFF;   /* 18 bit */
                    uint32_t ir  = (((uint32_t)d[3] << 16) | (d[4] << 8) | d[5]) & 0x3FFFF;
                    portENTER_CRITICAL(&s_mux);
                    memmove(s_red, s_red + 1, (PPG_N - 1) * sizeof(uint32_t));
                    memmove(s_ir, s_ir + 1, (PPG_N - 1) * sizeof(uint32_t));
                    s_red[PPG_N - 1] = red; s_ir[PPG_N - 1] = ir;
                    if (s_ppg_n < PPG_N) s_ppg_n++;
                    portEXIT_CRITICAL(&s_mux);
                }
            }
        }
        if (s_have_imu) {
            uint8_t d[6];
            if (rd(s_imu, 0x28, d, 6) == ESP_OK) {                       /* OUTX_L_A .. OUTZ_H_A, +-2 g: 0.061 mg/LSB */
                const float k = 0.000061f;
                float x = (int16_t)(d[0] | (d[1] << 8)) * k, y = (int16_t)(d[2] | (d[3] << 8)) * k, z = (int16_t)(d[4] | (d[5] << 8)) * k;
                portENTER_CRITICAL(&s_mux);
                memmove(s_ax, s_ax + 1, (IMU_N - 1) * sizeof(float)); memmove(s_ay, s_ay + 1, (IMU_N - 1) * sizeof(float));
                memmove(s_az, s_az + 1, (IMU_N - 1) * sizeof(float));
                s_ax[IMU_N - 1] = x; s_ay[IMU_N - 1] = y; s_az[IMU_N - 1] = z;
                if (s_imu_n < IMU_N) s_imu_n++;
                portEXIT_CRITICAL(&s_mux);
            }
        }
    }
}

esp_err_t hal_sensors_init(void)
{
    i2c_master_bus_config_t bc = { .i2c_port = I2C_NUM_0, .sda_io_num = PIN_I2C_SDA, .scl_io_num = PIN_I2C_SCL,
                                   .clk_source = I2C_CLK_SRC_DEFAULT, .glitch_ignore_cnt = 7, .flags.enable_internal_pullup = false };
    ESP_ERROR_CHECK(i2c_new_master_bus(&bc, &s_bus));
    s_ppg = add_dev(0x57); s_imu = add_dev(0x6A); s_gauge = add_dev(0x36);

    uint8_t id = 0;
    s_have_ppg = (rd(s_ppg, 0xFF, &id, 1) == ESP_OK && id == 0x15);   /* MAX30102 part ID */
    if (s_have_ppg) {
        wr(s_ppg, 0x09, 0x40); vTaskDelay(pdMS_TO_TICKS(10));         /* reset */
        wr(s_ppg, 0x08, 0x10);                                        /* FIFO: no averaging, rollover on */
        wr(s_ppg, 0x09, 0x03);                                        /* SpO2 mode (red + IR) */
        wr(s_ppg, 0x0A, 0x27);                                        /* 4096 nA range, 100 sps, 411 us pulse (18 bit) */
        wr(s_ppg, 0x0C, 0x24); wr(s_ppg, 0x0D, 0x24);                 /* LED currents ~7 mA */
    }
    s_have_imu = (rd(s_imu, 0x0F, &id, 1) == ESP_OK && id == 0x6C);   /* LSM6DSO WHO_AM_I */
    if (s_have_imu) wr(s_imu, 0x10, 0x40);                            /* accel 104 Hz, +-2 g */
    uint8_t v[2];
    s_have_gauge = (rd(s_gauge, 0x08, v, 2) == ESP_OK);               /* VERSION register */
    ESP_LOGI(TAG, "MAX30102 %s, LSM6DSO %s, MAX17048 %s", s_have_ppg ? "ok" : "absent", s_have_imu ? "ok" : "absent", s_have_gauge ? "ok" : "absent");

    xTaskCreate(sensor_task, "sensors", 4096, NULL, 6, NULL);
    return ESP_OK;
}

int hal_sensors_selftest(void)
{
    uint8_t id = 0, v[2];
    int e = 0;
    if (!(rd(s_ppg, 0xFF, &id, 1) == ESP_OK && id == 0x15)) e |= 1;
    if (rd(s_gauge, 0x08, v, 2) != ESP_OK) e |= 2;
    return e;
}

float hal_sensors_soc(void)
{
    uint8_t d[2];
    if (!s_have_gauge || rd(s_gauge, 0x04, d, 2) != ESP_OK) return -1.0f;
    return (float)d[0] + (float)d[1] / 256.0f;                         /* SOC register: 1 %/LSB high byte */
}

int hal_sensors_vitals(void *ctx, pulmo_vitals_t *v)
{
    (void)ctx;
    v->spo2 = v->hr = v->resp_rate = -1.0f;
    v->motion_ok = 1;
    v->battery_pct = hal_sensors_soc();

    static uint32_t red[PPG_N], ir[PPG_N];
    static float ax[IMU_N], ay[IMU_N], az[IMU_N];
    size_t np, ni;
    portENTER_CRITICAL(&s_mux);
    np = s_ppg_n; ni = s_imu_n;
    memcpy(red, s_red, sizeof red); memcpy(ir, s_ir, sizeof ir);
    memcpy(ax, s_ax, sizeof ax); memcpy(ay, s_ay, sizeof ay); memcpy(az, s_az, sizeof az);
    portEXIT_CRITICAL(&s_mux);

    if (np >= PPG_N) pulmo_ppg_analyse(red, ir, PPG_N, (float)PPG_FS, &v->spo2, &v->hr);
    if (ni >= IMU_N) v->motion_ok = pulmo_motion_ok(ax, ay, az, IMU_N, 0.05f);
    return 0;
}
