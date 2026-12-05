/*
 * hal_ble.c - NimBLE peripheral. GATT profile of Task 13 section 3.5 (subset implemented here):
 *   Device info (read)   hw_rev, fw, model, device id
 *   Result (notify)      session, class, 4 x uint8 probabilities, SpO2, HR, battery
 *   Control (write)      0x01 START_CAPTURE | 0x02 SYNC_BEGIN (reserved) | 0x03 SET_SUBJECT "<code>" | 0x04 TIME_SYNC <uint32 unix>
 * NOT implemented in this revision: WAV offload (Transfer) and OTA model update. Sessions are moved by SD card
 * (device_sim/import_sd.py imports them into the backend).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include "esp_log.h"
#include "host/ble_hs.h"
#include "host/util/util.h"
#include "nimble/nimble_port.h"
#include "nimble/nimble_port_freertos.h"
#include "services/gap/ble_svc_gap.h"
#include "services/gatt/ble_svc_gatt.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "hal_internal.h"

static const char *TAG = "ble";
static uint16_t s_conn = BLE_HS_CONN_HANDLE_NONE;
static uint16_t s_result_handle;
extern QueueHandle_t g_cmd_queue;      /* defined in hal_esp32.c: BLE START_CAPTURE becomes a button event */

/* 128-bit UUIDs (allocated for this project; replace if a SIG/commercial allocation is needed) */
static const ble_uuid128_t UUID_SVC  = BLE_UUID128_INIT(0x01, 0x00, 0x53, 0x50, 0x4C, 0x55, 0x4D, 0x4F, 0x00, 0x00, 0x53, 0x43, 0x41, 0x4E, 0xA0, 0x00);
static const ble_uuid128_t UUID_INFO = BLE_UUID128_INIT(0x02, 0x00, 0x53, 0x50, 0x4C, 0x55, 0x4D, 0x4F, 0x00, 0x00, 0x53, 0x43, 0x41, 0x4E, 0xA0, 0x00);
static const ble_uuid128_t UUID_RES  = BLE_UUID128_INIT(0x03, 0x00, 0x53, 0x50, 0x4C, 0x55, 0x4D, 0x4F, 0x00, 0x00, 0x53, 0x43, 0x41, 0x4E, 0xA0, 0x00);
static const ble_uuid128_t UUID_CTRL = BLE_UUID128_INIT(0x04, 0x00, 0x53, 0x50, 0x4C, 0x55, 0x4D, 0x4F, 0x00, 0x00, 0x53, 0x43, 0x41, 0x4E, 0xA0, 0x00);

static int access_cb(uint16_t conn, uint16_t attr, struct ble_gatt_access_ctxt *ctxt, void *arg)
{
    const ble_uuid_t *u = ctxt->chr->uuid;
    if (ble_uuid_cmp(u, &UUID_INFO.u) == 0 && ctxt->op == BLE_GATT_ACCESS_OP_READ_CHR) {
        char info[96];
        int n = snprintf(info, sizeof info, "hw=%s;fw=%s;id=%s", HW_REV, FW_VERSION, DEVICE_ID);
        return os_mbuf_append(ctxt->om, info, n) == 0 ? 0 : BLE_ATT_ERR_INSUFFICIENT_RES;
    }
    if (ble_uuid_cmp(u, &UUID_CTRL.u) == 0 && ctxt->op == BLE_GATT_ACCESS_OP_WRITE_CHR) {
        uint8_t buf[40];
        uint16_t len = OS_MBUF_PKTLEN(ctxt->om);
        if (len < 1 || len > sizeof buf) return BLE_ATT_ERR_INVALID_ATTR_VALUE_LEN;
        ble_hs_mbuf_to_flat(ctxt->om, buf, sizeof buf, &len);
        switch (buf[0]) {
        case 0x01: { int ev = BTN_CAP; xQueueSend(g_cmd_queue, &ev, 0); break; }
        case 0x03: buf[len < sizeof buf ? len : sizeof buf - 1] = 0; hal_set_subject((char *)buf + 1); break;
        case 0x04: if (len >= 5) { struct timeval tv = { .tv_sec = (time_t)(buf[1] | (buf[2] << 8) | (buf[3] << 16) | ((uint32_t)buf[4] << 24)) }; settimeofday(&tv, NULL); } break;
        default: return BLE_ATT_ERR_UNLIKELY;
        }
        return 0;
    }
    return BLE_ATT_ERR_UNLIKELY;
}

static const struct ble_gatt_svc_def k_svcs[] = {
    { .type = BLE_GATT_SVC_TYPE_PRIMARY, .uuid = &UUID_SVC.u,
      .characteristics = (struct ble_gatt_chr_def[]){
          { .uuid = &UUID_INFO.u, .access_cb = access_cb, .flags = BLE_GATT_CHR_F_READ },
          { .uuid = &UUID_RES.u,  .access_cb = access_cb, .val_handle = &s_result_handle, .flags = BLE_GATT_CHR_F_NOTIFY },
          { .uuid = &UUID_CTRL.u, .access_cb = access_cb, .flags = BLE_GATT_CHR_F_WRITE },
          { 0 } } },
    { 0 }
};

static void advertise(void);

static int gap_cb(struct ble_gap_event *e, void *arg)
{
    switch (e->type) {
    case BLE_GAP_EVENT_CONNECT:
        s_conn = e->connect.status == 0 ? e->connect.conn_handle : BLE_HS_CONN_HANDLE_NONE;
        if (e->connect.status != 0) advertise();
        break;
    case BLE_GAP_EVENT_DISCONNECT:
        s_conn = BLE_HS_CONN_HANDLE_NONE;
        advertise();
        break;
    case BLE_GAP_EVENT_ADV_COMPLETE:
        advertise();
        break;
    default: break;
    }
    return 0;
}

static void advertise(void)
{
    struct ble_hs_adv_fields f = { 0 };
    const char *name = "PulmoScan";
    f.flags = BLE_HS_ADV_F_DISC_GEN | BLE_HS_ADV_F_BREDR_UNSUP;
    f.name = (uint8_t *)name; f.name_len = strlen(name); f.name_is_complete = 1;
    ble_gap_adv_set_fields(&f);
    struct ble_gap_adv_params p = { .conn_mode = BLE_GAP_CONN_MODE_UND, .disc_mode = BLE_GAP_DISC_MODE_GEN,
                                    .itvl_min = BLE_GAP_ADV_ITVL_MS(500), .itvl_max = BLE_GAP_ADV_ITVL_MS(800) };   /* low duty: Idle ~ 55 mA budget */
    uint8_t own;
    ble_hs_id_infer_auto(0, &own);
    ble_gap_adv_start(own, NULL, BLE_HS_FOREVER, &p, gap_cb, NULL);
}

static void on_sync(void) { advertise(); }
static void host_task(void *p) { nimble_port_run(); nimble_port_freertos_deinit(); }

void hal_ble_init(void)
{
    if (nimble_port_init() != ESP_OK) { ESP_LOGW(TAG, "nimble init failed"); return; }
    ble_hs_cfg.sync_cb = on_sync;
    ble_svc_gap_init();
    ble_svc_gatt_init();
    ble_gatts_count_cfg(k_svcs);
    ble_gatts_add_svcs(k_svcs);
    ble_svc_gap_device_name_set("PulmoScan");
    nimble_port_freertos_init(host_task);
}

bool hal_ble_connected(void) { return s_conn != BLE_HS_CONN_HANDLE_NONE; }

void hal_ble_notify_result(const pulmo_session_t *s)
{
    if (!hal_ble_connected()) return;
    uint8_t pl[16];
    memset(pl, 0, sizeof pl);
    pl[0] = (uint8_t)(strtoul(s->session + 1, NULL, 10) & 0xFF);              /* session number, low byte */
    pl[1] = (uint8_t)(s->result.cls < 0 ? 0xFF : s->result.cls);
    for (int i = 0; i < 4; i++) pl[2 + i] = (uint8_t)(s->result.p[i] * 255.0f + 0.5f);
    pl[6] = (uint8_t)(s->result.conf * 100.0f + 0.5f);
    pl[7] = s->vitals.spo2 < 0 ? 0xFF : (uint8_t)s->vitals.spo2;
    pl[8] = s->vitals.hr < 0 ? 0xFF : (uint8_t)s->vitals.hr;
    pl[9] = s->vitals.battery_pct < 0 ? 0xFF : (uint8_t)s->vitals.battery_pct;
    struct os_mbuf *om = ble_hs_mbuf_from_flat(pl, 10);
    if (om) ble_gatts_notify_custom(s_conn, s_result_handle, om);
}
