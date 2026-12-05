/*
 * pulmo_json.c - writes the session record kept on the SD card (meta.json) and the WAV header.
 * Schema 1 = design_files/sd_meta_example.json; the backend (session_store.py) validates the same keys.
 */
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include "pulmo_core.h"

typedef struct { char *p; size_t cap, len; int err; } sb_t;

static void put(sb_t *b, const char *fmt, ...);
static void put(sb_t *b, const char *fmt, ...)
{
    if (b->err) return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(b->p + b->len, b->cap - b->len, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= b->cap - b->len) { b->err = 1; return; }
    b->len += (size_t)n;
}

static void put_str(sb_t *b, const char *key, const char *val)
{
    put(b, "\"%s\":\"", key);
    for (const char *c = val; *c; c++) {                       /* minimal escaping: values come from our own fields */
        if (*c == '"' || *c == '\\') put(b, "\\%c", *c);
        else if ((unsigned char)*c < 0x20) put(b, " ");
        else put(b, "%c", *c);
    }
    put(b, "\",");
}

static void put_opt(sb_t *b, const char *key, float v, const char *fmt)   /* negative = not available -> null */
{
    if (v < 0.0f) { put(b, "\"%s\":null,", key); return; }
    put(b, "\"%s\":", key); put(b, fmt, (double)v); put(b, ",");
}

int pulmo_session_json(const pulmo_session_t *s, char *buf, size_t cap)
{
    sb_t b = { buf, cap, 0, 0 };
    if (cap) buf[0] = 0;
    put(&b, "{\"schema\":1,");
    put_str(&b, "session", s->session);
    put_str(&b, "ts", s->ts);
    put_str(&b, "device_id", s->device_id);
    put_str(&b, "hw_rev", s->hw_rev);
    put_str(&b, "fw", s->fw);
    put_str(&b, "model", s->model);
    put_str(&b, "subject_code", s->subject_code);
    put_opt(&b, "battery_pct", s->vitals.battery_pct, "%.0f");
    put_opt(&b, "spo2", s->vitals.spo2, "%.0f");
    put_opt(&b, "hr", s->vitals.hr, "%.0f");
    put_opt(&b, "resp_rate", s->vitals.resp_rate, "%.0f");
    put(&b, "\"motion_ok\":%s,", s->vitals.motion_ok ? "true" : "false");
    put(&b, "\"status\":\"%s\",", s->status == PSS_VALID ? "VALID" : s->status == PSS_INVALID ? "INVALID" : "FAULT");
    put(&b, "\"fs\":%d,\"n_samples\":%u,", PULMO_FS_HZ, (unsigned)s->n_samples);
    put(&b, "\"windows\":[");
    for (int i = 0; i < s->n_windows; i++) {
        const pulmo_window_t *w = &s->win[i];
        put(&b, "%s{\"idx\":%d,\"t0_ms\":%u,\"rms_dbfs\":%.1f,\"clip_pct\":%.2f,\"q_ok\":%s", i ? "," : "", i, (unsigned)w->t0_ms,
            (double)w->rms_dbfs, (double)w->clip_pct, w->q_ok ? "true" : "false");
        if (w->infer_done) {
            put(&b, ",\"p\":[");
            for (int c = 0; c < PULMO_N_SOUND; c++) put(&b, "%s%.4f", c ? "," : "", (double)w->p[c]);
            put(&b, "],\"pd\":[");
            for (int d = 0; d < PULMO_N_DIAG; d++) put(&b, "%s%.4f", d ? "," : "", (double)w->pd[d]);
            put(&b, "],\"t_infer_us\":%u", (unsigned)w->t_infer_us);
        }
        put(&b, "}");
    }
    put(&b, "],");
    put(&b, "\"class\":\"%s\",\"conf\":%.4f,", pulmo_class_name(s->result.cls), (double)s->result.conf);
    if (s->result.cls >= 0) put(&b, "\"diagnosis\":\"%s\",\"diag_conf\":%.4f,", pulmo_diag_name(s->result.top_diag), (double)s->result.diag_conf);
    put(&b, "\"label\":null}");
    return b.err ? -1 : (int)b.len;
}

static void le32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }
static void le16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }

void pulmo_wav_header(uint8_t h[44], uint32_t n_samples, uint32_t fs)
{
    memcpy(h, "RIFF", 4);  le32(h + 4, 36 + n_samples * 2);
    memcpy(h + 8, "WAVEfmt ", 8); le32(h + 16, 16); le16(h + 20, 1); le16(h + 22, 1);
    le32(h + 24, fs); le32(h + 28, fs * 2); le16(h + 32, 2); le16(h + 34, 16);
    memcpy(h + 36, "data", 4); le32(h + 40, n_samples * 2);
}
