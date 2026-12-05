/*
 * test_core.c - unit / scenario tests of pulmo_core on a PC (no hardware).
 * A fake pulmo_hal_t feeds synthetic audio and a stub "model"; the assertions encode the behaviour
 * required by Task 12 (Fig. 12-1b / 12-1c / 12-3).  Exit code 0 = all pass.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pulmo_core.h"

static int g_fail, g_checks;
#define CHECK(cond, msg) do { g_checks++; if (!(cond)) { g_fail++; printf("  FAIL: %s  (%s:%d)\n", msg, __FILE__, __LINE__); } else printf("  ok   : %s\n", msg); } while (0)

/* ------------------------------------------------------------ fake hardware */
typedef struct {
    int16_t *buf;           /* whole pre-recorded stream */
    size_t   avail;         /* samples "captured" so far = limit of the stream */
    int      infer_rc;      /* what infer() returns */
    int      infer_calls, ui_calls, hint_press, stores, store_rc, started, stopped;
    uint32_t t_infer_us;
    int      last_state;
    float    ps[4];
    float    pd[7];
    pulmo_vitals_t vit;
    int      audio_stall;   /* if set audio_wait returns less than requested */
} fake_t;

static int   f_start(void *c) { ((fake_t *)c)->started++; return 0; }
static void  f_stop(void *c)  { ((fake_t *)c)->stopped++; }
static size_t f_wait(void *c, size_t need, uint32_t to) { (void)to; fake_t *f = c; if (f->audio_stall) return need / 2; return need <= f->avail ? need : f->avail; }
static const int16_t *f_buf(void *c) { return ((fake_t *)c)->buf; }
static int   f_infer(void *c, const int8_t *mel, float *ps, float *pd, uint32_t *t)
{
    fake_t *f = c; (void)mel; f->infer_calls++;
    memcpy(ps, f->ps, sizeof f->ps); memcpy(pd, f->pd, sizeof f->pd); *t = f->t_infer_us;
    return f->infer_rc;
}
static int   f_vit(void *c, pulmo_vitals_t *v) { *v = ((fake_t *)c)->vit; return 0; }
static void  f_ui(void *c, int st, int hint) { fake_t *f = c; f->ui_calls++; f->last_state = st; if (hint == PH_PRESS_FIRMLY) f->hint_press++; }
static int   f_store(void *c, const pulmo_session_t *s, const int16_t *p, size_t n) { fake_t *f = c; (void)s; (void)p; (void)n; f->stores++; return f->store_rc; }
static uint32_t f_ms(void *c) { (void)c; return 0; }

static pulmo_hal_t hal_for(fake_t *f)
{
    pulmo_hal_t h = { f, f_start, f_stop, f_wait, f_buf, f_infer, f_vit, f_ui, NULL, f_store, f_ms };
    return h;
}

static uint32_t lcg = 12345u;
static float frand(void) { lcg = lcg * 1664525u + 1013904223u; return ((lcg >> 8) & 0xFFFF) / 32768.0f - 1.0f; }

static void make_audio(int16_t *b, size_t n, float amp)   /* band-limited noise + 300 Hz tone */
{
    float lp = 0;
    for (size_t i = 0; i < n; i++) {
        lp += 0.3f * (frand() - lp);
        float v = amp * (0.7f * lp + 0.3f * sinf(6.2831853f * 300.0f * (float)i / 16000.0f));
        b[i] = (int16_t)(v * 32767.0f);
    }
}

static float *wsm(size_t n) { float *p = calloc(n, sizeof(float)); return p; }

int main(void)
{
    pulmo_dsp_init();
    pulmo_cfg_default(&(pulmo_cfg_t){0});
    pulmo_cfg_t cfg; pulmo_cfg_default(&cfg);
    pulmo_dsp_ws_t ws = { wsm(PULMO_WS_SIG_FLOATS), wsm(PULMO_WS_MEL_FLOATS), wsm(PULMO_WS_SCRATCH_FLOATS) };
    int8_t *mel_q = malloc(PULMO_N_MELS * PULMO_FRAMES);
    int16_t *stream = malloc(PULMO_MAX_SAMPLES * sizeof(int16_t));
    static pulmo_session_t s;

    printf("[1] signal-quality gate\n");
    {
        int16_t *w = malloc(PULMO_WIN_SAMPLES * 2); pulmo_quality_t q;
        make_audio(w, PULMO_WIN_SAMPLES, 0.05f); pulmo_quality(w, PULMO_WIN_SAMPLES, &cfg, &q);
        CHECK(q.ok, "normal breath-level signal passes");
        memset(w, 0, PULMO_WIN_SAMPLES * 2); pulmo_quality(w, PULMO_WIN_SAMPLES, &cfg, &q);
        CHECK(!q.ok && q.rms_dbfs < -100.0f, "digital silence fails (RMS too low)");
        CHECK(q.rms_dbfs >= -140.0f, "silence level is floored (-120 dBFS) so meta.json stays inside the backend range");
        make_audio(w, PULMO_WIN_SAMPLES, 2.0f); pulmo_quality(w, PULMO_WIN_SAMPLES, &cfg, &q);
        for (int i = 0; i < PULMO_WIN_SAMPLES; i++) { int v = w[i] * 4; w[i] = v > 32767 ? 32767 : v < -32768 ? -32768 : (int16_t)v; }
        pulmo_quality(w, PULMO_WIN_SAMPLES, &cfg, &q);
        CHECK(!q.ok && q.clip_pct > 0.1f, "clipped signal fails (clip % above limit)");
        free(w);
    }

    printf("[2] decision with threshold weights\n");
    {
        float ps[1][4] = {{0.50f, 0.10f, 0.30f, 0.10f}}, pd[1][7] = {{0.1f, 0.5f, 0.1f, 0.1f, 0.1f, 0.05f, 0.05f}};
        pulmo_result_t r; pulmo_decide(ps, pd, 1, &r);
        /* 0.5*0.8=0.40  0.1*0.5=0.05  0.3*2=0.60  0.1*10=1.0  -> Both wins although p(Normal) is largest */
        CHECK(r.cls == 3, "weights [0.8,0.5,2,10] promote 'Both' (as backend app.py)");
        CHECK(fabsf(r.conf - 0.10f) < 1e-6f && r.top_diag == 1, "confidence = raw mean prob; top diagnosis COPD");
        float p3[3][4] = {{0.9f,0.05f,0.03f,0.02f},{0.9f,0.05f,0.03f,0.02f},{0.9f,0.05f,0.03f,0.02f}}, d3[3][7] = {{0}};
        pulmo_decide(p3, d3, 3, &r);
        CHECK(r.cls == 0, "clear Normal stays Normal (0.9*0.8 > 0.02*10)");
    }

    printf("[3] device state machine (Fig. 12-3)\n");
    {
        pulmo_fsm_t f; pulmo_fsm_init(&f);
        CHECK(pulmo_fsm_step(&f, PEV_SELFTEST_OK, 80, 0) == PS_IDLE, "BOOT -> IDLE on self-test OK");
        CHECK(pulmo_fsm_step(&f, PEV_CAP, 80, 0) == PS_CAPTURE, "IDLE -> CAPTURE on CAP with SoC 80 %");
        CHECK(pulmo_fsm_step(&f, PEV_SESSION_VALID, 80, 0) == PS_RESULT, "CAPTURE -> RESULT");
        CHECK(pulmo_fsm_step(&f, PEV_RESULT_DONE, 80, 0) == PS_IDLE, "RESULT -> IDLE after 5 s");
        CHECK(pulmo_fsm_step(&f, PEV_CAP, 7, 0) == PS_IDLE, "CAP with SoC 7 % and no USB is blocked (low battery)");
        CHECK(pulmo_fsm_step(&f, PEV_CAP, 7, 1) == PS_CAPTURE, "... allowed when USB is present");
        pulmo_fsm_step(&f, PEV_SESSION_INVALID, 7, 1);
        pulmo_fsm_step(&f, PEV_RESULT_DONE, 7, 1);
        CHECK(pulmo_fsm_step(&f, PEV_CAP, 3, 0) == PS_SLEEP, "SoC < 5 % -> SLEEP");
        CHECK(pulmo_fsm_step(&f, PEV_WAKE, 3, 1) == PS_IDLE, "SLEEP -> IDLE on wake");
        CHECK(pulmo_fsm_step(&f, PEV_MODE, 80, 0) == PS_SYNC && pulmo_fsm_step(&f, PEV_SYNC_DONE, 80, 0) == PS_IDLE, "IDLE <-> SYNC");
        CHECK(pulmo_fsm_step(&f, PEV_IDLE_TIMEOUT, 80, 0) == PS_SLEEP, "idle > 60 s -> SLEEP");
        pulmo_fsm_init(&f);
        pulmo_fsm_step(&f, PEV_SELFTEST_FAIL, 80, 0); pulmo_fsm_step(&f, PEV_SELFTEST_FAIL, 80, 0);
        CHECK(f.state == PS_BOOT, "two failed self-tests: still retrying");
        CHECK(pulmo_fsm_step(&f, PEV_SELFTEST_FAIL, 80, 0) == PS_FAULT, "third failed self-test -> FAULT");
        CHECK(pulmo_fsm_step(&f, PEV_REBOOT_HOLD, 80, 0) == PS_BOOT, "FAULT -> BOOT on CAP held 3 s");
        pulmo_fsm_step(&f, PEV_SELFTEST_OK, 80, 0); pulmo_fsm_step(&f, PEV_CAP, 80, 0);
        CHECK(pulmo_fsm_step(&f, PEV_SESSION_FAULT, 80, 0) == PS_FAULT, "inference fault -> FAULT");
        CHECK(pulmo_fsm_step(&f, PEV_FAULT_TIMEOUT, 80, 0) == PS_SLEEP, "FAULT idle 10 s -> SLEEP");
    }

    pulmo_hal_t h;
    fake_t f;
    memset(&s, 0, sizeof s);
    strcpy(s.session, "S0001"); strcpy(s.device_id, "PS-0001"); strcpy(s.hw_rev, "A.1"); strcpy(s.fw, "0.1.0");
    strcpy(s.model, "L1-0.1"); strcpy(s.subject_code, "SUBJ-017"); strcpy(s.ts, "2026-10-16T10:15:42Z");

    printf("[4] session: good signal -> 3 valid windows -> VALID\n");
    {
        memset(&f, 0, sizeof f); f.buf = stream; f.avail = PULMO_MAX_SAMPLES; f.t_infer_us = 900000;
        make_audio(stream, PULMO_MAX_SAMPLES, 0.05f);
        f.ps[0] = 0.62f; f.ps[1] = 0.21f; f.ps[2] = 0.12f; f.ps[3] = 0.05f; f.pd[1] = 0.5f; f.pd[0] = 0.1f;
        f.vit = (pulmo_vitals_t){ 97, 74, -1, 1, 81 };
        h = hal_for(&f);
        int rc = pulmo_run_session(&h, &cfg, &ws, mel_q, &s);
        CHECK(rc == PE_OK && s.status == PSS_VALID, "returns OK / VALID");
        CHECK(s.n_valid == 3 && s.n_windows == 3 && s.n_failed == 0 && f.infer_calls == 3, "exactly 3 windows analysed");
        CHECK(s.n_samples == PULMO_WIN_SAMPLES + 2 * PULMO_STRIDE_SAMPLES, "captured 6.144 s (3.072 + 2 x 1.536)");
        CHECK(s.win[1].t0_ms == 1536 && s.win[2].t0_ms == 3072, "window start times 0 / 1536 / 3072 ms");
        CHECK(s.result.cls == 3 || s.result.cls == 0, "class chosen");
        CHECK(f.started == 1 && f.stopped == 1 && f.stores == 1 && s.sd_ok, "audio started/stopped once, session stored");
        char js[4096]; int n = pulmo_session_json(&s, js, sizeof js);
        CHECK(n > 100 && strstr(js, "\"schema\":1") && strstr(js, "\"windows\":[") && strstr(js, "\"status\":\"VALID\""), "meta.json written");
        FILE *fp = fopen("host_session_meta.json", "wb"); if (fp) { fwrite(js, 1, (size_t)n, fp); fclose(fp); }
        CHECK(pulmo_session_json(&s, js, 50) == -1, "JSON writer reports truncation instead of overflowing");
    }

    printf("[5] session: poor signal -> 3 failed windows -> INVALID\n");
    {
        memset(&f, 0, sizeof f); f.buf = stream; f.avail = PULMO_MAX_SAMPLES; f.t_infer_us = 900000;
        memset(stream, 0, PULMO_MAX_SAMPLES * 2);               /* sensor not touching the skin: digital silence */
        f.vit = (pulmo_vitals_t){ -1, -1, -1, 1, 81 };
        h = hal_for(&f);
        int rc = pulmo_run_session(&h, &cfg, &ws, mel_q, &s);
        CHECK(rc == PE_OK && s.status == PSS_INVALID && s.result.cls == PULMO_CLASS_INVALID, "INVALID after 3 failures");
        CHECK(s.n_failed == 3 && f.infer_calls == 0, "3 failed windows, inference never run");
        CHECK(f.hint_press == 3, "'press firmly, keep still' hint shown for each failure");
        char js[4096]; pulmo_session_json(&s, js, sizeof js);
        CHECK(strstr(js, "\"class\":\"INVALID\"") && strstr(js, "\"spo2\":null"), "meta.json: INVALID and spo2 null");
    }

    printf("[6] session: motion flag from IMU rejects windows\n");
    {
        memset(&f, 0, sizeof f); f.buf = stream; f.avail = PULMO_MAX_SAMPLES;
        make_audio(stream, PULMO_MAX_SAMPLES, 0.05f);
        f.vit = (pulmo_vitals_t){ 97, 74, -1, 0, 81 };          /* motion_ok = 0 */
        h = hal_for(&f);
        pulmo_run_session(&h, &cfg, &ws, mel_q, &s);
        CHECK(s.status == PSS_INVALID && f.infer_calls == 0, "moving patient -> INVALID (good audio is not enough)");
    }

    printf("[7] session: faults\n");
    {
        memset(&f, 0, sizeof f); f.buf = stream; f.avail = PULMO_MAX_SAMPLES; f.infer_rc = -1; f.vit = (pulmo_vitals_t){ 97, 74, -1, 1, 81 };
        make_audio(stream, PULMO_MAX_SAMPLES, 0.05f);
        h = hal_for(&f);
        CHECK(pulmo_run_session(&h, &cfg, &ws, mel_q, &s) == PE_INFER && s.status == PSS_FAULT && f.stopped == 1, "inference error -> E-INF, FAULT, audio stopped");
        memset(&f, 0, sizeof f); f.buf = stream; f.avail = PULMO_MAX_SAMPLES; f.t_infer_us = 2500000; f.vit = (pulmo_vitals_t){ 97, 74, -1, 1, 81 };
        h = hal_for(&f);
        CHECK(pulmo_run_session(&h, &cfg, &ws, mel_q, &s) == PE_INFER, "inference slower than 2 s -> E-INF");
        memset(&f, 0, sizeof f); f.buf = stream; f.avail = PULMO_MAX_SAMPLES; f.audio_stall = 1; f.vit = (pulmo_vitals_t){ 97, 74, -1, 1, 81 };
        h = hal_for(&f);
        CHECK(pulmo_run_session(&h, &cfg, &ws, mel_q, &s) == PE_MIC && s.status == PSS_FAULT, "I2S stall -> E-MIC, FAULT");
        memset(&f, 0, sizeof f); f.buf = stream; f.avail = PULMO_MAX_SAMPLES; f.store_rc = -1; f.vit = (pulmo_vitals_t){ 97, 74, -1, 1, 81 };
        f.ps[0] = 1.0f; h = hal_for(&f);
        CHECK(pulmo_run_session(&h, &cfg, &ws, mel_q, &s) == PE_OK && s.status == PSS_VALID && !s.sd_ok, "SD write failure: result still produced, flagged not logged (E-SD)");
    }

    printf("[8] PPG vitals (synthetic 72 bpm, R = 0.5 -> SpO2 = 97.5 %)\n");
    {
        enum { N = 600 }; static uint32_t red[N], ir[N]; const float fs = 100.0f;
        for (int i = 0; i < N; i++) {
            float ph = 6.2831853f * 1.2f * (float)i / fs;       /* 1.2 Hz = 72 bpm */
            float s_ir = sinf(ph) + 0.25f * sinf(2.0f * ph);    /* skewed pulse shape */
            ir[i]  = (uint32_t)(100000.0f + 2000.0f * s_ir);
            red[i] = (uint32_t)(80000.0f  + 0.5f * 2000.0f * (80000.0f / 100000.0f) * s_ir);   /* (ACr/DCr)/(ACi/DCi) = 0.5 */
        }
        float sp, hr; int rc = pulmo_ppg_analyse(red, ir, N, fs, &sp, &hr);
        CHECK(rc == 0 && fabsf(sp - 97.5f) < 1.0f, "SpO2 within 1 % of 97.5");
        CHECK(fabsf(hr - 72.0f) < 3.0f, "heart rate within 3 bpm of 72");
        for (int i = 0; i < N; i++) ir[i] = 500;                 /* no finger */
        CHECK(pulmo_ppg_analyse(red, ir, N, fs, &sp, &hr) != 0 && sp < 0, "no finger -> no reading");
        float ax[100], ay[100], az[100];
        for (int i = 0; i < 100; i++) { ax[i] = 0.001f * frand(); ay[i] = 0.001f * frand(); az[i] = 1.0f + 0.001f * frand(); }
        CHECK(pulmo_motion_ok(ax, ay, az, 100, 0.05f) == 1, "still device: motion_ok");
        for (int i = 0; i < 100; i++) az[i] = 1.0f + 0.5f * frand();
        CHECK(pulmo_motion_ok(ax, ay, az, 100, 0.05f) == 0, "shaking device: motion not ok");
    }

    printf("[9] WAV header\n");
    {
        uint8_t hd[44]; pulmo_wav_header(hd, 98304, 16000);
        CHECK(memcmp(hd, "RIFF", 4) == 0 && memcmp(hd + 8, "WAVEfmt ", 8) == 0 && hd[24] == 0x80 && hd[25] == 0x3E, "RIFF header, 16 kHz");
        CHECK((hd[40] | hd[41] << 8 | hd[42] << 16 | (uint32_t)hd[43] << 24) == 98304u * 2u, "data chunk size");
    }

    printf("\n%d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
