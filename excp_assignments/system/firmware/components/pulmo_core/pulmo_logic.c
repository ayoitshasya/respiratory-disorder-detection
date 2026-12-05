/*
 * pulmo_logic.c - signal-quality gate, class decision, portable vitals maths, device state machine.
 */
#include <math.h>
#include <string.h>
#include "pulmo_core.h"

/* ---------------------------------------------------------------- configuration */
void pulmo_cfg_default(pulmo_cfg_t *c)
{
    c->min_rms_dbfs      = -78.0f;
    c->max_rms_dbfs      = -6.0f;
    c->max_clip_pct      = 0.1f;
    c->in_scale          = 1.0f / 16.0f;   /* replaced by the value stored in the .tflite at start-up */
    c->in_zp             = 0;
    c->infer_timeout_ms  = 2000;
    c->audio_timeout_ms  = 4000;
}

/* ---------------------------------------------------------------- quality gate (Fig. 12-1b "Signal quality OK?") */
void pulmo_quality(const int16_t *pcm, size_t n, const pulmo_cfg_t *cfg, pulmo_quality_t *q)
{
    double acc = 0.0;
    int32_t peak = 0;
    size_t clipped = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t v = pcm[i];
        int32_t a = v < 0 ? -v : v;
        acc += (double)v * (double)v;
        if (a > peak) peak = a;
        if (a >= 32735) clipped++;           /* >= 99.9 % of full scale */
    }
    const double rms = n ? sqrt(acc / (double)n) / 32768.0 : 0.0;
    /* floor at -120 dBFS: 16-bit PCM of pure digital silence has no finite level, and meta.json must stay inside the
     * -140..0 range the backend accepts (found by the Task 18 integration run: -180 dBFS was rejected with HTTP 400) */
    q->rms_dbfs = (float)(20.0 * log10(rms > 1e-6 ? rms : 1e-6));
    q->peak     = (float)peak / 32768.0f;
    q->clip_pct = n ? 100.0f * (float)clipped / (float)n : 0.0f;
    q->ok = (q->rms_dbfs >= cfg->min_rms_dbfs) && (q->rms_dbfs <= cfg->max_rms_dbfs) && (q->clip_pct <= cfg->max_clip_pct);
}

/* ---------------------------------------------------------------- decision */
static const char *k_cls[PULMO_N_SOUND] = { "Normal", "Crackle", "Wheeze", "Both" };
static const char *k_diag[PULMO_N_DIAG] = { "Healthy", "COPD", "URTI", "Bronchiectasis", "Pneumonia", "Bronchiolitis", "Other" };
static const float k_thr[PULMO_N_SOUND] = { 0.8f, 0.5f, 2.0f, 10.0f };    /* app.py THRESHOLD_WEIGHTS */

const char *pulmo_class_name(int c) { return (c >= 0 && c < PULMO_N_SOUND) ? k_cls[c] : "INVALID"; }
const char *pulmo_diag_name(int d)  { return (d >= 0 && d < PULMO_N_DIAG) ? k_diag[d] : "?"; }

int pulmo_decide(const float (*ps)[PULMO_N_SOUND], const float (*pd)[PULMO_N_DIAG], int n, pulmo_result_t *r)
{
    memset(r, 0, sizeof *r);
    r->cls = PULMO_CLASS_INVALID;
    if (n <= 0) return -1;
    for (int w = 0; w < n; w++) {
        for (int c = 0; c < PULMO_N_SOUND; c++) r->p[c]  += ps[w][c] / (float)n;
        for (int d = 0; d < PULMO_N_DIAG; d++)  r->pd[d] += pd[w][d] / (float)n;
    }
    int best = 0;
    float bv = -1.0f;
    for (int c = 0; c < PULMO_N_SOUND; c++) {
        float v = r->p[c] * k_thr[c];
        if (v > bv) { bv = v; best = c; }
    }
    r->cls = best;
    r->conf = r->p[best];                  /* app.py reports the raw mean probability of the tuned winner */
    int td = 0;
    for (int d = 1; d < PULMO_N_DIAG; d++) if (r->pd[d] > r->pd[td]) td = d;
    r->top_diag = td;
    r->diag_conf = r->pd[td];
    return 0;
}

/* ---------------------------------------------------------------- vitals */
int pulmo_ppg_analyse(const uint32_t *red, const uint32_t *ir, size_t n, float fs, float *spo2, float *hr)
{
    *spo2 = -1.0f; *hr = -1.0f;
    if (n < (size_t)(3.0f * fs)) return -1;                       /* need >= 3 s */
    double dcr = 0, dci = 0;
    for (size_t i = 0; i < n; i++) { dcr += red[i]; dci += ir[i]; }
    dcr /= (double)n; dci /= (double)n;
    if (dci < 20000.0) return -2;                                  /* no finger on the sensor */

    /* AC component: remove a 1 s moving average (low-pass baseline) */
    const size_t w = (size_t)fs | 1u;
    double acr = 0, aci = 0;
    size_t cnt = 0;
    size_t peak_idx[64]; size_t npk = 0;
    double prev2 = 0, prev1 = 0;
    for (size_t i = w; i + w < n; i++) {
        double mr = 0, mi = 0;
        for (size_t j = i - w / 2; j <= i + w / 2; j++) { mr += red[j]; mi += ir[j]; }
        mr /= (double)(w); mi /= (double)(w);
        double dr = (double)red[i] - mr, di = (double)ir[i] - mi;
        acr += dr * dr; aci += di * di; cnt++;
        /* IR peak detector on the detrended signal (local maximum above 40 % of the RMS, refractory 0.33 s) */
        if (prev1 > prev2 && prev1 >= di && prev1 > 0.0) {
            size_t pi = i - 1;
            if (npk == 0 || (double)(pi - peak_idx[npk - 1]) > 0.33 * (double)fs) {
                if (npk < 64) peak_idx[npk++] = pi;
            }
        }
        prev2 = prev1; prev1 = di;
    }
    if (cnt == 0) return -1;
    acr = sqrt(acr / (double)cnt); aci = sqrt(aci / (double)cnt);
    if (aci <= 0.0 || acr <= 0.0) return -3;
    const double R = (acr / dcr) / (aci / dci);
    double s = 110.0 - 25.0 * R;                                   /* empirical, UNCALIBRATED */
    if (s > 100.0) s = 100.0;
    if (s < 70.0)  s = 70.0;
    *spo2 = (float)s;
    if (npk >= 3) {
        double sum = 0;
        for (size_t k = 1; k < npk; k++) sum += (double)(peak_idx[k] - peak_idx[k - 1]);
        const double mean_int = sum / (double)(npk - 1) / (double)fs;
        double bpm = 60.0 / mean_int;
        if (bpm >= 40.0 && bpm <= 180.0) *hr = (float)bpm;
    }
    return 0;
}

int pulmo_motion_ok(const float *ax, const float *ay, const float *az, size_t n, float threshold_g)
{
    if (n < 2) return 1;
    double sum = 0, sq = 0;
    for (size_t i = 0; i < n; i++) {
        double m = sqrt((double)ax[i] * ax[i] + (double)ay[i] * ay[i] + (double)az[i] * az[i]);
        sum += m; sq += m * m;
    }
    const double mean = sum / (double)n;
    const double var = sq / (double)n - mean * mean;
    return sqrt(var > 0 ? var : 0) < (double)threshold_g;
}

/* ---------------------------------------------------------------- device state machine (Fig. 12-3) */
static const char *k_state[] = { "BOOT", "IDLE", "CAPTURE", "ANALYSE", "RESULT", "SYNC", "SLEEP", "FAULT" };
const char *pulmo_state_name(int s) { return (s >= 0 && s <= PS_FAULT) ? k_state[s] : "?"; }

void pulmo_fsm_init(pulmo_fsm_t *f) { f->state = PS_BOOT; f->boot_fail = 0; }

int pulmo_fsm_step(pulmo_fsm_t *f, int ev, float soc_pct, int usb)
{
    switch (f->state) {
    case PS_BOOT:
        if (ev == PEV_SELFTEST_OK)      { f->boot_fail = 0; f->state = PS_IDLE; }
        else if (ev == PEV_SELFTEST_FAIL && ++f->boot_fail >= 3) f->state = PS_FAULT;   /* "3 failed self-tests" */
        break;
    case PS_IDLE:
        if (ev == PEV_CAP) {
            if (soc_pct < 5.0f && !usb)               f->state = PS_SLEEP;     /* SoC < 5 % -> SLEEP */
            else if (soc_pct >= 10.0f || usb)         f->state = PS_CAPTURE;   /* CAP pressed and SoC >= 10 % (or USB) */
            /* else: low battery - stay in IDLE, amber LED */
        }
        else if (ev == PEV_MODE)         f->state = PS_SYNC;
        else if (ev == PEV_IDLE_TIMEOUT) f->state = PS_SLEEP;
        break;
    case PS_CAPTURE:
        if (ev == PEV_SESSION_VALID || ev == PEV_SESSION_INVALID) f->state = PS_RESULT;   /* ANALYSE is interleaved inside the session */
        else if (ev == PEV_SESSION_FAULT)                         f->state = PS_FAULT;
        break;
    case PS_ANALYSE:
        if (ev == PEV_SESSION_VALID || ev == PEV_SESSION_INVALID) f->state = PS_RESULT;
        else if (ev == PEV_SESSION_FAULT)                         f->state = PS_FAULT;
        break;
    case PS_RESULT:
        if (ev == PEV_RESULT_DONE || ev == PEV_CAP) f->state = PS_IDLE;    /* 5 s elapsed or CAP */
        break;
    case PS_SYNC:
        if (ev == PEV_SYNC_DONE) f->state = PS_IDLE;                       /* done or 30 s timeout */
        break;
    case PS_SLEEP:
        if (ev == PEV_WAKE || ev == PEV_CAP || ev == PEV_MODE) f->state = PS_IDLE;
        break;
    case PS_FAULT:
        if (ev == PEV_REBOOT_HOLD)        { f->state = PS_BOOT; f->boot_fail = 0; }   /* CAP held 3 s */
        else if (ev == PEV_FAULT_TIMEOUT) f->state = PS_SLEEP;                         /* idle 10 s: avoid battery drain */
        break;
    }
    return f->state;
}
