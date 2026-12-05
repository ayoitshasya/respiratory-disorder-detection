/*
 * pulmo_session.c - one measurement cycle: capture -> quality gate -> features -> inference ->
 * aggregation -> result + logging (Task 12, Fig. 12-1b / 12-1c).  Pure logic: all hardware goes
 * through the pulmo_hal_t table, so this exact code runs on the ESP32-S3 and on the PC test bench.
 */
#include <stdio.h>
#include <string.h>
#include "pulmo_core.h"

static void set_state(const pulmo_hal_t *h, int st, int hint)
{
    if (h->ui_state) h->ui_state(h->ctx, st, hint);
}

int pulmo_run_session(const pulmo_hal_t *hal, const pulmo_cfg_t *cfg, pulmo_dsp_ws_t *ws,
                      int8_t *mel_q, pulmo_session_t *s)
{
    if (!hal || !cfg || !ws || !mel_q || !s || !hal->audio_start || !hal->audio_wait || !hal->audio_buf || !hal->infer)
        return PE_ARG;

    /* keep the identity fields the caller filled in; reset everything else */
    s->n_windows = s->n_valid = s->n_failed = 0;
    memset(s->win, 0, sizeof s->win);
    memset(&s->result, 0, sizeof s->result);
    s->result.cls = PULMO_CLASS_INVALID;
    s->status = PSS_INVALID;
    s->n_samples = 0;
    s->sd_ok = 0;

    float ps[PULMO_MAX_WINDOWS][PULMO_N_SOUND];
    float pd[PULMO_MAX_WINDOWS][PULMO_N_DIAG];
    int   nps = 0;
    int   rc = PE_OK;

    set_state(hal, PS_CAPTURE, PH_NONE);
    if (hal->vitals) hal->vitals(hal->ctx, &s->vitals);        /* snapshot SpO2 / HR / IMU / battery */
    else { s->vitals.spo2 = s->vitals.hr = s->vitals.resp_rate = -1.0f; s->vitals.motion_ok = 1; s->vitals.battery_pct = -1.0f; }

    if (hal->audio_start(hal->ctx) != 0) { s->status = PSS_FAULT; return PE_MIC; }

    int k = 0;
    while (s->n_valid < PULMO_VALID_NEEDED && s->n_failed < PULMO_MAX_FAILED && k < PULMO_MAX_WINDOWS) {
        const size_t need = PULMO_WIN_SAMPLES + (size_t)k * PULMO_STRIDE_SAMPLES;
        const size_t got  = hal->audio_wait(hal->ctx, need, cfg->audio_timeout_ms + (uint32_t)(k * 1536));
        if (got < need) { rc = PE_MIC; break; }                 /* E-MIC: I2S stalled */
        const int16_t *pcm = hal->audio_buf(hal->ctx);
        const int16_t *win = pcm + (size_t)k * PULMO_STRIDE_SAMPLES;

        pulmo_window_t *w = &s->win[s->n_windows];
        memset(w, 0, sizeof *w);
        w->t0_ms = (uint32_t)(((uint64_t)k * PULMO_STRIDE_SAMPLES * 1000u) / PULMO_FS_HZ);
        s->n_samples = need;

        pulmo_quality_t q;
        pulmo_quality(win, PULMO_WIN_SAMPLES, cfg, &q);
        w->rms_dbfs = q.rms_dbfs;
        w->clip_pct = q.clip_pct;
        w->q_ok = q.ok && s->vitals.motion_ok;
        s->n_windows++;
        k++;

        if (!w->q_ok) {                                         /* hint and keep capturing */
            s->n_failed++;
            set_state(hal, PS_CAPTURE, PH_PRESS_FIRMLY);
            continue;
        }

        set_state(hal, PS_ANALYSE, PH_NONE);
        if (pulmo_features(win, PULMO_WIN_SAMPLES, ws, NULL, mel_q, cfg->in_scale, cfg->in_zp) != 0) { rc = PE_ARG; break; }
        uint32_t t_us = 0;
        if (hal->infer(hal->ctx, mel_q, w->p, w->pd, &t_us) != 0) { rc = PE_INFER; break; }   /* E-INF */
        w->t_infer_us = t_us;
        w->infer_done = 1;
        if (t_us > (uint32_t)cfg->infer_timeout_ms * 1000u) { rc = PE_INFER; break; }          /* "time < 2 s" */
        memcpy(ps[nps], w->p, sizeof ps[nps]);
        memcpy(pd[nps], w->pd, sizeof pd[nps]);
        nps++;
        s->n_valid++;
        set_state(hal, PS_CAPTURE, PH_NONE);
    }
    if (hal->audio_stop) hal->audio_stop(hal->ctx);

    if (rc != PE_OK) { s->status = PSS_FAULT; set_state(hal, PS_FAULT, PH_NONE); return rc; }

    if (s->n_valid >= PULMO_VALID_NEEDED) {
        pulmo_decide((const float (*)[PULMO_N_SOUND])ps, (const float (*)[PULMO_N_DIAG])pd, nps, &s->result);
        s->status = PSS_VALID;
    } else {
        s->status = PSS_INVALID;                                /* 3 failed attempts: INVALID */
        s->result.cls = PULMO_CLASS_INVALID;
    }

    set_state(hal, PS_RESULT, PH_NONE);
    if (hal->store) {                                           /* Fig. 12-1c: SD mounted? */
        s->sd_ok = (hal->store(hal->ctx, s, hal->audio_buf(hal->ctx), s->n_samples) == 0);
        if (!s->sd_ok) set_state(hal, PS_RESULT, PH_SD_FAIL);   /* E-SD: result not logged, continue */
    }
    if (hal->ui_result) hal->ui_result(hal->ctx, s);
    return PE_OK;
}
