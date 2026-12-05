/*
 * pulmo_core.h - portable core of the PulmoScan firmware (no ESP-IDF, no RTOS).
 *
 * Everything that decides *what the device does* lives here so that the same C code
 *   (a) is linked into the ESP32-S3 application (main/main.c + pulmo_hal_esp32), and
 *   (b) is compiled for a PC (host/) and tested against the Python training pipeline.
 * Hardware access goes through the pulmo_hal_t function table only.
 *
 * Constants must stay in sync with src/preprocessing.py and respiratory-dashboard/backend/app.py
 * (see Task 13, section 3.6).
 */
#ifndef PULMO_CORE_H
#define PULMO_CORE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(PULMO_BUILD_DLL)
#define PULMO_API __declspec(dllexport)
#else
#define PULMO_API
#endif

/* ------------------------------------------------------------------ pipeline constants */
#define PULMO_FS_HZ              16000
#define PULMO_N_FFT              2048
#define PULMO_HOP                256
#define PULMO_N_MELS             128
#define PULMO_FRAMES             192                         /* model input width (Sem 7 brief, section 6) */
#define PULMO_WIN_SAMPLES        (PULMO_FRAMES * PULMO_HOP)  /* 49152 samples = 3.072 s */
#define PULMO_STRIDE_SAMPLES     (PULMO_WIN_SAMPLES / 2)     /* 50 % overlap = 1.536 s cadence */
#define PULMO_MEL_FRAMES_FULL    (PULMO_FRAMES + 1)          /* librosa centre=True: 1 + n/hop */
#define PULMO_FILT_PAD           27                          /* scipy filtfilt / sosfiltfilt edge length */

#define PULMO_N_SOUND            4                           /* Normal, Crackle, Wheeze, Both */
#define PULMO_N_DIAG             7                           /* Healthy, COPD, URTI, Bronchiectasis, Pneumonia, Bronchiolitis, Other */
#define PULMO_MAX_WINDOWS        6
#define PULMO_VALID_NEEDED       3                           /* Fig. 12-1b: n >= 3 windows */
#define PULMO_MAX_FAILED         3                           /* Fig. 12-1b: attempts < 3 */
#define PULMO_MAX_SAMPLES        (PULMO_WIN_SAMPLES + (PULMO_MAX_WINDOWS - 1) * PULMO_STRIDE_SAMPLES)
#define PULMO_CLASS_INVALID      (-1)

/* Workspace sizes (floats). Allocate in PSRAM on the device: ~ 0.3 MB in total. */
#define PULMO_WS_SIG_FLOATS      (PULMO_WIN_SAMPLES + 2 * PULMO_FILT_PAD)
#define PULMO_WS_MEL_FLOATS      (PULMO_N_MELS * PULMO_MEL_FRAMES_FULL)
#define PULMO_WS_SCRATCH_FLOATS  (2 * PULMO_N_FFT)

typedef struct {
    float *sig;      /* PULMO_WS_SIG_FLOATS     */
    float *mel;      /* PULMO_WS_MEL_FLOATS     */
    float *scratch;  /* PULMO_WS_SCRATCH_FLOATS */
} pulmo_dsp_ws_t;

/* ------------------------------------------------------------------ DSP */
PULMO_API void pulmo_dsp_init(void);   /* once: twiddles, Hann window, filter initial conditions */

/* Zero-phase 4th-order Butterworth band-pass 100-2000 Hz (same algorithm as scipy.signal.sosfiltfilt:
 * odd extension by 27 samples, steady-state initial conditions). ext must hold n + 2*PULMO_FILT_PAD floats. */
PULMO_API void pulmo_filtfilt(const float *x, size_t n, float *y, float *ext);

/* int16 PCM window (exactly PULMO_WIN_SAMPLES) -> z-scored log-mel, 128 x 192, row-major [mel][frame].
 * feat_f (float, may be NULL) and feat_q (int8, may be NULL) receive the result; feat_q uses
 * q = round(x / scale) + zp clamped to int8 (model input quantisation).  Returns 0 or -1 on bad length. */
PULMO_API int pulmo_features(const int16_t *pcm, size_t n, pulmo_dsp_ws_t *ws,
                             float *feat_f, int8_t *feat_q, float scale, int zp);

/* ------------------------------------------------------------------ signal quality */
typedef struct {
    float rms_dbfs;
    float peak;        /* 0..1 of full scale */
    float clip_pct;    /* % of samples at or beyond 99.9 % of full scale */
    int   ok;
} pulmo_quality_t;

typedef struct {
    float min_rms_dbfs;     /* default -78: >= 13 dB above the -91 dBFS(A) microphone noise floor */
    float max_rms_dbfs;     /* default  -6 */
    float max_clip_pct;     /* default 0.1 */
    float in_scale;         /* model input quantisation (read from the .tflite) */
    int   in_zp;
    uint32_t infer_timeout_ms;   /* budget per window (Fig. 12-1b: 2 s) */
    uint32_t audio_timeout_ms;
} pulmo_cfg_t;

PULMO_API void pulmo_cfg_default(pulmo_cfg_t *c);
PULMO_API void pulmo_quality(const int16_t *pcm, size_t n, const pulmo_cfg_t *cfg, pulmo_quality_t *q);

/* ------------------------------------------------------------------ decision */
typedef struct {
    int   cls;                       /* 0..3 or PULMO_CLASS_INVALID */
    float conf;                      /* mean softmax of the winning class */
    float p[PULMO_N_SOUND];          /* mean softmax over valid windows */
    float pd[PULMO_N_DIAG];
    int   top_diag;
    float diag_conf;
} pulmo_result_t;

PULMO_API const char *pulmo_class_name(int cls);
PULMO_API const char *pulmo_diag_name(int d);
/* mean softmax x threshold weights [0.8, 0.5, 2.0, 10.0] (app.py THRESHOLD_WEIGHTS) -> argmax */
PULMO_API int pulmo_decide(const float (*ps)[PULMO_N_SOUND], const float (*pd)[PULMO_N_DIAG], int n, pulmo_result_t *r);

/* ------------------------------------------------------------------ vitals (portable parts) */
typedef struct {
    float spo2;          /* %, <0 = not available */
    float hr;            /* bpm, <0 = not available */
    float resp_rate;     /* breaths/min, <0 = not available */
    int   motion_ok;
    float battery_pct;
} pulmo_vitals_t;

/* Reflectance PPG (MAX30102 FIFO, uncalibrated): HR from IR peaks, SpO2 = 110 - 25 R, R = (AC/DC)red / (AC/DC)ir. */
PULMO_API int pulmo_ppg_analyse(const uint32_t *red, const uint32_t *ir, size_t n, float fs, float *spo2, float *hr);
/* Motion gate: standard deviation of |a| in g over the buffer below threshold_g (default 0.05). */
PULMO_API int pulmo_motion_ok(const float *ax, const float *ay, const float *az, size_t n, float threshold_g);

/* ------------------------------------------------------------------ session (the application logic) */
typedef enum { PS_BOOT, PS_IDLE, PS_CAPTURE, PS_ANALYSE, PS_RESULT, PS_SYNC, PS_SLEEP, PS_FAULT } pulmo_state_t;
typedef enum { PH_NONE, PH_PRESS_FIRMLY, PH_LOW_BATTERY, PH_SD_FAIL } pulmo_hint_t;
typedef enum { PSS_VALID = 0, PSS_INVALID = 1, PSS_FAULT = 2 } pulmo_status_t;
enum { PE_OK = 0, PE_MIC = -1, PE_INFER = -2, PE_ARG = -3 };

typedef struct {
    float    rms_dbfs, clip_pct;
    uint32_t t0_ms;
    int      q_ok;
    int      infer_done;
    float    p[PULMO_N_SOUND];
    float    pd[PULMO_N_DIAG];
    uint32_t t_infer_us;
} pulmo_window_t;

typedef struct {
    char     session[12];            /* "S0001" */
    char     device_id[16];
    char     hw_rev[8];
    char     fw[12];
    char     model[16];
    char     subject_code[24];
    char     ts[24];                 /* ISO 8601 UTC */
    pulmo_vitals_t vitals;
    int      n_windows, n_valid, n_failed;
    pulmo_window_t win[PULMO_MAX_WINDOWS];
    pulmo_result_t result;
    int      status;                 /* pulmo_status_t */
    size_t   n_samples;              /* captured stream length */
    int      sd_ok;                  /* store() succeeded */
} pulmo_session_t;

typedef struct {
    void *ctx;
    int    (*audio_start)(void *ctx);
    void   (*audio_stop)(void *ctx);
    /* blocks until >= min_samples are in the buffer (capture runs in the background); returns the count (< min on timeout) */
    size_t (*audio_wait)(void *ctx, size_t min_samples, uint32_t timeout_ms);
    const int16_t *(*audio_buf)(void *ctx);
    /* int8 mel (128 x 192, [mel][frame]) -> softmax outputs; returns 0 on success */
    int    (*infer)(void *ctx, const int8_t *mel, float *ps, float *pd, uint32_t *t_us);
    int    (*vitals)(void *ctx, pulmo_vitals_t *v);
    void   (*ui_state)(void *ctx, int state, int hint);
    void   (*ui_result)(void *ctx, const pulmo_session_t *s);
    int    (*store)(void *ctx, const pulmo_session_t *s, const int16_t *pcm, size_t n);
    uint32_t (*millis)(void *ctx);
} pulmo_hal_t;

/* Run one capture -> analyse -> result -> log cycle (Fig. 12-1b and 12-1c).
 * s must have its identity fields (session, device_id, ...) filled in by the caller.
 * Returns PE_OK (s->status says VALID / INVALID) or a negative PE_* fault code (s->status = FAULT). */
PULMO_API int pulmo_run_session(const pulmo_hal_t *hal, const pulmo_cfg_t *cfg, pulmo_dsp_ws_t *ws,
                                int8_t *mel_q /* N_MELS*FRAMES */, pulmo_session_t *s);

/* meta.json writer (schema 1, see design_files/sd_meta_example.json). Returns length or -1 if cap too small. */
PULMO_API int pulmo_session_json(const pulmo_session_t *s, char *buf, size_t cap);
/* 44-byte RIFF/WAVE header for 16 kHz mono int16. */
PULMO_API void pulmo_wav_header(uint8_t hdr[44], uint32_t n_samples, uint32_t fs);

/* ------------------------------------------------------------------ top-level device state machine (Fig. 12-3) */
typedef enum {
    PEV_SELFTEST_OK, PEV_SELFTEST_FAIL, PEV_CAP, PEV_MODE, PEV_SESSION_VALID, PEV_SESSION_INVALID,
    PEV_SESSION_FAULT, PEV_RESULT_DONE, PEV_IDLE_TIMEOUT, PEV_SYNC_DONE, PEV_WAKE, PEV_FAULT_TIMEOUT, PEV_REBOOT_HOLD
} pulmo_event_t;

typedef struct { int state; int boot_fail; } pulmo_fsm_t;
PULMO_API void pulmo_fsm_init(pulmo_fsm_t *f);
/* soc_pct: battery state of charge, usb: VBUS present. Returns the new state (also stored in f->state). */
PULMO_API int pulmo_fsm_step(pulmo_fsm_t *f, int event, float soc_pct, int usb);
PULMO_API const char *pulmo_state_name(int state);

#ifdef __cplusplus
}
#endif
#endif /* PULMO_CORE_H */
