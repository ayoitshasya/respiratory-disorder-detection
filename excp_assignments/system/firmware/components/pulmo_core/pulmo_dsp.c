/*
 * pulmo_dsp.c - on-device feature extraction. Mirrors src/preprocessing.py:
 *   int16 -> float [-1,1) -> Butterworth 4th order 100-2000 Hz (zero phase)
 *   -> STFT (n_fft 2048, hop 256, Hann, centre=True with zero padding, as librosa 0.11)
 *   -> power -> 128 mel bands 50-2000 Hz (Slaney) -> 10 log10, ref = max, top_db 80
 *   -> z-score over the whole spectrogram -> first 192 frames -> int8 (model input quantisation).
 * Float32 throughout; plain C so it builds on the ESP32-S3 and on a PC.
 */
#include <math.h>
#include <string.h>
#include "pulmo_core.h"
#include "pulmo_tables.h"

#define NH (PULMO_N_FFT / 2)   /* 1024-point complex FFT computes the 2048-point real FFT */

static float    g_tw_re[NH / 2], g_tw_im[NH / 2];     /* exp(-2 pi i k / NH) */
static float    g_rt_re[PULMO_MEL_BINS], g_rt_im[PULMO_MEL_BINS];  /* exp(-2 pi i k / N) for the real-FFT split */
static uint16_t g_bitrev[NH];
static float    g_hann[PULMO_N_FFT];
static float    g_zi[PULMO_N_SOS][2];                 /* sosfilt_zi: steady-state step response, cascade-scaled */
static int      g_ready;

void pulmo_dsp_init(void)
{
    if (g_ready) return;
    const double twopi = 6.283185307179586476925286766559;
    for (int k = 0; k < NH / 2; k++) {
        g_tw_re[k] = (float)cos(twopi * k / NH);
        g_tw_im[k] = (float)-sin(twopi * k / NH);
    }
    for (int k = 0; k < PULMO_MEL_BINS; k++) {
        g_rt_re[k] = (float)cos(twopi * k / PULMO_N_FFT);
        g_rt_im[k] = (float)-sin(twopi * k / PULMO_N_FFT);
    }
    int bits = 0;
    while ((1 << bits) < NH) bits++;
    for (int i = 0; i < NH; i++) {
        int r = 0;
        for (int b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
        g_bitrev[i] = (uint16_t)r;
    }
    for (int i = 0; i < PULMO_N_FFT; i++)             /* periodic Hann = scipy get_window('hann', N, fftbins=True) */
        g_hann[i] = (float)(0.5 - 0.5 * cos(twopi * i / PULMO_N_FFT));

    /* scipy.signal.sosfilt_zi: zi_k = scale * lfilter_zi(b_k, a_k); scale *= sum(b_k) / sum(a_k) */
    double scale = 1.0;
    for (int s = 0; s < PULMO_N_SOS; s++) {
        double b0 = pulmo_sos[s][0], b1 = pulmo_sos[s][1], b2 = pulmo_sos[s][2];
        double a1 = pulmo_sos[s][4], a2 = pulmo_sos[s][5];
        double g  = (b0 + b1 + b2) / (1.0 + a1 + a2);
        double z1 = b2 - a2 * g;
        double z0 = b1 - a1 * g + z1;
        g_zi[s][0] = (float)(scale * z0);
        g_zi[s][1] = (float)(scale * z1);
        scale *= g;
    }
    g_ready = 1;
}

/* ---------------------------------------------------------------- zero-phase filter */
/* one biquad section, transposed direct form II, in place over a[0..m) walking in direction dir (+1 / -1) */
static void biquad_pass(const float *c, float z0, float z1, float *a, size_t m, int dir)
{
    const float b0 = c[0], b1 = c[1], b2 = c[2], a1 = c[4], a2 = c[5];
    size_t i = (dir > 0) ? 0 : m - 1;
    for (size_t k = 0; k < m; k++, i += (size_t)dir) {
        float x = a[i];
        float y = b0 * x + z0;
        z0 = b1 * x - a1 * y + z1;
        z1 = b2 * x - a2 * y;
        a[i] = y;
    }
}

/* data lives at ext[PAD .. PAD+n); the function builds the odd extension around it, filters forward then backward
 * in place and leaves the result at ext[PAD .. PAD+n). */
static void filtfilt_inplace(float *ext, size_t n)
{
    const size_t P = PULMO_FILT_PAD, m = n + 2 * P;
    float *d = ext + P;
    /* odd extension: 2*x[0] - x[P..1] on the left, 2*x[n-1] - x[n-2..n-1-P] on the right (scipy padtype='odd') */
    for (size_t i = 0; i < P; i++) {
        ext[i]         = 2.0f * d[0]     - d[P - i];
        ext[P + n + i] = 2.0f * d[n - 1] - d[n - 2 - i];
    }
    const float x0 = ext[0];
    for (int s = 0; s < PULMO_N_SOS; s++)             /* forward pass, section by section */
        biquad_pass(pulmo_sos[s], g_zi[s][0] * x0, g_zi[s][1] * x0, ext, m, +1);
    const float y0 = ext[m - 1];                      /* backward pass restarts from zi * y[-1] */
    for (int s = 0; s < PULMO_N_SOS; s++)
        biquad_pass(pulmo_sos[s], g_zi[s][0] * y0, g_zi[s][1] * y0, ext, m, -1);
}

void pulmo_filtfilt(const float *x, size_t n, float *y, float *ext)
{
    pulmo_dsp_init();
    memcpy(ext + PULMO_FILT_PAD, x, n * sizeof(float));
    filtfilt_inplace(ext, n);
    memcpy(y, ext + PULMO_FILT_PAD, n * sizeof(float));
}

/* ---------------------------------------------------------------- real FFT (2048) via 1024-point complex FFT */
static void fft1024(float *a)   /* interleaved re,im; in place */
{
    for (int i = 0; i < NH; i++) {
        int j = g_bitrev[i];
        if (j > i) {
            float tr = a[2 * i], ti = a[2 * i + 1];
            a[2 * i] = a[2 * j]; a[2 * i + 1] = a[2 * j + 1];
            a[2 * j] = tr;       a[2 * j + 1] = ti;
        }
    }
    for (int len = 2; len <= NH; len <<= 1) {
        const int half = len >> 1, step = NH / len;
        for (int i = 0; i < NH; i += len) {
            for (int j = 0; j < half; j++) {
                const float wr = g_tw_re[j * step], wi = g_tw_im[j * step];
                float *u = &a[2 * (i + j)], *v = &a[2 * (i + j + half)];
                const float vr = v[0] * wr - v[1] * wi;
                const float vi = v[0] * wi + v[1] * wr;
                v[0] = u[0] - vr; v[1] = u[1] - vi;
                u[0] += vr;       u[1] += vi;
            }
        }
    }
}

/* power spectrum of one windowed frame (2048 real samples in fr) for bins 0..PULMO_MEL_BINS-1 */
static void frame_power(const float *fr, float *z /* 2*NH scratch */, float *pw)
{
    for (int i = 0; i < NH; i++) {
        z[2 * i]     = fr[2 * i];        /* even samples -> real part */
        z[2 * i + 1] = fr[2 * i + 1];    /* odd samples  -> imaginary part */
    }
    fft1024(z);
    for (int k = 0; k < PULMO_MEL_BINS; k++) {
        const int k2 = (NH - k) & (NH - 1);
        const float zr = z[2 * k],  zi = z[2 * k + 1];
        const float cr = z[2 * k2], ci = -z[2 * k2 + 1];            /* conj(Z[N/2-k]) */
        const float er = 0.5f * (zr + cr), ei = 0.5f * (zi + ci);    /* even-sample spectrum */
        const float dr = zr - cr,         di = zi - ci;
        const float orr =  0.5f * di,     oi = -0.5f * dr;           /* -0.5 i (Z - conj) : odd-sample spectrum */
        const float xr = er + (orr * g_rt_re[k] - oi * g_rt_im[k]);
        const float xi = ei + (orr * g_rt_im[k] + oi * g_rt_re[k]);
        pw[k] = xr * xr + xi * xi;
    }
}

/* ---------------------------------------------------------------- features */
int pulmo_features(const int16_t *pcm, size_t n, pulmo_dsp_ws_t *ws,
                   float *feat_f, int8_t *feat_q, float scale, int zp)
{
    if (n != PULMO_WIN_SAMPLES || !ws || !ws->sig || !ws->mel || !ws->scratch) return -1;
    pulmo_dsp_init();

    float *x = ws->sig + PULMO_FILT_PAD;               /* filtered signal ends up here (ws->sig is the padded buffer) */
    for (size_t i = 0; i < n; i++) x[i] = (float)pcm[i] * (1.0f / 32768.0f);
    filtfilt_inplace(ws->sig, n);

    float *frame = ws->scratch;                         /* 2048 */
    float *zbuf  = ws->scratch + PULMO_N_FFT;           /* 2048 */
    float  pw[PULMO_MEL_BINS];
    float *mel = ws->mel;                               /* [mel][frame], frame stride = FULL */
    const int T = PULMO_MEL_FRAMES_FULL;

    for (int t = 0; t < T; t++) {
        const long start = (long)t * PULMO_HOP - PULMO_N_FFT / 2;
        for (int i = 0; i < PULMO_N_FFT; i++) {
            const long idx = start + i;
            frame[i] = (idx >= 0 && idx < (long)n) ? x[idx] * g_hann[i] : 0.0f;
        }
        frame_power(frame, zbuf, pw);
        for (int m = 0; m < PULMO_N_MELS; m++) {
            const float *w = &pulmo_mel_w[pulmo_mel_off[m]];
            const float *p = &pw[pulmo_mel_start[m]];
            float acc = 0.0f;
            for (int j = 0; j < pulmo_mel_len[m]; j++) acc += w[j] * p[j];
            mel[m * T + t] = acc;
        }
    }

    /* power_to_db(ref = max, amin = 1e-10, top_db = 80) */
    const int total = PULMO_N_MELS * T;
    float mx = 0.0f;
    for (int i = 0; i < total; i++) if (mel[i] > mx) mx = mel[i];
    const float ref_db = 10.0f * log10f(mx > 1e-10f ? mx : 1e-10f);
    float max_db = -1e30f;
    for (int i = 0; i < total; i++) {
        float v = 10.0f * log10f(mel[i] > 1e-10f ? mel[i] : 1e-10f) - ref_db;
        mel[i] = v;
        if (v > max_db) max_db = v;
    }
    const float floor_db = max_db - 80.0f;
    double sum = 0.0;
    for (int i = 0; i < total; i++) {
        if (mel[i] < floor_db) mel[i] = floor_db;
        sum += mel[i];
    }
    const float mean = (float)(sum / total);
    double sq = 0.0;
    for (int i = 0; i < total; i++) { double d = mel[i] - mean; sq += d * d; }
    const float inv = 1.0f / ((float)sqrt(sq / total) + 1e-8f);

    /* z-score, keep the first PULMO_FRAMES frames (training crops at load time), optionally quantise */
    const float qs = scale > 0.0f ? 1.0f / scale : 0.0f;
    for (int m = 0; m < PULMO_N_MELS; m++) {
        for (int t = 0; t < PULMO_FRAMES; t++) {
            const float v = (mel[m * T + t] - mean) * inv;
            if (feat_f) feat_f[m * PULMO_FRAMES + t] = v;
            if (feat_q) {
                float q = roundf(v * qs) + (float)zp;
                if (q > 127.0f) q = 127.0f;
                if (q < -128.0f) q = -128.0f;
                feat_q[m * PULMO_FRAMES + t] = (int8_t)q;
            }
        }
    }
    return 0;
}
