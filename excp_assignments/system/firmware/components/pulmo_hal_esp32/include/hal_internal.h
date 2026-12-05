/* hal_internal.h - functions shared between the hal_*.c files (not part of the public API). */
#ifndef HAL_INTERNAL_H
#define HAL_INTERNAL_H
#include "esp_err.h"
#include "hal_esp32.h"

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t hal_audio_init(void);
int       hal_audio_start(void *ctx);
void      hal_audio_stop(void *ctx);
size_t    hal_audio_wait(void *ctx, size_t min_samples, uint32_t timeout_ms);
const int16_t *hal_audio_buf(void *ctx);
int       hal_audio_selftest(void);

/* inference (TFLite-Micro): reads the .tflite from the "model" partition, returns its input quantisation */
int       hal_infer_init(float *in_scale, int *in_zp);
int       hal_infer_run(void *ctx, const int8_t *mel, float *ps, float *pd, uint32_t *t_us);

int       hal_storage_init(void);
bool      hal_storage_mounted(void);
int       hal_storage_save(void *ctx, const pulmo_session_t *s, const int16_t *pcm, size_t n);

esp_err_t hal_sensors_init(void);
int       hal_sensors_vitals(void *ctx, pulmo_vitals_t *v);
int       hal_sensors_selftest(void);   /* bit0: MAX30102 ID wrong, bit1: MAX17048 not answering */
float     hal_sensors_soc(void);

#ifdef __cplusplus
}
#endif
#endif
