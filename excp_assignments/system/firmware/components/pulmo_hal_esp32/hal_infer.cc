/*
 * hal_infer.cc - TensorFlow Lite Micro wrapper. The model (int8 .tflite, 4-block CNN, two softmax heads) is
 * memory-mapped from the "model" flash partition; the tensor arena lives in PSRAM.
 * Layout contract: input (1, 128, 192, 1) int8 = the [mel][frame] array produced by pulmo_features().
 */
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

extern "C" {
#include "hal_internal.h"
}

static const char *TAG = "infer";
static const size_t kArenaBytes = 1280 * 1024;       /* measured need ~ 960 kB for model B (Task 14); the compact model needs less */

static tflite::MicroInterpreter *s_interp;
static TfLiteTensor *s_in, *s_out_sound, *s_out_diag;

extern "C" int hal_infer_init(float *in_scale, int *in_zp)
{
    const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
    if (!p) { ESP_LOGE(TAG, "model partition missing"); return -1; }
    const void *ptr = NULL;
    esp_partition_mmap_handle_t h;
    if (esp_partition_mmap(p, 0, p->size, ESP_PARTITION_MMAP_DATA, &ptr, &h) != ESP_OK) return -2;

    const tflite::Model *model = tflite::GetModel(ptr);
    if (model->version() != TFLITE_SCHEMA_VERSION) { ESP_LOGE(TAG, "bad .tflite (schema %lu)", (unsigned long)model->version()); return -3; }

    static tflite::MicroMutableOpResolver<8> res;
    res.AddConv2D(); res.AddMaxPool2D(); res.AddMean(); res.AddFullyConnected();
    res.AddSoftmax(); res.AddReshape(); res.AddQuantize(); res.AddDequantize();

    uint8_t *arena = (uint8_t *)heap_caps_aligned_alloc(16, kArenaBytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!arena) return -4;
    static tflite::MicroInterpreter interp(model, res, arena, kArenaBytes);
    s_interp = &interp;
    if (interp.AllocateTensors() != kTfLiteOk) { ESP_LOGE(TAG, "AllocateTensors failed (arena too small?)"); return -5; }
    ESP_LOGI(TAG, "arena used %u of %u bytes", (unsigned)interp.arena_used_bytes(), (unsigned)kArenaBytes);

    s_in = interp.input(0);
    if (s_in->type != kTfLiteInt8 || s_in->bytes != (size_t)(PULMO_N_MELS * PULMO_FRAMES)) { ESP_LOGE(TAG, "unexpected input tensor"); return -6; }
    for (size_t i = 0; i < interp.outputs_size(); i++) {          /* the heads are told apart by length: 4 sound, 7 diagnosis */
        TfLiteTensor *o = interp.output(i);
        int last = o->dims->data[o->dims->size - 1];
        if (last == PULMO_N_SOUND) s_out_sound = o;
        else if (last == PULMO_N_DIAG) s_out_diag = o;
    }
    if (!s_out_sound || !s_out_diag) return -7;
    *in_scale = s_in->params.scale;
    *in_zp = s_in->params.zero_point;
    return 0;
}

static void dequant(const TfLiteTensor *t, float *dst, int n)
{
    for (int i = 0; i < n; i++) dst[i] = (float)(t->data.int8[i] - t->params.zero_point) * t->params.scale;
}

extern "C" int hal_infer_run(void *ctx, const int8_t *mel, float *ps, float *pd, uint32_t *t_us)
{
    (void)ctx;
    if (!s_interp) return -1;
    memcpy(s_in->data.int8, mel, PULMO_N_MELS * PULMO_FRAMES);
    int64_t t0 = esp_timer_get_time();
    if (s_interp->Invoke() != kTfLiteOk) return -2;
    *t_us = (uint32_t)(esp_timer_get_time() - t0);
    dequant(s_out_sound, ps, PULMO_N_SOUND);
    dequant(s_out_diag, pd, PULMO_N_DIAG);
    return 0;
}
