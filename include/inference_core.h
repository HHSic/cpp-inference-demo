/*
 * InferenceCore - C ABI for the object detection module.
 *
 * Plain C types only, so the DLL can be called from C++, C# (P/Invoke) or any
 * other language with a C FFI. All buffers are owned by the caller; the DLL
 * never returns memory that the caller has to free.
 *
 * A handle is NOT thread-safe. Use one handle per thread.
 */
#ifndef INFERENCE_CORE_H
#define INFERENCE_CORE_H

#include <stdint.h>

#if defined(_WIN32)
#  if defined(INFERENCE_CORE_EXPORTS)
#    define IC_API __declspec(dllexport)
#  else
#    define IC_API __declspec(dllimport)
#  endif
#  define IC_CALL __cdecl
#else
#  define IC_API __attribute__((visibility("default")))
#  define IC_CALL
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define IC_ABI_VERSION 1

typedef enum ic_status {
    IC_OK = 0,
    IC_ERR_INVALID_ARG = -1,
    IC_ERR_MODEL_LOAD = -2,
    IC_ERR_INFERENCE = -3
} ic_status;

typedef struct ic_config {
    int32_t input_width;      /* model input width  (YOLOX-S: 640) */
    int32_t input_height;     /* model input height (YOLOX-S: 640) */
    float score_threshold;    /* drop boxes below this score */
    float nms_threshold;      /* IoU threshold for NMS */
    int32_t num_threads;      /* OpenCV threads, <= 0 keeps OpenCV default */
} ic_config;

typedef struct ic_detection {
    float x, y, width, height; /* box in original image pixels */
    float score;
    int32_t class_id;          /* COCO class index, see ic_class_name */
} ic_detection;

typedef struct ic_timing {
    double preprocess_ms;
    double inference_ms;
    double postprocess_ms;
    double total_ms;
} ic_timing;

typedef struct ic_engine ic_engine;

/* Fills cfg with defaults for the bundled YOLOX-S model. */
IC_API void IC_CALL ic_default_config(ic_config* cfg);

/* Loads the model. Returns NULL on failure; ic_last_error(NULL) tells why. */
IC_API ic_engine* IC_CALL ic_create(const char* model_path, const ic_config* cfg);
IC_API void IC_CALL ic_destroy(ic_engine* engine);

/*
 * Runs preprocess -> inference -> postprocess on one 8-bit BGR image.
 *   stride        bytes per row (>= width * 3)
 *   out/capacity  caller buffer; detections sorted by score, at most capacity
 *   out_count     number of detections written
 *   timing        optional, may be NULL
 */
IC_API int32_t IC_CALL ic_detect_bgr(ic_engine* engine,
                                     const uint8_t* bgr, int32_t width, int32_t height, int32_t stride,
                                     ic_detection* out, int32_t capacity, int32_t* out_count,
                                     ic_timing* timing);

/* Draws boxes and labels in place on an 8-bit BGR image. */
IC_API int32_t IC_CALL ic_draw_detections(uint8_t* bgr, int32_t width, int32_t height, int32_t stride,
                                          const ic_detection* dets, int32_t count);

/* COCO class name for class_id, or "unknown". Static string, do not free. */
IC_API const char* IC_CALL ic_class_name(int32_t class_id);

/* Last error message of the engine (or of ic_create when engine is NULL). */
IC_API const char* IC_CALL ic_last_error(const ic_engine* engine);

IC_API int32_t IC_CALL ic_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_CORE_H */
