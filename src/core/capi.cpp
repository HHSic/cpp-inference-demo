// C ABI wrapper around ic::Engine. No C++ exception crosses this boundary.
#include "inference_core.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>

#include <opencv2/imgproc.hpp>

#include "engine.h"

struct ic_engine {
    std::unique_ptr<ic::Engine> impl;
    std::string last_error;
};

namespace {

thread_local std::string g_create_error; // errors of ic_create (no engine yet)

const char* const kCocoNames[80] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"};

bool valid_image(const uint8_t* bgr, int32_t width, int32_t height, int32_t stride) {
    return bgr && width > 0 && height > 0 && stride >= width * 3;
}

// Wraps caller memory, no copy.
cv::Mat wrap(const uint8_t* bgr, int32_t width, int32_t height, int32_t stride) {
    return cv::Mat(height, width, CV_8UC3, const_cast<uint8_t*>(bgr), static_cast<size_t>(stride));
}

cv::Scalar class_color(int id) {
    // deterministic, well spread colours
    return cv::Scalar((id * 67 + 40) % 256, (id * 141 + 90) % 256, (id * 199 + 160) % 256);
}

} // namespace

extern "C" {

IC_API int32_t IC_CALL ic_abi_version(void) { return IC_ABI_VERSION; }

IC_API void IC_CALL ic_default_config(ic_config* cfg) {
    if (!cfg) return;
    ic::EngineConfig d;
    cfg->input_width = d.input_width;
    cfg->input_height = d.input_height;
    cfg->score_threshold = d.score_threshold;
    cfg->nms_threshold = d.nms_threshold;
    cfg->num_threads = d.num_threads;
}

IC_API ic_engine* IC_CALL ic_create(const char* model_path, const ic_config* cfg) {
    g_create_error.clear();
    if (!model_path) {
        g_create_error = "model_path is NULL";
        return nullptr;
    }
    try {
        ic::EngineConfig c;
        if (cfg) {
            if (cfg->input_width <= 0 || cfg->input_height <= 0 || cfg->input_width % 32 || cfg->input_height % 32) {
                g_create_error = "input size must be a positive multiple of 32";
                return nullptr;
            }
            c.input_width = cfg->input_width;
            c.input_height = cfg->input_height;
            c.score_threshold = cfg->score_threshold;
            c.nms_threshold = cfg->nms_threshold;
            c.num_threads = cfg->num_threads;
        }
        auto e = std::make_unique<ic_engine>();
        e->impl = std::make_unique<ic::Engine>(model_path, c);
        return e.release();
    } catch (const std::exception& ex) {
        g_create_error = ex.what();
    } catch (...) {
        g_create_error = "unknown error";
    }
    return nullptr;
}

IC_API void IC_CALL ic_destroy(ic_engine* engine) { delete engine; }

IC_API int32_t IC_CALL ic_detect_bgr(ic_engine* engine, const uint8_t* bgr, int32_t width, int32_t height,
                                     int32_t stride, ic_detection* out, int32_t capacity, int32_t* out_count,
                                     ic_timing* timing) {
    if (out_count) *out_count = 0;
    if (!engine) return IC_ERR_INVALID_ARG;
    if (!valid_image(bgr, width, height, stride) || !out_count || capacity < 0 || (capacity > 0 && !out)) {
        engine->last_error = "invalid argument";
        return IC_ERR_INVALID_ARG;
    }
    try {
        ic::StageTiming t;
        const auto& dets = engine->impl->detect(wrap(bgr, width, height, stride), &t);
        const int32_t n = std::min<int32_t>(capacity, static_cast<int32_t>(dets.size()));
        for (int32_t i = 0; i < n; ++i) {
            out[i] = {dets[i].box.x, dets[i].box.y, dets[i].box.width, dets[i].box.height, dets[i].score,
                      dets[i].class_id};
        }
        *out_count = n;
        if (timing) *timing = {t.preprocess_ms, t.inference_ms, t.postprocess_ms, t.total_ms};
        engine->last_error.clear();
        return IC_OK;
    } catch (const std::exception& ex) {
        engine->last_error = ex.what();
    } catch (...) {
        engine->last_error = "unknown error";
    }
    return IC_ERR_INFERENCE;
}

IC_API int32_t IC_CALL ic_draw_detections(uint8_t* bgr, int32_t width, int32_t height, int32_t stride,
                                          const ic_detection* dets, int32_t count) {
    if (!valid_image(bgr, width, height, stride) || count < 0 || (count > 0 && !dets)) return IC_ERR_INVALID_ARG;
    try {
        cv::Mat img = wrap(bgr, width, height, stride);
        const int thick = std::max(2, std::min(width, height) / 400);
        const double font = std::max(0.5, std::min(width, height) / 1000.0);
        for (int32_t i = 0; i < count; ++i) {
            const ic_detection& d = dets[i];
            const cv::Rect r(cvRound(d.x), cvRound(d.y), cvRound(d.width), cvRound(d.height));
            const cv::Scalar col = class_color(d.class_id);
            cv::rectangle(img, r, col, thick);
            char label[64];
            std::snprintf(label, sizeof(label), "%s %.2f", ic_class_name(d.class_id), d.score);
            int base = 0;
            const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, font, 1, &base);
            const int ty = std::max(r.y, ts.height + base);
            cv::rectangle(img, cv::Rect(r.x, ty - ts.height - base, ts.width, ts.height + base), col, cv::FILLED);
            cv::putText(img, label, cv::Point(r.x, ty - base), cv::FONT_HERSHEY_SIMPLEX, font,
                        cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        }
        return IC_OK;
    } catch (...) {
        return IC_ERR_INFERENCE;
    }
}

IC_API const char* IC_CALL ic_class_name(int32_t class_id) {
    return (class_id >= 0 && class_id < 80) ? kCocoNames[class_id] : "unknown";
}

IC_API const char* IC_CALL ic_last_error(const ic_engine* engine) {
    return engine ? engine->last_error.c_str() : g_create_error.c_str();
}

} // extern "C"
