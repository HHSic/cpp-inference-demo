#include "engine.h"

#include <chrono>
#include <stdexcept>

#include <opencv2/core/utility.hpp>

namespace ic {

namespace {
PreprocessOptions make_pre_options(const EngineConfig& cfg) {
    PreprocessOptions o;
    o.input_width = cfg.input_width;
    o.input_height = cfg.input_height;
    return o; // YOLOX defaults: pad 114, raw 0..255, RGB
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
} // namespace

Engine::Engine(const std::string& model_path, const EngineConfig& cfg)
    : cfg_(cfg), pre_(make_pre_options(cfg)), decoder_(cfg.input_width, cfg.input_height) {
    if (cfg_.num_threads > 0) cv::setNumThreads(cfg_.num_threads);
    net_ = cv::dnn::readNetFromONNX(model_path);
    if (net_.empty()) throw std::runtime_error("failed to load model: " + model_path);
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    output_names_ = net_.getUnconnectedOutLayersNames();
    detections_.reserve(256);
}

const std::vector<Detection>& Engine::detect(const cv::Mat& bgr, StageTiming* timing) {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();

    const LetterboxInfo lb = pre_.run(bgr, blob_);
    const auto t1 = clock::now();

    net_.setInput(blob_);
    net_.forward(outputs_, output_names_);
    const auto t2 = clock::now();

    decoder_.run(outputs_[0], lb, bgr.cols, bgr.rows, cfg_.score_threshold, cfg_.nms_threshold, detections_);

    if (timing) {
        timing->preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        timing->inference_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        timing->postprocess_ms = ms_since(t2);
        timing->total_ms = ms_since(t0);
    }
    return detections_;
}

} // namespace ic
