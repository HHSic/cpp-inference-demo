#pragma once
#include <string>
#include <vector>

#include <opencv2/dnn.hpp>

#include "postprocess.h"
#include "preprocess.h"

namespace ic {

struct EngineConfig {
    int input_width = 640;
    int input_height = 640;
    float score_threshold = 0.35f;
    float nms_threshold = 0.45f;
    int num_threads = 0;
};

struct StageTiming {
    double preprocess_ms = 0, inference_ms = 0, postprocess_ms = 0, total_ms = 0;
};

// Owns the network and every buffer used by one inference call. All buffers are
// members, so after the first call a repeated detect() on same-sized input does
// not allocate on the C++ side (OpenCV DNN also reuses its internal blobs).
class Engine {
public:
    Engine(const std::string& model_path, const EngineConfig& cfg); // throws on failure

    const std::vector<Detection>& detect(const cv::Mat& bgr, StageTiming* timing = nullptr);

    const EngineConfig& config() const { return cfg_; }

private:
    EngineConfig cfg_;
    cv::dnn::Net net_;
    std::vector<cv::String> output_names_;
    Preprocessor pre_;
    YoloxDecoder decoder_;
    cv::Mat blob_;
    std::vector<cv::Mat> outputs_;
    std::vector<Detection> detections_;
};

} // namespace ic
