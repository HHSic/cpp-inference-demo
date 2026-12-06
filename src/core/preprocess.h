#pragma once
#include <opencv2/core.hpp>

namespace ic {

// Letterbox resize parameters: how the source image was mapped into the model input.
struct LetterboxInfo {
    float scale = 1.0f; // model pixels per source pixel
    int resized_width = 0;
    int resized_height = 0;
};

struct PreprocessOptions {
    int input_width = 640;
    int input_height = 640;
    float pad_value = 114.0f;  // YOLOX padding gray
    float scale_factor = 1.0f; // YOLOX-S (OpenCV Zoo) takes raw 0..255 values
    cv::Scalar mean{0, 0, 0};  // per channel in BGR order, subtracted before scale_factor
    bool swap_rb = true;       // BGR -> RGB
};

// Converts an 8-bit BGR image into an NCHW float blob (1x3xHxW).
// The image is resized keeping aspect ratio and placed at the top-left corner,
// the rest is filled with pad_value. `letterbox` and `blob` are reused between
// calls: when their size/type already match nothing is reallocated.
class Preprocessor {
public:
    explicit Preprocessor(const PreprocessOptions& opt);

    LetterboxInfo run(const cv::Mat& bgr, cv::Mat& blob);

    const PreprocessOptions& options() const { return opt_; }

private:
    PreprocessOptions opt_;
    cv::Mat letterbox_; // HxWx3 uint8, reused
    cv::Mat channels_[3];
};

} // namespace ic
