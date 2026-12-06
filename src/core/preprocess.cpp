#include "preprocess.h"

#include <algorithm>
#include <opencv2/imgproc.hpp>

namespace ic {

Preprocessor::Preprocessor(const PreprocessOptions& opt) : opt_(opt) {
    letterbox_.create(opt_.input_height, opt_.input_width, CV_8UC3);
}

LetterboxInfo Preprocessor::run(const cv::Mat& bgr, cv::Mat& blob) {
    CV_Assert(!bgr.empty() && bgr.type() == CV_8UC3);
    const int W = opt_.input_width;
    const int H = opt_.input_height;

    LetterboxInfo info;
    info.scale = std::min(static_cast<float>(W) / bgr.cols, static_cast<float>(H) / bgr.rows);
    info.resized_width = std::max(1, std::min(W, static_cast<int>(bgr.cols * info.scale + 0.5f)));
    info.resized_height = std::max(1, std::min(H, static_cast<int>(bgr.rows * info.scale + 0.5f)));

    // 1) letterbox: pad colour + resized image at top-left (no new allocation after the first call)
    letterbox_.create(H, W, CV_8UC3);
    letterbox_.setTo(cv::Scalar::all(opt_.pad_value));
    cv::Mat roi = letterbox_(cv::Rect(0, 0, info.resized_width, info.resized_height));
    cv::resize(bgr, roi, roi.size(), 0, 0, cv::INTER_LINEAR);

    // 2) HWC uint8 -> CHW float, with channel swap and (x - mean) * scale.
    //    Each channel plane of the blob is wrapped by a Mat header (no copy), and
    //    convertTo writes straight into it.
    const int sz[4] = {1, 3, H, W};
    blob.create(4, sz, CV_32F);
    cv::split(letterbox_, channels_);
    for (int c = 0; c < 3; ++c) {
        const int src = opt_.swap_rb ? 2 - c : c;
        cv::Mat plane(H, W, CV_32F, blob.ptr<float>(0, c));
        channels_[src].convertTo(plane, CV_32F, opt_.scale_factor, -opt_.mean[src] * opt_.scale_factor);
    }
    return info;
}

} // namespace ic
