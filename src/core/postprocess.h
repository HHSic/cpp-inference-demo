#pragma once
#include <vector>

#include <opencv2/core.hpp>

#include "preprocess.h"

namespace ic {

struct Detection {
    cv::Rect2f box; // x, y, width, height
    float score = 0.f;
    int class_id = -1;
};

float iou(const cv::Rect2f& a, const cv::Rect2f& b);

// Greedy class-wise NMS. `dets` is sorted by score (descending) in place,
// then boxes overlapping a higher-scored box of the same class by more than
// iou_threshold are removed.
void nms(std::vector<Detection>& dets, float iou_threshold);

// Decodes the raw YOLOX head output (1 x N x (5 + classes)) into boxes in
// source-image coordinates. Grid tables and candidate vectors are members so
// that repeated calls do not reallocate.
class YoloxDecoder {
public:
    YoloxDecoder(int input_width, int input_height, const std::vector<int>& strides = {8, 16, 32});

    void run(const cv::Mat& output, const LetterboxInfo& lb, int image_width, int image_height,
             float score_threshold, float nms_threshold, std::vector<Detection>& out);

    size_t anchor_count() const { return grid_.size(); }

private:
    struct Anchor { float gx, gy, stride; };
    std::vector<Anchor> grid_;
};

} // namespace ic
