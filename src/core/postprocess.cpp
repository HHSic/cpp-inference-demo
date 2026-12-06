#include "postprocess.h"

#include <algorithm>
#include <cmath>

namespace ic {

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float inter = (a & b).area();
    const float uni = a.area() + b.area() - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

void nms(std::vector<Detection>& dets, float iou_threshold) {
    std::stable_sort(dets.begin(), dets.end(),
                     [](const Detection& l, const Detection& r) { return l.score > r.score; });
    size_t kept = 0;
    for (size_t i = 0; i < dets.size(); ++i) {
        bool suppressed = false;
        for (size_t k = 0; k < kept; ++k) {
            if (dets[k].class_id == dets[i].class_id && iou(dets[k].box, dets[i].box) > iou_threshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) dets[kept++] = dets[i];
    }
    dets.resize(kept); // shrinking never frees capacity
}

YoloxDecoder::YoloxDecoder(int input_width, int input_height, const std::vector<int>& strides) {
    for (int s : strides) {
        const int gw = input_width / s;
        const int gh = input_height / s;
        for (int y = 0; y < gh; ++y)
            for (int x = 0; x < gw; ++x)
                grid_.push_back({static_cast<float>(x), static_cast<float>(y), static_cast<float>(s)});
    }
}

void YoloxDecoder::run(const cv::Mat& output, const LetterboxInfo& lb, int image_width, int image_height,
                       float score_threshold, float nms_threshold, std::vector<Detection>& out) {
    out.clear();
    // Accept 1xNxC (3-D) or NxC (2-D).
    const int rows = output.dims == 3 ? output.size[1] : output.rows;
    const int cols = output.dims == 3 ? output.size[2] : output.cols;
    CV_Assert(output.type() == CV_32F && output.isContinuous());
    CV_Assert(static_cast<size_t>(rows) == grid_.size() && cols > 5);
    const int num_classes = cols - 5;
    const float* data = output.ptr<float>();

    for (int i = 0; i < rows; ++i) {
        const float* p = data + static_cast<size_t>(i) * cols;
        const float objectness = p[4];
        if (objectness < score_threshold) continue; // score = obj * cls <= obj
        const float* cls = p + 5;
        const int best = static_cast<int>(std::max_element(cls, cls + num_classes) - cls);
        const float score = objectness * cls[best];
        if (score < score_threshold) continue;

        const Anchor& a = grid_[i];
        const float cx = (p[0] + a.gx) * a.stride;
        const float cy = (p[1] + a.gy) * a.stride;
        const float w = std::exp(p[2]) * a.stride;
        const float h = std::exp(p[3]) * a.stride;

        // model input coords -> source image coords, clipped to the image
        float x0 = (cx - 0.5f * w) / lb.scale, y0 = (cy - 0.5f * h) / lb.scale;
        float x1 = (cx + 0.5f * w) / lb.scale, y1 = (cy + 0.5f * h) / lb.scale;
        x0 = std::clamp(x0, 0.f, static_cast<float>(image_width));
        y0 = std::clamp(y0, 0.f, static_cast<float>(image_height));
        x1 = std::clamp(x1, 0.f, static_cast<float>(image_width));
        y1 = std::clamp(y1, 0.f, static_cast<float>(image_height));
        if (x1 <= x0 || y1 <= y0) continue;

        out.push_back({cv::Rect2f(x0, y0, x1 - x0, y1 - y0), score, best});
    }
    nms(out, nms_threshold);
}

} // namespace ic
