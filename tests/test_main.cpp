// Minimal unit tests (no external test framework). Run through CTest.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "inference_core.h"
#include "postprocess.h"
#include "preprocess.h"

namespace {

int g_failed = 0;
int g_checks = 0;

#define CHECK(cond)                                                                    \
    do {                                                                               \
        ++g_checks;                                                                    \
        if (!(cond)) {                                                                 \
            ++g_failed;                                                                \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
        }                                                                              \
    } while (0)
#define CHECK_NEAR(a, b, eps) CHECK(std::fabs((a) - (b)) <= (eps))

struct TestCase { const char* name; std::function<void()> fn; };
std::vector<TestCase>& registry() { static std::vector<TestCase> r; return r; }
struct Reg { Reg(const char* n, std::function<void()> f) { registry().push_back({n, std::move(f)}); } };
#define TEST(name) static void name(); static Reg reg_##name(#name, name); static void name()

float blob_at(const cv::Mat& blob, int c, int y, int x) { return blob.ptr<float>(0, c)[y * blob.size[3] + x]; }

// ---------------------------------------------------------------- preprocess

TEST(preprocess_shape_and_letterbox) {
    ic::Preprocessor pre({});
    cv::Mat img(720, 1280, CV_8UC3, cv::Scalar(10, 20, 30));
    cv::Mat blob;
    const ic::LetterboxInfo lb = pre.run(img, blob);
    CHECK(blob.dims == 4);
    CHECK(blob.size[0] == 1 && blob.size[1] == 3 && blob.size[2] == 640 && blob.size[3] == 640);
    CHECK(blob.type() == CV_32F);
    CHECK_NEAR(lb.scale, 0.5f, 1e-6f);
    CHECK(lb.resized_width == 640 && lb.resized_height == 360);
    // image area (RGB order after swap): R=30, G=20, B=10
    CHECK_NEAR(blob_at(blob, 0, 100, 100), 30.f, 1e-4f);
    CHECK_NEAR(blob_at(blob, 2, 100, 100), 10.f, 1e-4f);
    // padding area below the image is 114 in every channel
    for (int c = 0; c < 3; ++c) CHECK_NEAR(blob_at(blob, c, 500, 100), 114.f, 1e-4f);
}

TEST(preprocess_portrait_pads_right) {
    ic::Preprocessor pre({});
    cv::Mat img(1000, 500, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat blob;
    const ic::LetterboxInfo lb = pre.run(img, blob);
    CHECK_NEAR(lb.scale, 0.64f, 1e-6f);
    CHECK(lb.resized_width == 320 && lb.resized_height == 640);
    CHECK_NEAR(blob_at(blob, 1, 300, 100), 0.f, 1e-4f);   // image
    CHECK_NEAR(blob_at(blob, 1, 300, 500), 114.f, 1e-4f); // padding
}

TEST(preprocess_normalization_mean_scale) {
    ic::PreprocessOptions opt;
    opt.input_width = 64;
    opt.input_height = 64;
    opt.scale_factor = 1.f / 255.f;
    opt.mean = cv::Scalar(10, 20, 30); // BGR order
    opt.swap_rb = false;
    ic::Preprocessor pre(opt);
    cv::Mat img(64, 64, CV_8UC3, cv::Scalar(255, 120, 30));
    cv::Mat blob;
    pre.run(img, blob);
    CHECK_NEAR(blob_at(blob, 0, 5, 5), (255.f - 10.f) / 255.f, 1e-5f);
    CHECK_NEAR(blob_at(blob, 1, 5, 5), (120.f - 20.f) / 255.f, 1e-5f);
    CHECK_NEAR(blob_at(blob, 2, 5, 5), 0.f, 1e-5f);
}

TEST(preprocess_reuses_buffers) {
    ic::Preprocessor pre({});
    cv::Mat a(480, 640, CV_8UC3, cv::Scalar::all(1)), b(1080, 1920, CV_8UC3, cv::Scalar::all(2));
    cv::Mat blob;
    pre.run(a, blob);
    const float* first = blob.ptr<float>();
    for (int i = 0; i < 5; ++i) pre.run(i % 2 ? a : b, blob); // different source sizes
    CHECK(blob.ptr<float>() == first);
}

// ---------------------------------------------------------------- postprocess

ic::Detection det(float x, float y, float w, float h, float s, int c) { return {cv::Rect2f(x, y, w, h), s, c}; }

TEST(iou_values) {
    CHECK_NEAR(ic::iou({0, 0, 10, 10}, {0, 0, 10, 10}), 1.f, 1e-6f);
    CHECK_NEAR(ic::iou({0, 0, 10, 10}, {20, 20, 5, 5}), 0.f, 1e-6f);
    CHECK_NEAR(ic::iou({0, 0, 10, 10}, {5, 0, 10, 10}), 50.f / 150.f, 1e-6f);
}

TEST(nms_suppresses_same_class_overlap) {
    std::vector<ic::Detection> d = {
        det(0, 0, 10, 10, 0.6f, 0),
        det(1, 1, 10, 10, 0.9f, 0),   // overlaps first, higher score -> kept
        det(1, 1, 10, 10, 0.8f, 1),   // same place, other class -> kept
        det(100, 100, 10, 10, 0.5f, 0) // far away -> kept
    };
    ic::nms(d, 0.45f);
    CHECK(d.size() == 3);
    CHECK_NEAR(d[0].score, 0.9f, 1e-6f); // sorted by score
    CHECK(d[1].class_id == 1);
    CHECK_NEAR(d[2].score, 0.5f, 1e-6f);
}

TEST(nms_threshold_boundary) {
    // IoU = 50/150 = 0.333
    std::vector<ic::Detection> d = {det(0, 0, 10, 10, 0.9f, 0), det(5, 0, 10, 10, 0.8f, 0)};
    auto keep = d;
    ic::nms(keep, 0.4f);
    CHECK(keep.size() == 2);
    ic::nms(d, 0.3f);
    CHECK(d.size() == 1);
}

TEST(yolox_decode_maps_back_to_source) {
    // 64x64 input, strides 8/16/32 -> 64 + 16 + 4 = 84 anchors, 2 classes
    ic::YoloxDecoder dec(64, 64);
    CHECK(dec.anchor_count() == 84);
    const int sz[3] = {1, 84, 7};
    cv::Mat out(3, sz, CV_32F, cv::Scalar(0));
    float* row = out.ptr<float>() + 9 * 7; // anchor 9: stride 8, grid (1,1)
    row[0] = 0.5f; row[1] = 0.5f;          // center (1.5*8, 1.5*8) = (12, 12)
    row[2] = std::log(2.f); row[3] = std::log(1.f); // w=16, h=8
    row[4] = 0.9f; row[5] = 0.1f; row[6] = 1.0f;    // class 1, score 0.9
    ic::LetterboxInfo lb;
    lb.scale = 0.5f; // source was 128x128
    std::vector<ic::Detection> dets;
    dec.run(out, lb, 128, 128, 0.3f, 0.45f, dets);
    CHECK(dets.size() == 1);
    if (!dets.empty()) {
        CHECK(dets[0].class_id == 1);
        CHECK_NEAR(dets[0].score, 0.9f, 1e-6f);
        CHECK_NEAR(dets[0].box.x, 8.f, 1e-4f);  // (12 - 8) / 0.5
        CHECK_NEAR(dets[0].box.y, 16.f, 1e-4f); // (12 - 4) / 0.5
        CHECK_NEAR(dets[0].box.width, 32.f, 1e-4f);
        CHECK_NEAR(dets[0].box.height, 16.f, 1e-4f);
    }
}

// ---------------------------------------------------------------- C API

TEST(capi_rejects_bad_input) {
    CHECK(ic_abi_version() == IC_ABI_VERSION);
    CHECK(ic_create("does_not_exist.onnx", nullptr) == nullptr);
    CHECK(std::string(ic_last_error(nullptr)).size() > 0);
    ic_config cfg;
    ic_default_config(&cfg);
    cfg.input_width = 100; // not a multiple of 32
    CHECK(ic_create("x.onnx", &cfg) == nullptr);
    int32_t n = 5;
    uint8_t px[3] = {};
    CHECK(ic_detect_bgr(nullptr, px, 1, 1, 3, nullptr, 0, &n, nullptr) == IC_ERR_INVALID_ARG);
    CHECK(n == 0);
    CHECK(std::string(ic_class_name(0)) == "person");
    CHECK(std::string(ic_class_name(80)) == "unknown");
}

TEST(capi_end_to_end_with_model) {
    const std::string model = IC_TEST_MODEL;
    const std::string image = IC_TEST_IMAGE;
    if (!std::filesystem::exists(model) || !std::filesystem::exists(image)) {
        std::printf("  (skipped: run scripts/setup_deps.ps1 to get the model and sample images)\n");
        return;
    }
    ic_engine* e = ic_create(model.c_str(), nullptr);
    CHECK(e != nullptr);
    if (!e) return;
    cv::Mat img = cv::imread(image);
    ic_detection dets[100];
    int32_t n = 0;
    ic_timing t{};
    CHECK(ic_detect_bgr(e, img.data, img.cols, img.rows, (int32_t)img.step, dets, 100, &n, &t) == IC_OK);
    int persons = 0;
    for (int i = 0; i < n; ++i) persons += dets[i].class_id == 0;
    CHECK(persons >= 1);
    CHECK(t.total_ms > 0.0);
    // capacity smaller than the number of detections: only `capacity` written
    int32_t n1 = 0;
    CHECK(ic_detect_bgr(e, img.data, img.cols, img.rows, (int32_t)img.step, dets, 1, &n1, nullptr) == IC_OK);
    CHECK(n1 == 1);
    ic_destroy(e);
}

} // namespace

int main() {
    for (const auto& t : registry()) {
        const int before = g_failed;
        std::printf("[ RUN  ] %s\n", t.name);
        t.fn();
        std::printf("[ %s ] %s\n", g_failed == before ? " OK " : "FAIL", t.name);
    }
    std::printf("\n%zu tests, %d checks, %d failed\n", registry().size(), g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
