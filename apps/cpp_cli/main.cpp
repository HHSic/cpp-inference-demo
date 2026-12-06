// Console client for InferenceCore.dll. Uses only the C ABI (inference_core.h);
// OpenCV is used here just to read/write image files.
//
//   ic_cli <model.onnx> <image-or-folder> [--out DIR] [--bench N] [--csv FILE] [--threads N]
#define NOMINMAX
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "inference_core.h"

namespace fs = std::filesystem;

namespace {

struct Args {
    std::string model, input, out_dir = "out", csv;
    int bench = 0;
    int threads = 0;
};

bool parse(int argc, char** argv, Args& a) {
    if (argc < 3) return false;
    a.model = argv[1];
    a.input = argv[2];
    for (int i = 3; i < argc; ++i) {
        const std::string k = argv[i];
        if (i + 1 >= argc) return false;
        if (k == "--out") a.out_dir = argv[++i];
        else if (k == "--bench") a.bench = std::atoi(argv[++i]);
        else if (k == "--csv") a.csv = argv[++i];
        else if (k == "--threads") a.threads = std::atoi(argv[++i]);
        else return false;
    }
    return true;
}

struct Mem { double working_set_mb, private_mb; };

Mem memory_now() {
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc));
    return {pmc.WorkingSetSize / (1024.0 * 1024.0), pmc.PrivateUsage / (1024.0 * 1024.0)};
}

std::vector<fs::path> collect_images(const fs::path& p) {
    std::vector<fs::path> files;
    if (fs::is_directory(p)) {
        for (const auto& e : fs::directory_iterator(p)) {
            std::string ext = e.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return (char)std::tolower(c); });
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") files.push_back(e.path());
        }
        std::sort(files.begin(), files.end());
    } else {
        files.push_back(p);
    }
    return files;
}

double percentile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1, static_cast<size_t>(q * (v.size() - 1) + 0.5));
    return v[idx];
}

constexpr int kMaxDets = 300;

int run_images(ic_engine* eng, const Args& a) {
    fs::create_directories(a.out_dir);
    ic_detection dets[kMaxDets];
    for (const auto& path : collect_images(a.input)) {
        cv::Mat img = cv::imread(path.string(), cv::IMREAD_COLOR);
        if (img.empty()) {
            std::printf("skip (cannot read): %s\n", path.string().c_str());
            continue;
        }
        int32_t n = 0;
        ic_timing t{};
        if (ic_detect_bgr(eng, img.data, img.cols, img.rows, (int32_t)img.step, dets, kMaxDets, &n, &t) != IC_OK) {
            std::printf("error: %s\n", ic_last_error(eng));
            return 1;
        }
        std::printf("%s (%dx%d): %d objects | pre %.1f ms, infer %.1f ms, post %.2f ms, total %.1f ms\n",
                    path.filename().string().c_str(), img.cols, img.rows, n, t.preprocess_ms, t.inference_ms,
                    t.postprocess_ms, t.total_ms);
        for (int i = 0; i < n; ++i)
            std::printf("    %-14s %.2f  [%.0f, %.0f, %.0f, %.0f]\n", ic_class_name(dets[i].class_id), dets[i].score,
                        dets[i].x, dets[i].y, dets[i].width, dets[i].height);
        ic_draw_detections(img.data, img.cols, img.rows, (int32_t)img.step, dets, n);
        const fs::path out = fs::path(a.out_dir) / (path.stem().string() + "_result.jpg");
        cv::imwrite(out.string(), img);
        std::printf("    saved: %s\n", out.string().c_str());
    }
    return 0;
}

int run_bench(ic_engine* eng, const Args& a) {
    const auto files = collect_images(a.input);
    if (files.empty()) return 1;
    cv::Mat img = cv::imread(files[0].string(), cv::IMREAD_COLOR);
    if (img.empty()) return 1;
    std::printf("bench: %s (%dx%d), %d iterations\n", files[0].string().c_str(), img.cols, img.rows, a.bench);

    FILE* csv = a.csv.empty() ? nullptr : std::fopen(a.csv.c_str(), "w");
    if (csv) std::fprintf(csv, "iteration,working_set_mb,private_mb,total_ms\n");

    ic_detection dets[kMaxDets];
    std::vector<double> pre, inf, post, total;
    pre.reserve(a.bench); inf.reserve(a.bench); post.reserve(a.bench); total.reserve(a.bench);
    const Mem before = memory_now();
    Mem after_first{};
    for (int i = 1; i <= a.bench; ++i) {
        int32_t n = 0;
        ic_timing t{};
        if (ic_detect_bgr(eng, img.data, img.cols, img.rows, (int32_t)img.step, dets, kMaxDets, &n, &t) != IC_OK) {
            std::printf("error: %s\n", ic_last_error(eng));
            return 1;
        }
        pre.push_back(t.preprocess_ms); inf.push_back(t.inference_ms);
        post.push_back(t.postprocess_ms); total.push_back(t.total_ms);
        if (i == 1) after_first = memory_now();
        if (i == 1 || i % 50 == 0) {
            const Mem m = memory_now();
            if (csv) std::fprintf(csv, "%d,%.2f,%.2f,%.3f\n", i, m.working_set_mb, m.private_mb, t.total_ms);
            if (i == 1 || i % 100 == 0)
                std::printf("  iter %5d  working set %.1f MB  private %.1f MB  total %.1f ms\n", i, m.working_set_mb,
                            m.private_mb, t.total_ms);
        }
    }
    if (csv) std::fclose(csv);
    const Mem end = memory_now();

    auto avg = [](const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return s / v.size(); };
    // first iteration includes lazy allocation inside OpenCV DNN; report steady state separately
    std::vector<double> steady(total.begin() + (total.size() > 1 ? 1 : 0), total.end());
    std::printf("\nstage        avg(ms)   p50     p95\n");
    std::printf("preprocess   %7.2f %7.2f %7.2f\n", avg(pre), percentile(pre, .5), percentile(pre, .95));
    std::printf("inference    %7.2f %7.2f %7.2f\n", avg(inf), percentile(inf, .5), percentile(inf, .95));
    std::printf("postprocess  %7.2f %7.2f %7.2f\n", avg(post), percentile(post, .5), percentile(post, .95));
    std::printf("total        %7.2f %7.2f %7.2f\n", avg(total), percentile(total, .5), percentile(total, .95));
    std::printf("first call total %.2f ms, steady-state avg (iter 2..N) %.2f ms\n", total[0], avg(steady));
    std::printf("memory (private MB): before %.1f, after 1st %.1f, after %d %.1f (delta since 1st %+.2f)\n",
                before.private_mb, after_first.private_mb, a.bench, end.private_mb,
                end.private_mb - after_first.private_mb);
    std::printf("memory (working set MB): before %.1f, after 1st %.1f, after %d %.1f (delta since 1st %+.2f)\n",
                before.working_set_mb, after_first.working_set_mb, a.bench, end.working_set_mb,
                end.working_set_mb - after_first.working_set_mb);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse(argc, argv, a)) {
        std::printf("usage: ic_cli <model.onnx> <image-or-folder> [--out DIR] [--bench N] [--csv FILE] [--threads N]\n");
        return 2;
    }
    ic_config cfg;
    ic_default_config(&cfg);
    cfg.num_threads = a.threads;

    const Mem m0 = memory_now();
    ic_engine* eng = ic_create(a.model.c_str(), &cfg);
    if (!eng) {
        std::printf("ic_create failed: %s\n", ic_last_error(nullptr));
        return 1;
    }
    const Mem m1 = memory_now();
    std::printf("model loaded (private %.1f -> %.1f MB)\n", m0.private_mb, m1.private_mb);

    const int rc = a.bench > 0 ? run_bench(eng, a) : run_images(eng, a);
    ic_destroy(eng);
    return rc;
}
