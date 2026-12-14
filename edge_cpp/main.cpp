#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <opencv2/opencv.hpp>
#include <vector>
#include "detector.hpp"
#include "optimizer.hpp"

using Clock = std::chrono::high_resolution_clock;

struct BenchResult {
    int threads;
    size_t frames;
    double mean_ms;
    double p95_ms;
    double fps;
};

BenchResult runBenchmark(const std::string& video_path, int num_threads) {
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        throw std::runtime_error("Failed to open video: " + video_path);
    }

    DetectorConfig cfg;
    cfg.model_path = "../models/yolov8n.onnx";
    cfg.conf_threshold = 0.35f;
    cfg.iou_threshold = 0.45f;
    cfg.min_width = 20;
    cfg.min_height = 20;
    cfg.intra_op_threads = num_threads;

    OnnxVehicleDetector detector(cfg);
    TrafficOptimizer optimizer(90, 15);

    const int warmup_frames = 15;
    int frame_idx = 0;
    std::vector<double> latencies_ms;

    cv::Mat frame;
    while (cap.read(frame)) {
        auto t0 = Clock::now();
        auto detections = detector.detect(frame);
        int green_sec = optimizer.calculateDynamicTimer(detections);
        (void)green_sec;
        auto t1 = Clock::now();

        if (frame_idx >= warmup_frames) {
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            latencies_ms.push_back(ms);
        }
        ++frame_idx;
    }
    cap.release();

    double sum_ms = std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0);
    double mean_ms = sum_ms / static_cast<double>(latencies_ms.size());

    std::vector<double> sorted_ms = latencies_ms;
    std::sort(sorted_ms.begin(), sorted_ms.end());
    size_t p95_idx = static_cast<size_t>(0.95 * static_cast<double>(sorted_ms.size() - 1));
    double p95_ms = sorted_ms[p95_idx];

    return BenchResult{
        num_threads,
        latencies_ms.size(),
        mean_ms,
        p95_ms,
        1000.0 / mean_ms
    };
}

int main() {
    std::string video_path = "../test3.mp4";
    std::vector<int> thread_configs = {2, 4, 6};

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Threads | Frames | Mean (ms) | P95 (ms) | Avg FPS\n";
    std::cout << "---------------------------------------------------\n";

    for (int t : thread_configs) {
        BenchResult res = runBenchmark(video_path, t);
        std::cout << std::setw(7) << res.threads << " | "
                  << std::setw(6) << res.frames << " | "
                  << std::setw(9) << res.mean_ms << " | "
                  << std::setw(8) << res.p95_ms << " | "
                  << std::setw(7) << res.fps << "\n";
    }

    return 0;
}