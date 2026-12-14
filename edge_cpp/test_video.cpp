#include <chrono>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <vector>
#include "optimizer.hpp"

using Clock = std::chrono::high_resolution_clock;

int main() {
    std::string video_path = "../test3.mp4";
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::cerr << "Failed to open video: " << video_path << "\n";
        return 1;
    }

    TrafficOptimizer optimizer(90, 15);
    cv::Mat frame;
    int frame_count = 0;

    auto t_start = Clock::now();
    while (cap.read(frame)) {
        // Placeholder detections until ONNX detector is connected
        std::vector<Detection> dummy_detections = {
            {"CAR", 120, 220, 90, 65}
        };
        int green_sec = optimizer.calculateDynamicTimer(dummy_detections);
        ++frame_count;

        if (frame_count == 1) {
            std::cout << "Frame size: " << frame.cols << "x" << frame.rows
                      << " | Sample green time: " << green_sec << "s\n";
        }
    }
    auto t_end = Clock::now();

    double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    std::cout << "Total frames read: " << frame_count
              << " | Video read + loop time: " << total_ms << " ms\n";
    return 0;
}