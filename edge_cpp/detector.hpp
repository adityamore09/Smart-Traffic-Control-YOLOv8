#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include "optimizer.hpp"

struct DetectorConfig {
    std::string model_path = "../models/yolov8n.onnx";
    int input_width = 640;
    int input_height = 640;
    float conf_threshold = 0.35f;
    float iou_threshold = 0.45f;
    int min_width = 20;
    int min_height = 20;
    int intra_op_threads = 4;
};

class OnnxVehicleDetector {
public:
    explicit OnnxVehicleDetector(const DetectorConfig& cfg = DetectorConfig())
        : cfg_(cfg),
          env_(ORT_LOGGING_LEVEL_WARNING, "SmartTrafficEdge"),
          session_options_() {
        session_options_.SetIntraOpNumThreads(cfg_.intra_op_threads);
        session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        std::wstring wide_model_path(cfg_.model_path.begin(), cfg_.model_path.end());
        session_ = std::make_unique<Ort::Session>(env_, wide_model_path.c_str(), session_options_);
    }

    std::vector<Detection> detect(const cv::Mat& bgr_frame) {
        if (bgr_frame.empty()) {
            return {};
        }

        float scale = 1.0f;
        int pad_x = 0;
        int pad_y = 0;
        cv::Mat input_blob = preprocessLetterbox(bgr_frame, scale, pad_x, pad_y);

        std::array<int64_t, 4> input_shape = {1, 3, cfg_.input_height, cfg_.input_width};
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault);

        std::vector<float> input_tensor_values(
            static_cast<size_t>(3 * cfg_.input_height * cfg_.input_width));
        hwcToChwFloat(input_blob, input_tensor_values);

        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            mem_info,
            input_tensor_values.data(),
            input_tensor_values.size(),
            input_shape.data(),
            input_shape.size());

        const char* input_names[] = {"images"};
        const char* output_names[] = {"output0"};

        auto output_tensors = session_->Run(
            Ort::RunOptions{nullptr},
            input_names,
            &input_tensor,
            1,
            output_names,
            1);

        float* raw_output = output_tensors.front().GetTensorMutableData<float>();
        auto out_shape = output_tensors.front().GetTensorTypeAndShapeInfo().GetShape();
        // YOLOv8 ONNX standard shape: [1, 84, 8400]
        int num_channels = static_cast<int>(out_shape[1]);
        int num_anchors = static_cast<int>(out_shape[2]);

        std::vector<cv::Rect> boxes;
        std::vector<float> scores;
        std::vector<std::string> labels;

        for (int i = 0; i < num_anchors; ++i) {
            float best_score = 0.0f;
            std::string best_label;

            // COCO class IDs: 2=car, 3=motorcycle, 5=bus, 7=truck
            checkClassScore(raw_output, num_channels, num_anchors, i, 2, "CAR", best_score, best_label);
            checkClassScore(raw_output, num_channels, num_anchors, i, 3, "BIKE", best_score, best_label);
            checkClassScore(raw_output, num_channels, num_anchors, i, 5, "BUS", best_score, best_label);
            checkClassScore(raw_output, num_channels, num_anchors, i, 7, "TRUCK", best_score, best_label);

            if (best_score < cfg_.conf_threshold || best_label.empty()) {
                continue;
            }

            float cx = raw_output[0 * num_anchors + i];
            float cy = raw_output[1 * num_anchors + i];
            float w = raw_output[2 * num_anchors + i];
            float h = raw_output[3 * num_anchors + i];

            float x1_f = ((cx - w * 0.5f) - static_cast<float>(pad_x)) / scale;
            float y1_f = ((cy - h * 0.5f) - static_cast<float>(pad_y)) / scale;
            float w_f = w / scale;
            float h_f = h / scale;

            int x1 = std::clamp(static_cast<int>(std::round(x1_f)), 0, bgr_frame.cols - 1);
            int y1 = std::clamp(static_cast<int>(std::round(y1_f)), 0, bgr_frame.rows - 1);
            int x2 = std::clamp(static_cast<int>(std::round(x1_f + w_f)), 0, bgr_frame.cols);
            int y2 = std::clamp(static_cast<int>(std::round(y1_f + h_f)), 0, bgr_frame.rows);

            int box_w = x2 - x1;
            int box_h = y2 - y1;

            if (box_w < cfg_.min_width || box_h < cfg_.min_height) {
                continue;
            }

            boxes.emplace_back(x1, y1, box_w, box_h);
            scores.push_back(best_score);
            labels.push_back(best_label);
        }

        std::vector<int> keep_indices;
        cv::dnn::NMSBoxes(boxes, scores, cfg_.conf_threshold, cfg_.iou_threshold, keep_indices);

        std::vector<Detection> results;
        results.reserve(keep_indices.size());
        for (int idx : keep_indices) {
            results.push_back(Detection{
                labels[idx],
                boxes[idx].x,
                boxes[idx].y,
                boxes[idx].width,
                boxes[idx].height
            });
        }
        return results;
    }

private:
    DetectorConfig cfg_;
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    std::unique_ptr<Ort::Session> session_;

    cv::Mat preprocessLetterbox(const cv::Mat& src, float& scale, int& pad_x, int& pad_y) const {
        float r_w = static_cast<float>(cfg_.input_width) / static_cast<float>(src.cols);
        float r_h = static_cast<float>(cfg_.input_height) / static_cast<float>(src.rows);
        scale = std::min(r_w, r_h);

        int new_w = static_cast<int>(std::round(src.cols * scale));
        int new_h = static_cast<int>(std::round(src.rows * scale));

        cv::Mat resized;
        cv::resize(src, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

        pad_x = (cfg_.input_width - new_w) / 2;
        pad_y = (cfg_.input_height - new_h) / 2;

        cv::Mat padded(cfg_.input_height, cfg_.input_width, src.type(), cv::Scalar(114, 114, 114));
        resized.copyTo(padded(cv::Rect(pad_x, pad_y, new_w, new_h)));

        cv::Mat rgb;
        cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
        return rgb;
    }

    static void hwcToChwFloat(const cv::Mat& rgb_u8, std::vector<float>& dst) {
        int h = rgb_u8.rows;
        int w = rgb_u8.cols;
        size_t plane_size = static_cast<size_t>(h * w);

        for (int y = 0; y < h; ++y) {
            const uchar* row_ptr = rgb_u8.ptr<uchar>(y);
            for (int x = 0; x < w; ++x) {
                size_t idx = static_cast<size_t>(y * w + x);
                dst[0 * plane_size + idx] = static_cast<float>(row_ptr[x * 3 + 0]) / 255.0f;
                dst[1 * plane_size + idx] = static_cast<float>(row_ptr[x * 3 + 1]) / 255.0f;
                dst[2 * plane_size + idx] = static_cast<float>(row_ptr[x * 3 + 2]) / 255.0f;
            }
        }
    }

    static void checkClassScore(
        const float* out,
        int /*num_channels*/,
        int num_anchors,
        int anchor_idx,
        int coco_class_id,
        const char* label_name,
        float& best_score,
        std::string& best_label) {
        float score = out[(4 + coco_class_id) * num_anchors + anchor_idx];
        if (score > best_score) {
            best_score = score;
            best_label = label_name;
        }
    }
};