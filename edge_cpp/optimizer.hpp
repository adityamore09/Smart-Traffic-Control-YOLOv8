#pragma once

#include <algorithm>
#include <string>
#include <vector>

struct Detection {
    std::string vehicle_type; // "CAR", "BIKE", "TRUCK", "BUS"
    int x1;
    int y1;
    int w;
    int h;
};

class TrafficOptimizer {
public:
    TrafficOptimizer(int max_time = 90, int min_time = 15)
        : max_time_(max_time), min_time_(min_time), current_green_time_(min_time) {}

    int calculateDynamicTimer(const std::vector<Detection>& detected_vehicles) {
        if (detected_vehicles.empty()) {
            current_green_time_ = min_time_;
            return current_green_time_;
        }

        int extra_seconds = 0;
        bool emergency_detected = false;

        for (const auto& det : detected_vehicles) {
            if ((det.vehicle_type == "TRUCK" || det.vehicle_type == "BUS") && det.w > 200) {
                emergency_detected = true;
            }
            extra_seconds += getVehicleWeight(det.vehicle_type);
        }

        if (emergency_detected) {
            current_green_time_ = max_time_;
        } else {
            int calculated_time = min_time_ + extra_seconds;
            current_green_time_ = std::clamp(calculated_time, min_time_, max_time_);
        }

        return current_green_time_;
    }

    int getCurrentGreenTime() const {
        return current_green_time_;
    }

private:
    int max_time_;
    int min_time_;
    int current_green_time_;

    static int getVehicleWeight(const std::string& type) {
        if (type == "CAR") return 2;
        if (type == "BIKE") return 1;
        if (type == "TRUCK") return 4;
        if (type == "BUS") return 4;
        return 0;
    }
};