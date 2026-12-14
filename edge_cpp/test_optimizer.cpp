#include <iostream>
#include <vector>
#include "optimizer.hpp"

int main() {
    TrafficOptimizer opt(90, 15);

    // Case 1: Empty road -> should be 15s
    std::vector<Detection> empty_road = {};
    std::cout << "Empty road green time: " << opt.calculateDynamicTimer(empty_road) << "s\n";

    // Case 2: 2 cars + 1 bike -> 15 + (2*2 + 1) = 20s
    std::vector<Detection> normal_traffic = {
        {"CAR", 100, 200, 120, 80},
        {"CAR", 250, 210, 110, 75},
        {"BIKE", 400, 260, 45, 50}
    };
    std::cout << "Normal traffic green time: " << opt.calculateDynamicTimer(normal_traffic) << "s\n";

    // Case 3: Wide truck (w = 240 > 200) -> should override to 90s
    std::vector<Detection> heavy_block = {
        {"TRUCK", 150, 180, 240, 150}
    };
    std::cout << "Heavy truck block green time: " << opt.calculateDynamicTimer(heavy_block) << "s\n";

    return 0;
}