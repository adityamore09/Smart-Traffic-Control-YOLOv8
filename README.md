# Density-Based Smart Traffic Control System using YOLOv8

This is a B.Tech mini-project designed to simulate an adaptive traffic management pipeline. The system uses deep learning to detect vehicles, track their movement across predefined threshold lines, and dynamically calculate appropriate green-signal durations based on instantaneous vehicle density and weightage.

## 🛠️ Project Architecture & Workflow
The project is built using a modular software approach to ensure cleanliness and structured code separation:
1. **`config.yaml`**: Houses all external variables like video configurations, vehicle class IDs, and dynamic counting thresholds.
2. **`detector.py`**: Handles frame preprocessing and runs the core deep learning inference using YOLOv8 weights.
3. **`tracker.py`**: Manages vehicle coordinates, computes centroids, triggers cumulative counts, and handles automated region-of-interest (ROI) image crops.
4. **`logger.py`**: Standard text panel renderer that simulates real-time crossway telemetry on the screen interface.
5. **`optimizer.py`**: Contains the core logic that adapts the traffic light timers depending on the load of the street.
6. **`main.py`**: Orchestrates the input streams (Webcam/MP4 files) and pipes frames through the specialized modules.

## 📊 Core Signal Optimization Logic
Instead of hardcoded loops, this project calculates light timers dynamically. Heavy vehicles (trucks and buses) require more time to clear an intersection than smaller commuter cars or motorbikes.

The implementation applies a localized linear scaling approach:
- **Car**: 2 seconds weightage
- **Bike**: 1 second weightage
- **Truck / Bus**: 4 seconds weightage

**Algorithm Principle:**
The pipeline sets a base interval ($15\text{ seconds}$). For every vehicle detected simultaneously in the operational window, the corresponding weight is calculated. 
- *B.Tech Feature Flag:* If a heavy logistics vehicle (Truck/Bus) is caught directly over the tracking zone with an overarching bounding box width ($>200\text{ pixels}$), it signals a choke-point hazard. The system immediately overrides standard allocation to trigger the absolute ceiling threshold ($90\text{ seconds}$) to prevent traffic gridlock.

## 🚀 How to Run locally

### 1. Prerequisites
Ensure you have Python installed, then set up the essential open-source visual processing stack:
```bash
pip install ultralytics opencv-python pyyaml numpy
