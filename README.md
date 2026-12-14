# Smart Traffic Control YOLOv8 (Edge C++ v2.0)

Real-time vehicle perception and adaptive green-signal control ported from a modular Python pipeline to **C++17 (`ONNX Runtime` + `OpenCV 5`)** for CPU-only edge deployment without a discrete GPU.

## Edge C++ Architecture (`edge_cpp/`)
- **`detector.hpp`**: Letterbox preprocessing (`640x640`), HWC-to-CHW float32 normalization, ONNX Runtime CPU session management (`CPUExecutionProvider`), class-filtered decoding (`CAR`, `BIKE`, `BUS`, `TRUCK`), and OpenCV DNN NMS.
- **`optimizer.hpp`**: Dynamic green-signal timer calculation (`15s` minimum, `90s` cap) with vehicle class weights and heavy-vehicle priority handling.
- **`main.cpp`**: End-to-end video benchmark harness measuring warm-up-excluded mean latency, P95 tail latency, and throughput (FPS) across CPU thread counts.

## Benchmark Results (`test3.mp4` | 493 Measured Frames | CPU-Only)

| Pipeline / Runtime | Intra-Op Threads | Mean Latency (ms) | P95 Latency (ms) | Avg FPS | Speedup vs. Python |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Python (`ultralytics` + ONNX Runtime) | Default | 299.26 | 638.57 | 3.34 | 1.00x (Baseline) |
| C++17 (`ONNX Runtime` + `OpenCV 5`) | 2 | 128.84 | 149.96 | 7.76 | 2.32x |
| C++17 (`ONNX Runtime` + `OpenCV 5`) | 4 | 101.43 | 112.97 | 9.86 | 2.95x |
| **C++17 (`ONNX Runtime` + `OpenCV 5`)** | **6** | **95.39** | **102.56** | **10.48** | **3.14x** |

## Build & Run (MSYS2 UCRT64)
1. Place ONNX Runtime headers and libraries under `edge_cpp/third_party/onnxruntime/` (`include/` and `lib/`) and copy `onnxruntime.dll` into `edge_cpp/`.
2. Compile and run from `edge_cpp/`:
   ```bash
   g++ -std=c++17 -O2 main.cpp -o main.exe -I./third_party/onnxruntime/include -L./third_party/onnxruntime/lib -lonnxruntime $(pkg-config --cflags --libs opencv5)
   ./main.exe