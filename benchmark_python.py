import inspect
import time
import cv2
import numpy as np
from ultralytics import YOLO
from optimizer import TrafficOptimizer


def build_optimizer():
    sig = inspect.signature(TrafficOptimizer.__init__)
    params = [p for p in sig.parameters.values() if p.name != "self"]
    if len(params) >= 2 and params[0].default is inspect.Parameter.empty:
        return TrafficOptimizer(90, 15)
    return TrafficOptimizer()


def main():
    video_path = "test3.mp4"
    model_path = "models/yolov8n.onnx"

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    model = YOLO(model_path, task="detect")
    optimizer = build_optimizer()

    timer_fn = getattr(optimizer, "calculate_dynamic_timer", None) or getattr(
        optimizer, "calculateDynamicTimer", None
    )
    if timer_fn is None:
        raise AttributeError("Timer method not found on TrafficOptimizer")

    # COCO IDs: 2=car, 3=motorcycle, 5=bus, 7=truck
    class_map = {2: "CAR", 3: "BIKE", 5: "BUS", 7: "TRUCK"}
    warmup_frames = 15
    frame_idx = 0
    latencies_ms = []
    green_timers = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        results = model.predict(
            source=frame,
            imgsz=640,
            conf=0.35,
            iou=0.45,
            classes=[2, 3, 5, 7],
            device="cpu",
            verbose=False,
        )

        detections = []
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), cid in zip(xyxy, cls_ids):
                w = int(round(x2 - x1))
                h = int(round(y2 - y1))
                if w < 20 or h < 20:
                    continue
                detections.append(
                    (class_map.get(cid, "CAR"), int(round(x1)), int(round(y1)), w, h)
                )

        green_sec = timer_fn(detections)
        t1 = time.perf_counter()

        if frame_idx >= warmup_frames:
            latencies_ms.append((t1 - t0) * 1000.0)
            green_timers.append(green_sec)

        frame_idx += 1

    cap.release()

    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / mean_ms

    print(f"Measured frames: {len(arr)}")
    print(f"Mean latency: {mean_ms:.2f} ms | P95 latency: {p95_ms:.2f} ms")
    print(f"Avg FPS: {fps:.2f}")
    print("First 5 green timers:", ", ".join(f"{t}s" for t in green_timers[:5]))


if __name__ == "__main__":
    main()