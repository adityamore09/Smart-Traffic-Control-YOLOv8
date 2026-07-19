import cv2
import datetime
import yaml
from detector import VehicleDetector
from tracker import VehicleTracker
from logger import EventLogger
from optimizer import TrafficOptimizer

def load_config(config_path="config.yaml"):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def main():
    # 1. Load configuration file
    config = load_config()
    
    # 2. Initialize our custom modules
    detector = VehicleDetector(config)
    tracker = VehicleTracker(config)
    logger = EventLogger(max_lines=10)
    optimizer = TrafficOptimizer(max_time=90, min_time=15)
    
    # 3. Setup Video Input Source
    video_source = config['video']['source']
    display_w = config['video']['display_width']
    display_h = config['video']['display_height']
    
    cap = cv2.VideoCapture(video_source)
    use_webcam = isinstance(video_source, int) or video_source == "0"

    print("\n--- Pipeline Initialized Successfully! Running System ---")
    print("Press [W] for Webcam | [V] for Video | [Q] to Quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            if not use_webcam:
                # Loop video source if it ends
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            else:
                print("[ERROR] Webcam stream failed.")
                break

        # Resize the frame globally for consistent processing and display
        frame = cv2.resize(frame, (display_w, display_h), interpolation=cv2.INTER_LINEAR)

        # 4. Run Object Detection Module
        detected_vehicles = detector.detect_vehicles(frame)

        # 5. Run Tracking and Counting Pipeline
        line_in, line_out = tracker.process_counters(frame, detected_vehicles, display_h, logger)

        # 6. Run Adaptive Signal Optimizer Module
        dynamic_green_time = optimizer.calculate_dynamic_timer(detected_vehicles)

        # ---------------------------------------------------------
        # RENDER DASHBOARD HUD OVERLAY
        # ---------------------------------------------------------
        # Draw Threshold Counting Lines
        cv2.line(frame, (20, line_in), (display_w - 20, line_in), (0, 255, 0), 3)
        cv2.line(frame, (20, line_out), (display_w - 20, line_out), (255, 0, 0), 3)

        # Draw Bounding Boxes and Bounding Centers for current vehicles
        for (veh, x, y, w, h) in detected_vehicles:
            cx, cy = tracker.get_center(x, y, w, h)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, veh, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

        # Draw Masters and Class-wise Counting Dashboard (Left Panel)
        cv2.putText(frame, f"TOTAL IN: {tracker.count_in}", (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"TOTAL OUT: {tracker.count_out}", (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        
        y_metrics = 140
        for v_type in tracker.counts:
            in_c = tracker.counts[v_type]["in"]
            out_c = tracker.counts[v_type]["out"]
            cv2.putText(frame, f"{v_type}s: {in_c} | {out_c}", (40, y_metrics), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            y_metrics += 30

        # Draw Live Adaptive Signal Optimizer (Right Panel Upper)
        optimizer.draw_optimizer_ui(frame, start_x=display_w - 430, start_y=50)

        # Draw Real-time Event Logger Panel (Right Panel Lower)
        logger.draw_log_panel(frame, start_x=display_w - 430, start_y=160)

        # System Controls and Live Clock
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        cv2.putText(frame, timestamp, (40, display_h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, "[W] Webcam | [V] Video | [Q] Quit", (40, display_h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # 7. Render Output Window
        cv2.imshow("Smart Traffic Control System (Adaptive AI Dashboard)", frame)

        # Handle Keyboard Inputs
        key = cv2.waitKey(1)
        if key in [ord('q'), ord('Q')]:
            break
        elif key in [ord('w'), ord('W')]:
            cap.release()
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            use_webcam = True
            print("[CONTROL] Switched to Live Webcam Feed")
        elif key in [ord('v'), ord('V')]:
            cap.release()
            cap = cv2.VideoCapture(config['video']['source'])
            use_webcam = False
            print("[CONTROL] Switched to Configuration Video File")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()