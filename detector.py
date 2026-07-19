import cv2
from ultralytics import YOLO

class VehicleDetector:
    def __init__(self, config):
        """
        Initializes the YOLOv8 model with configurations from config.yaml
        """
        print(f"Loading YOLO model from: {config['model']['path']}...")
        self.model = YOLO(config['model']['path'])
        self.min_w = config['model']['min_width']
        self.min_h = config['model']['min_height']
        self.conf = config['model']['confidence']
        
        # Class IDs from config
        self.allowed_classes = [
            config['classes']['car'],
            config['classes']['motorbike'],
            config['classes']['truck'],
            config['classes']['bus']
        ]
        
        # Map IDs to human-readable names
        self.class_mapping = {
            config['classes']['car']: "CAR",
            config['classes']['motorbike']: "BIKE",
            config['classes']['truck']: "TRUCK",
            config['classes']['bus']: "BUS"
        }

    def detect_vehicles(self, frame):
        """
        Runs YOLO inference on the frame and returns filtered vehicle detections
        """
        results = self.model(frame, stream=True, verbose=False, conf=self.conf)
        detected_vehicles = []

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                
                # Filter only required vehicle classes
                if cls in self.allowed_classes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    w = x2 - x1
                    h = y2 - y1

                    # Size filter to remove false positives/noise
                    if w < self.min_w or h < self.min_h:
                        continue

                    vehicle_type = self.class_mapping[cls]
                    detected_vehicles.append((vehicle_type, x1, y1, w, h))
                    
        return detected_vehicles