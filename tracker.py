import cv2
import datetime
import os

class VehicleTracker:
    def __init__(self, config):
        """
        Initializes counters, line positions, and snapshot directory from config.yaml
        """
        self.offset = config['lines']['offset']
        self.snapshot_mode = "BOTH"  # Options: "IN", "OUT", "BOTH", "NONE"
        self.snapshot_dir = "snapshots"
        os.makedirs(self.snapshot_dir, exist_ok=True)
        
        # Line ratios (will be multiplied by actual display height in main loop)
        self.line_in_ratio = config['lines']['line_in_ratio']
        self.line_out_ratio = config['lines']['line_out_ratio']
        
        # Master Counters
        self.count_in = 0
        self.count_out = 0
        
        # Class-wise Counters
        self.counts = {
            "CAR": {"in": 0, "out": 0},
            "BIKE": {"in": 0, "out": 0},
            "TRUCK": {"in": 0, "out": 0},
            "BUS": {"in": 0, "out": 0}
        }
        
        # Timestamps for last detected vehicle
        self.last_seen_time = {"CAR": "—", "BIKE": "—", "TRUCK": "—", "BUS": "—"}

    def get_center(self, x, y, w, h):
        """Calculates centroid of a bounding box"""
        return x + w // 2, y + h // 2

    def save_snapshot(self, frame, bbox, vehicle_type, direction, counter):
        """Crops the vehicle bounding box and saves it automatically"""
        x, y, w, h = bbox
        h_frame, w_frame = frame.shape[:2]
        
        # Adding a little padding around the crop
        x1 = max(0, x - 5)
        y1 = max(0, y - 5)
        x2 = min(w_frame, x + w + 5)
        y2 = min(h_frame, y + h + 5)
        
        crop = frame[y1:y2, x1:x2]
        ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"{self.snapshot_dir}/snap_{ts}_{vehicle_type}_{direction}_{counter}.jpg"
        
        try:
            cv2.imwrite(filename, crop)
            print(f"[SNAPSHOT] Saved: {filename}")
        except Exception as e:
            print(f"[ERROR] Snapshot failed: {e}")

    def process_counters(self, frame, detected_vehicles, display_h, logger):
        """
        Tracks the centroids against the threshold lines, updates counters and triggers snapshots
        """
        # Calculate dynamic line positions based on current frame display height
        line_in = int(display_h * self.line_in_ratio)
        line_out = int(display_h * self.line_out_ratio)
        
        current_time = datetime.datetime.now().strftime("%H:%M:%S")

        for (veh, x, y, w, h) in detected_vehicles:
            cx, cy = self.get_center(x, y, w, h)
            
            # ---------------- IN LINE CROSSING ----------------
            if (line_in - self.offset) < cy < (line_in + self.offset):
                self.count_in += 1
                self.counts[veh]["in"] += 1
                self.last_seen_time[veh] = current_time
                
                # Log event to our logger module
                logger.add_log(f"{current_time}    {veh}  IN")
                
                if self.snapshot_mode in ("IN", "BOTH"):
                    self.save_snapshot(frame, (x, y, w, h), veh, "IN", self.counts[veh]["in"])

            # ---------------- OUT LINE CROSSING ----------------
            elif (line_out - self.offset) < cy < (line_out + self.offset):
                self.count_out += 1
                self.counts[veh]["out"] += 1
                self.last_seen_time[veh] = current_time
                
                logger.add_log(f"{current_time}    {veh}  OUT")
                
                if self.snapshot_mode in ("OUT", "BOTH"):
                    self.save_snapshot(frame, (x, y, w, h), veh, "OUT", self.counts[veh]["out"])
                    
        return line_in, line_out