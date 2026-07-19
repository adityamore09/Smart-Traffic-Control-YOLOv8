import cv2

class TrafficOptimizer:
    def __init__(self, max_time=90, min_time=15):
        # Setting upper and lower limits for the traffic timer
        self.max_time = max_time  
        self.min_time = min_time  
        
        # Giving different importance to different vehicles
        # Trucks and buses take more space, so they get more green light time
        self.weights = {
            "CAR": 2,
            "BIKE": 1,
            "TRUCK": 4,
            "BUS": 4
        }
        self.current_green_time = min_time

    def calculate_dynamic_timer(self, detected_vehicles):
        """
        Simple Logic: Read the list of detected vehicles, multiply count with weights, 
        and add to the minimum base time (15 seconds).
        """
        if not detected_vehicles:
            self.current_green_time = self.min_time
            return self.current_green_time

        extra_seconds = 0
        emergency_detected = False

        for (vehicle_type, x1, y1, w, h) in detected_vehicles:
            # B.Tech Project Feature: Priority Logic
            # If a very large vehicle (like a big truck/bus) is stuck close to the line,
            # we consider it a heavy block and instantly give maximum green time.
            if (vehicle_type == "TRUCK" or vehicle_type == "BUS") and w > 200:
                emergency_detected = True
            
            if vehicle_type in self.weights:
                extra_seconds += self.weights[vehicle_type]
        
        # If heavy vehicle blockage logic triggers, override everything to max time
        if emergency_detected:
            self.current_green_time = self.max_time
        else:
            # Normal calculation: Base time + extra seconds based on density
            calculated_time = self.min_time + int(extra_seconds)
            # Keeping the final time between our min and max limits
            if calculated_time > self.max_time:
                self.current_green_time = self.max_time
            elif calculated_time < self.min_time:
                self.current_green_time = self.min_time
            else:
                self.current_green_time = calculated_time
        
        return self.current_green_time

    def draw_optimizer_ui(self, frame, start_x, start_y):
        """
        Displays the calculated green light time on the top right screen
        """
        # If timer is high, display in Orange, else show in Green
        color = (0, 165, 255) if self.current_green_time > 40 else (0, 255, 0)
        
        cv2.putText(frame, "TRAFFIC SIGNAL CONTROL:", (start_x, start_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.putText(frame, f"Calculated Green Light: {self.current_green_time} Seconds", (start_x, start_y + 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)