import cv2

class EventLogger:
    def __init__(self, max_lines=10):
        """
        Initializes the event log queue with a fixed maximum number of visible lines
        """
        self.event_log = []
        self.max_lines = max_lines

    def add_log(self, message):
        """
        Adds a new timestamped crossing event to the log panel
        """
        self.event_log.append(message)
        # Keep only the latest 'max_lines' logs to prevent UI overflow
        if len(self.event_log) > self.max_lines:
            self.event_log.pop(0)

    def draw_log_panel(self, frame, start_x, start_y):
        """
        Renders the event log history dynamically onto the right side of the screen
        """
        y_offset = start_y
        cv2.putText(frame, "EVENT LOG:", (start_x, y_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        y_offset += 30
        for line in self.event_log:
            cv2.putText(frame, line, (start_x, y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            y_offset += 25