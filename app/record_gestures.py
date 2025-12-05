"""
Data collection script for recording gesture-labeled pose data.
"""

import cv2
import numpy as np
import pandas as pd
import os
import time
from datetime import datetime
import config
from cv.pose_capture import PoseExtractor


def main():
    """Main data collection loop."""
    print("Starting gesture recording...")
    print("Controls:")
    print("  1 - Label as 'Punch'")
    print("  2 - Label as 'Kick'")
    print("  0 - Label as 'Idle'")
    print("  q - Quit and save")
    print()
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Initialize pose extractor
    pose_extractor = PoseExtractor()
    
    # Data storage
    data_records = []
    current_label = "idle"
    frame_count = 0
    
    print("Recording started. Press keys to label gestures.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Extract pose features
        features, landmarks = pose_extractor.process_frame(frame)
        
        # Draw skeleton if pose detected
        if landmarks:
            frame = pose_extractor.draw_landmarks(frame, landmarks)
        
        # Store data if features available
        if features is not None:
            record = {
                'timestamp': time.time(),
                'label': current_label,
                **{f'feature_{i}': features[i] for i in range(len(features))}
            }
            data_records.append(record)
            frame_count += 1
        
        # Display current label
        cv2.putText(frame, f"Label: {current_label.upper()}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Frames: {frame_count}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "1=Punch, 2=Kick, 0=Idle, q=Quit", (10, config.CAMERA_HEIGHT - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow("Gesture Recording", frame)
        
        # Check for key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('1'):
            current_label = "punch"
            print(f"Label changed to: {current_label}")
        elif key == ord('2'):
            current_label = "kick"
            print(f"Label changed to: {current_label}")
        elif key == ord('0'):
            current_label = "idle"
            print(f"Label changed to: {current_label}")
    
    # Save data
    cap.release()
    cv2.destroyAllWindows()
    
    if data_records:
        df = pd.DataFrame(data_records)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(config.RAW_DATA_DIR, f"session_{timestamp}.csv")
        df.to_csv(filename, index=False)
        print(f"\nSaved {len(data_records)} frames to {filename}")
    else:
        print("\nNo data recorded.")


if __name__ == "__main__":
    main()

