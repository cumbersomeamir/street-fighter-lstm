"""
Main live controller for real-time gesture recognition and game input.
"""

import cv2
import numpy as np
import time
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from cv.pose_capture import PoseExtractor
from ml.inference_model import ActionClassifier
from control.game_input import GameInputHandler
from app.debug_ui import DebugUI


class LiveController:
    """Main controller for real-time gesture recognition."""
    
    def __init__(self):
        """Initialize all components."""
        print("Initializing Live Controller...")
        
        # Initialize camera - try multiple indices with timeout
        self.cap = None
        import signal
        
        def timeout_handler(signum, frame):
            raise TimeoutError("Camera read timeout")
        
        for camera_idx in [0, 1, 2]:
            print(f"Trying camera index {camera_idx}...")
            try:
                cap = cv2.VideoCapture(camera_idx)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer to avoid lag
                
                if cap.isOpened():
                    # Set a timeout for frame read
                    signal.signal(signal.SIGALRM, timeout_handler)
                    signal.alarm(2)  # 2 second timeout
                    
                    try:
                        ret, test_frame = cap.read()
                        signal.alarm(0)  # Cancel timeout
                        
                        if ret and test_frame is not None and test_frame.size > 0:
                            self.cap = cap
                            print(f"✓ Camera {camera_idx} working")
                            break
                        else:
                            cap.release()
                    except TimeoutError:
                        signal.alarm(0)
                        print(f"  Camera {camera_idx} timeout")
                        cap.release()
                    except Exception as e:
                        signal.alarm(0)
                        print(f"  Camera {camera_idx} error: {e}")
                        cap.release()
                else:
                    cap.release()
            except Exception as e:
                print(f"  Camera {camera_idx} failed: {e}")
                if 'cap' in locals():
                    cap.release()
        
        if self.cap is None:
            raise RuntimeError("Could not open any webcam. Please check:\n1. Camera permissions (System Settings > Privacy > Camera)\n2. Camera is not in use by another app\n3. Camera hardware is connected")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)
        
        # Initialize components
        self.pose_extractor = PoseExtractor()
        self.classifier = None
        self.input_handler = None
        self.demo_mode = False
        self.debug_ui = DebugUI(width=1280, height=480)
        
        # Try to load model, use demo mode if not available
        try:
            self.classifier = ActionClassifier()
            self.input_handler = GameInputHandler()
            print("✓ Model loaded successfully")
        except FileNotFoundError as e:
            print(f"\n⚠ Model not found: {e}")
            print("Running in DEMO MODE (pose tracking only)")
            print("To enable full functionality:")
            print("  1. Collect data: python3 app/record_gestures.py")
            print("  2. Build dataset: python3 ml/dataset_builder.py")
            print("  3. Train model: python3 ml/train_lstm.py")
            print()
            self.demo_mode = True
        
        # FPS tracking
        self.fps_start_time = time.time()
        self.fps_frame_count = 0
        self.current_fps = 0.0
        
        # Current state
        self.current_action = "idle"
        self.current_probs = {"idle": 1.0, "punch": 0.0, "kick": 0.0}
        self.last_input_sent = None  # Track last input sent for UI feedback
        self.input_sent_time = 0
        
        print("Initialization complete!")
    
    def update_fps(self):
        """Update FPS counter."""
        self.fps_frame_count += 1
        elapsed = time.time() - self.fps_start_time
        
        if elapsed >= 1.0:
            self.current_fps = self.fps_frame_count / elapsed
            self.fps_frame_count = 0
            self.fps_start_time = time.time()
    
    def run(self):
        """Main control loop."""
        print("\nStarting live controller...")
        print("Press 'q' to quit")
        print()
        
        try:
            frame_count = 0
            consecutive_failures = 0
            print("\n=== Window should be opening now ===")
            print("If window doesn't appear, check camera permissions in System Settings")
            
            while True:
                ret, frame = self.cap.read()
                
                if not ret or frame is None or frame.size == 0:
                    consecutive_failures += 1
                    if consecutive_failures > 5:
                        # Create a black frame as fallback so window still shows
                        frame = np.zeros((config.CAMERA_HEIGHT, config.CAMERA_WIDTH, 3), dtype=np.uint8)
                        cv2.putText(frame, "Camera not accessible", (50, config.CAMERA_HEIGHT//2),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        cv2.putText(frame, "Check permissions/availability", (30, config.CAMERA_HEIGHT//2 + 40),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    else:
                        time.sleep(0.05)
                        continue
                else:
                    consecutive_failures = 0
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Extract pose features
                features, landmarks = self.pose_extractor.process_frame(frame)
                
                # Update classifier buffer (if model available)
                if not self.demo_mode and features is not None:
                    ready = self.classifier.add_frame(features)
                    
                    if ready:
                        # Get prediction
                        action, probs = self.classifier.predict()
                        self.current_action = action
                        self.current_probs = probs
                        
                        # Send game input (only if action changed or high confidence)
                        max_prob = max(probs.values()) if probs else 0
                        if action != "idle" and max_prob > 0.6:  # Only send if confident
                            success = self.input_handler.send_action(action, debug=False)
                            if success:
                                self.last_input_sent = action
                                self.input_sent_time = time.time()
                elif features is None:
                    # No pose detected - use default
                    self.current_action = "idle"
                
                # Update FPS
                self.update_fps()
                
                # Create debug UI
                debug_frame = self.debug_ui.create_debug_frame(
                    frame,
                    landmarks,
                    self.current_action,
                    self.current_probs,
                    self.current_fps,
                    self.demo_mode
                )
                
                # Display - make sure window is visible
                cv2.namedWindow("Street Fighter Gesture Controller", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("Street Fighter Gesture Controller", 1280, 480)
                cv2.imshow("Street Fighter Gesture Controller", debug_frame)
                
                # Force window to front (macOS)
                try:
                    import subprocess
                    subprocess.run(['osascript', '-e', 
                                   f'tell application "System Events" to set frontmost of process "Python" to true'], 
                                  stderr=subprocess.DEVNULL, timeout=0.1)
                except:
                    pass
                
                # Check for quit
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # 'q' or ESC
                    break
                
                # Show window on first frame
                if frame_count == 0:
                    print("✓ Window opened - you should see the camera feed now")
                frame_count += 1
                
                # Small delay to maintain target FPS
                time.sleep(1.0 / config.TARGET_FPS)
        
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources."""
        print("\nCleaning up...")
        self.cap.release()
        cv2.destroyAllWindows()
        print("Done!")


def main():
    """Main entry point."""
    try:
        controller = LiveController()
        controller.run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

