"""
Debug UI for visualizing pose, predictions, and confidence.
"""

import cv2
import numpy as np
from typing import Dict, Optional
import config


class DebugUI:
    """Debug UI for displaying camera feed, skeleton, and predictions."""
    
    def __init__(self, width: int = 1280, height: int = 480):
        """Initialize debug UI dimensions."""
        self.width = width
        self.height = height
        self.panel_width = width // 2
    
    def draw_pose_frame(self, frame: np.ndarray, landmarks) -> np.ndarray:
        """
        Draw pose skeleton on frame.
        
        Args:
            frame: Input frame
            landmarks: MediaPipe landmarks
            
        Returns:
            Frame with skeleton drawn
        """
        if landmarks:
            from cv.pose_capture import PoseExtractor
            pose_extractor = PoseExtractor()
            frame = pose_extractor.draw_landmarks(frame, landmarks)
        return frame
    
    def draw_prediction_overlay(self, frame: np.ndarray, action: str, 
                                probabilities: Dict[str, float], fps: float,
                                demo_mode: bool = False) -> np.ndarray:
        """
        Draw prediction information on frame.
        
        Args:
            frame: Input frame
            action: Current predicted action
            probabilities: Dictionary of class probabilities
            fps: Current FPS
            demo_mode: Whether running in demo mode
            
        Returns:
            Frame with overlay
        """
        overlay = frame.copy()
        
        # Draw semi-transparent background for text (taller if demo mode)
        bg_height = 180 if demo_mode else 150
        cv2.rectangle(overlay, (10, 10), (300, bg_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw demo mode indicator
        if demo_mode:
            cv2.putText(frame, "DEMO MODE", (20, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            y_offset = 30
        else:
            y_offset = 0
        
        # Draw action with input status
        max_prob = max(probabilities.values()) if probabilities else 0
        if action != 'idle' and max_prob > 0.6:
            color = (0, 255, 0)  # Green - ready to send input
            status = "READY"
        elif action != 'idle':
            color = (0, 165, 255)  # Orange - low confidence
            status = f"LOW CONF ({max_prob:.2f})"
        else:
            color = (255, 255, 255)  # White - idle
            status = ""
        
        cv2.putText(frame, f"Action: {action.upper()}", (20, 40 + y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        if status:
            cv2.putText(frame, status, (20, 80 + y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Add note about focusing game window
        note_y = config.CAMERA_HEIGHT - 30
        cv2.putText(frame, "Focus game window to receive inputs", (20, note_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # Draw FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 70 + y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw confidence bar
        conf_y = 100
        cv2.putText(frame, "Confidence:", (20, conf_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw probability bars
        bar_y = conf_y + 20
        bar_height = 15
        bar_width = 200
        bar_x = 20
        
        sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        
        for i, (class_name, prob) in enumerate(sorted_probs[:3]):  # Top 3
            y_pos = bar_y + i * (bar_height + 5)
            bar_fill = int(bar_width * prob)
            
            # Draw background bar
            cv2.rectangle(frame, (bar_x, y_pos), 
                         (bar_x + bar_width, y_pos + bar_height),
                         (50, 50, 50), -1)
            
            # Draw filled bar
            cv2.rectangle(frame, (bar_x, y_pos),
                         (bar_x + bar_fill, y_pos + bar_height),
                         (0, 255, 0), -1)
            
            # Draw text
            text = f"{class_name}: {prob:.2f}"
            cv2.putText(frame, text, (bar_x + bar_width + 10, y_pos + bar_height - 2),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return frame
    
    def create_debug_frame(self, camera_frame: np.ndarray, landmarks,
                          action: str, probabilities: Dict[str, float],
                          fps: float, demo_mode: bool = False) -> np.ndarray:
        """
        Create complete debug UI frame.
        
        Args:
            camera_frame: Camera feed frame
            landmarks: MediaPipe landmarks
            action: Current action
            probabilities: Class probabilities
            fps: Current FPS
            demo_mode: Whether running in demo mode
            
        Returns:
            Complete debug frame
        """
        # Draw pose on camera frame
        camera_frame = self.draw_pose_frame(camera_frame.copy(), landmarks)
        camera_frame = self.draw_prediction_overlay(
            camera_frame, action, probabilities, fps, demo_mode
        )
        
        # Resize camera frame to panel width
        camera_frame_resized = cv2.resize(
            camera_frame,
            (self.panel_width, self.height),
            interpolation=cv2.INTER_AREA
        )
        
        # Create placeholder panel (or game screen if available)
        placeholder = np.zeros((self.height, self.panel_width, 3), dtype=np.uint8)
        placeholder[:] = (20, 20, 20)  # Dark gray
        
        # Draw placeholder text
        cv2.putText(placeholder, "Street Fighter", 
                   (self.panel_width // 2 - 100, self.height // 2 - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(placeholder, "Game View",
                   (self.panel_width // 2 - 70, self.height // 2 + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 2)
        
        # Combine panels
        debug_frame = np.hstack([camera_frame_resized, placeholder])
        
        return debug_frame

