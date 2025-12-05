"""
MediaPipe Pose tracking module for extracting 21 keypoints.
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import Tuple, Optional, List
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


class PoseExtractor:
    """Extracts and normalizes pose keypoints using MediaPipe Pose."""
    
    # Map of 21 keypoints we want to track (using MediaPipe indices)
    # MediaPipe Pose has 33 landmarks, we select 21 stable ones
    KEYPOINT_INDICES = [
        0,   # nose
        2,   # left_eye_inner
        5,   # right_eye_inner
        7,   # left_ear
        8,   # right_ear
        11,  # left_shoulder
        12,  # right_shoulder
        13,  # left_elbow
        14,  # right_elbow
        15,  # left_wrist
        16,  # right_wrist
        23,  # left_hip
        24,  # right_hip
        25,  # left_knee
        26,  # right_knee
        27,  # left_ankle
        28,  # right_ankle
        31,  # left_heel
        32,  # right_heel
        29,  # left_foot_index
        30   # right_foot_index
    ]
    
    def __init__(self):
        """Initialize MediaPipe Pose model."""
        self.pose = mp_pose.Pose(
            model_complexity=config.MP_POSE_MODEL_COMPLEXITY,
            min_detection_confidence=config.MP_POSE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MP_POSE_MIN_TRACKING_CONFIDENCE,
            enable_segmentation=False,
            smooth_landmarks=True
        )
    
    def extract_features(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract normalized pose features from frame.
        
        Args:
            frame: BGR image frame
            
        Returns:
            Normalized feature vector of shape (FEATURE_DIM,) or None if no pose detected
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        
        # Process frame
        results = self.pose.process(rgb_frame)
        
        if not results.pose_landmarks:
            return None
        
        # Extract 21 keypoints
        landmarks = results.pose_landmarks.landmark
        keypoints = []
        
        for idx in self.KEYPOINT_INDICES:
            if idx < len(landmarks):
                landmark = landmarks[idx]
                keypoints.append([landmark.x, landmark.y])
        
        if len(keypoints) != config.NUM_KEYPOINTS:
            return None
        
        keypoints = np.array(keypoints, dtype=np.float32)
        
        # Normalize using torso/shoulder distance
        normalized_keypoints = self._normalize_pose(keypoints)
        
        return normalized_keypoints.flatten()
    
    def _normalize_pose(self, keypoints: np.ndarray) -> np.ndarray:
        """
        Normalize keypoints using torso/shoulder distance.
        
        Args:
            keypoints: Array of shape (NUM_KEYPOINTS, 2)
            
        Returns:
            Normalized keypoints
        """
        # Get shoulder keypoints (indices 5 and 6 in our keypoint list)
        # left_shoulder is at index 5 (KEYPOINT_INDICES[5] = 11)
        # right_shoulder is at index 6 (KEYPOINT_INDICES[6] = 12)
        left_shoulder = keypoints[5]  # left_shoulder in KEYPOINT_INDICES
        right_shoulder = keypoints[6]  # right_shoulder in KEYPOINT_INDICES
        
        # Calculate shoulder center
        shoulder_center = (left_shoulder + right_shoulder) / 2.0
        
        # Calculate shoulder distance (normalization factor)
        shoulder_dist = np.linalg.norm(left_shoulder - right_shoulder)
        
        if shoulder_dist < 1e-6:  # Avoid division by zero
            shoulder_dist = 1.0
        
        # Normalize: translate to shoulder center, scale by shoulder distance
        normalized = (keypoints - shoulder_center) / shoulder_dist
        
        return normalized
    
    def draw_landmarks(self, frame: np.ndarray, landmarks) -> np.ndarray:
        """
        Draw pose landmarks on frame.
        
        Args:
            frame: BGR image frame
            landmarks: MediaPipe pose landmarks
            
        Returns:
            Frame with landmarks drawn
        """
        mp_drawing.draw_landmarks(
            frame,
            landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
        )
        return frame
    
    def process_frame(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[object]]:
        """
        Process frame and return features + landmarks for drawing.
        
        Args:
            frame: BGR image frame
            
        Returns:
            Tuple of (feature_vector, landmarks) or (None, None)
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        
        results = self.pose.process(rgb_frame)
        
        if not results.pose_landmarks:
            return None, None
        
        # Extract features
        features = self.extract_features(frame)
        landmarks = results.pose_landmarks
        
        return features, landmarks

