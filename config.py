"""
Configuration file for gesture-controlled Street Fighter system.
"""

import os

# Project directories
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(DATA_DIR, "models")

# Create directories if they don't exist
for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# MediaPipe Pose configuration
MP_POSE_MODEL_COMPLEXITY = 1  # 0, 1, or 2
MP_POSE_MIN_DETECTION_CONFIDENCE = 0.5
MP_POSE_MIN_TRACKING_CONFIDENCE = 0.5

# Feature extraction configuration
NUM_KEYPOINTS = 21  # Number of keypoints to extract
FEATURE_DIM = NUM_KEYPOINTS * 2  # x, y coordinates

# Data collection configuration
WINDOW_SIZE = 30  # Frames per sample
STRIDE = 5  # Overlap between windows

# LSTM model configuration
LSTM_UNITS = 128
DROPOUT_RATE = 0.3
NUM_EPOCHS = 50
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2

# Real-time inference configuration
INFERENCE_BUFFER_SIZE = WINDOW_SIZE
SMOOTHING_WINDOW = 5  # Frames for majority vote smoothing

# Game input configuration
ACTION_TO_KEYS = {
    "idle": [],
    "punch": ["j"],
    "kick": ["k"]
}
INPUT_COOLDOWN_MS = 300  # Minimum time between inputs in milliseconds

# UI configuration
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
TARGET_FPS = 30

# Model file paths
LSTM_MODEL_PATH = os.path.join(MODELS_DIR, "lstm_action_classifier.h5")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
LABEL_ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")

