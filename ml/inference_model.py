"""
Real-time inference model with rolling buffer and smoothing.
"""

import numpy as np
from tensorflow import keras
import joblib
import config
from collections import deque


class ActionClassifier:
    """LSTM-based action classifier with rolling buffer and smoothing."""
    
    def __init__(self):
        """Initialize the classifier with model, scaler, and label encoder."""
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.feature_buffer = deque(maxlen=config.INFERENCE_BUFFER_SIZE)
        self.prediction_history = deque(maxlen=config.SMOOTHING_WINDOW)
        
        self._load_model()
    
    def _load_model(self):
        """Load trained model, scaler, and label encoder."""
        import os
        
        if not os.path.exists(config.LSTM_MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {config.LSTM_MODEL_PATH}. "
                "Please train the model first using ml/train_lstm.py"
            )
        
        print(f"Loading model from {config.LSTM_MODEL_PATH}")
        self.model = keras.models.load_model(config.LSTM_MODEL_PATH)
        
        if os.path.exists(config.SCALER_PATH):
            self.scaler = joblib.load(config.SCALER_PATH)
            print(f"Loaded scaler from {config.SCALER_PATH}")
        else:
            raise FileNotFoundError(f"Scaler not found at {config.SCALER_PATH}")
        
        if os.path.exists(config.LABEL_ENCODER_PATH):
            self.label_encoder = joblib.load(config.LABEL_ENCODER_PATH)
            print(f"Loaded label encoder from {config.LABEL_ENCODER_PATH}")
        else:
            raise FileNotFoundError(f"Label encoder not found at {config.LABEL_ENCODER_PATH}")
        
        print(f"Classes: {self.label_encoder.classes_}")
    
    def add_frame(self, features: np.ndarray) -> bool:
        """
        Add a new frame's features to the buffer.
        
        Args:
            features: Feature vector of shape (FEATURE_DIM,)
            
        Returns:
            True if buffer is full and ready for prediction, False otherwise
        """
        if features is None or np.isnan(features).any():
            return False
        
        self.feature_buffer.append(features)
        return len(self.feature_buffer) >= config.INFERENCE_BUFFER_SIZE
    
    def predict(self) -> tuple:
        """
        Predict action from current buffer.
        
        Returns:
            Tuple of (current_action, class_probabilities_dict)
        """
        if len(self.feature_buffer) < config.INFERENCE_BUFFER_SIZE:
            # Return default if buffer not full
            default_probs = {label: 0.0 for label in self.label_encoder.classes_}
            default_probs['idle'] = 1.0
            return 'idle', default_probs
        
        # Convert buffer to window
        window = np.array(list(self.feature_buffer))
        window = window.reshape(1, config.INFERENCE_BUFFER_SIZE, config.FEATURE_DIM)
        
        # Scale features
        n_samples, n_timesteps, n_features = window.shape
        window_flat = window.reshape(-1, n_features)
        window_scaled = self.scaler.transform(window_flat)
        window_scaled = window_scaled.reshape(n_samples, n_timesteps, n_features)
        
        # Predict
        predictions = self.model.predict(window_scaled, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = self.label_encoder.inverse_transform([predicted_class_idx])[0]
        
        # Store prediction for smoothing
        self.prediction_history.append(predicted_class)
        
        # Create probability dictionary
        class_probs = {}
        for i, class_name in enumerate(self.label_encoder.classes_):
            class_probs[class_name] = float(predictions[0][i])
        
        # Apply smoothing (majority vote)
        if len(self.prediction_history) >= config.SMOOTHING_WINDOW:
            from collections import Counter
            smoothed_class = Counter(self.prediction_history).most_common(1)[0][0]
            return smoothed_class, class_probs
        
        return predicted_class, class_probs
    
    def reset(self):
        """Reset the buffer and prediction history."""
        self.feature_buffer.clear()
        self.prediction_history.clear()

