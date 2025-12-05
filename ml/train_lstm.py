"""
Train LSTM model for action classification.
"""

import os
import sys
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow import keras
from tensorflow.keras import layers
import joblib

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def load_processed_data():
    """Load processed dataset."""
    X_path = os.path.join(config.PROCESSED_DATA_DIR, "X.npy")
    y_path = os.path.join(config.PROCESSED_DATA_DIR, "y.npy")
    encoder_path = os.path.join(config.PROCESSED_DATA_DIR, "label_encoder.pkl")
    
    if not os.path.exists(X_path) or not os.path.exists(y_path):
        raise FileNotFoundError(
            "Processed data not found. Please run ml/dataset_builder.py first."
        )
    
    X = np.load(X_path)
    y = np.load(y_path)
    
    # Load or create label encoder
    if os.path.exists(encoder_path):
        label_encoder = joblib.load(encoder_path)
    else:
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)
        joblib.dump(label_encoder, encoder_path)
    
    y_encoded = label_encoder.transform(y)
    
    print(f"Loaded data: X shape {X.shape}, y shape {y_encoded.shape}")
    print(f"Classes: {label_encoder.classes_}")
    
    return X, y_encoded, label_encoder


def scale_features(X_train, X_val, X_test):
    """Scale features using StandardScaler."""
    # Reshape for scaling (flatten time steps)
    n_samples, n_timesteps, n_features = X_train.shape
    X_train_flat = X_train.reshape(-1, n_features)
    X_val_flat = X_val.reshape(-1, n_features)
    X_test_flat = X_test.reshape(-1, n_features)
    
    # Fit scaler on training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_flat)
    X_val_scaled = scaler.transform(X_val_flat)
    X_test_scaled = scaler.transform(X_test_flat)
    
    # Reshape back
    X_train_scaled = X_train_scaled.reshape(n_samples, n_timesteps, n_features)
    X_val_scaled = X_val_scaled.reshape(X_val.shape[0], n_timesteps, n_features)
    X_test_scaled = X_test_scaled.reshape(X_test.shape[0], n_timesteps, n_features)
    
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def build_lstm_model(input_shape, num_classes):
    """Build LSTM model architecture."""
    model = keras.Sequential([
        layers.LSTM(
            config.LSTM_UNITS,
            return_sequences=True,
            input_shape=input_shape
        ),
        layers.Dropout(config.DROPOUT_RATE),
        layers.LSTM(config.LSTM_UNITS // 2, return_sequences=False),
        layers.Dropout(config.DROPOUT_RATE),
        layers.Dense(config.LSTM_UNITS // 2, activation='relu'),
        layers.Dropout(config.DROPOUT_RATE),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def main():
    """Main training pipeline."""
    print("Loading processed data...")
    X, y, label_encoder = load_processed_data()
    
    # Train/validation/test split
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=config.VALIDATION_SPLIT, random_state=42, stratify=y_temp
    )
    
    print(f"\nData split:")
    print(f"  Train: {len(X_train)} samples")
    print(f"  Validation: {len(X_val)} samples")
    print(f"  Test: {len(X_test)} samples")
    
    # Scale features
    print("\nScaling features...")
    X_train, X_val, X_test, scaler = scale_features(X_train, X_val, X_test)
    
    # Build model
    print("\nBuilding LSTM model...")
    input_shape = (X_train.shape[1], X_train.shape[2])
    num_classes = len(label_encoder.classes_)
    model = build_lstm_model(input_shape, num_classes)
    
    model.summary()
    
    # Train model
    print("\nTraining model...")
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            config.LSTM_MODEL_PATH,
            monitor='val_loss',
            save_best_only=True
        )
    ]
    
    history = model.fit(
        X_train, y_train,
        batch_size=config.BATCH_SIZE,
        epochs=config.NUM_EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    
    # Save final model
    model.save(config.LSTM_MODEL_PATH)
    print(f"\nModel saved to: {config.LSTM_MODEL_PATH}")
    
    # Save scaler
    joblib.dump(scaler, config.SCALER_PATH)
    print(f"Scaler saved to: {config.SCALER_PATH}")
    
    # Save label encoder (if not already saved)
    if not os.path.exists(config.LABEL_ENCODER_PATH):
        joblib.dump(label_encoder, config.LABEL_ENCODER_PATH)
        print(f"Label encoder saved to: {config.LABEL_ENCODER_PATH}")
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()

