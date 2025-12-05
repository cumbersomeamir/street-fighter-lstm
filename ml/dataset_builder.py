"""
Build dataset from raw CSV files using sliding windows.
"""

import os
import sys
import numpy as np
import pandas as pd
from typing import Tuple
from collections import Counter
from sklearn.preprocessing import LabelEncoder

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def load_raw_data() -> pd.DataFrame:
    """Load all raw CSV files from data/raw directory."""
    all_data = []
    
    for filename in os.listdir(config.RAW_DATA_DIR):
        if filename.endswith('.csv'):
            filepath = os.path.join(config.RAW_DATA_DIR, filename)
            df = pd.read_csv(filepath)
            all_data.append(df)
            print(f"Loaded {len(df)} records from {filename}")
    
    if not all_data:
        raise ValueError("No raw data files found in data/raw/. Please record some data first.")
    
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"\nTotal records loaded: {len(combined_df)}")
    return combined_df


def create_sliding_windows(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sliding windows from raw data.
    
    Args:
        df: DataFrame with timestamp, label, and feature columns
        
    Returns:
        Tuple of (X, y) arrays
    """
    # Sort by timestamp
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Extract feature columns
    feature_cols = [col for col in df.columns if col.startswith('feature_')]
    feature_cols.sort(key=lambda x: int(x.split('_')[1]))  # Sort by feature index
    
    # Extract labels
    labels = df['label'].values
    
    # Extract features
    features = df[feature_cols].values.astype(np.float32)
    
    # Create sliding windows
    windows = []
    window_labels = []
    
    window_size = config.WINDOW_SIZE
    stride = config.STRIDE
    
    for i in range(0, len(features) - window_size + 1, stride):
        window = features[i:i + window_size]
        
        # Only include windows where all frames have valid pose data
        if not np.isnan(window).any():
            windows.append(window)
            
            # Majority label for the window
            window_label = labels[i:i + window_size]
            majority_label = Counter(window_label).most_common(1)[0][0]
            window_labels.append(majority_label)
    
    X = np.array(windows, dtype=np.float32)
    y = np.array(window_labels)
    
    print(f"\nCreated {len(X)} windows from {len(features)} frames")
    print(f"Window size: {window_size}, Stride: {stride}")
    print(f"Label distribution: {Counter(y)}")
    
    return X, y


def save_processed_data(X: np.ndarray, y: np.ndarray):
    """Save processed dataset and label encoder."""
    # Save arrays
    X_path = os.path.join(config.PROCESSED_DATA_DIR, "X.npy")
    y_path = os.path.join(config.PROCESSED_DATA_DIR, "y.npy")
    
    np.save(X_path, X)
    np.save(y_path, y)
    
    print(f"\nSaved processed data:")
    print(f"  X: {X_path} (shape: {X.shape})")
    print(f"  y: {y_path} (shape: {y.shape})")
    
    # Create and save label encoder
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    encoder_path = os.path.join(config.PROCESSED_DATA_DIR, "label_encoder.pkl")
    import joblib
    joblib.dump(label_encoder, encoder_path)
    print(f"  Label encoder: {encoder_path}")
    print(f"  Classes: {label_encoder.classes_}")


def main():
    """Main dataset building pipeline."""
    print("Building dataset from raw data...")
    
    # Load raw data
    df = load_raw_data()
    
    # Create sliding windows
    X, y = create_sliding_windows(df)
    
    # Save processed data
    save_processed_data(X, y)
    
    print("\nDataset building complete!")


if __name__ == "__main__":
    main()

