"""
Generate synthetic pose data for initial training.
This creates realistic pose sequences for punch, kick, and idle gestures.
"""

import numpy as np
import pandas as pd
import os
import sys
import time
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def generate_idle_pose() -> np.ndarray:
    """Generate a typical idle standing pose."""
    # Normalized keypoints for a standing person (centered, arms down)
    keypoints = np.array([
        [0.0, -0.3],      # nose (above center)
        [-0.1, -0.25],    # left_eye_inner
        [0.1, -0.25],     # right_eye_inner
        [-0.15, -0.2],    # left_ear
        [0.15, -0.2],     # right_ear
        [-0.2, -0.1],     # left_shoulder
        [0.2, -0.1],      # right_shoulder
        [-0.25, 0.05],    # left_elbow
        [0.25, 0.05],     # right_elbow
        [-0.25, 0.2],     # left_wrist
        [0.25, 0.2],      # right_wrist
        [-0.15, 0.15],    # left_hip
        [0.15, 0.15],     # right_hip
        [-0.15, 0.4],     # left_knee
        [0.15, 0.4],      # right_knee
        [-0.15, 0.65],    # left_ankle
        [0.15, 0.65],     # right_ankle
        [-0.12, 0.7],     # left_heel
        [0.12, 0.7],      # right_heel
        [-0.15, 0.75],    # left_foot_index
        [0.15, 0.75],     # right_foot_index
    ])
    
    # Add small random variations
    noise = np.random.normal(0, 0.02, keypoints.shape)
    return keypoints + noise


def generate_punch_pose(frame_in_sequence: int, total_frames: int = 30) -> np.ndarray:
    """Generate a punching motion sequence."""
    progress = frame_in_sequence / total_frames
    
    # Start from idle, move to punch, then return
    if progress < 0.3:
        # Preparation phase - slight backward lean
        base = generate_idle_pose()
        base[:, 0] -= 0.05 * progress  # Lean back slightly
    elif progress < 0.7:
        # Punch phase - extend right arm forward
        base = generate_idle_pose()
        punch_extent = (progress - 0.3) / 0.4
        
        # Extend right arm (index 10 = right_wrist, 9 = right_elbow)
        base[10, 0] = 0.25 + punch_extent * 0.4  # Move right wrist forward
        base[10, 1] = 0.2 - punch_extent * 0.1   # Slight upward
        base[9, 0] = 0.25 + punch_extent * 0.2   # Elbow extends
        base[6, 0] = 0.2 + punch_extent * 0.1    # Shoulder moves forward
    else:
        # Return phase
        base = generate_idle_pose()
        return_extent = (progress - 0.7) / 0.3
        base[10, 0] = 0.25 + (1 - return_extent) * 0.3
        base[10, 1] = 0.2 - (1 - return_extent) * 0.05
    
    noise = np.random.normal(0, 0.02, base.shape)
    return base + noise


def generate_kick_pose(frame_in_sequence: int, total_frames: int = 30) -> np.ndarray:
    """Generate a kicking motion sequence."""
    progress = frame_in_sequence / total_frames
    
    # Start from idle, move to kick, then return
    if progress < 0.2:
        # Preparation - slight squat
        base = generate_idle_pose()
        base[:, 1] += 0.02 * progress  # Slight downward
    elif progress < 0.6:
        # Kick phase - lift right leg and extend
        base = generate_idle_pose()
        kick_extent = (progress - 0.2) / 0.4
        
        # Right leg indices: 14=right_knee, 16=right_ankle, 18=right_heel, 20=right_foot_index
        base[14, 1] = 0.4 - kick_extent * 0.2  # Knee lifts
        base[14, 0] = 0.15 + kick_extent * 0.15  # Knee moves forward
        base[16, 1] = 0.65 - kick_extent * 0.3  # Ankle lifts
        base[16, 0] = 0.15 + kick_extent * 0.35  # Ankle extends forward
        base[20, 0] = 0.15 + kick_extent * 0.4   # Foot extends
        base[13, 1] += kick_extent * 0.05  # Left knee bends slightly
    else:
        # Return phase
        base = generate_idle_pose()
        return_extent = (progress - 0.6) / 0.4
        kick_remaining = 1 - return_extent
        base[14, 1] = 0.4 - kick_remaining * 0.2
        base[14, 0] = 0.15 + kick_remaining * 0.15
        base[16, 1] = 0.65 - kick_remaining * 0.3
        base[16, 0] = 0.15 + kick_remaining * 0.35
    
    noise = np.random.normal(0, 0.02, base.shape)
    return base + noise


def generate_synthetic_session(label: str, num_sequences: int = 20, frames_per_sequence: int = 50):
    """Generate a synthetic data session for a given label."""
    records = []
    base_time = time.time()
    
    for seq_idx in range(num_sequences):
        for frame_idx in range(frames_per_sequence):
            if label == "idle":
                keypoints = generate_idle_pose()
            elif label == "punch":
                keypoints = generate_punch_pose(frame_idx, frames_per_sequence)
            elif label == "kick":
                keypoints = generate_kick_pose(frame_idx, frames_per_sequence)
            else:
                keypoints = generate_idle_pose()
            
            # Flatten to feature vector
            features = keypoints.flatten()
            
            record = {
                'timestamp': base_time + (seq_idx * frames_per_sequence + frame_idx) * 0.033,  # ~30 FPS
                'label': label,
                **{f'feature_{i}': float(features[i]) for i in range(len(features))}
            }
            records.append(record)
    
    return records


def main():
    """Generate synthetic training data."""
    print("Generating synthetic training data...")
    
    # Generate data for each class
    all_records = []
    
    print("  Generating idle poses...")
    all_records.extend(generate_synthetic_session("idle", num_sequences=30, frames_per_sequence=50))
    
    print("  Generating punch poses...")
    all_records.extend(generate_synthetic_session("punch", num_sequences=30, frames_per_sequence=50))
    
    print("  Generating kick poses...")
    all_records.extend(generate_synthetic_session("kick", num_sequences=30, frames_per_sequence=50))
    
    # Save to CSV
    df = pd.DataFrame(all_records)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(config.RAW_DATA_DIR, f"session_synthetic_{timestamp}.csv")
    df.to_csv(filename, index=False)
    
    print(f"\n✓ Generated {len(all_records)} frames")
    print(f"✓ Saved to {filename}")
    print(f"  Label distribution:")
    print(f"    {df['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()

