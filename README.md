# Gesture-Controlled Street Fighter Input System

A real-time gesture recognition system that uses MediaPipe Pose tracking and LSTM neural networks to control Street Fighter games through body movements.

## Features

- Real-time pose tracking using MediaPipe Pose (21 keypoints)
- LSTM-based action classification (Punch, Kick, Idle)
- Automatic keyboard input generation for Street Fighter emulators
- Debug UI with skeleton visualization and confidence bars
- Data collection tool for training custom models

## Installation

```bash
pip install -r requirements.txt
```

## Project Structure

```
street_fighter/
├── config.py                  # Configuration settings
├── cv/
│   └── pose_capture.py       # MediaPipe pose extraction
├── ml/
│   ├── dataset_builder.py    # Sliding window dataset builder
│   ├── train_lstm.py         # LSTM model training
│   └── inference_model.py    # Real-time inference
├── control/
│   └── game_input.py         # Keyboard input generation
├── app/
│   ├── record_gestures.py    # Data collection tool
│   ├── live_controller.py    # Main real-time controller
│   └── debug_ui.py           # Debug visualization UI
└── data/
    ├── raw/                   # Raw collected data
    ├── processed/             # Processed datasets
    └── models/                # Trained models
```

## Usage

### 1. Collect Training Data

```bash
python app/record_gestures.py
```

- Press `1` to label "Punch"
- Press `2` to label "Kick"
- Press `0` to label "Idle"
- Press `q` to quit

### 2. Build Dataset

```bash
python ml/dataset_builder.py
```

This creates sliding windows from raw data and saves processed datasets.

### 3. Train Model

```bash
python ml/train_lstm.py
```

Trains the LSTM model and saves it to `data/models/`.

### 4. Run Live Controller

```bash
python app/live_controller.py
```

Starts the real-time gesture recognition and game input system.

## Controls

- **Punch**: Perform a punching gesture with your right hand
- **Kick**: Perform a kicking gesture with your right leg
- **Idle**: Default state when no action is detected

## Technical Details

- **Pose Tracking**: MediaPipe Pose with 21 keypoints
- **Normalization**: Torso/shoulder distance-based normalization
- **Model**: LSTM with 128 units, dropout regularization
- **Window Size**: 30 frames per sample
- **Input Cooldown**: 300ms to prevent input spamming

## License

MIT License

# street-fighter-lstm
