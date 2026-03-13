# Gesture Control & Camera Analysis

A Python project that combines real-time camera analysis with gesture-based computer control. Detect faces, objects, and motion in your camera feed, and control your mouse cursor using hand gestures!

## Features

### Camera Analysis (`camera_analysis/`)
- **Face Detection**: Uses OpenCV's DNN module with a pre-trained SSD model to detect faces in real-time
- **Object Detection**: Identifies 20 common objects (cars, people, chairs, etc.) using MobileNet SSD
- **Motion Detection**: Analyzes frame differences to detect movement
- **Live HUD**: Displays detection counts, motion status, and frame info overlayed on the video feed

### Gesture Control (`gesture_control/`)
- **Hand Tracking**: Powered by MediaPipe for accurate hand landmark detection
- **Mouse Control**: Move cursor with index finger, click with pinch gestures
- **Gestures Supported**:
  - ☝ Index finger only → Move cursor
  - 🤏 Pinch (thumb+index) → Left click (hold to drag)
  - ✌ Peace (index+middle) → Scroll (move hand up/down)
  - 👍 Thumb + middle close → Right click
  - ✊ Fist → Grab + drag
  - 🖐 Open palm → Release / reset

## Installation

1. **Clone or download** this repository
2. **Set up Python environment** (recommended: Python 3.8+)
3. **Install dependencies**:
   ```bash
   pip install opencv-python mediapipe pyautogui numpy tqdm requests
   ```
4. **Download models** (run once):
   ```bash
   cd camera_analysis
   python setup.py
   ```

## Usage

### Camera Analysis
```bash
cd camera_analysis
python main.py
```
- Opens camera window with real-time analysis
- Press `Q` to quit

### Gesture Control
```bash
cd gesture_control
python gesture_control.py
```
- Enables gesture-based mouse control
- Press `Q` in camera window to quit
- **Failsafe**: Move mouse to top-left corner to emergency exit

## Requirements

- Python 3.8+
- Webcam/camera device
- Dependencies: OpenCV, MediaPipe, PyAutoGUI, NumPy

## Model Files

The `models/` directory contains pre-trained models:
- `deploy.prototxt` & `res10_300x300_ssd_iter_140000.caffemodel` - Face detection
- `MobileNetSSD_deploy.prototxt` & `MobileNetSSD_deploy.caffemodel` - Object detection
- `hand_landmarker.task` - Hand landmark model (for gesture control)

Models are automatically downloaded by `setup.py`.

## Project Structure

```
├── camera_analysis/
│   ├── main.py          # Main camera analysis script
│   └── setup.py         # Model downloader
├── gesture_control/
│   ├── gesture_control.py  # Gesture control script
│   └── hand_landmarker.task  # Hand model
├── models/              # Pre-trained models
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Contributing

Feel free to open issues or submit pull requests! This is a fun project for exploring computer vision and gesture recognition.

## License

MIT License - feel free to use and modify!</content>
<parameter name="filePath">/Users/sagarnepali/Desktop/Python/Python 1/README.md