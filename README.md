

# 🔥 Fire & Smoke Detection Using YOLO

An AI-powered Computer Vision project for detecting fire and smoke in video footage using YOLO, PyTorch, and OpenCV.

## 📌 Project Overview

Fire incidents can escalate rapidly, causing serious damage to people, property, and the environment. Early detection of fire and smoke can help people respond more quickly and potentially reduce the impact of these incidents.

This project implements an object detection system capable of identifying two classes:

- **Fire**
- **Smoke**

Using a trained YOLO model, the system analyzes video frames, detects fire and smoke, draws bounding boxes around detected objects, displays confidence scores, and generates annotated output videos.

## 🎯 Project Objectives

- Detect fire and smoke in video footage.
- Identify detected objects using bounding boxes.
- Display confidence scores for each detection.
- Process videos frame by frame.
- Generate annotated output videos.
- Explore practical applications of Computer Vision in fire monitoring.

## 🧠 Model

The project uses **YOLO (You Only Look Once)** for object detection.

YOLO identifies objects within an image by predicting:

- **Class:** Fire or Smoke.
- **Bounding Box:** The location of the detected object.
- **Confidence Score:** The model's confidence in its prediction.

The trained model is stored in `models/best.pt` and loaded using the Ultralytics framework.

## ⚙️ Technologies & Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLO | Object detection |
| PyTorch | Deep Learning framework |
| Ultralytics | YOLO model loading and inference |
| OpenCV | Image and video processing |
| ImageIO | Video export |
| FFmpeg | Video encoding |

## 🏗️ Project Structure

```text
FireSmoke/
│
├── models/
│   └── best.pt
│
├── videos/
│   └── fire_smoke_test_3.mp4
│
├── outputs/
│
├── app/
│   ├── __init__.py
│   ├── detector.py
│   └── video.py
│
├── requirements.txt
│
└── README.md
```

### Folder Description

- `models/`: Contains the trained YOLO model.
- `videos/`: Stores input videos for detection.
- `outputs/`: Stores generated annotated videos.
- `app/`: Contains the detection and video processing scripts.
- `requirements.txt`: Lists the project dependencies.

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone [YOUR_GITHUB_REPOSITORY_URL]
cd FireSmoke
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Usage

### Video Detection

1. Place your input video inside the `videos/` directory.
2. Make sure the trained model is available at `models/best.pt`.
3. Configure the video filename in `app/video.py`.
4. Run the script:

```bash
python app/video.py
```

The system processes the video frame by frame, displays detection results, and saves the annotated video in the `outputs/` directory.

Press `Q` or `ESC` to stop processing.

## 🔍 Detection Pipeline

The system follows these processing steps:

1. **Video Input:** Read frames from the input video.
2. **Frame Processing:** Prepare each frame for inference.
3. **Object Detection:** Detect fire and smoke using YOLO.
4. **Confidence Filtering:** Filter predictions using confidence thresholds.
5. **Visualization:** Draw bounding boxes, class labels, and confidence scores.
6. **Status Display:** Show visual indicators based on detection results.
7. **Video Export:** Save the annotated video.

```text
Input Video
     |
     v
Frame Extraction
     |
     v
YOLO Object Detection
     |
     v
Confidence Filtering
     |
     v
Bounding Boxes & Labels
     |
     v
Visual Status Indicators
     |
     v
Annotated Output Video
```

## 🎨 Detection Visualization

Different colors are used to distinguish between detected classes:

- 🔴 **Fire:** Red bounding boxes.
- 🔵 **Smoke:** Cyan bounding boxes.

Each detection displays its class name and confidence score.

The system also displays a visual status indicator:

- FIRE DETECTED
- SMOKE DETECTED
- FIRE AND SMOKE DETECTED
- NO FIRE OR SMOKE DETECTED

## 🔮 Future Improvements

- Real-time monitoring using camera streams.
- Audio alarms and notification systems.
- Detection event logging.
- A monitoring dashboard.
- Optimization for edge devices.

## ⚠️ Disclaimer

This project is an experimental Computer Vision prototype developed for educational and demonstration purposes.

It is not a certified fire alarm or safety system and should not replace professional fire detection equipment or emergency procedures.

## 👨‍💻 Author

**Morad Benaissa**

- GitHub: https://github.com/canmorad
- Portfolio: https://moradvenaiss.com
- LinkedIn: https://www.linkedin.com/in/moradbenaissa/

---

**Built with Python, YOLO, PyTorch, and OpenCV.**

