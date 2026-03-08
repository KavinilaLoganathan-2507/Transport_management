# Transport Management System
## College Bus Number Plate Detection and Tracking

A comprehensive system for detecting and tracking college bus number plates using YOLOv8 and OCR, with a web-based dashboard for monitoring entries and exits.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-green.svg)
![Flask](https://img.shields.io/badge/Flask-3.0-red.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-orange.svg)

---

## Features

- **Number Plate Detection**: YOLOv8-based license plate detection
- **OCR Recognition**: EasyOCR for reading plate numbers
- **Web Dashboard**: Modern, responsive dashboard for monitoring
- **Entry/Exit Tracking**: Automatic logging of bus arrivals and departures
- **Live Camera Feed**: Real-time detection from camera stream
- **Bus Management**: Register and manage college buses
- **Statistics**: Daily, weekly statistics and reports
- **Image Upload**: Upload images for detection

---

## Project Structure

```
Transport management system/
│
├── app.py                 # Flask web application
├── detect.py              # Number plate detection module
├── train.py               # YOLOv8 training script
├── create_dataset.py      # Dataset collection and annotation tool
├── data.yaml              # YOLOv8 dataset configuration
├── requirements.txt       # Python dependencies
│
├── dataset/               # Training dataset
│   ├── train/
│   │   ├── images/        # Training images
│   │   └── labels/        # Training labels (YOLO format)
│   └── valid/
│       ├── images/        # Validation images
│       └── labels/        # Validation labels
│
├── templates/             # HTML templates
│   ├── index.html         # Home page with detection
│   ├── dashboard.html     # Entry/exit records
│   ├── live.html          # Live camera feed
│   └── buses.html         # Bus management
│
├── static/                # Static files (CSS, JS)
├── uploads/               # Uploaded images
└── runs/                  # Training outputs
```

---

## Installation

### 1. Clone/Setup the Project

```bash
cd "K:\IPS\Transport management system"
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download YOLOv8 Base Model

```bash
# This will be downloaded automatically on first run
# Or manually:
pip install ultralytics
yolo download model=yolov8n.pt
```

---

## Usage

### 1. Create Dataset

```bash
# Show dataset creation guide
python create_dataset.py --guide

# Capture images from camera
python create_dataset.py --capture --count 200

# Extract frames from video
python create_dataset.py --video path/to/video.mp4 --interval 30

# Manually annotate images
python create_dataset.py --annotate

# Split into train/validation sets
python create_dataset.py --split --ratio 0.8

# View dataset statistics
python create_dataset.py --stats
```

### 2. Train the Model

```bash
# Basic training
python train.py

# Custom training parameters
python train.py --model n --epochs 100 --batch 16 --img-size 640

# Resume training
python train.py --resume

# Validate trained model
python train.py --validate

# Export model
python train.py --export onnx
```

Training options:
- `--model`: Model size (n, s, m, l, x) - 'n' is fastest, 'x' is most accurate
- `--epochs`: Number of training epochs (default: 100)
- `--batch`: Batch size (default: 16, reduce if GPU memory issues)
- `--img-size`: Image size (default: 640)

### 3. Test Detection

```bash
# Test on single image
python detect.py --image path/to/image.jpg

# Test with webcam
python detect.py --source 0

# Test with video file
python detect.py --source path/to/video.mp4

# Use GPU
python detect.py --gpu
```

### 4. Run Web Dashboard

```bash
python app.py
```

Open browser: **http://127.0.0.1:5000**

---

## Web Dashboard Features

### Home Page (/)
- Upload images for detection
- View detection results with annotated images
- Quick log entry/exit buttons
- Recent activity table

### Dashboard (/dashboard)
- Complete entry/exit records
- Filter by date, type, bus number
- Pagination
- Statistics overview

### Live Feed (/live)
- Real-time camera detection
- Start/stop camera controls
- Detection log

### Buses (/buses)
- Register new buses
- View all registered buses
- Edit/delete buses

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/entries` | GET | Get all entry records |
| `/api/entries/today` | GET | Get today's entries |
| `/api/stats` | GET | Get dashboard statistics |
| `/api/buses` | GET | Get all registered buses |
| `/api/buses` | POST | Register a new bus |
| `/api/buses/<id>` | DELETE | Delete a bus |
| `/api/detect` | POST | Detect plate from image |
| `/api/log_entry` | POST | Manually log entry/exit |
| `/video_feed` | GET | Live video stream |

---

## Dataset Format

Images should be placed in `dataset/train/images/` and `dataset/valid/images/`.

Labels should be in YOLO format in corresponding `labels/` folders:
```
<class_id> <x_center> <y_center> <width> <height>
```

Example:
```
0 0.4521 0.6234 0.1875 0.0892
```

All values are normalized (0-1) relative to image dimensions.

---

## Configuration

### data.yaml
```yaml
path: ./dataset
train: train/images
val: valid/images
nc: 1
names:
  0: license_plate
```

### Model Settings
Edit in `train.py`:
- Epochs, batch size, image size
- Data augmentation parameters
- Optimizer settings

### Flask Settings
Edit in `app.py`:
- `SECRET_KEY`: Change for production
- `UPLOAD_FOLDER`: Upload directory
- `MAX_CONTENT_LENGTH`: Max upload size

---

## Tips for Better Detection

1. **Dataset Quality**:
   - Include diverse lighting conditions
   - Include various angles and distances
   - Include different weather conditions
   - Annotate accurately around the plate

2. **Training**:
   - Start with 100+ annotated images
   - Use data augmentation
   - Monitor validation metrics
   - Increase epochs if underfitting

3. **OCR Improvement**:
   - Ensure good image quality
   - Preprocess plates before OCR
   - Train on your specific plate format

---

## Troubleshooting

### "No module named 'ultralytics'"
```bash
pip install ultralytics
```

### "CUDA out of memory"
Reduce batch size in training:
```bash
python train.py --batch 8
```

### "Camera not found"
- Check camera connection
- Try different camera index (0, 1, 2)
- Verify camera permissions

### "No plates detected"
- Ensure model is trained
- Lower confidence threshold
- Check image quality

---

## Requirements

- Python 3.8+
- CUDA (optional, for GPU acceleration)
- Webcam (for live detection)

### Python Packages
- ultralytics >= 8.0.0
- opencv-python >= 4.8.0
- easyocr >= 1.7.0
- flask >= 3.0.0
- flask-sqlalchemy >= 3.1.0
- numpy >= 1.24.0
- Pillow >= 10.0.0

---

## License

This project is for educational purposes.

---

## Contact

For questions or issues, please create an issue in the project repository.

---

**Happy Detecting! 🚌**
