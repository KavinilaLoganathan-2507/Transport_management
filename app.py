"""
Transport Management System - Flask Web Application
Dashboard for College Bus Number Plate Detection and Tracking

Features:
- Real-time number plate detection
- Entry/Exit logging with timestamps
- Dashboard with bus records
- Image upload for detection
- Live camera feed processing
"""

from flask import Flask, render_template, request, jsonify, Response, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime, timedelta
import cv2
import numpy as np
import os
import base64
from werkzeug.utils import secure_filename
import threading
import json

# Import our detection module
from detect import NumberPlateDetector

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'transport-management-secret-key-2024'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///transport.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# Initialize database
db = SQLAlchemy(app)

# Initialize detector (lazy loading)
detector = None
detector_lock = threading.Lock()

def get_detector():
    """Get or initialize the detector"""
    global detector
    if detector is None:
        with detector_lock:
            if detector is None:
                model_path = 'runs/detect/train/weights/best.pt'
                if not os.path.exists(model_path):
                    model_path = 'yolov8n.pt'
                detector = NumberPlateDetector(
                    model_path=model_path,
                    confidence_threshold=0.5
                )
    return detector


# Database Models
class BusEntry(db.Model):
    """Model for bus entry/exit records"""
    id = db.Column(db.Integer, primary_key=True)
    bus_number = db.Column(db.String(20), nullable=False)
    plate_number = db.Column(db.String(20), nullable=False)
    entry_type = db.Column(db.String(10), nullable=False)  # 'ENTRY' or 'EXIT'
    timestamp = db.Column(db.DateTime, default=datetime.now)
    confidence = db.Column(db.Float, default=0.0)
    image_path = db.Column(db.String(200), nullable=True)
    
    def to_dict(self):
        return {
            'id': self.id,
            'bus_number': self.bus_number,
            'plate_number': self.plate_number,
            'entry_type': self.entry_type,
            'date': self.timestamp.strftime('%Y-%m-%d'),
            'time': self.timestamp.strftime('%H:%M:%S'),
            'timestamp': self.timestamp.isoformat(),
            'confidence': round(self.confidence * 100, 2),
            'image_path': self.image_path
        }


class RegisteredBus(db.Model):
    """Model for registered college buses"""
    id = db.Column(db.Integer, primary_key=True)
    bus_number = db.Column(db.String(20), unique=True, nullable=False)
    plate_number = db.Column(db.String(20), unique=True, nullable=False)
    driver_name = db.Column(db.String(100), nullable=True)
    route = db.Column(db.String(200), nullable=True)
    capacity = db.Column(db.Integer, default=40)
    active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.now)
    
    def to_dict(self):
        return {
            'id': self.id,
            'bus_number': self.bus_number,
            'plate_number': self.plate_number,
            'driver_name': self.driver_name,
            'route': self.route,
            'capacity': self.capacity,
            'active': self.active
        }


# Create database tables
with app.app_context():
    db.create_all()
    
    # Add some sample registered buses if none exist
    if RegisteredBus.query.count() == 0:
        sample_buses = [
            RegisteredBus(bus_number='BUS-001', plate_number='KA01AB1234', 
                         driver_name='John Smith', route='Route A - North Campus', capacity=45),
            RegisteredBus(bus_number='BUS-002', plate_number='KA01CD5678', 
                         driver_name='Mike Johnson', route='Route B - South Campus', capacity=40),
            RegisteredBus(bus_number='BUS-003', plate_number='KA01EF9012', 
                         driver_name='David Wilson', route='Route C - East Campus', capacity=50),
            RegisteredBus(bus_number='BUS-004', plate_number='KA01GH3456', 
                         driver_name='Robert Brown', route='Route D - West Campus', capacity=45),
            RegisteredBus(bus_number='BUS-005', plate_number='KA01IJ7890', 
                         driver_name='James Davis', route='Route E - Central', capacity=40),
        ]
        for bus in sample_buses:
            db.session.add(bus)
        db.session.commit()


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_bus_from_plate(plate_number):
    """Get registered bus info from plate number"""
    # Clean the plate number
    plate_clean = plate_number.upper().replace(' ', '').replace('-', '')
    
    # Search for matching bus
    buses = RegisteredBus.query.filter_by(active=True).all()
    for bus in buses:
        bus_plate_clean = bus.plate_number.upper().replace(' ', '').replace('-', '')
        # Check for exact or partial match
        if bus_plate_clean == plate_clean or plate_clean in bus_plate_clean or bus_plate_clean in plate_clean:
            return bus
    return None


def determine_entry_type(plate_number):
    """Determine if this is an entry or exit based on last record"""
    last_record = BusEntry.query.filter_by(plate_number=plate_number).order_by(
        BusEntry.timestamp.desc()
    ).first()
    
    if last_record is None or last_record.entry_type == 'EXIT':
        return 'ENTRY'
    return 'EXIT'


# Routes
@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')


@app.route('/dashboard')
def dashboard():
    """Dashboard with all records"""
    return render_template('dashboard.html')


@app.route('/live')
def live_feed():
    """Live camera feed page"""
    return render_template('live.html')


@app.route('/buses')
def buses():
    """Registered buses management page"""
    return render_template('buses.html')


# API Endpoints
@app.route('/api/entries', methods=['GET'])
def get_entries():
    """Get all entry/exit records"""
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    
    # Filter options
    date_filter = request.args.get('date', None)
    entry_type = request.args.get('type', None)
    bus_number = request.args.get('bus', None)
    
    query = BusEntry.query
    
    if date_filter:
        filter_date = datetime.strptime(date_filter, '%Y-%m-%d')
        query = query.filter(
            BusEntry.timestamp >= filter_date,
            BusEntry.timestamp < filter_date + timedelta(days=1)
        )
    
    if entry_type:
        query = query.filter_by(entry_type=entry_type.upper())
    
    if bus_number:
        query = query.filter_by(bus_number=bus_number)
    
    # Order by most recent first
    entries = query.order_by(BusEntry.timestamp.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )
    
    return jsonify({
        'entries': [entry.to_dict() for entry in entries.items],
        'total': entries.total,
        'pages': entries.pages,
        'current_page': page
    })


@app.route('/api/entries/today', methods=['GET'])
def get_today_entries():
    """Get today's entries"""
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    
    entries = BusEntry.query.filter(
        BusEntry.timestamp >= today
    ).order_by(BusEntry.timestamp.desc()).all()
    
    return jsonify({
        'entries': [entry.to_dict() for entry in entries],
        'count': len(entries)
    })


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get dashboard statistics"""
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    
    # Today's counts
    today_entries = BusEntry.query.filter(
        BusEntry.timestamp >= today,
        BusEntry.entry_type == 'ENTRY'
    ).count()
    
    today_exits = BusEntry.query.filter(
        BusEntry.timestamp >= today,
        BusEntry.entry_type == 'EXIT'
    ).count()
    
    # Currently inside (entries - exits for today)
    currently_inside = max(0, today_entries - today_exits)
    
    # Total registered buses
    total_buses = RegisteredBus.query.filter_by(active=True).count()
    
    # Last 7 days activity
    week_ago = today - timedelta(days=7)
    weekly_entries = BusEntry.query.filter(
        BusEntry.timestamp >= week_ago
    ).count()
    
    return jsonify({
        'today_entries': today_entries,
        'today_exits': today_exits,
        'currently_inside': currently_inside,
        'total_buses': total_buses,
        'weekly_activity': weekly_entries
    })


@app.route('/api/buses', methods=['GET'])
def get_buses():
    """Get all registered buses"""
    buses = RegisteredBus.query.all()
    return jsonify({
        'buses': [bus.to_dict() for bus in buses]
    })


@app.route('/api/buses', methods=['POST'])
def add_bus():
    """Register a new bus"""
    data = request.get_json()
    
    bus = RegisteredBus(
        bus_number=data['bus_number'],
        plate_number=data['plate_number'],
        driver_name=data.get('driver_name', ''),
        route=data.get('route', ''),
        capacity=data.get('capacity', 40)
    )
    
    db.session.add(bus)
    db.session.commit()
    
    return jsonify({'success': True, 'bus': bus.to_dict()})


@app.route('/api/buses/<int:bus_id>', methods=['DELETE'])
def delete_bus(bus_id):
    """Delete a registered bus"""
    bus = RegisteredBus.query.get_or_404(bus_id)
    db.session.delete(bus)
    db.session.commit()
    
    return jsonify({'success': True})


@app.route('/api/detect', methods=['POST'])
def detect_plate():
    """Detect number plate from uploaded image"""
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400
    
    if file and allowed_file(file.filename):
        # Read image
        file_bytes = file.read()
        nparr = np.frombuffer(file_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Invalid image'}), 400
        
        # Get detector and process image
        det = get_detector()
        detections = det.detect_plates(image)
        
        results = []
        for detection in detections:
            plate_text = detection['plate_text']
            confidence = detection['confidence']
            
            # Get registered bus info
            bus = get_bus_from_plate(plate_text)
            
            result = {
                'plate_number': plate_text,
                'confidence': confidence,
                'bus_info': bus.to_dict() if bus else None,
                'recognized': bus is not None
            }
            results.append(result)
            
            # Auto-log entry if plate recognized
            if bus and request.args.get('auto_log', 'false').lower() == 'true':
                entry_type = determine_entry_type(plate_text)
                
                # Save image
                filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{plate_text}.jpg"
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                cv2.imwrite(filepath, image)
                
                # Create entry record
                entry = BusEntry(
                    bus_number=bus.bus_number,
                    plate_number=plate_text,
                    entry_type=entry_type,
                    confidence=confidence,
                    image_path=filepath
                )
                db.session.add(entry)
                db.session.commit()
                
                result['logged'] = True
                result['entry_type'] = entry_type
                result['entry_id'] = entry.id
        
        # Draw detections and encode image
        annotated = det.draw_detections(image, detections)
        _, buffer = cv2.imencode('.jpg', annotated)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'detections': results,
            'annotated_image': f'data:image/jpeg;base64,{img_base64}'
        })
    
    return jsonify({'error': 'Invalid file type'}), 400


@app.route('/api/log_entry', methods=['POST'])
def log_entry():
    """Manually log a bus entry/exit"""
    data = request.get_json()
    
    plate_number = data.get('plate_number', '').upper()
    entry_type = data.get('entry_type', 'ENTRY').upper()
    
    # Get bus info
    bus = get_bus_from_plate(plate_number)
    bus_number = bus.bus_number if bus else f"UNKNOWN-{plate_number}"
    
    entry = BusEntry(
        bus_number=bus_number,
        plate_number=plate_number,
        entry_type=entry_type,
        confidence=1.0 if bus else 0.0
    )
    
    db.session.add(entry)
    db.session.commit()
    
    return jsonify({
        'success': True,
        'entry': entry.to_dict()
    })


# Video streaming for live detection
class VideoCamera:
    """Video camera class for streaming"""
    def __init__(self, source=0):
        self.source = source
        self.video = cv2.VideoCapture(source)
        self.detector = get_detector()
        self.last_detection = None
        self.lock = threading.Lock()
    
    def __del__(self):
        if self.video:
            self.video.release()
    
    def get_frame(self):
        with self.lock:
            ret, frame = self.video.read()
            if not ret:
                return None
            
            # Detect plates
            detections = self.detector.detect_plates(frame)
            
            # Draw detections
            annotated = self.detector.draw_detections(frame, detections)
            
            # Store last detection
            self.last_detection = detections
            
            # Encode frame
            _, jpeg = cv2.imencode('.jpg', annotated)
            return jpeg.tobytes()


camera = None
camera_lock = threading.Lock()

def get_camera():
    global camera
    if camera is None:
        with camera_lock:
            if camera is None:
                camera = VideoCamera(0)
    return camera


def gen_frames():
    """Generate frames for video streaming"""
    cam = get_camera()
    while True:
        frame = cam.get_frame()
        if frame is None:
            break
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(
        gen_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/api/camera/start', methods=['POST'])
def start_camera():
    """Start camera"""
    try:
        get_camera()
        return jsonify({'success': True, 'message': 'Camera started'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/camera/stop', methods=['POST'])
def stop_camera():
    """Stop camera"""
    global camera
    if camera:
        del camera
        camera = None
    return jsonify({'success': True, 'message': 'Camera stopped'})


# Error handlers
@app.errorhandler(404)
def not_found(e):
    return render_template('404.html'), 404


@app.errorhandler(500)
def server_error(e):
    return render_template('500.html'), 500


if __name__ == '__main__':
    # Ensure upload folder exists
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    
    print("\n" + "="*60)
    print("Transport Management System")
    print("College Bus Number Plate Detection Dashboard")
    print("="*60)
    print(f"\nStarting server...")
    print(f"Dashboard URL: http://127.0.0.1:5000")
    print(f"\nPress Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
