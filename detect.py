"""
Number Plate Detection and OCR Module
Transport Management System - College Bus Number Plate Detection

This module handles:
1. License plate detection using YOLOv8
2. OCR reading using EasyOCR
3. Entry/Exit tracking
"""

import cv2
import numpy as np
from ultralytics import YOLO
import easyocr
from datetime import datetime
import os
import re


class NumberPlateDetector:
    """
    Number Plate Detection and Recognition System
    Uses YOLOv8 for detection and EasyOCR for text recognition
    """
    
    def __init__(
        self,
        model_path: str = 'runs/detect/train/weights/best.pt',
        confidence_threshold: float = 0.5,
        use_gpu: bool = False
    ):
        """
        Initialize the detector
        
        Args:
            model_path: Path to trained YOLOv8 model
            confidence_threshold: Minimum confidence for detection
            use_gpu: Whether to use GPU for inference
        """
        self.confidence_threshold = confidence_threshold
        self.use_gpu = use_gpu
        
        # Load YOLOv8 model
        print(f"Loading YOLOv8 model from: {model_path}")
        if os.path.exists(model_path):
            self.model = YOLO(model_path)
        else:
            print(f"Custom model not found. Using pretrained yolov8n.pt")
            self.model = YOLO('yolov8n.pt')
        
        # Initialize EasyOCR reader
        print("Initializing EasyOCR...")
        self.reader = easyocr.Reader(
            ['en'],
            gpu=use_gpu,
            verbose=False
        )
        
        print("Number Plate Detector initialized successfully!")
    
    def preprocess_plate(self, plate_img: np.ndarray) -> np.ndarray:
        """
        Preprocess the license plate image for better OCR results
        
        Args:
            plate_img: Cropped license plate image
            
        Returns:
            Preprocessed image
        """
        # Convert to grayscale
        if len(plate_img.shape) == 3:
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_img
        
        # Resize for better OCR (width should be around 300-400 pixels)
        height, width = gray.shape
        if width < 300:
            scale = 300 / width
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        
        # Apply bilateral filter to reduce noise while keeping edges sharp
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        
        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        return thresh
    
    def extract_plate_text(self, plate_img: np.ndarray) -> str:
        """
        Extract text from license plate image using OCR
        
        Args:
            plate_img: Cropped license plate image
            
        Returns:
            Extracted text from the plate
        """
        # Preprocess the plate image
        processed = self.preprocess_plate(plate_img)
        
        # Perform OCR on both original and processed images
        results = []
        
        # Try with original image
        ocr_result = self.reader.readtext(plate_img)
        for detection in ocr_result:
            text = detection[1]
            confidence = detection[2]
            if confidence > 0.3:
                results.append((text, confidence))
        
        # Try with processed image
        ocr_result_processed = self.reader.readtext(processed)
        for detection in ocr_result_processed:
            text = detection[1]
            confidence = detection[2]
            if confidence > 0.3:
                results.append((text, confidence))
        
        # Combine and clean results
        if results:
            # Sort by confidence and get the best result
            results.sort(key=lambda x: x[1], reverse=True)
            best_text = results[0][0]
            
            # Clean the text
            cleaned_text = self.clean_plate_text(best_text)
            return cleaned_text
        
        return ""
    
    def clean_plate_text(self, text: str) -> str:
        """
        Clean and format the extracted plate text
        
        Args:
            text: Raw OCR text
            
        Returns:
            Cleaned plate number
        """
        # Remove unwanted characters
        text = text.upper()
        text = re.sub(r'[^A-Z0-9]', '', text)
        
        # Common OCR corrections
        corrections = {
            'O': '0',  # O to zero in number positions
            'I': '1',  # I to one
            'S': '5',  # S to 5
            'B': '8',  # B to 8 in number positions
        }
        
        # Apply corrections carefully (keeping letters in letter positions)
        # Indian plate format: XX 00 XX 0000
        
        return text
    
    def detect_plates(self, image: np.ndarray) -> list:
        """
        Detect license plates in an image
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            List of detections with bounding boxes and plate text
        """
        results = self.model(image, conf=self.confidence_threshold, verbose=False)
        
        detections = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                confidence = float(box.conf[0].cpu().numpy())
                
                # Crop the plate region
                plate_img = image[y1:y2, x1:x2]
                
                # Extract text from plate
                plate_text = self.extract_plate_text(plate_img)
                
                detection = {
                    'bbox': (x1, y1, x2, y2),
                    'confidence': confidence,
                    'plate_text': plate_text,
                    'plate_image': plate_img
                }
                
                detections.append(detection)
        
        return detections
    
    def draw_detections(self, image: np.ndarray, detections: list) -> np.ndarray:
        """
        Draw bounding boxes and labels on the image
        
        Args:
            image: Input image
            detections: List of detections
            
        Returns:
            Annotated image
        """
        annotated = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            plate_text = det['plate_text']
            confidence = det['confidence']
            
            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label background
            label = f"{plate_text} ({confidence:.2f})"
            (label_width, label_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            cv2.rectangle(
                annotated,
                (x1, y1 - label_height - 10),
                (x1 + label_width, y1),
                (0, 255, 0),
                -1
            )
            
            # Draw label text
            cv2.putText(
                annotated,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2
            )
        
        return annotated
    
    def process_video(self, video_source, callback=None, show_preview: bool = True):
        """
        Process video stream for real-time detection
        
        Args:
            video_source: Video file path or camera index (0 for webcam)
            callback: Callback function for each detection
            show_preview: Whether to show preview window
        """
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            print(f"Error: Could not open video source: {video_source}")
            return
        
        print("Starting video processing... Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect plates
            detections = self.detect_plates(frame)
            
            # Call callback for each detection
            if callback and detections:
                for det in detections:
                    callback(det)
            
            # Draw detections
            annotated = self.draw_detections(frame, detections)
            
            if show_preview:
                cv2.imshow('Number Plate Detection', annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def process_image(self, image_path: str, save_path: str = None) -> list:
        """
        Process a single image
        
        Args:
            image_path: Path to input image
            save_path: Optional path to save annotated image
            
        Returns:
            List of detections
        """
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Could not read image: {image_path}")
            return []
        
        detections = self.detect_plates(image)
        
        if save_path:
            annotated = self.draw_detections(image, detections)
            cv2.imwrite(save_path, annotated)
            print(f"Annotated image saved to: {save_path}")
        
        return detections


def main():
    """
    Main function for testing the detector
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Number Plate Detection')
    parser.add_argument('--model', type=str, default='runs/detect/train/weights/best.pt',
                        help='Path to YOLOv8 model')
    parser.add_argument('--source', type=str, default='0',
                        help='Video source (0 for webcam, or video file path)')
    parser.add_argument('--image', type=str, default=None,
                        help='Process single image')
    parser.add_argument('--conf', type=float, default=0.5,
                        help='Confidence threshold')
    parser.add_argument('--gpu', action='store_true',
                        help='Use GPU for inference')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = NumberPlateDetector(
        model_path=args.model,
        confidence_threshold=args.conf,
        use_gpu=args.gpu
    )
    
    if args.image:
        # Process single image
        detections = detector.process_image(args.image, save_path='output.jpg')
        print(f"\nDetected {len(detections)} plates:")
        for i, det in enumerate(detections):
            print(f"  {i+1}. {det['plate_text']} (conf: {det['confidence']:.2f})")
    else:
        # Process video
        source = int(args.source) if args.source.isdigit() else args.source
        detector.process_video(source)


if __name__ == "__main__":
    main()
