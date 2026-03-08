"""
Dataset Collection and Annotation Tool
Transport Management System - College Bus Number Plate Detection

This script helps create and manage the dataset for training:
1. Capture images from camera or video
2. Auto-annotate using existing model
3. Manual annotation helper
4. Dataset validation and statistics
"""

import cv2
import os
import json
import argparse
from datetime import datetime
import numpy as np
import random
import shutil


class DatasetCollector:
    """
    Tool for collecting and organizing training data
    """
    
    def __init__(self, dataset_path: str = 'dataset'):
        self.dataset_path = dataset_path
        self.train_images = os.path.join(dataset_path, 'train', 'images')
        self.train_labels = os.path.join(dataset_path, 'train', 'labels')
        self.valid_images = os.path.join(dataset_path, 'valid', 'images')
        self.valid_labels = os.path.join(dataset_path, 'valid', 'labels')
        
        # Create directories
        for path in [self.train_images, self.train_labels, 
                     self.valid_images, self.valid_labels]:
            os.makedirs(path, exist_ok=True)
        
        self.current_bbox = None
        self.drawing = False
        self.start_point = None
        
    def capture_from_camera(self, camera_id: int = 0, target_count: int = 100):
        """
        Capture images from camera for dataset
        
        Args:
            camera_id: Camera device ID
            target_count: Number of images to capture
        """
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        count = 0
        print(f"\nCapture Mode - Target: {target_count} images")
        print("Controls:")
        print("  SPACE - Capture image")
        print("  Q - Quit")
        print("-" * 40)
        
        while count < target_count:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Show frame counter
            cv2.putText(frame, f"Captured: {count}/{target_count}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow('Capture', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  # Space to capture
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = f"bus_plate_{timestamp}.jpg"
                filepath = os.path.join(self.train_images, filename)
                cv2.imwrite(filepath, frame)
                count += 1
                print(f"Captured: {filename}")
            elif key == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"\nCapture complete! {count} images saved to {self.train_images}")
    
    def extract_from_video(self, video_path: str, frame_interval: int = 30):
        """
        Extract frames from video file
        
        Args:
            video_path: Path to video file
            frame_interval: Extract every N frames
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video: {video_path}")
            return
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"\nVideo: {video_path}")
        print(f"Total frames: {total_frames}")
        print(f"FPS: {fps}")
        print(f"Extracting every {frame_interval} frames...")
        
        frame_count = 0
        extracted = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"video_frame_{timestamp}_{frame_count}.jpg"
                filepath = os.path.join(self.train_images, filename)
                cv2.imwrite(filepath, frame)
                extracted += 1
            
            frame_count += 1
        
        cap.release()
        print(f"Extracted {extracted} frames to {self.train_images}")
    
    def mouse_callback(self, event, x, y, flags, param):
        """Mouse callback for annotation"""
        image = param['image']
        
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
        
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            temp = image.copy()
            cv2.rectangle(temp, self.start_point, (x, y), (0, 255, 0), 2)
            cv2.imshow('Annotate', temp)
        
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.current_bbox = (
                min(self.start_point[0], x),
                min(self.start_point[1], y),
                max(self.start_point[0], x),
                max(self.start_point[1], y)
            )
            temp = image.copy()
            cv2.rectangle(temp, 
                         (self.current_bbox[0], self.current_bbox[1]),
                         (self.current_bbox[2], self.current_bbox[3]),
                         (0, 255, 0), 2)
            cv2.imshow('Annotate', temp)
    
    def annotate_images(self, images_dir: str = None, labels_dir: str = None):
        """
        Manual annotation tool for images
        
        Args:
            images_dir: Directory containing images
            labels_dir: Directory to save labels
        """
        if images_dir is None:
            images_dir = self.train_images
        if labels_dir is None:
            labels_dir = self.train_labels
        
        # Get list of images without labels
        images = [f for f in os.listdir(images_dir) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        unannotated = []
        for img in images:
            label_file = os.path.splitext(img)[0] + '.txt'
            if not os.path.exists(os.path.join(labels_dir, label_file)):
                unannotated.append(img)
        
        print(f"\nAnnotation Mode")
        print(f"Total images: {len(images)}")
        print(f"Unannotated: {len(unannotated)}")
        print("\nControls:")
        print("  Draw box - Click and drag")
        print("  S - Save annotation")
        print("  N - Next image (skip)")
        print("  R - Reset current box")
        print("  Q - Quit")
        print("-" * 40)
        
        for i, img_name in enumerate(unannotated):
            img_path = os.path.join(images_dir, img_name)
            image = cv2.imread(img_path)
            
            if image is None:
                continue
            
            height, width = image.shape[:2]
            self.current_bbox = None
            
            print(f"\nImage {i+1}/{len(unannotated)}: {img_name}")
            
            cv2.namedWindow('Annotate')
            cv2.setMouseCallback('Annotate', self.mouse_callback, {'image': image})
            cv2.imshow('Annotate', image)
            
            while True:
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('s') and self.current_bbox:
                    # Save annotation in YOLO format
                    x1, y1, x2, y2 = self.current_bbox
                    
                    # Convert to YOLO format (normalized center x, y, width, height)
                    x_center = ((x1 + x2) / 2) / width
                    y_center = ((y1 + y2) / 2) / height
                    box_width = (x2 - x1) / width
                    box_height = (y2 - y1) / height
                    
                    # Save label file
                    label_file = os.path.splitext(img_name)[0] + '.txt'
                    label_path = os.path.join(labels_dir, label_file)
                    
                    with open(label_path, 'w') as f:
                        f.write(f"0 {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}\n")
                    
                    print(f"  Saved: {label_file}")
                    break
                
                elif key == ord('n'):
                    print("  Skipped")
                    break
                
                elif key == ord('r'):
                    self.current_bbox = None
                    cv2.imshow('Annotate', image)
                
                elif key == ord('q'):
                    cv2.destroyAllWindows()
                    return
        
        cv2.destroyAllWindows()
        print("\nAnnotation complete!")
    
    def split_dataset(self, train_ratio: float = 0.8):
        """
        Split dataset into train and validation sets
        
        Args:
            train_ratio: Ratio of training data (0-1)
        """
        print(f"\nSplitting dataset (train: {train_ratio*100:.0f}%, val: {(1-train_ratio)*100:.0f}%)")
        
        # Get all annotated images
        images = [f for f in os.listdir(self.train_images)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        annotated = []
        for img in images:
            label_file = os.path.splitext(img)[0] + '.txt'
            if os.path.exists(os.path.join(self.train_labels, label_file)):
                annotated.append(img)
        
        if not annotated:
            print("No annotated images found!")
            return
        
        # Shuffle and split
        random.shuffle(annotated)
        split_idx = int(len(annotated) * train_ratio)
        
        train_set = annotated[:split_idx]
        valid_set = annotated[split_idx:]
        
        # Move validation files
        for img_name in valid_set:
            # Move image
            src_img = os.path.join(self.train_images, img_name)
            dst_img = os.path.join(self.valid_images, img_name)
            shutil.move(src_img, dst_img)
            
            # Move label
            label_name = os.path.splitext(img_name)[0] + '.txt'
            src_label = os.path.join(self.train_labels, label_name)
            dst_label = os.path.join(self.valid_labels, label_name)
            if os.path.exists(src_label):
                shutil.move(src_label, dst_label)
        
        print(f"Train set: {len(train_set)} images")
        print(f"Validation set: {len(valid_set)} images")
    
    def get_stats(self):
        """Print dataset statistics"""
        train_imgs = len([f for f in os.listdir(self.train_images) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        train_labels = len([f for f in os.listdir(self.train_labels) 
                           if f.endswith('.txt')])
        
        valid_imgs = len([f for f in os.listdir(self.valid_images) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        valid_labels = len([f for f in os.listdir(self.valid_labels) 
                           if f.endswith('.txt')])
        
        print("\n" + "=" * 50)
        print("DATASET STATISTICS")
        print("=" * 50)
        print(f"\nTraining Set:")
        print(f"  Images: {train_imgs}")
        print(f"  Labels: {train_labels}")
        print(f"  Annotated: {min(train_imgs, train_labels)}")
        
        print(f"\nValidation Set:")
        print(f"  Images: {valid_imgs}")
        print(f"  Labels: {valid_labels}")
        print(f"  Annotated: {min(valid_imgs, valid_labels)}")
        
        print(f"\nTotal: {train_imgs + valid_imgs} images")
        print("=" * 50)
    
    def download_sample_data(self):
        """
        Download sample number plate images for testing
        This creates placeholder instructions since we can't download directly
        """
        print("\n" + "=" * 50)
        print("DATASET CREATION GUIDE")
        print("=" * 50)
        print("""
To create your dataset for college bus number plate detection:

1. COLLECT IMAGES:
   - Use 'python create_dataset.py --capture' to capture from camera
   - Or 'python create_dataset.py --video <path>' to extract from video
   - Collect 200-500 images for good results
   - Include various:
     * Lighting conditions (day, night, cloudy)
     * Angles (front, side, tilted)
     * Distances (close, medium, far)
     * Weather conditions

2. ANNOTATE IMAGES:
   - Use 'python create_dataset.py --annotate' for manual annotation
   - Draw bounding boxes around license plates
   - Save annotations in YOLO format

3. SPLIT DATASET:
   - Use 'python create_dataset.py --split' to create train/val split
   - Default is 80% train, 20% validation

4. ALTERNATIVE DATASETS:
   You can also use public datasets:
   - Kaggle: "Vehicle Number Plate Detection"
   - Roboflow: Search for "license plate detection"
   - Open Images Dataset: Filter for license plate class
   
   Download and convert to YOLO format, then place in:
   - dataset/train/images/ and dataset/train/labels/
   - dataset/valid/images/ and dataset/valid/labels/

5. LABEL FORMAT (YOLO):
   Each image needs a .txt file with same name containing:
   <class> <x_center> <y_center> <width> <height>
   
   Example: 0 0.5 0.5 0.2 0.1
   (class 0 = license_plate, all values normalized 0-1)
""")
        print("=" * 50)


def main():
    parser = argparse.ArgumentParser(description='Dataset Collection Tool')
    parser.add_argument('--capture', action='store_true', help='Capture from camera')
    parser.add_argument('--video', type=str, help='Extract frames from video')
    parser.add_argument('--annotate', action='store_true', help='Annotate images')
    parser.add_argument('--split', action='store_true', help='Split into train/val')
    parser.add_argument('--stats', action='store_true', help='Show dataset statistics')
    parser.add_argument('--guide', action='store_true', help='Show dataset creation guide')
    parser.add_argument('--count', type=int, default=100, help='Number of images to capture')
    parser.add_argument('--interval', type=int, default=30, help='Frame interval for video')
    parser.add_argument('--ratio', type=float, default=0.8, help='Train/val split ratio')
    
    args = parser.parse_args()
    
    collector = DatasetCollector()
    
    if args.capture:
        collector.capture_from_camera(target_count=args.count)
    elif args.video:
        collector.extract_from_video(args.video, args.interval)
    elif args.annotate:
        collector.annotate_images()
    elif args.split:
        collector.split_dataset(args.ratio)
    elif args.stats:
        collector.get_stats()
    elif args.guide:
        collector.download_sample_data()
    else:
        # Default: show stats and guide
        collector.get_stats()
        print("\nUse --guide for dataset creation instructions")
        print("Use --help for all available options")


if __name__ == "__main__":
    main()
