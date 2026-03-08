"""
YOLOv8 Training Script for Number Plate Detection
Transport Management System - College Bus Number Plate Detection

This script trains a YOLOv8 model to detect license plates on college buses.
"""

from ultralytics import YOLO
import os
import argparse

def train_model(
    model_size: str = 'n',
    epochs: int = 100,
    batch_size: int = 16,
    img_size: int = 640,
    data_yaml: str = 'data.yaml',
    resume: bool = False
):
    """
    Train YOLOv8 model for license plate detection
    
    Args:
        model_size: YOLOv8 model size ('n', 's', 'm', 'l', 'x')
        epochs: Number of training epochs
        batch_size: Batch size for training
        img_size: Image size for training
        data_yaml: Path to data.yaml configuration file
        resume: Whether to resume training from last checkpoint
    """
    
    # Initialize model
    if resume and os.path.exists('runs/detect/train/weights/last.pt'):
        print("Resuming training from last checkpoint...")
        model = YOLO('runs/detect/train/weights/last.pt')
    else:
        # Load pretrained YOLOv8 model
        model_name = f'yolov8{model_size}.pt'
        print(f"Loading pretrained model: {model_name}")
        model = YOLO(model_name)
    
    # Train the model
    print(f"\n{'='*60}")
    print("Starting Training for License Plate Detection")
    print(f"{'='*60}")
    print(f"Model: YOLOv8{model_size}")
    print(f"Epochs: {epochs}")
    print(f"Batch Size: {batch_size}")
    print(f"Image Size: {img_size}")
    print(f"Data Config: {data_yaml}")
    print(f"{'='*60}\n")
    
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        patience=50,
        save=True,
        save_period=10,
        project='runs/detect',
        name='train',
        exist_ok=True,
        pretrained=True,
        optimizer='auto',
        verbose=True,
        seed=42,
        deterministic=True,
        plots=True,
        # Data augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
    )
    
    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"Best model saved at: runs/detect/train/weights/best.pt")
    print(f"{'='*60}\n")
    
    return results


def validate_model(model_path: str = 'runs/detect/train/weights/best.pt'):
    """
    Validate the trained model
    """
    print("\nValidating model...")
    model = YOLO(model_path)
    metrics = model.val()
    
    print(f"\nValidation Results:")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    
    return metrics


def export_model(
    model_path: str = 'runs/detect/train/weights/best.pt',
    format: str = 'onnx'
):
    """
    Export the trained model to different formats
    
    Args:
        model_path: Path to the trained model
        format: Export format ('onnx', 'torchscript', 'tflite', etc.)
    """
    print(f"\nExporting model to {format} format...")
    model = YOLO(model_path)
    model.export(format=format)
    print(f"Model exported successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train YOLOv8 for License Plate Detection')
    parser.add_argument('--model', type=str, default='n', choices=['n', 's', 'm', 'l', 'x'],
                        help='YOLOv8 model size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--img-size', type=int, default=640, help='Image size')
    parser.add_argument('--data', type=str, default='data.yaml', help='Path to data.yaml')
    parser.add_argument('--resume', action='store_true', help='Resume training')
    parser.add_argument('--validate', action='store_true', help='Only validate model')
    parser.add_argument('--export', type=str, default=None, help='Export format')
    
    args = parser.parse_args()
    
    if args.validate:
        validate_model()
    elif args.export:
        export_model(format=args.export)
    else:
        train_model(
            model_size=args.model,
            epochs=args.epochs,
            batch_size=args.batch,
            img_size=args.img_size,
            data_yaml=args.data,
            resume=args.resume
        )
