from ultralytics import YOLO

# Load your trained or pre-trained model
model = YOLO("yolov8n.pt")

# Export to TFLite with INT8 quantization
# The 'data' parameter provides calibration images
# Using coco128.yaml as it handles the download automatically
export_path = model.export(
    format="tflite",           # Export format
    int8=True,                 # Enable INT8 quantization
    data="coco128.yaml",       # Calibration dataset
    imgsz=640,                 # Input image size (default: 640)
    optimize=True,             # Apply mobile optimizations
    half=False                 # Don't use FP16 (we want INT8)
)

print(f"Model exported to: {export_path}")
