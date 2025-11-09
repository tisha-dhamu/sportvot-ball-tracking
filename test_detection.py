"""
Quick test script for ball detection
"""
from ultralytics import YOLO
import cv2

# Load your trained model
model = YOLO("runs/detect/train5/weights/best.pt")

# Test on an image
results = model.predict(
    source="data/valid/images",
    conf=0.25,
    save=True,
    project="test_results"
)

print(f"\n✅ Processed {len(results)} images")
print(f"📁 Results saved to: test_results/")

# Show statistics
total_detections = sum(len(r.boxes) for r in results)
print(f"🎯 Total balls detected: {total_detections}")
