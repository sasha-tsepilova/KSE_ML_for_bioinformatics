from ultralytics import YOLO

# Initialize the OBB model
model = YOLO('yolov8n-obb.pt')

# Train using MPS acceleration on your Apple Silicon Mac
results = model.train(
    data='/Users/sasha/Downloads/obb_exp/data.yaml',
    epochs=100,
    imgsz=640,
    batch=8,
    device='mps' 
)