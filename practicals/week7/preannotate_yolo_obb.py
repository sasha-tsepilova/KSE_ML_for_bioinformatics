from ultralytics import YOLO

# Load your custom trained model directly
model = YOLO('/Users/sasha/Desktop/KSE/ml/KSE_ML_for_bioinformatics/runs/obb/train-4/weights/best.pt')

# Run inference and save annotations
results = model.predict(
    source='/Users/sasha/Desktop/KSE/ml/KSE_ML_for_bioinformatics/practicals/week7/hometask/part_3',
    save_txt=True,       # Generates the .txt label files
    save_conf=False,     # Excludes confidence scores to match CVAT import format
    device='mps'
)