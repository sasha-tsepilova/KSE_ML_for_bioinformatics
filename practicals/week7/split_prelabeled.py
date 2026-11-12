import shutil
from pathlib import Path

def split_ultralytics_dataset(source_dir, num_parts=3):
    source = Path(source_dir)
    
    # Updated instructions based on your working method
    instructions = """How to Import this Dataset into CVAT:

1. Compress this entire folder into a single `.zip` archive.
2. Open CVAT and navigate to the **Projects** tab.
3. Click **+ Create new project**.
4. In the "Labels" section, define the exact class names expected by this dataset.
5. Click **Submit & Open**.
6. Inside the Project view, click **Actions > Import dataset**.
7. Select the applicable "Ultralytics YOLO 1.0" format.
8. Upload your `.zip` file.

CVAT will automatically read the train/val splits, create the necessary Tasks, and perfectly overlay the pre-labeled annotations on the images."""

    # Locate the YAML file
    yaml_files = list(source.glob("*.yaml"))
    yaml_file = yaml_files[0] if yaml_files else None

    # Set up the folder structures and base files for each part
    for i in range(num_parts):
        part_dir = source.parent / f"{source.name}_part_{i+1}"
        
        # Create images/train, images/val, labels/train, labels/val
        for split in ['train', 'val']:
            (part_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
            (part_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)
            
        # Inject the text instructions
        (part_dir / "CVAT_IMPORT_INSTRUCTIONS.txt").write_text(instructions, encoding='utf-8')
        
        # Copy the configuration YAML
        if yaml_file:
            shutil.copy2(yaml_file, part_dir / yaml_file.name)

    # Distribute the images and their corresponding labels
    for split in ['train', 'val']:
        img_dir = source / 'images' / split
        if not img_dir.exists():
            continue
            
        images = [f for f in img_dir.iterdir() if f.is_file()]
        
        for i, img_path in enumerate(images):
            # Round-robin distribution
            part_dir = source.parent / f"{source.name}_part_{(i % num_parts) + 1}"
            
            # Copy the image
            shutil.copy2(img_path, part_dir / 'images' / split / img_path.name)
            
            # Find and copy the exact matching label file
            label_path = source / 'labels' / split / f"{img_path.stem}.txt"
            if label_path.exists():
                shutil.copy2(label_path, part_dir / 'labels' / split / label_path.name)

    print(f"Successfully split the dataset into {num_parts} fully functional parts.")

# Replace with your actual folder path
split_ultralytics_dataset("/Users/sasha/Desktop/KSE/ml/KSE_ML_for_bioinformatics/practicals/week7/detection/colonies_annotation/ultralytics_ready", num_parts=3)