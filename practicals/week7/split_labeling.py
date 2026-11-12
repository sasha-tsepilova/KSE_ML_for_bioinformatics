import shutil
from pathlib import Path

def split_folder_into_thirds(source_dir, move_files=False):
    source = Path(source_dir)

    files = [f for f in source.iterdir() if f.is_file()]
    
    subfolders = [source / f"part_{i+1}" for i in range(3)]
    for folder in subfolders:
        folder.mkdir(exist_ok=True)
        
    for i, file_path in enumerate(files):
        dest = subfolders[i % 3] / file_path.name
        
        if move_files:
            shutil.move(file_path, dest)
        else:
            shutil.copy2(file_path, dest)
            
    print(f"Split {len(files)} files into 3 folders.")

split_folder_into_thirds("/Users/sasha/Desktop/KSE/ml/KSE_ML_for_bioinformatics/practicals/week7/hometask")