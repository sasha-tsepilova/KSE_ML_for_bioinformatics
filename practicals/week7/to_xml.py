import os
import cv2
from xml.etree.ElementTree import Element, SubElement, tostring
from xml.dom import minidom

# --- CONFIGURATION ---
txt_dir = "//Users/sasha/Desktop/KSE/ml/KSE_ML_for_bioinformatics/runs/obb/predict-2/labels"  # Path to your YOLO .txt files
img_dir = "/Users/sasha/Desktop/KSE/ml/KSE_ML_for_bioinformatics/practicals/week7/hometask/part_3"      # Path to the folder containing the actual images
label_name = "colony"
# ---------------------

annotations = Element('annotations')

image_id_counter = 0  # Added ID counter

for txt_file in os.listdir(txt_dir):
    if not txt_file.endswith('.txt'): continue
    
    base_name = os.path.splitext(txt_file)[0]
    
    # Find the matching image file (.jpg, .png, etc.)
    img_path = None
    img_name = None
    for ext in ['.jpg', '.png', '.jpeg', '.JPG', '.PNG']:
        temp_path = os.path.join(img_dir, base_name + ext)
        if os.path.exists(temp_path):
            img_path = temp_path
            img_name = base_name + ext
            break
            
    if img_path is None:
        print(f"Warning: Could not find matching image in {img_dir} for {txt_file}")
        continue
        
    # Dynamically extract exact width and height using OpenCV
    img = cv2.imread(img_path)
    if img is None:
        print(f"Warning: Could not read {img_path}")
        continue
    image_height, image_width = img.shape[:2]
    
    # Added id=str(image_id_counter) to satisfy CVAT's XML schema
    image_node = SubElement(annotations, 'image', id=str(image_id_counter), name=img_name, width=str(image_width), height=str(image_height))
    image_id_counter += 1
    
    with open(os.path.join(txt_dir, txt_file), 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 9: continue
            
            # Denormalize coordinates using the dynamic width/height
            pts = [float(p) for p in parts[1:9]]
            points_str = f"{pts[0]*image_width},{pts[1]*image_height};" \
                         f"{pts[2]*image_width},{pts[3]*image_height};" \
                         f"{pts[4]*image_width},{pts[5]*image_height};" \
                         f"{pts[6]*image_width},{pts[7]*image_height}"
            
            SubElement(image_node, 'polygon', label=label_name, points=points_str, occluded="0")

xml_str = minidom.parseString(tostring(annotations)).toprettyxml(indent="  ")
with open("cvat_upload.xml", "w") as f:
    f.write(xml_str)
print("Saved cvat_upload.xml with image IDs!")