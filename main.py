from src.feature_extraction import process_input

import json
import os
import numpy as np

os.makedirs("outputs", exist_ok=True)

def convert_numpy(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy(i) for i in obj]
    else:
        return obj

# IMAGE
img_path = "src/data/images/img1.jpg"
img_result = process_input(img_path)
img_result = convert_numpy(img_result)

with open("outputs/image_features.json", "w") as f:
    json.dump(img_result, f, indent=4)

print("✅ Image feature extraction completed")

# VIDEO
vid_path = "src/data/videos/vid1.mp4"
vid_result = process_input(vid_path)
vid_result = convert_numpy(vid_result)

with open("outputs/video_features.json", "w") as f:
    json.dump(vid_result, f, indent=4)

print("✅ Video feature extraction completed")
