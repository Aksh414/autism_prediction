import pandas as pd
import os
import json
from src.feature_extraction import process_input
import numpy as np

def create_dataset_from_media():
    """Create dataset by processing all images and videos in the data directory"""

    data_dir = "src/data"
    images_dir = os.path.join(data_dir, "images")
    videos_dir = os.path.join(data_dir, "videos")

    dataset = []

    # Sample labels for demonstration (in real project, these would come from clinical assessment)
    # Let's assume some files are from autism cases and others are typical
    autism_labels = {
        "img1.jpg": 1,  # autism case
        "img2.jpg": 0,  # typical case
        "vid1.mp4": 1,  # autism case
        "vid2.mp4": 0,  # typical case
        "vid3.mp4": 1,  # autism case
        "vid4.mp4": 0   # typical case
    }

    # Process images
    if os.path.exists(images_dir):
        for img_file in os.listdir(images_dir):
            if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(images_dir, img_file)
                try:
                    features = process_input(img_path)
                    if features and "landmark_features" in features:
                        row = {
                            "input_type": "image",
                            "file_path": img_path,
                            "label": autism_labels.get(img_file, 0),  # Default to 0 if not specified
                            **features["landmark_features"]
                        }
                        dataset.append(row)
                        print(f"✅ Processed {img_file} (label: {row['label']})")
                except Exception as e:
                    print(f"❌ Error processing {img_file}: {e}")

    # Process videos
    if os.path.exists(videos_dir):
        for vid_file in os.listdir(videos_dir):
            if vid_file.lower().endswith(('.mp4', '.avi', '.mov')):
                vid_path = os.path.join(videos_dir, vid_file)
                try:
                    features = process_input(vid_path)
                    if features and "temporal_features" in features:
                        row = {
                            "input_type": "video",
                            "file_path": vid_path,
                            "label": autism_labels.get(vid_file, 0),  # Default to 0 if not specified
                            **features["temporal_features"]
                        }
                        dataset.append(row)
                        print(f"✅ Processed {vid_file} (label: {row['label']})")
                except Exception as e:
                    print(f"❌ Error processing {vid_file}: {e}")

    # Convert to DataFrame
    df = pd.DataFrame(dataset)

    # Save to CSV
    output_path = "src/data/processed_features.csv"
    df.to_csv(output_path, index=False)
    print(f"📁 Dataset saved to {output_path}")
    print(f"📊 Shape: {df.shape}")
    print(f"📈 Label distribution: {df['label'].value_counts().to_dict()}")

    return df

if __name__ == "__main__":
    create_dataset_from_media()