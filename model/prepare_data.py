import os
import numpy as np
from tqdm import tqdm
import requests
import zipfile
import shutil
import cv2
import pandas as pd
from PIL import Image
import subprocess
import sys

def download_dataset():
    """Download the FER2013 dataset using Kaggle API."""
    print("Downloading FER2013 dataset...")
    
    # Create data directory if it doesn't exist
    os.makedirs('data/fer2013', exist_ok=True)
    
    # Check if kaggle is installed
    try:
        import kaggle
    except ImportError:
        print("Installing kaggle package...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])
        import kaggle
    
    # Download dataset
    print("\nDownloading from Kaggle...")
    try:
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files('msambare/fer2013', 
                                        path='data/fer2013',
                                        unzip=True)
        print("Dataset downloaded successfully!")
        return True
    except Exception as e:
        print(f"\nError downloading dataset: {str(e)}")
        print("\nTo download the dataset, you need to:")
        print("1. Create a Kaggle account at https://www.kaggle.com")
        print("2. Go to your account settings")
        print("3. Scroll to API section and click 'Create New API Token'")
        print("4. Move the downloaded 'kaggle.json' to ~/.kaggle/")
        print("5. Run: chmod 600 ~/.kaggle/kaggle.json")
        print("\nThen run this script again.")
        return False

def process_fer2013():
    """Process the FER2013 dataset into images."""
    print("Processing FER2013 dataset...")
    
    # Create directories
    base_dir = 'data/fer2013'
    emotions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
    
    for split in ['train', 'validation', 'test']:
        for emotion in emotions:
            os.makedirs(os.path.join(base_dir, split, emotion), exist_ok=True)
    
    # Process training images
    print("\nProcessing training images...")
    train_dir = os.path.join(base_dir, 'train')
    for emotion in emotions:
        emotion_dir = os.path.join(train_dir, emotion)
        if not os.path.exists(emotion_dir):
            os.makedirs(emotion_dir)
        
        # Move images to their respective emotion directories
        for img_file in os.listdir(train_dir):
            if img_file.startswith('Training_') and img_file.endswith('.jpg'):
                # Extract emotion from filename (assuming format Training_XXXXX.jpg)
                try:
                    img_path = os.path.join(train_dir, img_file)
                    img = cv2.imread(img_path)
                    if img is not None:
                        # Save to emotion directory
                        new_path = os.path.join(emotion_dir, img_file)
                        cv2.imwrite(new_path, img)
                        os.remove(img_path)  # Remove from original location
                except Exception as e:
                    print(f"Error processing image {img_file}: {str(e)}")
                    continue
    
    print("\nCounting images in each split:")
    total_images = 0
    for split in ['train', 'validation', 'test']:
        print(f"\n{split.capitalize()} set:")
        split_total = 0
        for emotion in emotions:
            path = os.path.join(base_dir, split, emotion)
            count = len([f for f in os.listdir(path) if f.endswith('.jpg')])
            print(f"{emotion}: {count} images")
            split_total += count
        print(f"Total {split}: {split_total} images")
        total_images += split_total
    
    print(f"\nTotal dataset size: {total_images} images")

if __name__ == "__main__":
    print("Starting dataset preparation...")
    
    # Clean up existing data
    if os.path.exists('data/fer2013'):
        print("Cleaning up existing dataset...")
        shutil.rmtree('data/fer2013')
    
    # Download dataset
    success = download_dataset()
    if not success:
        print("\nFailed to download dataset. Please follow the instructions above and try again.")
        exit(1)
    
    # Process the dataset
    process_fer2013()
    print("\nDataset is ready for training!") 