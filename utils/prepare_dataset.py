import os
import pandas as pd
import numpy as np
from PIL import Image
import requests
import zipfile
from tqdm import tqdm

def download_fer2013():
    """
    Download FER2013 dataset from Kaggle
    Note: You need to have a Kaggle account and API token set up
    """
    print("Please download the FER2013 dataset from Kaggle manually:")
    print("1. Go to https://www.kaggle.com/datasets/msambare/fer2013")
    print("2. Download the dataset")
    print("3. Extract the contents to the data/fer2013 directory")
    print("\nAlternatively, you can use sample images for testing:")
    print("1. Create directories for each emotion in data/fer2013/")
    print("2. Add some face images in each directory")
    
    # Create necessary directories
    emotions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
    for emotion in emotions:
        os.makedirs(f'data/fer2013/{emotion}', exist_ok=True)

def prepare_sample_dataset():
    """
    Create a small sample dataset for testing
    """
    print("Creating sample dataset structure...")
    emotions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
    
    # Create directories
    for emotion in emotions:
        os.makedirs(f'data/fer2013/{emotion}', exist_ok=True)
    
    print("\nDataset structure created!")
    print("\nPlease add some face images to the following directories:")
    for emotion in emotions:
        print(f"- data/fer2013/{emotion}/")
    print("\nThe images should be:")
    print("1. Face images showing the corresponding emotion")
    print("2. In jpg or png format")
    print("3. Preferably in grayscale")
    print("4. At least a few images per emotion for testing")

if __name__ == "__main__":
    # Create base directories
    os.makedirs('data/fer2013', exist_ok=True)
    
    # Prepare the dataset
    prepare_sample_dataset() 