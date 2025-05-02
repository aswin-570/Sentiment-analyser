import cv2
import numpy as np
from mtcnn import MTCNN
from tensorflow.keras.preprocessing.image import img_to_array
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress INFO and WARNING logs

def detect_face(image):
    """
    Detect face in an image using MTCNN
    Returns the face region if found, None otherwise
    """
    # Defensive checks
    if image is None or not isinstance(image, np.ndarray):
        return None
    if image.ndim != 3 or image.shape[2] != 3:
        return None
    detector = MTCNN()
    faces = detector.detect_faces(image)
    
    if not faces:
        return None
    
    # Get the first face
    face = faces[0]
    x, y, w, h = face['box']
    
    # Add padding
    padding = 20
    x = max(0, x - padding)
    y = max(0, y - padding)
    w = min(image.shape[1] - x, w + 2 * padding)
    h = min(image.shape[0] - y, h + 2 * padding)
    
    return image[y:y+h, x:x+w]

def preprocess_image(image, target_size=(48, 48)):
    """
    Preprocess image for model input
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Resize image
    image = cv2.resize(image, target_size)
    
    # Normalize pixel values
    image = image.astype('float32') / 255.0
    
    # Add channel dimension
    image = np.expand_dims(image, axis=-1)
    
    # Add batch dimension
    image = np.expand_dims(image, axis=0)
    
    return image

def get_emotion_label(emotion_idx):
    """
    Convert emotion index to human-readable label
    """
    emotion_labels = {
        0: 'Angry',
        1: 'Disgust',
        2: 'Fear',
        3: 'Happy',
        4: 'Sad',
        5: 'Surprise',
        6: 'Neutral'
    }
    return emotion_labels.get(emotion_idx, 'Unknown')

def get_emotion_emoji(emotion_idx):
    """
    Get emoji for the emotion
    """
    emotion_emojis = {
        0: '😠',  # Angry
        1: '🤢',  # Disgust
        2: '😨',  # Fear
        3: '😊',  # Happy
        4: '😢',  # Sad
        5: '😲',  # Surprise
        6: '😐'   # Neutral
    }
    return emotion_emojis.get(emotion_idx, '❓') 