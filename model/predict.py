import cv2
import numpy as np
from tensorflow.keras.models import load_model
import joblib
import argparse
import os

def preprocess_face(face_img):
    # Resize to 48x48 and convert to grayscale
    face_img = cv2.resize(face_img, (48, 48))
    if len(face_img.shape) == 3:  # If image is BGR, convert to grayscale
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    # Normalize pixel values
    face_img = face_img.astype('float32') / 255.0
    # Reshape for model input
    face_img = np.expand_dims(face_img, axis=-1)
    face_img = np.expand_dims(face_img, axis=0)
    return face_img

def process_image(image_path, model, emotion_labels, face_cascade):
    # Read the image
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Could not read image at {image_path}")
        return None
    
    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    # If no faces detected
    if len(faces) == 0:
        print("No faces detected in the image.")
        return frame
    
    # Process each face
    for (x, y, w, h) in faces:
        # Extract face ROI
        face_roi = frame[y:y+h, x:x+w]
        
        # Preprocess face for prediction
        processed_face = preprocess_face(face_roi)
        
        # Predict emotion
        prediction = model.predict(processed_face)
        emotion_idx = np.argmax(prediction[0])
        emotion = emotion_labels[emotion_idx]
        confidence = prediction[0][emotion_idx] * 100
        
        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Display emotion and confidence
        text = f"{emotion}: {confidence:.1f}%"
        cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    return frame

def webcam_detection(model, emotion_labels, face_cascade):
    # Start video capture
    cap = cv2.VideoCapture(0)
    
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        # Process each face
        for (x, y, w, h) in faces:
            # Extract face ROI
            face_roi = frame[y:y+h, x:x+w]
            
            # Preprocess face for prediction
            processed_face = preprocess_face(face_roi)
            
            # Predict emotion
            prediction = model.predict(processed_face)
            emotion_idx = np.argmax(prediction[0])
            emotion = emotion_labels[emotion_idx]
            confidence = prediction[0][emotion_idx] * 100
            
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Display emotion and confidence
            text = f"{emotion}: {confidence:.1f}%"
            cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        # Display the frame
        cv2.imshow('Emotion Detection', frame)
        
        # Break loop on 'q' press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Emotion Detection from Face')
    parser.add_argument('--image', type=str, help='Path to input image file')
    parser.add_argument('--output', type=str, help='Path to save output image (optional)')
    args = parser.parse_args()

    if args.image and not os.path.exists(args.image):
        print(f"Error: Input image not found at path: {args.image}")
        print("Please provide the correct path to your image.")
        return

    # Create output directory if it doesn't exist
    if args.output:
        output_dir = os.path.dirname(args.output)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Created output directory: {output_dir}")

    # Load the trained model
    try:
        model = load_model('model/sentiment_model.h5')
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return

    try:
        # Load class indices
        class_indices = joblib.load('model/class_indices.joblib')
        # Reverse the dictionary to map indices to emotions
        emotion_labels = {v: k for k, v in class_indices.items()}
    except Exception as e:
        print(f"Error loading class indices: {str(e)}")
        return
    
    # Load face cascade classifier
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    if args.image:
        # Process single image
        print(f"Processing image: {args.image}")
        result_frame = process_image(args.image, model, emotion_labels, face_cascade)
        
        if result_frame is not None:
            try:
                # Save or display the result
                output_path = args.output if args.output else 'output.jpg'
                cv2.imwrite(output_path, result_frame)
                print(f"Result saved to: {os.path.abspath(output_path)}")
                
                # Show the result in a window if no output path was specified
                if not args.output:
                    cv2.imshow('Emotion Detection Result', result_frame)
                    print("Press any key to exit")
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
            except Exception as e:
                print(f"Error saving or displaying result: {str(e)}")
    else:
        # Run real-time webcam detection
        webcam_detection(model, emotion_labels, face_cascade)

if __name__ == "__main__":
    main() 