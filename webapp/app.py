import sys
import os
# Suppress TensorFlow and CUDA warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress all TensorFlow logs
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Force CPU usage
os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices=false'  # Disable XLA
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'  # Use async GPU allocator
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
import joblib
from utils.preprocessing import detect_face, preprocess_image, get_emotion_label, get_emotion_emoji
import time
from utils.mongo_auth import signup_user, login_user
from model.train import AttentionModule  # Import custom layer

# Configure TensorFlow to use CPU
tf.config.set_visible_devices([], 'GPU')
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

# Set page config
st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="😊",
    layout="wide"
)

def show_signup():
    st.subheader("Sign Up")
    username = st.text_input("Username", key="signup_user")
    password = st.text_input("Password", type="password", key="signup_pass")
    if st.button("Sign Up"):
        if username and password:
            success, msg = signup_user(username, password)
            if success:
                st.success(msg)
            else:
                st.error(msg)
        else:
            st.warning("Please enter both username and password.")

def show_login():
    st.subheader("Login")
    username = st.text_input("Username", key="login_user")
    password = st.text_input("Password", type="password", key="login_pass")
    if st.button("Login"):
        if username and password:
            success, msg = login_user(username, password)
            if success:
                st.session_state["authenticated"] = True
                st.session_state["username"] = username
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)
        else:
            st.warning("Please enter both username and password.")

# Load model and class indices
@st.cache_resource
def load_model():
    try:
        model_path = 'sentiment_model.keras'
        if not os.path.exists(model_path):
            raise FileNotFoundError('No trained model file found. Please train the model first.')
        
        # Load the model using TensorFlow's Keras
        model = keras.models.load_model(
            model_path,
            compile=False
        )
        
        # Load class indices
        class_indices = joblib.load('class_indices.joblib')
        return model, class_indices
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.stop()

def try_open_camera():
    # Try multiple camera indices
    for idx in range(3):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            return cap
        cap.release()
    return None

def main():
    st.title("🎭 Sentiment Analyzer")
    st.write("Upload an image or use your webcam to analyze facial emotions!")

    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    menu = ["Login", "Sign Up"]
    if not st.session_state["authenticated"]:
        choice = st.sidebar.selectbox("Menu", menu)
        if choice == "Login":
            show_login()
        else:
            show_signup()
        return
    else:
        st.sidebar.success(f"Logged in as {st.session_state['username']}")
        if st.sidebar.button("Logout"):
            st.session_state["authenticated"] = False
            st.session_state["username"] = ""
            st.rerun()

    # Sidebar for input method
    st.sidebar.title("Options")
    input_method = st.sidebar.radio(
        "Choose input method:",
        ["Upload Image", "Webcam"]
    )

    # Load model
    try:
        model, class_indices = load_model()
    except Exception as e:
        st.error(f"Model not found or failed to load: {e}\nPlease train the model first using train.py and ensure the model file is in the 'model/' directory.")
        return

    if input_method == "Upload Image":
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            image = np.array(image)
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            if min(image.shape[0], image.shape[1]) <= 64:
                face = image
            else:
                face = detect_face(image)
            if face is not None:
                processed_image = preprocess_image(face)
                prediction = model.predict(processed_image, verbose=0)
                emotion_idx = np.argmax(prediction)
                confidence = prediction[0][emotion_idx]
                emotion_label = get_emotion_label(emotion_idx)
                emotion_emoji = get_emotion_emoji(emotion_idx)
                st.image(face, caption="Detected Face", use_column_width=True)
                st.markdown(f"## The given face is: <span style='color:#0099ff'>{emotion_label} {emotion_emoji}</span>", unsafe_allow_html=True)
                st.write(f"Confidence: {confidence:.2%}")
            else:
                st.error("No face detected in the image. Please try another image.")
    else:  # Webcam
        st.write("Click the button below to start webcam")
        if "webcam_active" not in st.session_state:
            st.session_state.webcam_active = False
        if "webcam_result" not in st.session_state:
            st.session_state.webcam_result = None
        if "webcam_confidence" not in st.session_state:
            st.session_state.webcam_confidence = None
        if "webcam_progress" not in st.session_state:
            st.session_state.webcam_progress = 0
        if not st.session_state.webcam_active:
            if st.button("Start Webcam"):
                st.session_state.webcam_active = True
                st.session_state.webcam_result = None
                st.session_state.webcam_confidence = None
                st.session_state.webcam_progress = 0
        if st.session_state.webcam_active:
            cap = try_open_camera()
            if cap is None:
                st.error("Could not open any webcam. Please check your camera connection or permissions. You can still use the Upload Image feature.")
                st.session_state.webcam_active = False
                return
            frame_placeholder = st.empty()
            result_placeholder = st.empty()
            progress_bar = st.progress(0)
            predictions = []
            confidences = []
            start_time = time.time()
            duration = 5  # seconds
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    result_placeholder.warning("No frame captured from webcam.")
                    continue
                face = detect_face(frame)
                if face is not None:
                    processed_image = preprocess_image(face)
                    prediction = model.predict(processed_image, verbose=0)
                    emotion_idx = np.argmax(prediction)
                    confidence = prediction[0][emotion_idx]
                    predictions.append(emotion_idx)
                    confidences.append(confidence)
                frame_placeholder.image(frame, channels="BGR")
                elapsed = time.time() - start_time
                progress = min(int((elapsed / duration) * 100), 100)
                progress_bar.progress(progress)
                if elapsed > duration:
                    break
            cap.release()
            st.session_state.webcam_active = False
            if predictions:
                from collections import Counter
                most_common_idx, count = Counter(predictions).most_common(1)[0]
                avg_confidence = np.mean([c for i, c in zip(predictions, confidences) if i == most_common_idx])
                emotion_label = get_emotion_label(most_common_idx)
                emotion_emoji = get_emotion_emoji(most_common_idx)
                st.session_state.webcam_result = f"## Your image is: <span style='color:#0099ff'>{emotion_label} {emotion_emoji}</span>"
                st.session_state.webcam_confidence = f"Confidence: {avg_confidence:.2%}"
            else:
                st.session_state.webcam_result = None
                st.session_state.webcam_confidence = None
                result_placeholder.warning("No face detected during the 5 seconds. Please try again.")
        if st.session_state.webcam_result:
            st.markdown(st.session_state.webcam_result, unsafe_allow_html=True)
            st.write(st.session_state.webcam_confidence)
            if st.button("Restart Webcam"):
                st.session_state.webcam_active = True
                st.session_state.webcam_result = None
                st.session_state.webcam_confidence = None
                st.session_state.webcam_progress = 0

if __name__ == "__main__":
    main()
