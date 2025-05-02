# Emotion Detection Application

A deep learning-based application that detects emotions from facial expressions using Convolutional Neural Networks (CNN).

## Features

- Real-time emotion detection from images
- Web interface using Streamlit
- Support for image upload and webcam capture
- Seven emotion classes: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise
- High accuracy using CNN with attention mechanisms

## Project Structure

```
.
├── data/                    # Dataset directory
│   └── fer2013/            # FER2013 dataset
│       ├── train/          # Training images
│       └── test/           # Test images
├── model/                  # Model-related code
│   ├── train.py           # Training script
│   ├── prepare_data.py    # Data preparation
│   └── predict.py         # CLI prediction script
├── utils/                  # Utility functions
│   └── preprocessing.py   # Image preprocessing
├── webapp/                 # Web application
│   └── app.py             # Streamlit web app
├── sentiment_model.keras   # Trained model (in root)
├── class_indices.joblib    # Class mapping (in root)
├── requirements.txt        # Python dependencies
└── setup.py               # Installation script
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd emotion-detection
```

2. Create and activate a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

1. Ensure your dataset is in the correct structure:
```
data/fer2013/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/
```

2. Run the training script:
```bash
python model/train.py
```

The trained model will be saved as `sentiment_model.keras` in the root directory, and class indices will be saved as `class_indices.joblib`.

### Web Application

1. Start the Streamlit app:
```bash
streamlit run webapp/app.py
```

2. Open your browser and navigate to the provided URL (usually http://localhost:8501)

3. Use the web interface to:
   - Upload images
   - Use webcam for real-time detection
   - View emotion predictions

### Command Line Prediction

For command-line predictions:
```bash
python model/predict.py --image path/to/image.jpg
```

## Model Architecture

The model uses a CNN with:
- Attention mechanisms for focusing on important facial features
- Residual blocks for better gradient flow
- AdamW optimizer with weight decay
- Data augmentation for better generalization

## Dependencies

- TensorFlow 2.19.0
- Keras 3.5.0
- NumPy 1.26.4
- OpenCV
- scikit-learn
- MTCNN
- Streamlit
- Other dependencies listed in requirements.txt

## Workflow

1. Data Preparation:
   - Images are organized into emotion classes
   - Preprocessed (resize, grayscale, normalize)

2. Model Training:
   - CNN model is trained on preprocessed images
   - Model is saved as sentiment_model.keras
   - Class indices are saved as class_indices.joblib

3. Prediction:
   - Web app or CLI loads the trained model
   - New images are preprocessed
   - Model predicts emotions
   - Results are displayed

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details. 