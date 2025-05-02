from setuptools import setup, find_packages

setup(
    name="sentiment_analyzer",
    version="0.1",
    packages=find_packages(),
    install_requires=[
        'numpy>=1.26.0',
        'opencv-python>=4.8.0',
        'tensorflow>=2.15.0',
        'streamlit>=1.27.0',
        'scikit-learn>=1.3.0',
        'pillow>=10.0.0',
        'mtcnn>=0.1.1',
        'joblib>=1.3.1',
    ],
) 