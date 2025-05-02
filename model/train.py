import sys
import os
# Suppress TensorFlow and CUDA warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress all TensorFlow logs
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Force CPU usage
os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices=false'  # Disable XLA
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'  # Use async GPU allocator
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, BatchNormalization, Activation, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import AdamW
import matplotlib.pyplot as plt
import joblib
from utils.preprocessing import preprocess_image
import pymongo
import bcrypt
import math

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = "sentiment_app"
COLLECTION_NAME = "users"

client = pymongo.MongoClient(MONGO_URI)
db = client[DB_NAME]
users = db[COLLECTION_NAME]

def signup_user(username, password):
    if users.find_one({"username": username}):
        return False, "Username already exists."
    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt())
    users.insert_one({"username": username, "password": hashed})
    return True, "Signup successful!"

def login_user(username, password):
    user = users.find_one({"username": username})
    if not user:
        return False, "User not found."
    if bcrypt.checkpw(password.encode(), user["password"]):
        return True, "Login successful!"
    else:
        return False, "Incorrect password."

class AttentionModule(keras.layers.Layer):
    def __init__(self, **kwargs):
        super(AttentionModule, self).__init__(**kwargs)
        
    def build(self, input_shape):
        self.conv = Conv2D(1, (7, 7), padding='same', activation='sigmoid')
        super(AttentionModule, self).build(input_shape)
    
    def call(self, x):
        # Spatial attention
        avg_pool = keras.layers.Lambda(lambda x: keras.backend.mean(x, axis=3, keepdims=True))(x)
        max_pool = keras.layers.Lambda(lambda x: keras.backend.max(x, axis=3, keepdims=True))(x)
        concat = Concatenate()([avg_pool, max_pool])
        attention = self.conv(concat)
        return Multiply()([x, attention])
    
    def compute_output_shape(self, input_shape):
        return input_shape

def residual_block(x, filters, kernel_size=3):
    shortcut = x
    
    x = Conv2D(filters, kernel_size, padding='same', kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    
    x = Conv2D(filters, kernel_size, padding='same', kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = BatchNormalization()(x)
    
    if shortcut.shape[-1] != filters:
        shortcut = Conv2D(filters, 1, padding='same')(shortcut)
        shortcut = BatchNormalization()(shortcut)
    
    x = Add()([x, shortcut])
    x = Activation('relu')(x)
    return x

def create_model(input_shape=(48, 48, 1), num_classes=7):
    """Create a simple CNN model for emotion detection."""
    model = Sequential([
        # First Conv Block
        Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2, 2)),
        
        # Second Conv Block
        Conv2D(64, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2, 2)),
        
        # Third Conv Block
        Conv2D(128, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2, 2)),
        
        # Dense layers
        Flatten(),
        Dense(512, kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.5),
        
        # Output layer
        Dense(num_classes, activation='softmax')
    ])
    
    # Compile model
    optimizer = AdamW(
        learning_rate=1e-3,
        weight_decay=1e-4
    )
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def plot_training_history(history, save_path='training_history.png'):
    plt.figure(figsize=(12, 4))
    
    # Plot training & validation accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    # Plot training & validation loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def compute_class_weights(train_dir):
    """Compute class weights for imbalanced dataset."""
    total_samples = 0
    class_counts = {}
    
    for class_name in os.listdir(train_dir):
        class_dir = os.path.join(train_dir, class_name)
        if os.path.isdir(class_dir):
            count = len([f for f in os.listdir(class_dir) if os.path.isfile(os.path.join(class_dir, f))])
            class_counts[class_name] = count
            total_samples += count
    
    class_weights = {}
    max_count = max(class_counts.values())
    
    for class_name, count in class_counts.items():
        class_weights[class_name] = max_count / count if count > 0 else 1.0
    
    return class_weights

class MixupGenerator:
    def __init__(self, generator, alpha=0.2, class_weights=None):
        self.generator = generator
        self.alpha = alpha
        self.class_weights = class_weights
        self.class_indices = generator.class_indices
        self.num_classes = len(self.class_indices)
    
    def flow(self):
        while True:
            x_batch, y_batch = next(self.generator)
            
            if self.alpha > 0:
                lam = np.random.beta(self.alpha, self.alpha)
                batch_size = x_batch.shape[0]
                index = np.random.permutation(batch_size)
                
                mixed_x = lam * x_batch + (1 - lam) * x_batch[index]
                mixed_y = lam * y_batch + (1 - lam) * y_batch[index]
                
                # Apply class weights if provided
                if self.class_weights is not None:
                    sample_weights = np.zeros(batch_size)
                    for i in range(batch_size):
                        # Get the dominant class for each sample
                        class_idx = np.argmax(y_batch[i])
                        class_name = list(self.class_indices.keys())[list(self.class_indices.values()).index(class_idx)]
                        sample_weights[i] = self.class_weights[class_name]
                    
                    yield mixed_x, mixed_y, sample_weights
                else:
                    yield mixed_x, mixed_y
            else:
                if self.class_weights is not None:
                    batch_size = x_batch.shape[0]
                    sample_weights = np.zeros(batch_size)
                    for i in range(batch_size):
                        class_idx = np.argmax(y_batch[i])
                        class_name = list(self.class_indices.keys())[list(self.class_indices.values()).index(class_idx)]
                        sample_weights[i] = self.class_weights[class_name]
                    
                    yield x_batch, y_batch, sample_weights
                else:
                    yield x_batch, y_batch

# Configure TensorFlow to use CPU
tf.config.set_visible_devices([], 'GPU')
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

def step_decay_schedule(initial_lr=1e-3, decay_factor=0.75, step_size=10):
    def schedule(epoch):
        return initial_lr * (decay_factor ** np.floor(epoch/step_size))
    return schedule

def train_model():
    """Train the emotion detection model."""
    # Configure GPU/CPU before training
    print("Forcing CPU usage for training")
    tf.config.set_visible_devices([], 'GPU')
    
    # Data directories
    train_dir = 'data/fer2013/train'
    test_dir = 'data/fer2013/test'
    
    # Create data generators with minimal augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2
    )
    
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Load and augment training data
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(48, 48),
        color_mode='grayscale',
        batch_size=16,
        class_mode='categorical',
        subset='training'
    )
    
    validation_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(48, 48),
        color_mode='grayscale',
        batch_size=16,
        class_mode='categorical',
        subset='validation'
    )
    
    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(48, 48),
        color_mode='grayscale',
        batch_size=16,
        class_mode='categorical',
        shuffle=False
    )
    
    # Create model
    model = create_model()
    
    # Create callbacks
    checkpoint = ModelCheckpoint(
        'sentiment_model.keras',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stopping = EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
    
    # Train model
    history = model.fit(
        train_generator,
        epochs=50,
        validation_data=validation_generator,
        callbacks=[checkpoint, early_stopping, reduce_lr]
    )
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.close()
    
    # Save class indices
    joblib.dump(train_generator.class_indices, 'class_indices.joblib')
    
    # Evaluate on test set
    test_loss, test_accuracy = model.evaluate(test_generator)
    print(f"\nTest accuracy: {test_accuracy:.4f}")
    
    return model, history

if __name__ == "__main__":
    # Create necessary directories
    os.makedirs('model', exist_ok=True)
    
    # Train the model
    print("Starting emotion detection model training...")
    model, history = train_model()
    print("Training completed!") 