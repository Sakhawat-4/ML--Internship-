import os
import numpy as np
import pandas as pd # type: ignore
import matplotlib.pyplot as plt
import cv2
import urllib.request
import zipfile
from sklearn.model_selection import train_test_split # type: ignore
from sklearn.metrics import confusion_matrix, classification_report # type: ignore
import seaborn as sns # type: ignore
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout # type: ignore
from tensorflow.keras.optimizers import Adam # type: ignore
from tensorflow.keras.utils import to_categorical # type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore

## Dataset Download and Preparation
def download_and_extract_dataset():
    # Download from official GTSRB source
    url = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Training_Images.zip"
    data_dir = "traffic_sign_data"
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, "GTSRB.zip")
    
    print("Downloading dataset...")
    urllib.request.urlretrieve(url, zip_path)
    
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(data_dir)
    
    print("Dataset ready!")
    return os.path.join(data_dir, "GTSRB", "Final_Training", "Images")

# Download and get dataset path
dataset_path = download_and_extract_dataset()

## Data Loading and Preprocessing
def load_data(data_path, img_size=(32, 32)):
    images = []
    labels = []
    class_dirs = sorted(os.listdir(data_path))
    
    for class_dir in class_dirs:
        if not class_dir.startswith('000'):  # Skip non-class directories
            continue
            
        class_path = os.path.join(data_path, class_dir)
        annotation_file = os.path.join(class_path, f"GT-{class_dir}.csv")
        
        if not os.path.exists(annotation_file):
            continue
            
        annotations = pd.read_csv(annotation_file, sep=';')
        
        for _, row in annotations.iterrows():
            img_path = os.path.join(class_path, row['Filename'])
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB
            
            # Crop to ROI and resize
            x1, y1 = row['Roi.X1'], row['Roi.Y1']
            x2, y2 = row['Roi.X2'], row['Roi.Y2']
            img = img[y1:y2, x1:x2]
            img = cv2.resize(img, img_size)
            
            # Normalize
            img = img / 255.0
            
            images.append(img)
            labels.append(row['ClassId'])
    
    return np.array(images), np.array(labels)

print("Loading and preprocessing images...")
X, y = load_data(dataset_path)

# Visualize sample images
plt.figure(figsize=(12, 8))
for i in range(12):
    plt.subplot(3, 4, i+1)
    plt.imshow(X[i])
    plt.title(f"Class: {y[i]}")
    plt.axis('off')
plt.tight_layout()
plt.show()

## Data Splitting and Preparation
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Convert labels to one-hot encoding
num_classes = len(np.unique(y))
y_train = to_categorical(y_train, num_classes)
y_test = to_categorical(y_test, num_classes)

# Data augmentation
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=False,  # Traffic signs shouldn't be flipped
    fill_mode='nearest'
)
datagen.fit(X_train)

## CNN Model Architecture
def create_model(input_shape, num_classes):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

input_shape = X_train[0].shape
model = create_model(input_shape, num_classes)
model.summary()

## Model Training
print("Training model...")
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=32),
    epochs=20,
    validation_data=(X_test, y_test),
    verbose=1
)

## Evaluation
# Plot training history
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.show()

# Confusion matrix
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

# Classification report
print("\nClassification Report:")
print(classification_report(y_true, y_pred_classes))

# Save the model
model.save('traffic_sign_recognition.h5')
print("Model saved as 'traffic_sign_recognition.h5'")