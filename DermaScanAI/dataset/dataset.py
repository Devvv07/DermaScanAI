# ============================================
# CONFIG — EDIT THESE TWO LINES FOR YOUR SYSTEM
# ============================================
CSV_PATH = r"C:\Users\ASUS\OneDrive\Desktop\DermaScan AI\HAM10000_metadata.csv"      # <-- your metadata CSV
IMAGE_DIR = r"C:\path\to\HAM10000_images_all"        # <-- folder containing ALL images (merge part_1 + part_2 into one folder, or use the code below to search both)

IMAGE_SIZE = 64   # resize all images to 64x64 (keeps classical ML fast)
import os
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)
# Load metadata
df = pd.read_csv(CSV_PATH)
print(df.head())
print(df['dx'].value_counts())   # class distribution (HAM10000 is imbalanced!)

# Build full image path column
df['image_path'] = df['image_id'].apply(lambda x: find_image_path(x))
df = df[df['image_path'].notna()].reset_index(drop=True)  # drop rows with missing images

print(f"Total usable images: {len(df)}")

# Function to load + resize + normalize an image
def load_image(path, size=IMAGE_SIZE):
    img = cv2.imread(path)                      # reads as BGR
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # convert to RGB
    img = cv2.resize(img, (size, size))          # resize to fixed size
    img = img / 255.0                            # normalize pixel values to [0,1]
    return img

# Load all images into a numpy array (this can take a while depending on dataset size)
X_images = np.array([load_image(p) for p in df['image_path']])
y_labels = df['dx'].values

print("Image data shape:", X_images.shape)  # (num_samples, 64, 64, 3)
le = LabelEncoder()
y_encoded = le.fit_transform(y_labels)   # converts dx strings -> integers 0-6
print(dict(zip(le.classes_, range(len(le.classes_)))))
# e.g. {'akiec':0, 'bcc':1, 'bkl':2, 'df':3, 'mel':4, 'nv':5, 'vasc':6}
# Flatten each image: 64x64x3 -> 12288-length vector
X_flat = X_images.reshape(X_images.shape[0], -1)

# Standardize features (mean 0, std 1) — important for SVM, KNN, Logistic Regression
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_flat)

# Reduce dimensions with PCA (keep 95% of variance)
pca = PCA(n_components=0.95, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print("Reduced feature shape:", X_pca.shape)
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print("Train:", X_train.shape, "Test:", X_test.shape)
