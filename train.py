import os
import zipfile
import glob
import pickle
import numpy as np
import cv2
import pandas as pd
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from kaggle.api.kaggle_api_extended import KaggleApi

# Configuration
IMG_SIZE = 128
MAX_SAMPLES = 4000  # Reasonable size for quick and accurate CPU training
BATCH_SIZE = 64
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "utkface_data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

print("1. Authenticating with Kaggle...")
api = KaggleApi()
api.authenticate()

print("2. Downloading UTKFace dataset (might take a minute)...")
api.dataset_download_files(
    "jangedoo/utkface-new",
    path=DATA_DIR,
    unzip=False,
)

print("3. Extracting dataset zip...")
for f in os.listdir(DATA_DIR):
    if f.endswith(".zip"):
        zip_path = os.path.join(DATA_DIR, f)
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(DATA_DIR)
        print(f"Extracted {f}")

print("4. Parsing labels from filenames...")
# The dataset has subfolders or flat structure, let's find all jpgs recursively
image_paths = glob.glob(os.path.join(DATA_DIR, "**", "*.jpg"), recursive=True)
print(f"Total images found: {len(image_paths)}")
if len(image_paths) == 0:
    raise RuntimeError("No images found! Check download or extraction.")

records = []
for path in image_paths:
    fname = os.path.basename(path)
    parts = fname.split("_")
    if len(parts) < 2:
        continue
    try:
        age = int(parts[0])
        gender = int(parts[1])
        if gender not in (0, 1):
            continue
        records.append({"path": path, "age": age, "gender": gender})
    except ValueError:
        continue

df = pd.DataFrame(records)
print(f"Successfully parsed {len(df)} images.")

# Sample subset to speed up training
work_df = df.sample(min(MAX_SAMPLES, len(df)), random_state=42).reset_index(drop=True)
print(f"Using a subset of {len(work_df)} images for training.")

print("5. Initializing MobileNetV2 Feature Extractor...")
feature_extractor = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
    pooling="avg",
)

def load_and_preprocess(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)).astype("float32")
    return img

print("6. Extracting features from images...")
paths = work_df["path"].tolist()
ages = work_df["age"].tolist()
genders = work_df["gender"].tolist()

features_list = []
for start in range(0, len(paths), BATCH_SIZE):
    batch_paths = paths[start:start + BATCH_SIZE]
    batch_imgs = np.stack([load_and_preprocess(p) for p in batch_paths])
    batch_imgs = preprocess_input(batch_imgs)
    batch_features = feature_extractor.predict(batch_imgs, verbose=0)
    features_list.append(batch_features)
    if (start // BATCH_SIZE) % 10 == 0:
        print(f"Processed {start + len(batch_paths)}/{len(paths)} images")

X = np.vstack(features_list)
y_age = np.array(ages)
y_gender = np.array(genders)

print(f"Feature matrix shape: {X.shape}")

print("7. Splitting train and validation sets...")
X_train, X_val, y_age_train, y_age_val, y_gender_train, y_gender_val = train_test_split(
    X, y_age, y_gender, test_size=0.15, random_state=42, stratify=y_gender
)

print("8. Training Age Regressor (Random Forest)...")
age_regressor = make_pipeline(
    StandardScaler(),
    RandomForestRegressor(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42),
)
age_regressor.fit(X_train, y_age_train)

from sklearn.metrics import mean_absolute_error
age_pred = age_regressor.predict(X_val)
print(f"Validation MAE: {mean_absolute_error(y_age_val, age_pred):.2f} years")

print("9. Training Gender Classifier (Logistic Regression)...")
gender_classifier = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, C=1.0),
)
gender_classifier.fit(X_train, y_gender_train)

from sklearn.metrics import accuracy_score
gender_pred = gender_classifier.predict(X_val)
print(f"Validation Accuracy: {accuracy_score(y_gender_val, gender_pred):.2%}")

print("10. Saving models bundle...")
bundle = {
    "age_regressor": age_regressor,
    "gender_classifier": gender_classifier,
}
bundle_path = os.path.join(MODEL_DIR, "agesense_models.pkl")
with open(bundle_path, "wb") as f:
    pickle.dump(bundle, f)

print(f"Bundle successfully saved to: {bundle_path}")

print("11. Cleaning up raw dataset to save disk space...")
import shutil
shutil.rmtree(DATA_DIR)
print("Cleanup complete. Ready to run Streamlit app!")
