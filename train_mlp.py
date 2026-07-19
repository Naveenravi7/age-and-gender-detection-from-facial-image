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
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, accuracy_score
from kaggle.api.kaggle_api_extended import KaggleApi

# Configuration
IMG_SIZE = 128
MAX_SAMPLES = 15000  # Larger size for high accuracy
BATCH_SIZE = 64
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "utkface_data_mlp")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

print("1. Authenticating with Kaggle...")
api = KaggleApi()
api.authenticate()

print("2. Downloading UTKFace dataset...")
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

print("4. Parsing labels from filenames...")
image_paths = glob.glob(os.path.join(DATA_DIR, "**", "*.jpg"), recursive=True)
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
print(f"Total parsed images: {len(df)}")

work_df = df.sample(min(MAX_SAMPLES, len(df)), random_state=42).reset_index(drop=True)
print(f"Using {len(work_df)} images for training.")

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
    if (start // BATCH_SIZE) % 30 == 0:
        print(f"Processed {start + len(batch_paths)}/{len(paths)} images")

X = np.vstack(features_list)
y_age = np.array(ages)
y_gender = np.array(genders)

print("7. Splitting train and validation sets...")
X_train, X_val, y_age_train, y_age_val, y_gender_train, y_gender_val = train_test_split(
    X, y_age, y_gender, test_size=0.15, random_state=42, stratify=y_gender
)

print("8. Training Age Regressor (Neural Network MLP)...")
age_regressor = make_pipeline(
    StandardScaler(),
    MLPRegressor(
        hidden_layer_sizes=(256, 128),
        max_iter=1000,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=42
    ),
)
age_regressor.fit(X_train, y_age_train)
age_pred = age_regressor.predict(X_val)
mae = mean_absolute_error(y_age_val, age_pred)
print(f"Age Regressor - Validation MAE: {mae:.2f} years")

print("9. Training Gender Classifier (Neural Network MLP)...")
gender_classifier = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=(128, 64),
        max_iter=1000,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=42
    ),
)
gender_classifier.fit(X_train, y_gender_train)
gender_pred = gender_classifier.predict(X_val)
accuracy = accuracy_score(y_gender_val, gender_pred)
print(f"Gender Classifier - Validation Accuracy: {accuracy:.2%}")

print("10. Saving premium models bundle...")
bundle = {
    "age_regressor": age_regressor,
    "gender_classifier": gender_classifier,
}
bundle_path = os.path.join(MODEL_DIR, "agesense_models.pkl")
with open(bundle_path, "wb") as f:
    pickle.dump(bundle, f)

print(f"Bundle successfully saved to: {bundle_path}")

print("11. Cleaning up raw dataset...")
import shutil
shutil.rmtree(DATA_DIR)
print("Cleanup complete!")
