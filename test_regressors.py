import os
import zipfile
import glob
import numpy as np
import cv2
import pandas as pd
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error
from kaggle.api.kaggle_api_extended import KaggleApi

# Configuration
IMG_SIZE = 128
MAX_SAMPLES = 3000
BATCH_SIZE = 64
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "utkface_data_test")

os.makedirs(DATA_DIR, exist_ok=True)

print("1. Downloading dataset...")
api = KaggleApi()
api.authenticate()
api.dataset_download_files("jangedoo/utkface-new", path=DATA_DIR, unzip=False)

print("2. Extracting dataset zip...")
for f in os.listdir(DATA_DIR):
    if f.endswith(".zip"):
        zip_path = os.path.join(DATA_DIR, f)
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(DATA_DIR)

print("3. Parsing labels...")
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
work_df = df.sample(min(MAX_SAMPLES, len(df)), random_state=42).reset_index(drop=True)

print("4. Extracting features...")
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

paths = work_df["path"].tolist()
ages = work_df["age"].tolist()

features_list = []
for start in range(0, len(paths), BATCH_SIZE):
    batch_paths = paths[start:start + BATCH_SIZE]
    batch_imgs = np.stack([load_and_preprocess(p) for p in batch_paths])
    batch_imgs = preprocess_input(batch_imgs)
    batch_features = feature_extractor.predict(batch_imgs, verbose=0)
    features_list.append(batch_features)

X = np.vstack(features_list)
y = np.array(ages)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n--- Model Evaluation Results ---")

# 1. Ridge Regression
ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
ridge.fit(X_train, y_train)
print(f"Ridge Regressor MAE: {mean_absolute_error(y_val, ridge.predict(X_val)):.2f} years")

# 2. SVR (RBF Kernel)
svr = make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=0.2))
svr.fit(X_train, y_train)
print(f"SVR (RBF) MAE: {mean_absolute_error(y_val, svr.predict(X_val)):.2f} years")

# 3. MLP (Multi-Layer Perceptron)
mlp = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42))
mlp.fit(X_train, y_train)
print(f"MLP Regressor MAE: {mean_absolute_error(y_val, mlp.predict(X_val)):.2f} years")

# 4. Random Forest
rf = make_pipeline(StandardScaler(), RandomForestRegressor(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42))
rf.fit(X_train, y_train)
print(f"Random Forest MAE: {mean_absolute_error(y_val, rf.predict(X_val)):.2f} years")

print("Cleaning up...")
import shutil
shutil.rmtree(DATA_DIR)
