import os
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
ONNX_PATH = os.path.join(MODEL_DIR, "mobilenetv2_features.onnx")

os.makedirs(MODEL_DIR, exist_ok=True)

print("1. Loading MobileNetV2 feature extractor...")
feature_extractor = MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,
    weights="imagenet",
    pooling="avg",
)

print("2. Installing tf2onnx to convert the model...")
import subprocess
subprocess.check_call(["pip", "install", "tf2onnx"])

import tf2onnx

print("3. Converting MobileNetV2 to ONNX format...")
spec = (tf.TensorSpec((None, 128, 128, 3), tf.float32, name="input"),)
model_proto, _ = tf2onnx.convert.from_keras(feature_extractor, input_signature=spec, output_path=ONNX_PATH)

print(f"ONNX model saved successfully to: {ONNX_PATH}")
