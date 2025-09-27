import tensorflow as tf
import os

KERAS_MODEL_PATH = "fall_detection_cnn_model.h5"
TFLITE_OUTPUT_PATH = "fall_detection_model.tflite"

model = tf.keras.models.load_model(KERAS_MODEL_PATH)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open(TFLITE_OUTPUT_PATH, "wb") as f:
    f.write(tflite_model)

size_kb = os.path.getsize(TFLITE_OUTPUT_PATH) / 1024.0
print(f"Conversion complete — saved to: {TFLITE_OUTPUT_PATH} ({size_kb:.2f} KB)")
