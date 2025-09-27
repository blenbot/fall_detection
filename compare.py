import numpy as np
import tensorflow as tf

KERAS_MODEL_PATH = "fall_detection_cnn_model.h5"
TFLITE_PATH = "fall_detection_model.tflite"
REP_FEATURES = "X_cnn_features.npy"
REP_LABELS = "y_cnn_labels.npy"

X = np.load(REP_FEATURES)
y = np.load(REP_LABELS)
sample = X[0:1].astype(np.float32)

keras_model = tf.keras.models.load_model(KERAS_MODEL_PATH)
keras_pred = keras_model.predict(sample)[0][0]
print("Keras prediction:", float(keras_pred))

interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

try:
    interpreter.resize_tensor_input(input_details[0]['index'], sample.shape)
except Exception:
    pass
interpreter.allocate_tensors()

# If input is quantized this script will raise — but your minimal conversion is float32
if input_details[0]['dtype'] != sample.dtype:
    sample_to_feed = sample.astype(input_details[0]['dtype'])
else:
    sample_to_feed = sample

interpreter.set_tensor(input_details[0]['index'], sample_to_feed)
interpreter.invoke()
tflite_output = interpreter.get_tensor(output_details[0]['index'])
print("TFLite prediction:", float(tflite_output.flatten()[0]))

print("Absolute difference:", abs(float(keras_pred) - float(tflite_output.flatten()[0])))
