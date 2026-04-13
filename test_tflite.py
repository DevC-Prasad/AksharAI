import tensorflow as tf
import numpy as np
from PIL import Image

# Load TFLite
interpreter = tf.lite.Interpreter(model_path="model/aksharai_model_tf.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("✅ TFLite loaded")

# Load image
img = Image.open("assets/sample_images/chh.jpg").convert("RGB").resize((224,224))
arr = np.array(img, dtype=np.float32)/255.0
arr = np.expand_dims(arr, axis=0)

# Run inference
interpreter.set_tensor(input_details[0]['index'], arr)
interpreter.invoke()

output = interpreter.get_tensor(output_details[0]['index'])

print("Output shape:", output.shape)
print("Top class:", np.argmax(output))