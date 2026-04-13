# # from PIL import Image
# # from utils.predict import load_tflite_model, predict
# # import os
# #
# # # Paths (adjust if needed)
# # MODEL_PATH = r"C:\Users\ASUS\Downloads\aksharai_model.tflite"
# # LABELS_PATH = r"C:\Users\ASUS\Downloads\modi_labels.json"
# # IDX_PATH = r"C:\Users\ASUS\Downloads\idx_to_class.json"
# #
# # # Load model
# # print("Loading model...")
# # interpreter, modi_labels, idx_to_class = load_tflite_model(
# #     MODEL_PATH, LABELS_PATH, IDX_PATH
# # )
# #
# # # Load test image
# # img_path = r"C:\Users\ASUS\Downloads\Samples Images\two.jpg"   # change to any image
# # image = Image.open(img_path)
# #
# # # Predict
# # print("Running prediction...")
# # results = predict(image, interpreter, modi_labels, idx_to_class)
# #
# # # Print results nicely
# # print("\nTop Predictions:\n")
# # for r in results:
# #     print(f"Class: {r['class_name']}")
# #     print(f"Confidence: {r['confidence_pct']}")
# #     print(f"Devanagari: {r['devanagari']}")
# #     print(f"Pronunciation: {r['pronunciation']}")
# #     print(f"Example: {r['example_word']}")
# #     print("-" * 30)
#
from PIL import Image
from utils.predict import load_tflite_model, predict

MODEL_PATH = "model/aksharai_model_tf.tflite"
LABELS_PATH = "data/modi_labels.json"
IDX_PATH = "data/idx_to_class.json"

print("Loading model...")
interpreter, modi_labels, idx_to_class = load_tflite_model(
    MODEL_PATH, LABELS_PATH, IDX_PATH
)

img_path = "assets/sample_images/tha.jpg"
image = Image.open(img_path)

print("Running prediction...")
results = predict(image, interpreter, modi_labels, idx_to_class)

print("\nTop Predictions:\n")
for r in results:
    print(f"Class: {r['class_name']}")
    print(f"Confidence: {r['confidence_pct']}")
    print(f"Devanagari: {r['devanagari']}")
    print(f"Pronunciation: {r['pronunciation']}")
    print(f"Example: {r['example_word']}")
    print("-" * 30)

# import tensorflow as tf
# from PIL import Image
# import numpy as np
#
# # Load model
# model = tf.keras.models.load_model("model/aksharai_final.keras")
#
# print("✅ Model loaded")
#
# # Load test image
# img = Image.open("assets/sample_images/tha.jpg").convert("RGB").resize((224,224))
# arr = np.array(img)/255.0
# arr = np.expand_dims(arr, axis=0)
#
# # Predict
# pred = model.predict(arr)
#
# print("Prediction shape:", pred.shape)
# print("Top class index:", pred.argmax())