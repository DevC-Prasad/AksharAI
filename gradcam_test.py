# # from PIL import Image
# # import tensorflow as tf
# # from utils.gradcam import generate_gradcam, get_last_conv_layer
# #
# # # Load full model (NOT TFLite)
# # model = tf.keras.models.load_model("C:\Users\ASUS\Downloads\aksharai_model.tflite")
# #
# # # Get last conv layer
# # last_layer = get_last_conv_layer(model)
# # print("Last Conv Layer:", last_layer)
# #
# # # Load image
# # img = Image.open("C:\Users\ASUS\Downloads\Samples Images\two.jpg")
# #
# # # Generate heatmap
# # heatmap_img = generate_gradcam(img, model, last_layer)
# #
# # # Save output
# # heatmap_img.save("g_test.png")
# #
# # print("Grad-CAM saved as g_test.png")
# # from PIL import Image
# # import tensorflow as tf
# # from utils.gradcam import generate_gradcam, get_last_conv_layer
# #
# # model = tf.keras.models.load_model("model/aksharai_finetuned_best.h5")
# #
# #
# # last_layer = get_last_conv_layer(model)
# # print("Last Conv Layer:", last_layer)
# #
# # img = Image.open("assets/sample_images/two.jpg")
# #
# # heatmap_img = generate_gradcam(img, model, last_layer)
# #
# # heatmap_img.save("g_test.png")
# #
# # print("Grad-CAM saved as g_test.png")
# import tensorflow as tf
# from PIL import Image
# from utils.gradcam import generate_gradcam, get_last_conv_layer
# import os
#
# # ── Load model ──────────────────────────────────────────────
# # Use .keras format — works with all Keras 3 versions
# MODEL_PATH = "model/AksharAi_final.keras"
#
# # Fallback: if .keras not available, try .h5 with compile=False
# if os.path.exists(MODEL_PATH):
#     model = tf.keras.models.load_model(MODEL_PATH)
#     print(f"Loaded: {MODEL_PATH}")
# else:
#     model = tf.keras.models.load_model(
#         "model/aksharai_finetuned_best.h5",
#         compile=False
#     )
#     print("Loaded: aksharai_finetuned_best.h5 (legacy fallback)")
#
# # Warm up — call model once so graph is built
# import numpy as np
# _ = model.predict(np.zeros((1, 224, 224, 3)), verbose=0)
# print("Model warmed up")
#
# # ── Find last conv layer ────────────────────────────────────
# last_layer = get_last_conv_layer(model)
# print(f"Last conv layer: {last_layer}")
#
# if last_layer is None:
#     print("ERROR: Could not find conv layer")
#     exit(1)
#
# # ── Test Grad-CAM ───────────────────────────────────────────
# test_image = "assets/sample_images/thha.jpg"   # change to any image you have
#
# if not os.path.exists(test_image):
#     # Use any jpg in sample_images
#     folder = "assets/sample_images"
#     files  = [f for f in os.listdir(folder) if f.endswith('.jpg')]
#     test_image = os.path.join(folder, files[0])
#     print(f"Using: {test_image}")
#
# img = Image.open(test_image)
# print(f"Image loaded: {img.size} mode={img.mode}")
#
# result = generate_gradcam(img, model, last_layer)
# result.save("gradcam_test_output.png")
#
# print(f"\nSUCCESS — Grad-CAM saved as gradcam_test_output.png")
# print(f"Output size: {result.size}")
import tensorflow as tf
from PIL import Image
from utils.gradcam import generate_gradcam, get_last_conv_layer

model = tf.keras.models.load_model("model/aksharai_final.keras")

last_layer = get_last_conv_layer(model)
print("Last conv layer:", last_layer)

img = Image.open("assets/sample_images/aa.jpg")

heatmap = generate_gradcam(img, model, last_layer)

heatmap.save("gradcam_output.png")

print("✅ Grad-CAM generated")