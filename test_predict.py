import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing import image

#load the model
MODEL_PATH = "car_view_classifier.tflite"
IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.60

CLASSES = [
   "front",
    "frontleft",
    "frontright",
    "rear",
    "rearleft",
    "rearright",
    "unknown"
]

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# prediction function
def predict(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0).astype("float32")

    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]['index'])

    pred_idx = np.argmax(preds)
    confidence = float(np.max(preds))

    if confidence < CONFIDENCE_THRESHOLD:
        return "unknown", confidence
    else:
        return CLASSES[pred_idx], confidence


if __name__ == "__main__":

 
    if len(sys.argv) == 2 and os.path.isfile(sys.argv[1]):

        img_path = sys.argv[1]
        pred_class, confidence = predict(img_path)

        print("===================================")
        print(f" Image       : {img_path}")
        print(f" Prediction  : {pred_class}")
        print(f" Confidence  : {confidence:.2f}")
        print("===================================")

    # 🔹 FOLDER MODE → DATAFRAME
    else:
        test_dir = "data/test_images"
        results = []

        for img_name in os.listdir(test_dir):
            if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            img_path = os.path.join(test_dir, img_name)
            pred_class, _ = predict(img_path)

            results.append({
                "image_name": img_name,
                "prediction": pred_class
            })

        df_predictions = pd.DataFrame(results)

        print("\n Test Predictions:")
        print(df_predictions.head())

        df_predictions.to_csv("test_predictions.csv", index=False)
        print(" Saved to test_predictions.csv")
