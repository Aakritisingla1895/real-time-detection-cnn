import os
import shutil
import random
from tqdm import tqdm

import tensorflow as tf
import numpy as np
import pandas as pd
import os
import numpy as np
from sklearn.metrics import classification_report


from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    GlobalAveragePooling2D,
    Dense,
    Dropout,
    BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing import image

from sklearn.metrics import classification_report


random.seed(42)

SRC_DIR = "data/all"
DEST_DIR = "data"

TRAIN_RATIO = 0.8
VAL_RATIO   = 0.1   # remaining 10% will go to test

classes = [c for c in os.listdir(SRC_DIR) if os.path.isdir(os.path.join(SRC_DIR, c))]

for split in ["train", "val", "test"]:
    for cls in classes:
        os.makedirs(os.path.join(DEST_DIR, split, cls), exist_ok=True)

# Split the data
for cls in classes:
    images = os.listdir(os.path.join(SRC_DIR, cls))
    random.shuffle(images)

    total = len(images)
    train_end = int(total * TRAIN_RATIO)
    val_end   = train_end + int(total * VAL_RATIO)

    train_imgs = images[:train_end]
    val_imgs   = images[train_end:val_end]
    test_imgs  = images[val_end:]

    for img in tqdm(train_imgs, desc=f"Train {cls}"):
        shutil.copy(
            os.path.join(SRC_DIR, cls, img),
            os.path.join(DEST_DIR, "train", cls, img)
        )

    for img in tqdm(val_imgs, desc=f"Val {cls}"):
        shutil.copy(
            os.path.join(SRC_DIR, cls, img),
            os.path.join(DEST_DIR, "val", cls, img)
        )

    for img in tqdm(test_imgs, desc=f"Test {cls}"):
        shutil.copy(
            os.path.join(SRC_DIR, cls, img),
            os.path.join(DEST_DIR, "test", cls, img)
        )

print(" Dataset split completed: 80% Train | 10% Val | 10% Test")

for split in ["train", "val", "test"]:
    total = 0
    for cls in classes:
        total += len(os.listdir(f"data/{split}/{cls}"))
    print(f"{split}: {total} images")


IMG_SIZE = (224, 224)
BATCH_SIZE = 16
INITIAL_EPOCHS = 15
FINE_TUNE_EPOCHS = 10

CLASSES = [
    "front",
    "frontleft",
    "frontright",
    "rear",
    "rearleft",
    "rearright",
    "unknown"
]


NUM_CLASSES = len(CLASSES)

train_dir = "data/train"
val_dir   = "data/val"
test_dir  = "data/test"


train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.05,
    height_shift_range=0.05
)

val_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=CLASSES,
    shuffle=True
)

val_data = val_gen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=CLASSES,
    shuffle=False
)

assert train_data.num_classes == NUM_CLASSES
assert val_data.num_classes == NUM_CLASSES

print("Class indices:", train_data.class_indices)
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.3)(x)
outputs = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

model.fit(
    train_data,
    validation_data=val_data,
    epochs=INITIAL_EPOCHS
)

# Unfreeze last 20 layers
for layer in base_model.layers[-20:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_data,
    validation_data=val_data,
    epochs=FINE_TUNE_EPOCHS
)


# Predictions
y_pred_probs = model.predict(val_data)
y_pred = np.argmax(y_pred_probs, axis=1)

y_true = val_data.classes


# class_indices comes from val_data (already exists)
# Example: {'front':0, 'frontleft':1, ...}
idx_to_class = {v: k for k, v in val_data.class_indices.items()}

# Only labels that actually exist in validation set
labels_present = np.unique(y_true)

# Corresponding class names
target_names_present = [idx_to_class[i] for i in labels_present]

print("\n Classification Report (Dynamic & Fixed):\n")
print(
    classification_report(
        y_true,
        y_pred,
        labels=labels_present,
        target_names=target_names_present,
        zero_division=0
    )
)


model.save("saved_model_car_view", save_format="tf")
converter = tf.lite.TFLiteConverter.from_saved_model("saved_model_car_view")
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open("car_view_classifier.tflite", "wb") as f:
    f.write(tflite_model)

print(" TFLite model saved as car_view_classifier.tflite")

