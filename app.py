import os
import zipfile
from pathlib import Path
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from glob import glob
import cv2
import itertools
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50, MobileNetV2
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from sklearn.metrics import classification_report, confusion_matrix


print('TensorFlow version:', tf.__version__)

# %% Unzip dataset (if not already extracted)
ZIP_PATH = "C://Users//Mano Ranjith//Downloads//Solar_Panel_Dataset-20251103T071827Z-1-001.zip"
DATA_DIR = "C://Users//Mano Ranjith//Downloads//Solar_Panel_Dataset"


if not os.path.exists(DATA_DIR):
   os.makedirs(DATA_DIR, exist_ok=True)
   with zipfile.ZipFile(ZIP_PATH, 'r') as z:
      z.extractall(DATA_DIR)
   print('Extracted zip to', DATA_DIR)
else:
   print('Data directory exists:', DATA_DIR)

# Inspect folder structure (assumes dataset is organized in class folders or images+csv)
for root, dirs, files in os.walk(DATA_DIR):
   level = root.replace(DATA_DIR, '').count(os.sep)
   indent = ' ' * 2 * (level)
   print(f"{indent}{os.path.basename(root)}/")
   if level > 1:
      # only print few files for brevity
      for f in files[:5]:
          print(f"{indent} - {f}")
   if level > 2:
      break

# Create a dataframe of image paths and labels assuming folder-per-class structure
classes = []
image_paths = []
for class_dir in sorted(os.listdir(DATA_DIR)):
   p = os.path.join(DATA_DIR, class_dir)
   if os.path.isdir(p):
      for img in glob(os.path.join(p, '*')):
        if img.lower().endswith(('.jpg', '.jpeg', '.png')):
          image_paths.append(img)
          classes.append(class_dir)


df = pd.DataFrame({'image_path': image_paths, 'label': classes})
print('Total images found:', len(df))
print(df['label'].value_counts())

# Quick EDA: show sample images per class
plt.figure(figsize=(12,6))
for i, cls in enumerate(sorted(df['label'].unique())):
   sample = df[df['label']==cls].sample(1).iloc[0]['image_path']
   img = cv2.imread(sample)
   img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
   plt.subplot(2,3,i+1)
   plt.imshow(img)
   plt.title(cls)
   plt.axis('off')
plt.tight_layout()

# Split dataset into train/val/test
from sklearn.model_selection import train_test_split
train_df, test_df = train_test_split(df, test_size=0.15, stratify=df['label'], random_state=42)
train_df, val_df = train_test_split(train_df, test_size=0.15, stratify=train_df['label'], random_state=42)


print('Train:', len(train_df), 'Val:', len(val_df), 'Test:', len(test_df))
print(train_df['label'].value_counts())


# %%
# Parameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15

# Data generators with augmentation for training
train_datagen = ImageDataGenerator(
preprocessing_function=resnet_preprocess,
rotation_range=15,
width_shift_range=0.1,
height_shift_range=0.1,
shear_range=0.05,
zoom_range=0.1,
horizontal_flip=True,
fill_mode='nearest'
)


val_datagen = ImageDataGenerator(preprocessing_function=resnet_preprocess)


test_datagen = ImageDataGenerator(preprocessing_function=resnet_preprocess)


train_gen = train_datagen.flow_from_dataframe(
train_df, x_col='image_path', y_col='label', target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
)
val_gen = val_datagen.flow_from_dataframe(
val_df, x_col='image_path', y_col='label', target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
)

# Use same classes/order for test generator
test_gen = test_datagen.flow_from_dataframe(
test_df, x_col='image_path', y_col='label', target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
)

# Save class indices
CLASS_INDICES = train_gen.class_indices
print('Class indices:', CLASS_INDICES)

# Compute class weights to handle imbalance
# Compute class weights to handle imbalance
from sklearn.utils.class_weight import compute_class_weight

labels = train_df['label'].values
class_names = np.array(sorted(df['label'].unique()))   

class_weights = compute_class_weight('balanced', classes=class_names, y=labels)
class_weight_dict = {i: w for i, w in enumerate(class_weights)}

print("Class names:", class_names)
print('Class weights:', class_weight_dict)

# Build a transfer learning model using ResNet50
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
base_model.trainable = False


inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
# note: we already applied resnet_preprocess in generator
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(class_names), activation='softmax')(x)
model_resnet = keras.Model(inputs, outputs)


model_resnet.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4),
loss='categorical_crossentropy', metrics=['accuracy'])
model_resnet.summary()

# Callbacks
checkpoint_path = "C://Users//Mano Ranjith//Downloads//Solar_Panel_Dataset-20251103T071827Z-1-001//solarguard_resnet_best.h5"
callbacks = [
keras.callbacks.ModelCheckpoint(checkpoint_path, save_best_only=True, monitor='val_accuracy'),
keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
]

# Train ResNet model
history_resnet = model_resnet.fit(
train_gen,
validation_data=val_gen,
epochs=EPOCHS,
class_weight=class_weight_dict,
callbacks=callbacks
)

# Evaluate on test set
test_loss, test_acc = model_resnet.evaluate(test_gen)
print('Test accuracy:', test_acc)

# Predictions and classification report
test_gen.reset()
preds = model_resnet.predict(test_gen)
y_pred = np.argmax(preds, axis=1)
y_true = test_gen.labels
print(classification_report(y_true, y_pred, target_names=class_names))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

# Fine-tune some layers of ResNet
base_model.trainable = True
# Freeze until the last 50 layers (tune as needed)
for layer in base_model.layers[:-50]:
    layer.trainable = False

model_resnet.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-5),
                     loss='categorical_crossentropy', metrics=['accuracy'])

fine_history = model_resnet.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10,
    class_weight=class_weight_dict,
    callbacks=callbacks
)

# Predictions and classification report
test_gen.reset()
preds = model_resnet.predict(test_gen)
y_pred = np.argmax(preds, axis=1)
y_true = test_gen.labels
print(classification_report(y_true, y_pred, target_names=class_names))

# Save final model
model_resnet.save("C://Users//Mano Ranjith//Downloads//Solar_Panel_Dataset-20251103T071827Z-1-001//solarguard_resnet_final.h5")
print("Saved model to C://Users//Mano Ranjith//Downloads//Solar_Panel_Dataset-20251103T071827Z-1-001//solarguard_resnet_final.h5")

#Extract the true ResNet base
resnet_base = model_resnet.get_layer("resnet50")
last_conv_layer = resnet_base.get_layer("conv5_block3_out")

#Build a clean Grad-CAM model
grad_model = tf.keras.models.Model(
    inputs=resnet_base.input,      # IMPORTANT!!
    outputs=[last_conv_layer.output, model_resnet.output]
)

# ================================
# Robust Grad-CAM (works with your wrapper model)
# ================================
import numpy as np
import tensorflow as tf
from tensorflow import keras
import cv2
import matplotlib.pyplot as plt

# Params
IMG_SIZE = (224, 224)
LAST_CONV = "conv5_block3_out"   # last conv layer inside ResNet50

# 1) Pick a test image and preprocess
sample_img_path = test_df.sample(1).iloc[0]["image_path"]
print("Using:", sample_img_path)

img = keras.preprocessing.image.load_img(sample_img_path, target_size=IMG_SIZE)
img_array = keras.preprocessing.image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = resnet_preprocess(img_array.copy())   # IMPORTANT: same preprocessing as training
print("img_array shape:", img_array.shape, "dtype:", img_array.dtype)

# 2) Grad-CAM function
def make_gradcam_heatmap(img_array, full_model, last_conv_name=LAST_CONV, debug=False):
    """
    img_array: numpy array or tf.Tensor, shape (1,H,W,3)
    full_model: your wrapper model (input -> resnet50 -> GAP -> Dropout -> Dense)
    last_conv_name: conv layer name inside resnet50
    returns: heatmap numpy array (h, w)
    """
    # Extract nested resnet base
    resnet_base = full_model.get_layer("resnet50")
    if debug:
        print("resnet_base:", resnet_base.name)

    # last conv layer (inside resnet)
    last_conv_layer = resnet_base.get_layer(last_conv_name)
    if debug:
        # don't access .output_shape — some layer types may not have it
        print("last_conv_layer:", getattr(last_conv_layer, "name", str(last_conv_layer)))

    # Locate downstream layers from wrapper model (robust lookups)
    def get_layer_safe(m, name, fallback_type=None):
        try:
            return m.get_layer(name)
        except Exception:
            if fallback_type is not None:
                # return first layer of that type found after resnet_base in full_model
                for layer in m.layers:
                    if isinstance(layer, fallback_type):
                        return layer
            raise

    pool_layer = get_layer_safe(full_model, "global_average_pooling2d", fallback_type=keras.layers.GlobalAveragePooling2D)
    dropout_layer = get_layer_safe(full_model, "dropout", fallback_type=keras.layers.Dropout)
    dense_layer = get_layer_safe(full_model, "dense", fallback_type=keras.layers.Dense)

    # Build graph: start from resnet_base.input -> produce conv_maps and final preds from same graph
    resnet_input = resnet_base.input                     # KerasTensor (None,224,224,3)
    base_output = resnet_base.output                     # (None, 7, 7, 2048)

    # Build downstream classifier on top of base_output so it's in same graph
    x = pool_layer(base_output)                          # (None, 2048)
    # call dropout safely with training=False if it accepts it
    try:
        x = dropout_layer(x, training=False)
    except TypeError:
        x = dropout_layer(x)
    preds_from_base = dense_layer(x)                     # (None, num_classes)

    # Create grad_model mapping resnet_input -> [conv_maps, preds]
    conv_maps = last_conv_layer.output
    grad_model = keras.models.Model(inputs=resnet_input, outputs=[conv_maps, preds_from_base])

    if debug:
        print("grad_model inputs:", grad_model.inputs)
        print("grad_model outputs:", [o.shape for o in grad_model.outputs])

    # Ensure tensor and batch dimension
    img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)
    if img_tensor.ndim == 3:
        img_tensor = tf.expand_dims(img_tensor, axis=0)

    # Compute gradients
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)   # conv_outputs: (1,h,w,c), predictions: (1,C)
        # pick predicted class
        pred_index = tf.argmax(predictions[0])
        class_score = predictions[:, pred_index]             # shape (1,)

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        if debug:
            print("predictions:", predictions)
            print("conv_outputs:", conv_outputs)
        raise RuntimeError("Gradients are None — graph wiring failed. Run with debug=True to inspect.")

    # Channel-wise mean of gradients -> importance weights
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))   # (channels,)

    conv_outputs = conv_outputs[0]                         # (h,w,channels)
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    heatmap = heatmap / (max_val + 1e-8)

    return heatmap.numpy()

# 3) Generate heatmap (set debug=True only if you want prints)
heatmap = make_gradcam_heatmap(img_array, model_resnet, last_conv_name=LAST_CONV, debug=False)
print("Heatmap shape:", heatmap.shape)   # Expect (7,7)

# 4) Overlay & visualize
orig = cv2.cvtColor(cv2.imread(sample_img_path), cv2.COLOR_BGR2RGB)

heatmap_resized = cv2.resize(heatmap, (orig.shape[1], orig.shape[0]))
heatmap_uint8 = np.uint8(255 * heatmap_resized)
heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

alpha = 0.4
overlay = np.clip(heatmap_color * alpha + orig * (1 - alpha), 0, 255).astype(np.uint8)

plt.figure(figsize=(14,6))
plt.subplot(1,3,1); plt.imshow(orig); plt.title("Original"); plt.axis("off")
plt.subplot(1,3,2); plt.imshow(heatmap_resized, cmap="jet"); plt.title("Heatmap"); plt.axis("off")
plt.subplot(1,3,3); plt.imshow(overlay); plt.title("Overlay"); plt.axis("off")
plt.show()

# Streamlit app skeleton (save as app.py and run `streamlit run app.py`)

class_names = ['Bird-drop','Crack','Dust','Hotspot','Electrical-damage','Normal']
IMG_SIZE = (224, 224)

streamlit_app = f"""
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
import numpy as np
from PIL import Image

st.title('SolarGuard: Solar Panel Condition Classifier')

model = load_model('C://Users//Mano Ranjith//Downloads//Solar_Panel_Dataset-20251103T071827Z-1-001//solarguard_resnet_final.h5')
class_names = {class_names}

uploaded_file = st.file_uploader('Upload an image', type=['jpg','jpeg','png'])
if uploaded_file is not None:
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption='Uploaded Image', use_column_width=True)
    img = img.resize(({IMG_SIZE[0]}, {IMG_SIZE[1]}))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = resnet_preprocess(x)
    preds = model.predict(x)
    idx = np.argmax(preds[0])
    st.write('Prediction:', class_names[idx])
"""

with open('C://Users//Mano Ranjith//Downloads//Solar_Panel_Dataset-20251103T071827Z-1-001//streamlit_app.py', 'w') as f:
    f.write(streamlit_app)

print("Streamlit file saved successfully!")
