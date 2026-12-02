import warnings
import logging
import json
import os

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Concatenate,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Input,
    Rescaling,
    Resizing,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dataPath = os.path.join(BASE_DIR, "dataset-face-lab")
listaPersonas = ["Alessandro", "Iris", "Mauricio", "Roberto"]

rng = np.random.default_rng(42)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def detect_face_box(gray_img: np.ndarray):
    """Detecta la caja principal del rostro; si no detecta, usa la región central."""
    h, w = gray_img.shape[:2]
    faces = face_cascade.detectMultiScale(gray_img, scaleFactor=1.1, minNeighbors=4)
    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        return int(x), int(y), int(fw), int(fh)
    margin_x, margin_y = int(w * 0.15), int(h * 0.15)
    return margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y


def crop_with_pad(gray_img: np.ndarray, box, pad_ratio: float = 0.0) -> np.ndarray:
    h, w = gray_img.shape[:2]
    x, y, fw, fh = box
    pad_x = int(fw * pad_ratio)
    pad_y = int(fh * pad_ratio)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(w, x + fw + pad_x)
    y1 = min(h, y + fh + pad_y)
    crop = gray_img[y0:y1, x0:x1]
    return cv2.resize(crop, (150, 150), interpolation=cv2.INTER_LINEAR)


def mask_background_outside_face(gray_img: np.ndarray, box) -> np.ndarray:
    """Reemplaza el fondo/ropa fuera del óvalo facial con intensidad aleatoria para evitar overfitting al fondo."""
    h, w = gray_img.shape[:2]
    x, y, fw, fh = box
    bg_val = float(rng.uniform(20, 235))
    bg = np.clip(
        rng.normal(loc=bg_val, scale=25.0, size=(h, w)), 0, 255
    ).astype(np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    center = (x + fw // 2, y + fh // 2)
    axes = (int(fw * 0.52), int(fh * 0.62))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    mask_blur = cv2.GaussianBlur(mask, (15, 15), 0).astype(np.float32) / 255.0
    blended = gray_img.astype(np.float32) * mask_blur + bg.astype(np.float32) * (1.0 - mask_blur)
    return blended.astype(np.uint8)


def random_augment(gray_150: np.ndarray) -> np.ndarray:
    img = gray_150.copy()
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)

    angle = float(rng.uniform(-22.0, 22.0))
    scale = float(rng.uniform(0.88, 1.15))
    tx = float(rng.uniform(-10.0, 10.0))
    ty = float(rng.uniform(-10.0, 10.0))
    M = cv2.getRotationMatrix2D((75.0, 75.0), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    img = cv2.warpAffine(img, M, (150, 150), borderMode=cv2.BORDER_REFLECT_101)

    if rng.random() < 0.5:
        img = clahe.apply(img)

    gamma = float(rng.uniform(0.65, 1.45))
    img_f = np.power(img.astype(np.float32) / 255.0, gamma)
    alpha = float(rng.uniform(0.75, 1.25))
    beta = float(rng.uniform(-0.15, 0.15))
    img_f = np.clip(img_f * alpha + beta, 0.0, 1.0)
    return (img_f * 255.0).astype(np.uint8)


print(f"TensorFlow version: {tf.__version__}")
print(f"Cargando dataset desde: {dataPath}")

raw_images = []
labels = []

for nombrePersona in listaPersonas:
    rostrosPath = os.path.join(dataPath, nombrePersona)
    if not os.path.isdir(rostrosPath):
        raise FileNotFoundError(f"No se encontró la carpeta de clase: {rostrosPath}")

    count_persona = 0
    for filename in sorted(os.listdir(rostrosPath)):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img_path = os.path.join(rostrosPath, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if img.shape != (150, 150):
            img = cv2.resize(img, (150, 150))
        raw_images.append(img)
        labels.append(nombrePersona)
        count_persona += 1
    print(f"  - {nombrePersona}: {count_persona} imágenes base cargadas")

raw_images = np.array(raw_images, dtype=np.uint8)
labels = np.array(labels)

label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)

classes_map = {str(idx): str(name) for idx, name in enumerate(label_encoder.classes_)}
with open(os.path.join(BASE_DIR, "classes.json"), "w", encoding="utf-8") as f:
    json.dump(classes_map, f, indent=2, ensure_ascii=False)
print(f"Mapa de clases guardado en classes.json: {classes_map}")

X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
    raw_images,
    labels_encoded,
    test_size=0.2,
    random_state=42,
    stratify=labels_encoded,
)

aug_images = []
aug_labels = []

for img, lbl in zip(X_train_raw, y_train_raw):
    box = detect_face_box(img)
    tight_crop = crop_with_pad(img, box, pad_ratio=0.0)
    medium_crop = crop_with_pad(img, box, pad_ratio=0.14)
    masked_full = mask_background_outside_face(img, box)

    aug_images.extend([
        tight_crop,
        clahe.apply(tight_crop),
        random_augment(tight_crop),
        random_augment(medium_crop),
        random_augment(masked_full),
    ])
    aug_labels.extend([lbl] * 5)

perm = rng.permutation(len(aug_images))
X_train = (np.array(aug_images, dtype=np.float32)[perm] / 255.0).reshape(-1, 150, 150, 1)
y_train = np.array(aug_labels)[perm]

X_test_orig = (X_test_raw.astype(np.float32) / 255.0).reshape(-1, 150, 150, 1)
X_test_crops = np.array(
    [crop_with_pad(im, detect_face_box(im), pad_ratio=0.08) for im in X_test_raw],
    dtype=np.float32,
).reshape(-1, 150, 150, 1) / 255.0

X_val = np.concatenate([X_test_orig, X_test_crops], axis=0)
y_val = np.concatenate([y_test_raw, y_test_raw], axis=0)

print(f"Total muestras entrenamiento aumentado: {len(X_train)} | Muestras validación: {len(X_val)}")

# Transfer Learning con MobileNetV2 manteniendo entrada externa (150, 150, 1)
inp = Input(shape=(150, 150, 1), name="conv2d_input")
x = Resizing(160, 160)(inp)
x = Rescaling(2.0, offset=-1.0)(x)
x = Concatenate(axis=-1)([x, x, x])

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False

x = base_model(x, training=False)
x = GlobalAveragePooling2D()(x)
x = Dropout(0.4)(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.3)(x)
out = Dense(len(listaPersonas), activation="softmax")(x)

model = Model(inputs=inp, outputs=out)
model.summary()

graphs_dir = os.path.join(BASE_DIR, "graphs")
os.makedirs(graphs_dir, exist_ok=True)
tb_cb = tf.keras.callbacks.TensorBoard(log_dir=graphs_dir, histogram_freq=0, write_graph=True)

# Fase 1: Entrenar cabeza clasificadora con MobileNetV2 congelado
print("\n--- Fase 1: Feature Extraction (MobileNetV2 congelado) ---")
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.fit(
    X_train,
    y_train,
    batch_size=64,
    epochs=3,
    validation_data=(X_val, y_val),
    callbacks=[tb_cb],
)

# Fase 2: Fine-tuning de las últimas 30 capas de MobileNetV2
print("\n--- Fase 2: Fine-Tuning (últimas 30 capas) ---")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.fit(
    X_train,
    y_train,
    batch_size=64,
    epochs=4,
    validation_data=(X_val, y_val),
    callbacks=[
        tb_cb,
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
    ],
)

loss_orig, acc_orig = model.evaluate(X_test_orig, y_test_raw, verbose=0)
loss_crop, acc_crop = model.evaluate(X_test_crops, y_test_raw, verbose=0)
print(f"\nTest (imágenes completas) -> Loss: {loss_orig:.4f} | Accuracy: {acc_orig * 100:.2f}%")
print(f"Test (recortes faciales)  -> Loss: {loss_crop:.4f} | Accuracy: {acc_crop * 100:.2f}%")

export_path = os.path.join(BASE_DIR, "faces-model", "1")
tf.keras.models.save_model(model, export_path, save_format="tf")
print(f"Modelo exportado exitosamente en: {export_path}")
