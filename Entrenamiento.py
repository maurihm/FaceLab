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
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dataPath = os.path.join(BASE_DIR, "dataset-face-lab")

listaPersonas = ["Alessandro", "Mauricio"]

images = []
labels = []

print(f"TensorFlow version: {tf.__version__}")
print(f"Cargando dataset desde: {dataPath}")

for nombrePersona in listaPersonas:
    rostrosPath = os.path.join(dataPath, nombrePersona)
    if not os.path.isdir(rostrosPath):
        raise FileNotFoundError(f"No se encontró la carpeta de clase: {rostrosPath}")

    archivos = sorted(os.listdir(rostrosPath))
    count_persona = 0
    for filename in archivos:
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img_path = os.path.join(rostrosPath, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if img.shape != (150, 150):
            img = cv2.resize(img, (150, 150))
        images.append(img)
        labels.append(nombrePersona)
        count_persona += 1
    print(f"  - {nombrePersona}: {count_persona} imágenes cargadas")

images = np.array(images, dtype=np.float32)
labels = np.array(labels)

label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)

classes_map = {str(idx): str(name) for idx, name in enumerate(label_encoder.classes_)}
with open(os.path.join(BASE_DIR, "classes.json"), "w", encoding="utf-8") as f:
    json.dump(classes_map, f, indent=2, ensure_ascii=False)
print(f"Mapa de clases guardado en classes.json: {classes_map}")

X_train, X_test, y_train, y_test = train_test_split(
    images,
    labels_encoded,
    test_size=0.2,
    random_state=42,
    stratify=labels_encoded,
)

X_train = (X_train / 255.0).reshape(-1, 150, 150, 1)
X_test = (X_test / 255.0).reshape(-1, 150, 150, 1)

# Arquitectura CNN de FaceLab (diapositiva 32)
model = Sequential()
model.add(Conv2D(32, (3, 3), activation="relu", input_shape=(150, 150, 1)))
model.add(MaxPooling2D((2, 2)))
model.add(Conv2D(64, (3, 3), activation="relu"))
model.add(MaxPooling2D((2, 2)))
model.add(Flatten())
model.add(Dense(64, activation="relu"))
model.add(Dense(len(listaPersonas), activation="softmax"))

model.summary()

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

graphs_dir = os.path.join(BASE_DIR, "graphs")
os.makedirs(graphs_dir, exist_ok=True)
tensorboard_callback = tf.keras.callbacks.TensorBoard(
    log_dir=graphs_dir,
    histogram_freq=1,
    write_graph=True,
)

model.fit(
    X_train,
    y_train,
    epochs=10,
    validation_data=(X_test, y_test),
    callbacks=[tensorboard_callback],
)

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nEvaluación en conjunto de prueba -> Loss: {test_loss:.4f} | Accuracy: {test_acc * 100:.2f}%")

# Exporta en formato SavedModel para TensorFlow Serving
export_path = os.path.join(BASE_DIR, "faces-model", "1")
tf.keras.models.save_model(model, export_path, save_format="tf")
print(f"Modelo exportado exitosamente en: {export_path}")
