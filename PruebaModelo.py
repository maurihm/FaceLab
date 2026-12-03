import warnings
import logging
import argparse
import os

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import numpy as np
import tensorflow as tf

from faces_client import smart_face_crop_150

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "faces-model", "1")
LISTA_PERSONAS = ["Alessandro", "Fernanda", "Iris", "Mauricio", "Roberto"]


def preprocess_image(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {image_path}")
    face_150 = smart_face_crop_150(img)
    img_norm = face_150.astype(np.float32) / 255.0
    return img_norm.reshape(1, 150, 150, 1)


def probar_imagenes(model, image_paths):
    for path in image_paths:
        input_data = preprocess_image(path)
        predictions = model.predict(input_data, verbose=0)[0]
        idx = int(np.argmax(predictions))
        nombre = LISTA_PERSONAS[idx]
        confianza = float(predictions[idx]) * 100.0
        print(
            f"Imagen: {path} -> "
            f"Predicción: {nombre} (clase {idx}, confianza {confianza:.2f}%) | "
            f"Probabilidades: {np.round(predictions, 4).tolist()}"
        )


def probar_webcam(model):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara web.")

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    print("Presiona ESC para cerrar la ventana de predicción.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        for (x, y, w, h) in faces:
            pad_x, pad_y = int(w * 0.08), int(h * 0.08)
            x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
            x1, y1 = min(gray.shape[1], x + w + pad_x), min(gray.shape[0], y + h + pad_y)
            face_roi = gray[y0:y1, x0:x1]
            face_resized = cv2.resize(face_roi, (150, 150), interpolation=cv2.INTER_LINEAR)
            face_input = (face_resized.astype(np.float32) / 255.0).reshape(1, 150, 150, 1)

            prediction = model.predict(face_input, verbose=0)[0]
            idx = int(np.argmax(prediction))
            predicted_person = LISTA_PERSONAS[idx]
            confidence = float(prediction[idx]) * 100.0

            label = f"{predicted_person} ({confidence:.1f}%)"
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        cv2.imshow("Predicción de Rostros - FaceLab", frame)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prueba local del modelo SavedModel de FaceLab")
    parser.add_argument("--image", help="Ruta a una imagen específica para predecir")
    parser.add_argument("--webcam", action="store_true", help="Usar cámara web en vivo")
    args = parser.parse_args()

    loaded_model = tf.keras.models.load_model(MODEL_PATH)

    if args.webcam:
        probar_webcam(loaded_model)
    elif args.image:
        probar_imagenes(loaded_model, [args.image])
    else:
        muestras = [
            os.path.join(BASE_DIR, "dataset-face-lab", "Alessandro", "rostro_0.jpg"),
            os.path.join(BASE_DIR, "dataset-face-lab", "Mauricio", "rostro_0.jpg"),
        ]
        probar_imagenes(loaded_model, muestras)
