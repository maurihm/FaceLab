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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "faces-model", "1")
LISTA_PERSONAS = ["Alessandro", "Mauricio"]


def preprocess_image(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {image_path}")
    img_resized = cv2.resize(img, (150, 150), interpolation=cv2.INTER_AREA)
    img_norm = img_resized.astype(np.float32) / 255.0
    return img_norm.reshape(1, 150, 150, 1)


def probar_imagenes(model, image_paths):
    for path in image_paths:
        input_data = preprocess_image(path)
        predictions = model.predict(input_data, verbose=0)[0]
        idx = int(np.argmax(predictions))
        nombre = LISTA_PERSONAS[idx]
        confianza = float(predictions[idx]) * 100.0
        print(
            f"Imagen: {os.path.relpath(path, BASE_DIR)} -> "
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
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            face_roi = gray[y : y + h, x : x + w]
            face_resized = cv2.resize(face_roi, (150, 150), interpolation=cv2.INTER_AREA)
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
