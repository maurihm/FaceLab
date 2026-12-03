import argparse
import json
import os

import cv2
import numpy as np
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SERVER_URL = os.environ.get(
    "SERVER_URL",
    "http://localhost:8502/v1/models/faces-model:predict",
)
CLASSES_LABELS = ["Alessandro", "Fernanda", "Iris", "Mauricio", "Roberto"]

_FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def smart_face_crop_150(gray: np.ndarray) -> np.ndarray:
    """Detecta y recorta el rostro principal (incluso ligeramente inclinado) preservando proporción."""
    h, w = gray.shape[:2]
    for angle in (0, -15, 15, -25, 25):
        if angle == 0:
            work = gray
        else:
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            work = cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

        faces = _FACE_CASCADE.detectMultiScale(work, scaleFactor=1.1, minNeighbors=4)
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            pad_x, pad_y = int(fw * 0.08), int(fh * 0.08)
            x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
            x1, y1 = min(w, x + fw + pad_x), min(h, y + fh + pad_y)
            return cv2.resize(work[y0:y1, x0:x1], (150, 150), interpolation=cv2.INTER_LINEAR)

    # Fallback: recorte cuadrado central sin deformar relación de aspecto
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return cv2.resize(gray[y0 : y0 + side, x0 : x0 + side], (150, 150), interpolation=cv2.INTER_LINEAR)


def preprocess_for_serving(image_path: str) -> list:
    """Convierte una imagen a recorte facial en escala de grises 150x150 [0,1] con shape (1, 150, 150, 1)."""
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"No se pudo abrir la imagen: {image_path}")
    face_150 = smart_face_crop_150(gray)
    img_array = face_150.astype(np.float32) / 255.0
    img_batch = img_array.reshape(1, 150, 150, 1)
    return img_batch.tolist()


def predict_image(server_url: str, image_path: str, num_requests: int = 1):
    instances = preprocess_for_serving(image_path)
    predict_request = json.dumps({"instances": instances})

    total_time = 0.0
    prediction = None
    headers = {"Content-Type": "application/json"}

    for _ in range(num_requests):
        response = requests.post(server_url, data=predict_request, headers=headers, timeout=30)
        response.raise_for_status()
        total_time += response.elapsed.total_seconds()
        prediction = response.json()["predictions"]

    probs = prediction[0]
    class_idx = int(np.argmax(probs))
    predicted_class = CLASSES_LABELS[class_idx]
    avg_latency_ms = (total_time * 1000.0) / num_requests

    print("=" * 60)
    print(f"Imagen evaluada : {image_path}")
    print(f"Endpoint        : {server_url}")
    print(f"Clases          : {CLASSES_LABELS}")
    print(f"Probabilidades  : {probs}")
    print(f"Índice predicho : {class_idx}")
    print(f"The predicted class is: {predicted_class} ({probs[class_idx] * 100:.2f}%)")
    print(f"Avg latency     : {avg_latency_ms:.2f} ms ({num_requests} request(s))")


def main():
    parser = argparse.ArgumentParser(description="Cliente REST de TensorFlow Serving para FaceLab")
    parser.add_argument("--url", default=DEFAULT_SERVER_URL, help="URL del endpoint :predict")
    parser.add_argument("--image", help="Ruta de la imagen a enviar al servidor")
    parser.add_argument("--requests", type=int, default=5, help="Número de peticiones para medir latencia")
    args = parser.parse_args()

    if args.image:
        predict_image(args.url, args.image, args.requests)
    else:
        default_images = [
            os.path.join(BASE_DIR, "dataset-face-lab", "Alessandro", "rostro_0.jpg"),
            os.path.join(BASE_DIR, "dataset-face-lab", "Mauricio", "rostro_0.jpg"),
        ]
        for img_path in default_images:
            predict_image(args.url, img_path, args.requests)


if __name__ == "__main__":
    main()
