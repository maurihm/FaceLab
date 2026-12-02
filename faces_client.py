import argparse
import json
import os

import numpy as np
from PIL import Image
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SERVER_URL = os.environ.get(
    "SERVER_URL",
    "http://localhost:8502/v1/models/faces-model:predict",
)
CLASSES_LABELS = ["Alessandro", "Mauricio"]


def preprocess_for_serving(image_path: str) -> list:
    """Convierte una imagen a escala de grises 150x150 normalizada [0,1] con shape (1, 150, 150, 1)."""
    img = Image.open(image_path).convert("L").resize((150, 150))
    img_array = np.asarray(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=-1)  # (150, 150, 1)
    img_batch = np.expand_dims(img_array, axis=0)   # (1, 150, 150, 1)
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
