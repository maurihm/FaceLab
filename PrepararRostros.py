"""Convierte fotos grandes (p. ej. 4000x2252) en recortes de rostro 150x150.

Mismo formato que produce AlmacenarRostros.py, de modo que una persona nueva
puede agregarse al dataset sin volver a capturar con la cámara web.

Uso:
    python PrepararRostros.py --origen fotos-originales/Roberto --persona Roberto
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset-face-lab")
DETECT_WIDTH = 900  # el detector corre sobre una copia reducida, el recorte sale de la original


def _procesar(args):
    ruta, destino = args
    img = cv2.imread(ruta, cv2.IMREAD_COLOR)
    if img is None:
        return ruta, "ilegible"

    h, w = img.shape[:2]
    escala = DETECT_WIDTH / float(w) if w > DETECT_WIDTH else 1.0
    chica = cv2.resize(img, (int(w * escala), int(h * escala)), interpolation=cv2.INTER_AREA)
    gris = cv2.cvtColor(chica, cv2.COLOR_BGR2GRAY)

    cascada = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    caras = cascada.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=6, minSize=(60, 60))
    if len(caras) == 0:
        return ruta, "sin_rostro"

    x, y, fw, fh = max(caras, key=lambda b: b[2] * b[3])
    x, y, fw, fh = [int(v / escala) for v in (x, y, fw, fh)]
    rostro = img[max(0, y) : y + fh, max(0, x) : x + fw]
    rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_AREA)
    cv2.imwrite(destino, rostro, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return ruta, "ok"


def main():
    parser = argparse.ArgumentParser(description="Recorta rostros 150x150 desde fotos grandes")
    parser.add_argument("--origen", required=True, help="Carpeta con las fotos originales")
    parser.add_argument("--persona", required=True, help="Nombre de la clase (carpeta destino en dataset-face-lab)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    origen = os.path.abspath(args.origen)
    destino_dir = os.path.join(DATASET_DIR, args.persona)
    os.makedirs(destino_dir, exist_ok=True)

    archivos = sorted(
        f for f in os.listdir(origen) if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    tareas = [
        (os.path.join(origen, f), os.path.join(destino_dir, f"rostro_{i}.jpg"))
        for i, f in enumerate(archivos)
    ]
    print(f"{len(tareas)} fotos en {origen}")

    conteo = {"ok": 0, "sin_rostro": 0, "ilegible": 0}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for ruta, estado in pool.map(_procesar, tareas):
            conteo[estado] += 1

    print(f"Rostros guardados: {conteo['ok']} | sin rostro detectado: {conteo['sin_rostro']} | ilegibles: {conteo['ilegible']}")
    print(f"Salida: {destino_dir}")


if __name__ == "__main__":
    main()
