import argparse
import os
import time
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_PATH = os.path.join(BASE_DIR, "dataset-face-lab")


def capturar_rostros(nombre_persona: str, max_fotos: int = 500, data_path: str = DEFAULT_DATA_PATH):
    rostros_path = os.path.join(data_path, nombre_persona)
    os.makedirs(rostros_path, exist_ok=True)

    existentes = [f for f in os.listdir(rostros_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    count = len(existentes)

    print(f"Carpeta destino: {rostros_path} (imágenes actuales: {count})")
    for seconds in range(3, 0, -1):
        print(f"Abriendo cámara en {seconds}...")
        time.sleep(1)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara web (índice 0).")

    face_classif = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    capturadas = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        aux_frame = frame.copy()
        faces = face_classif.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            rostro = aux_frame[y : y + h, x : x + w]
            rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(os.path.join(rostros_path, f"rostro_{count}.jpg"), rostro)
            count += 1
            capturadas += 1

        cv2.imshow("Captura de Rostros - FaceLab (ESC para salir)", frame)
        if cv2.waitKey(1) == 27 or capturadas >= max_fotos:
            print(f"\n--- Se capturaron {capturadas} fotos nuevas para {nombre_persona} ---")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Captura de rostros 150x150 para FaceLab")
    parser.add_argument("--persona", default="Mauricio", help="Nombre de la persona a capturar")
    parser.add_argument("--cantidad", type=int, default=500, help="Cantidad máxima de fotos a capturar")
    args = parser.parse_args()
    capturar_rostros(args.persona, args.cantidad)
