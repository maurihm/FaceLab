"""Proxy HTTP con soporte CORS y detección automática de rostro para conectar Flutter Web con TensorFlow Serving."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np

_HAAR_CANDIDATES = [
    os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    if hasattr(cv2, "data")
    else "",
    "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
    "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml",
]
_HAAR_PATH = next((p for p in _HAAR_CANDIDATES if p and os.path.exists(p)), "")
_FACE_CASCADE = cv2.CascadeClassifier(_HAAR_PATH) if _HAAR_PATH else None


def _auto_crop_instance(instance_150) -> list:
    """Recibe una matriz (150, 150, 1) en [0, 1], detecta y alinea el rostro principal si existe."""
    if _FACE_CASCADE is None or _FACE_CASCADE.empty():
        return instance_150
    arr = np.asarray(instance_150, dtype=np.float32)
    if arr.shape != (150, 150, 1):
        return instance_150
    gray = np.clip(arr[:, :, 0] * 255.0, 0, 255).astype(np.uint8)
    h, w = gray.shape
    for angle in (0, -15, 15, -25, 25):
        if angle == 0:
            work = gray
        else:
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            work = cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        faces = _FACE_CASCADE.detectMultiScale(work, scaleFactor=1.08, minNeighbors=4, minSize=(45, 45))
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            pad_x, pad_y = int(fw * 0.08), int(fh * 0.08)
            x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
            x1, y1 = min(w, x + fw + pad_x), min(h, y + fh + pad_y)
            cropped = cv2.resize(work[y0:y1, x0:x1], (150, 150), interpolation=cv2.INTER_LINEAR)
            return (cropped.astype(np.float32) / 255.0).reshape(150, 150, 1).tolist()
    return instance_150


class CORSProxyHandler(BaseHTTPRequestHandler):
    target_base = "http://localhost:8502"
    web_dir = "/app/web"

    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def do_OPTIONS(self):
        self.send_response(200)
        self._send_cors_headers()
        self.end_headers()

    def _forward(self, method: str):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length > 0 else None

        if method == "POST" and body and self.path.endswith(":predict"):
            try:
                payload = json.loads(body.decode("utf-8"))
                if "instances" in payload and isinstance(payload["instances"], list):
                    payload["instances"] = [_auto_crop_instance(inst) for inst in payload["instances"]]
                    body = json.dumps(payload).encode("utf-8")
            except Exception:
                pass

        target_url = f"{self.target_base}{self.path}"
        req = urllib.request.Request(
            target_url,
            data=body,
            method=method,
            headers={"Content-Type": self.headers.get("Content-Type", "application/json")},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                resp_body = resp.read()
                self.send_response(resp.status)
                self._send_cors_headers()
                self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                self.end_headers()
                self.wfile.write(resp_body)
        except urllib.error.HTTPError as e:
            err_body = e.read()
            self.send_response(e.code)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(err_body)
        except Exception as e:
            self.send_response(502)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(f'{{"error": "{e}"}}'.encode("utf-8"))

    def _serve_static(self, head_only: bool = False):
        if not os.path.isdir(self.web_dir):
            self.send_response(404)
            self.end_headers()
            return

        rel_path = urllib.parse.unquote(self.path.split("?", 1)[0]).lstrip("/")
        if not rel_path:
            rel_path = "index.html"
        full_path = os.path.abspath(os.path.join(self.web_dir, rel_path))
        if not full_path.startswith(os.path.abspath(self.web_dir)) or not os.path.isfile(full_path):
            full_path = os.path.join(self.web_dir, "index.html")

        mime_type, _ = mimetypes.guess_type(full_path)
        mime_type = mime_type or "application/octet-stream"
        with open(full_path, "rb") as f:
            data = f.read()

        self.send_response(200)
        self._send_cors_headers()
        self.send_header("Content-Type", mime_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if not head_only:
            self.wfile.write(data)

    def do_HEAD(self):
        if self.path.startswith("/v1/"):
            self.send_response(200)
            self._send_cors_headers()
            self.end_headers()
        else:
            self._serve_static(head_only=True)

    def do_GET(self):
        if self.path.startswith("/v1/"):
            self._forward("GET")
        else:
            self._serve_static(head_only=False)

    def do_POST(self):
        self._forward("POST")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Proxy CORS para TensorFlow Serving (Flutter Web)")
    parser.add_argument("--port", type=int, default=8503, help="Puerto local del proxy CORS")
    parser.add_argument("--target", default="http://localhost:8502", help="URL destino de TensorFlow Serving")
    args = parser.parse_args()

    CORSProxyHandler.target_base = args.target.rstrip("/")
    server = ThreadingHTTPServer(("0.0.0.0", args.port), CORSProxyHandler)
    print(f"Proxy CORS + FaceCrop activo en http://localhost:{args.port} -> {CORSProxyHandler.target_base}")
    server.serve_forever()
