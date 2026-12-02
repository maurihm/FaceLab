"""Proxy HTTP con soporte CORS para conectar Flutter Web con TensorFlow Serving local."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import urllib.error
import urllib.request


class CORSProxyHandler(BaseHTTPRequestHandler):
    target_base = "http://localhost:8502"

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

    def do_GET(self):
        self._forward("GET")

    def do_POST(self):
        self._forward("POST")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Proxy CORS para TensorFlow Serving (Flutter Web)")
    parser.add_argument("--port", type=int, default=8503, help="Puerto local del proxy CORS")
    parser.add_argument("--target", default="http://localhost:8502", help="URL destino de TensorFlow Serving")
    args = parser.parse_args()

    CORSProxyHandler.target_base = args.target.rstrip("/")
    server = ThreadingHTTPServer(("0.0.0.0", args.port), CORSProxyHandler)
    print(f"Proxy CORS activo en http://localhost:{args.port} -> {CORSProxyHandler.target_base}")
    server.serve_forever()
