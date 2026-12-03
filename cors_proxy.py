import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
import os
import urllib.error
import urllib.parse
import urllib.request


class ProxyHandler(BaseHTTPRequestHandler):
    target_base = 'http://127.0.0.1:8599'
    web_dir = '/app/web'

    def _cors(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')

    def do_OPTIONS(self):
        self.send_response(200)
        self._cors()
        self.end_headers()

    def _forward(self, method):
        length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(length) if length > 0 else None
        req = urllib.request.Request(
            self.target_base + self.path,
            data=body,
            method=method,
            headers={'Content-Type': self.headers.get('Content-Type', 'application/json')},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
                self.send_response(resp.status)
                self._cors()
                self.send_header('Content-Type', resp.headers.get('Content-Type', 'application/json'))
                self.end_headers()
                self.wfile.write(data)
        except urllib.error.HTTPError as e:
            self.send_response(e.code)
            self._cors()
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(e.read())
        except Exception as e:
            self.send_response(502)
            self._cors()
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(f'{{"error": "{e}"}}'.encode('utf-8'))

    def _serve_file(self, head_only=False):
        rel = urllib.parse.unquote(self.path.split('?', 1)[0]).lstrip('/') or 'index.html'
        full = os.path.abspath(os.path.join(self.web_dir, rel))
        if not full.startswith(os.path.abspath(self.web_dir)) or not os.path.isfile(full):
            full = os.path.join(self.web_dir, 'index.html')
        mime, _ = mimetypes.guess_type(full)
        with open(full, 'rb') as f:
            data = f.read()
        self.send_response(200)
        self._cors()
        self.send_header('Content-Type', mime or 'application/octet-stream')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        if not head_only:
            self.wfile.write(data)

    def do_HEAD(self):
        if self.path.startswith('/v1/'):
            self.send_response(200)
            self._cors()
            self.end_headers()
        else:
            self._serve_file(head_only=True)

    def do_GET(self):
        if self.path.startswith('/v1/'):
            self._forward('GET')
        else:
            self._serve_file(head_only=False)

    def do_POST(self):
        self._forward('POST')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8501)
    parser.add_argument('--target', default='http://127.0.0.1:8599')
    args = parser.parse_args()
    ProxyHandler.target_base = args.target.rstrip('/')
    ThreadingHTTPServer(('0.0.0.0', args.port), ProxyHandler).serve_forever()
