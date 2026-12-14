"""Local, loopback-only teaching server."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from .predict import predict
from .utils import load, logger


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/predict":
            return self.reply(404, {"error": "Unknown route"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 65536:
                return self.reply(413, {"error": "Expected 1 to 65536 bytes"})
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict) or set(data) != {"texts"}:
                raise ValueError("Expected texts field")
            rows = predict(data["texts"], self.server.bundle)
        except (ValueError, TypeError, RecursionError):
            return self.reply(400, {"error": "Invalid JSON or message batch"})
        self.reply(200, {"version": self.server.bundle["version"], "predictions": rows})


def server(bundle, port=8000):
    service = HTTPServer(("127.0.0.1", port), Handler)
    service.bundle = bundle
    return service


if __name__ == "__main__":
    with server(load()) as service:
        logger().info("Listening on http://127.0.0.1:8000/predict")
        service.serve_forever()
