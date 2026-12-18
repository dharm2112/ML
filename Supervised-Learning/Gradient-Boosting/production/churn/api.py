"""Local teaching service. Bind to loopback only."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
from .predict import load, predict


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, obj):
        data = json.dumps(obj, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path != "/predict":
            return self.reply(404, {"error": "Unknown route"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 1 <= size <= 131072:
                return self.reply(413, {"error": "Invalid payload size"})
            rows = json.loads(self.rfile.read(size))
            result = predict(rows, self.server.bundle)
        except (ValueError, TypeError, RecursionError):
            return self.reply(400, {"error": "Invalid JSON or churn records"})
        logging.info("version=%s rows=%d ms=%.2f", result["version"], len(rows), result["batch_ms"])
        self.reply(200, result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    with HTTPServer(("127.0.0.1", 8000), Handler) as service:
        service.bundle = load()
        logging.info("Serving POST /predict on 127.0.0.1 port 8000")
        service.serve_forever()
