"""Serve the local interactive explorer using the Python standard library."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
from time import perf_counter
from urllib.parse import urlparse

from .agent import TargetPacket
from .demo import example_record
from .engine import Engine, Query
from .postings import STAGE_OPTIONS


def handler(engine):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, value):
            payload = json.dumps(value).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/record":
                record = engine.record
                self.send_json(200, {
                    "epochs": len(record.states), "epoch_seconds": record.epoch_seconds,
                    "states": record.states.tolist(), "state_names": STAGE_OPTIONS,
                    "scores": record.scores.tolist(), "observed": record.observed.tolist(),
                    "modalities": record.modalities, "events": record.events,
                })
                return
            names = {"/": "index.html", "/style.css": "style.css", "/app.js": "app.js"}
            if path not in names:
                self.send_error(404)
                return
            content = files("somnomemory").joinpath("web", names[path]).read_bytes()
            mime = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}
            suffix = "." + names[path].rsplit(".", 1)[1]
            self.send_response(200)
            self.send_header("Content-Type", mime[suffix] + "; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_POST(self):
            if self.path != "/api/query":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8192:
                    raise ValueError("invalid request size")
                body = json.loads(self.rfile.read(length))
                query = Query(
                    event=body["event"], interval=tuple(body["interval"]),
                    states=tuple(body.get("states", ())),
                    modalities=tuple(body.get("modalities", ())), k=body.get("k", 5),
                )
                started = perf_counter()
                result = engine.query(query, body.get("executor", "postings"))
                elapsed = (perf_counter() - started) * 1000
                reference = engine.query(query, "scan")
                scores = [row["score"] for row in result["evidence"]]
                expected = [row["score"] for row in reference["evidence"]]
                result["matches_scan"] = scores == expected
                result["elapsed_ms"] = elapsed
                result["packet"] = TargetPacket.from_result(result).context()
                self.send_json(200, result)
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
                self.send_json(400, {"error": str(error)})

        def log_message(self, format, *args):
            return

    return Handler


def main():
    parser = argparse.ArgumentParser(description="SomnoMemory local query explorer")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    engine = Engine(example_record())
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(engine))
    print(f"SomnoMemory explorer at http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
