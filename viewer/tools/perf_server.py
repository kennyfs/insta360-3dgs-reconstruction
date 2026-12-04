#!/usr/bin/env python3
"""Local test server for viewer performance work.

Serves the viewer code from this repo on top of a served viewer folder that holds the data (lib/, scenes/,
scenes.json), so the code under test is always the working tree and the scene files are never copied.
A page opened with ?bench=... posts its results to /bench; each result is appended as one JSON line to --out.

    perf_server.py --data ~/toyo_view --port 8080 --out scratch/bench/toyo.jsonl

It binds to 127.0.0.1 only. For a phone, forward the port with `adb reverse tcp:8080 tcp:8080` and open
http://localhost:8080/ there: localhost is a secure context, which the bench needs for the screen wake lock.
"""
import argparse
import json
import os
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="served viewer folder with lib/, scenes/ and scenes.json")
    ap.add_argument("--code", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."),
                    help="folder with index.html and the modules (default: viewer/ of this repo)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--out", default="bench.jsonl", help="file that collects the posted bench results")
    ap.add_argument("--cache-scenes", action="store_true",
                    help="let the browser cache scenes/ (an hour), so a reload times decoding, not the transfer: "
                         "adb reverse over Wi-Fi moves about 0.5 MB/s")
    args = ap.parse_args()
    data, code = os.path.abspath(os.path.expanduser(args.data)), os.path.abspath(args.code)

    class Handler(SimpleHTTPRequestHandler):
        def translate_path(self, path):
            rel = path.split("?", 1)[0].split("#", 1)[0].lstrip("/") or "index.html"
            # A top-level file that exists in the code folder (index.html, the modules) wins over the served copy.
            root = code if "/" not in rel and os.path.isfile(os.path.join(code, rel)) else data
            full = os.path.normpath(os.path.join(root, rel))
            return full if full.startswith(root + os.sep) else os.path.join(root, "not-found")

        def end_headers(self):
            # The code changes between runs: a cached module would make an "after" run measure the old code.
            cache = args.cache_scenes and self.path.split("?", 1)[0].startswith("/scenes/")
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            super().end_headers()

        def do_POST(self):
            if self.path.split("?", 1)[0] != "/bench":
                self.send_error(404)
                return
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            try:
                rec = json.loads(body)
            except ValueError:
                self.send_error(400)
                return
            rec["received"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            rec["ua"] = self.headers.get("User-Agent", "")
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.send_response(204)
            self.end_headers()

        def log_message(self, fmt, *a):
            if self.command == "POST":
                super().log_message(fmt, *a)

    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
