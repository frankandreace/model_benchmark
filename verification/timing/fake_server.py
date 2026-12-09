"""Fake OpenAI-compatible chat server with a known latency and known token counts.

Each /v1/chat/completions call sleeps DELAY seconds, then answers with
PROMPT_TOKENS / COMPLETION_TOKENS in `usage`. Calls made by the judge (their
prompt contains "Reply with exactly one word") answer CORRECT, so judged
benchmarks score; everything else answers "ANSWER: 1".

Usage: python fake_server.py [port] [delay_seconds]
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
DELAY = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
PROMPT_TOKENS, COMPLETION_TOKENS = 100, 50
calls = 0
lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # quiet
        pass

    def do_GET(self):
        body = json.dumps({"calls": calls}).encode() if self.path == "/calls" else b"{}"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        global calls
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        with lock:
            calls += 1
        time.sleep(DELAY)
        text = json.dumps(req.get("messages", []))
        content = "CORRECT" if "Reply with exactly one word" in text else "ANSWER: 1"
        body = json.dumps({
            "id": f"fake-{calls}", "object": "chat.completion", "created": int(time.time()),
            "model": req.get("model", "fake"),
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": COMPLETION_TOKENS,
                      "total_tokens": PROMPT_TOKENS + COMPLETION_TOKENS},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
