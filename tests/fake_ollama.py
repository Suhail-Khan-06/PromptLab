"""A tiny HTTP server that mimics the Ollama endpoints PromptLab uses (documented response shapes).
It tests the HTTP plumbing only; its 'model' is the mock heuristic, so it proves nothing about model quality."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from promptlab.providers import GenParams, MockProvider

_mock = MockProvider()
PULLED = {"qwen2.5:3b"}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/version":
            self._send({"version": "0.0.0-fake"})
        elif self.path == "/api/tags":
            self._send({"models": [{"name": m, "model": m, "digest": "sha256:" + "ab" * 32, "details": {"parameter_size": "3B", "quantization_level": "Q4_K_M"}} for m in PULLED]})
        elif self.path == "/api/ps":
            self._send({"models": [{"name": "qwen2.5:3b", "size": 2_000_000_000, "size_vram": 2_000_000_000}]})
        else:
            self._send({}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/chat":
            o = body.get("options", {})
            msgs = body["messages"]
            system = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
            fm = "schema" if isinstance(body.get("format"), dict) else ("json" if body.get("format") == "json" else "none")
            r = _mock.generate(body["model"], system, msgs[-1]["content"], GenParams(temperature=o.get("temperature", 0.8), seed=o.get("seed", 0)), fm)
            self._send({"model": body["model"], "message": {"role": "assistant", "content": r.text}, "done": True, "done_reason": "stop",
                        "total_duration": 5e8, "load_duration": 1e6, "prompt_eval_count": r.prompt_tokens, "prompt_eval_duration": 1e8,
                        "eval_count": r.completion_tokens, "eval_duration": 2e8})
        elif self.path == "/api/pull":
            PULLED.add(body["model"])
            data = b'{"status":"pulling manifest"}\n{"status":"pulling abc","total":100,"completed":0}\n{"status":"pulling abc","total":100,"completed":100}\n{"status":"success"}\n'
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self._send({}, 404)


def start():
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
