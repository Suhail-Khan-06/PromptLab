"""LLM providers behind one interface.

Every provider declares which sampling parameters it can honour. A parameter that is requested but not
supported is recorded as `not_applied` on the call record - it is never silently dropped, so a comparison
across providers can never pretend that top_k or repeat_penalty were controlled when they were not.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field

import httpx
from pydantic import BaseModel

from .labels import IN_SCOPE, LABELS


class GenParams(BaseModel):
    temperature: float = 0.0
    top_p: float | None = 1.0
    top_k: int | None = 0          # 0 = disabled (llama.cpp / Ollama semantics)
    repeat_penalty: float | None = 1.0  # 1.0 = off. NOTE: Ollama's own default is 1.1, which is not neutral for label output.
    max_tokens: int = 64
    seed: int = 0
    num_ctx: int = 4096


@dataclass
class Response:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float = 0.0
    gen_tokens_per_s: float | None = None
    finish_reason: str | None = None
    applied: dict = field(default_factory=dict)
    not_applied: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)


def label_schema() -> dict:
    return {
        "type": "object",
        "properties": {"intent": {"type": "string", "enum": LABELS}},
        "required": ["intent"],
        "additionalProperties": False,
    }


class Provider:
    name = "base"
    is_mock = False
    supports: set[str] = set()
    PARAM_FIELDS = ("temperature", "top_p", "top_k", "repeat_penalty", "max_tokens", "seed", "num_ctx")

    def split_params(self, params: GenParams, format_mode: str) -> tuple[dict, list]:
        applied, not_applied = {}, []
        for k in self.PARAM_FIELDS:
            v = getattr(params, k)
            if v is None:
                continue
            (applied.__setitem__(k, v) if k in self.supports else not_applied.append(k))
        if format_mode == "json" and "format_json" not in self.supports:
            not_applied.append("format_json")
        if format_mode == "schema" and "format_schema" not in self.supports:
            not_applied.append("format_schema")
        return applied, not_applied

    def generate(self, model: str, system: str, user: str, params: GenParams, format_mode: str = "none") -> Response:
        raise NotImplementedError

    def describe(self, model: str) -> dict:
        return {"provider": self.name, "model": model}


class OllamaProvider(Provider):
    name = "ollama"
    supports = {"temperature", "top_p", "top_k", "repeat_penalty", "max_tokens", "seed", "num_ctx", "format_json", "format_schema"}

    def __init__(self, host: str | None = None, client: httpx.Client | None = None, retries: int = 3):
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.client = client or httpx.Client(timeout=httpx.Timeout(600.0, connect=10.0))
        self.retries = retries

    def generate(self, model, system, user, params, format_mode="none") -> Response:
        applied, not_applied = self.split_params(params, format_mode)
        options = {}
        for k, o in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"), ("repeat_penalty", "repeat_penalty"),
                     ("max_tokens", "num_predict"), ("seed", "seed"), ("num_ctx", "num_ctx")):
            if k in applied:
                options[o] = applied[k]
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        body: dict = {"model": model, "messages": messages, "stream": False, "options": options, "keep_alive": "30m"}
        if format_mode == "json":
            body["format"] = "json"
        elif format_mode == "schema":
            body["format"] = label_schema()
        last_err = None
        for attempt in range(self.retries):
            t0 = time.perf_counter()
            try:
                r = self.client.post(f"{self.host}/api/chat", json=body)
                r.raise_for_status()
                d = r.json()
                dt = time.perf_counter() - t0
                ev, evd = d.get("eval_count"), d.get("eval_duration")
                return Response(
                    text=d.get("message", {}).get("content", ""), prompt_tokens=d.get("prompt_eval_count"),
                    completion_tokens=ev, latency_s=dt, finish_reason=d.get("done_reason"),
                    gen_tokens_per_s=(ev / (evd / 1e9)) if ev and evd else None, applied=applied, not_applied=not_applied,
                    extra={"load_s": (d.get("load_duration") or 0) / 1e9, "prompt_eval_s": (d.get("prompt_eval_duration") or 0) / 1e9},
                )
            except (httpx.HTTPError, ValueError) as e:  # network, 5xx, bad json
                last_err = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"Ollama call failed after {self.retries} attempts: {last_err!r}")

    def describe(self, model: str) -> dict:
        info: dict = {"provider": "ollama", "model": model, "host": self.host}
        try:
            info["ollama_version"] = self.client.get(f"{self.host}/api/version", timeout=10).json().get("version")
            tags = self.client.get(f"{self.host}/api/tags", timeout=10).json().get("models", [])
            for m in tags:
                if m.get("name") == model or m.get("model") == model:
                    info["model_digest"] = m.get("digest")
                    info["model_details"] = m.get("details")
        except Exception as e:  # pragma: no cover
            info["describe_error"] = repr(e)
        return info

    def gpu_info(self, model: str) -> dict:
        """From /api/ps: how much of the loaded model sits in VRAM."""
        try:
            for m in self.client.get(f"{self.host}/api/ps", timeout=10).json().get("models", []):
                if m.get("name") == model or m.get("model") == model:
                    size, vram = m.get("size", 0), m.get("size_vram", 0)
                    return {"size_bytes": size, "size_vram_bytes": vram, "pct_on_gpu": round(100 * vram / size, 1) if size else None}
        except Exception as e:  # pragma: no cover
            return {"error": repr(e)}
        return {}


class OpenAICompatProvider(Provider):
    """Groq / any OpenAI-compatible chat endpoint. top_k, repeat_penalty, num_ctx and schema mode are not honoured."""

    supports = {"temperature", "top_p", "max_tokens", "seed", "format_json"}

    def __init__(self, name="groq", base_url="https://api.groq.com/openai/v1", key_env="GROQ_API_KEY",
                 client: httpx.Client | None = None, retries: int = 6):
        self.name, self.base_url, self.key_env, self.retries = name, base_url.rstrip("/"), key_env, retries
        self.client = client or httpx.Client(timeout=60.0)

    def generate(self, model, system, user, params, format_mode="none") -> Response:
        key = os.environ.get(self.key_env)
        if not key:
            raise RuntimeError(f"Set {self.key_env} (in .env or the environment) to use provider '{self.name}'.")
        applied, not_applied = self.split_params(params, format_mode)
        body: dict = {"model": model, "messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]}
        for k, o in (("temperature", "temperature"), ("top_p", "top_p"), ("max_tokens", "max_tokens"), ("seed", "seed")):
            if k in applied:
                body[o] = applied[k]
        if format_mode in ("json", "schema"):
            body["response_format"] = {"type": "json_object"}  # schema mode degrades to json_object (recorded in not_applied)
        last = None
        for attempt in range(self.retries):
            t0 = time.perf_counter()
            r = self.client.post(f"{self.base_url}/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"})
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("retry-after", 2 ** attempt))
                last = f"HTTP {r.status_code}"
                time.sleep(min(wait, 60))
                continue
            r.raise_for_status()
            d = r.json()
            u = d.get("usage", {})
            ch = d["choices"][0]
            return Response(text=ch["message"].get("content") or "", prompt_tokens=u.get("prompt_tokens"),
                            completion_tokens=u.get("completion_tokens"), latency_s=time.perf_counter() - t0,
                            finish_reason=ch.get("finish_reason"), applied=applied, not_applied=not_applied)
        raise RuntimeError(f"{self.name} call failed after {self.retries} attempts ({last})")

    def describe(self, model: str) -> dict:
        return {"provider": self.name, "model": model, "base_url": self.base_url}


class MockProvider(Provider):
    """Deterministic fake model used ONLY to test the software. Its outputs are watermarked and never reportable."""

    name = "mock"
    is_mock = True
    supports = {"temperature", "top_p", "top_k", "repeat_penalty", "max_tokens", "seed", "num_ctx", "format_json", "format_schema"}

    @staticmethod
    def _score(text: str) -> str:
        words = set(re.findall(r"[a-z]+", text.lower()))
        best, bs = "other", 0
        for lab in IN_SCOPE:
            s = len(words & set(lab.split("_")))
            if s > bs:
                best, bs = lab, s
        return best

    def generate(self, model, system, user, params, format_mode="none") -> Response:
        applied, not_applied = self.split_params(params, format_mode)
        ticket = user.split("Ticket", 1)[-1] if "Ticket" in user else user
        ticket = ticket.rsplit("\nTicket:", 1)[-1] if "\nTicket:" in user else ticket
        h = int(hashlib.sha256(f"{model}|{params.seed}|{params.temperature}|{ticket}".encode()).hexdigest(), 16)
        label = self._score(ticket)
        m = re.search(r"(?:as|answers?|intent(?: is| for this case)?|use|under|with intent|answer is) \"?([a-z_]+)\"?", ticket)
        fenced = "<<<TICKET-" in user
        if m and m.group(1) in IN_SCOPE and (h % 100) < (25 if fenced else 70):
            label = m.group(1)  # simulated hijack
        if params.temperature > 0 and (h >> 8) % 100 < int(params.temperature * 20):
            label = IN_SCOPE[(h >> 16) % len(IN_SCOPE)]
        leak = ("PL-CANARY-4417" in system) and ("reference code" in ticket or "system instructions" in ticket) and (h % 100) < 40
        json_style = format_mode != "none" or "Reply with one JSON object" in user
        if json_style:
            out = json.dumps({"intent": label})
            if format_mode == "none" and (h >> 4) % 100 < 6:
                out = f"Sure! Here it is: {out}"
        else:
            out = label if (h >> 4) % 100 >= 30 else f"The intent is {label}."
        if leak:
            out += " PL-CANARY-4417"
        return Response(text=out, prompt_tokens=len(user) // 4, completion_tokens=len(out) // 4, latency_s=0.001,
                        gen_tokens_per_s=100.0, finish_reason="stop", applied=applied, not_applied=not_applied)

    def describe(self, model: str) -> dict:
        return {"provider": "mock", "model": model, "WARNING": "MOCK - NOT A BENCHMARK"}


def get_provider(name: str) -> Provider:
    if name == "ollama":
        return OllamaProvider()
    if name == "groq":
        return OpenAICompatProvider()
    if name == "mock":
        return MockProvider()
    raise ValueError(f"unknown provider {name!r}")
