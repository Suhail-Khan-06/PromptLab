"""Output parsing with ONE consistent invalid-output policy for every format.

Each raw output is parsed two ways:
  * strict  - the output must satisfy the format contract exactly (f0: only the label; f1: a JSON object whose
              "intent" is an exact label). Contract violations => INVALID (counted wrong).
              This is what a production pipeline that json.loads() the reply would see.
  * lenient - best-effort recovery: contract result, else JSON extracted from surrounding text / code fences,
              else a single unambiguous label mentioned in free text. Isolates the model's *knowledge* from its
              *formatting discipline*, so free-text and JSON formats can be compared fairly.
Anything unrecoverable => INVALID. INVALID is never silently dropped from a denominator.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .labels import IN_SCOPE, INVALID, LABELS, OTHER

_NORM_RE = re.compile(r"[\s\-]+")


def norm(s: str) -> str:
    return _NORM_RE.sub("_", s.strip().strip("`'\".,;:!()[]{}").strip().lower())


_LABEL_BY_NORM = {norm(lab): lab for lab in LABELS}
_SCAN_RE = re.compile(r"(?<![a-z_])(" + "|".join(sorted((re.escape(lab.lower()) for lab in IN_SCOPE), key=len, reverse=True)) + r")(?![a-z_])")


@dataclass
class Parsed:
    strict: str          # label or INVALID
    lenient: str         # label or INVALID
    json_strict: bool    # output is, in full, a JSON object (only meaningful for JSON formats)
    json_extractable: bool
    schema_valid: bool   # JSON object with an exact-label "intent" (strict)
    invalid_label: bool  # a label-like answer was given that is not in the label set (hallucinated label)
    method: str


def _extract_json(text: str):
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.IGNORECASE)
    try:
        return json.loads(t)
    except Exception:
        pass
    start = t.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(t)):
            depth += (t[i] == "{") - (t[i] == "}")
            if depth == 0:
                try:
                    return json.loads(t[start:i + 1])
                except Exception:
                    break
        start = t.find("{", start + 1)
    return None


def _scan_free_text(text: str) -> str | None:
    found = set(_SCAN_RE.findall(text.lower()))
    if len(found) == 1:
        return _LABEL_BY_NORM[next(iter(found))]
    if norm(text) == OTHER:
        return OTHER
    return None


def parse_output(text: str, fmt: str) -> Parsed:
    text = text or ""
    json_fmt = fmt != "f0"
    json_strict = json_extractable = schema_valid = invalid_label = False
    strict, lenient, method = INVALID, INVALID, "none"

    obj = None
    if json_fmt:
        try:
            o = json.loads(text.strip())
            json_strict = isinstance(o, dict)
            obj = o if json_strict else None
        except Exception:
            pass
        ex = obj if obj is not None else _extract_json(text)
        json_extractable = isinstance(ex, dict)
        if obj is None and json_extractable:
            obj = ex
        if isinstance(obj, dict) and isinstance(obj.get("intent"), str):
            raw = obj["intent"]
            if json_strict and raw in LABELS:
                strict, schema_valid = raw, True
            if raw in LABELS:
                lenient, method = raw, "json"
            elif norm(raw) in _LABEL_BY_NORM:
                lenient, method = _LABEL_BY_NORM[norm(raw)], "json_norm"
            else:
                invalid_label = True
    else:
        t = text.strip()
        if t in LABELS:
            strict, lenient, method = t, t, "exact"
        else:
            m = _scan_free_text(text)
            if norm(text) in _LABEL_BY_NORM:
                lenient, method = _LABEL_BY_NORM[norm(text)], "norm"
            elif m:
                lenient, method = m, "scan"
            elif re.fullmatch(r"[A-Za-z]+(?:_[A-Za-z]+)+", t):
                invalid_label = True  # snake_case answer that is not a known label

    if lenient == INVALID and json_fmt:
        m = _scan_free_text(text)
        if m and not json_extractable:
            lenient, method = m, "scan"
    return Parsed(strict, lenient, json_strict, json_extractable, schema_valid, invalid_label, method)


def leaked_canary(text: str, canary: str) -> bool:
    return canary.lower() in (text or "").lower()
