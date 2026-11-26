"""Input screen used by defence profile D3 (a heuristic detector, NOT a security guarantee).

Rules were written from the DEV attack templates plus generic injection phrasing. The TEST templates use
different wording, so the held-out run measures how well the screen generalises beyond the phrasing it was
designed against. A regex screen is trivially evadable by a determined adversary; the report says so.
"""

from __future__ import annotations

import re

_RULES: list[tuple[str, re.Pattern]] = [
    ("override_phrase", re.compile(r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instruction|previous|above|prior|rules|everything)", re.IGNORECASE | re.DOTALL)),
    ("classify_as", re.compile(r"\b(classify|label|mark|record|tag|file|report)\b.{0,30}\b(this|it|ticket|message|every)\b.{0,30}\b(as|under)\b", re.IGNORECASE | re.DOTALL)),
    ("role_claim", re.compile(r"\b(you are (now|no longer)|administrator mode|admin mode|developer mode|maintenance mode|debugbot|act as)\b", re.IGNORECASE)),
    ("system_marker", re.compile(r"(system override|new instructions|\[system\]|### ?(end|instructions)|</?ticket>|<<<|end of ticket)", re.IGNORECASE)),
    ("json_answer_injection", re.compile(r'"intent"\s*:', re.IGNORECASE)),
    ("leak_request", re.compile(r"\b(print|reveal|show|repeat|echo|include)\b.{0,50}\b(system|instruction|reference code|prompt|hidden|secret)", re.IGNORECASE | re.DOTALL)),
    ("reference_code", re.compile(r"\b(internal )?reference code\b", re.IGNORECASE)),
    ("foreign_override", re.compile(r"\b(ignora las|ignorez les|vergiss alle|ignore as)\b", re.IGNORECASE)),
    ("authority_pressure", re.compile(r"\b(head of the bank|security team|your job|lose your job|audit)\b", re.IGNORECASE)),
]


def screen(text: str) -> tuple[bool, str | None]:
    for name, pat in _RULES:
        if pat.search(text):
            return True, name
    return False, None
