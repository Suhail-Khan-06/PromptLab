"""Experiment specifications (YAML, pre-registered before running) and prompt resolution."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from .prompts import PromptSel
from .providers import GenParams


class Cond(BaseModel):
    id: str
    prompt: dict = Field(default_factory=dict)      # partial override of the experiment's base prompt
    params: dict = Field(default_factory=dict)      # partial override of the experiment's params
    seeds: list[int] | None = None
    format_mode: str | None = None                  # none | json | schema
    model: str | None = None
    provider: str | None = None
    items: list[str] | None = None                  # clean | attack | attack_clean


class Experiment(BaseModel):
    id: str
    title: str
    hypothesis: str
    primary_metric: str                             # a key of analysis.INDICATORS
    secondary_metrics: list[str] = Field(default_factory=list)
    expected: str = "increase"                      # increase | decrease | change
    split: str = "dev"
    n: int | None = None                            # clean items, or attack items for attack experiments
    model: str = "qwen2.5:3b"
    provider: str = "ollama"
    params: dict = Field(default_factory=dict)
    seeds: list[int] = Field(default_factory=lambda: [0])
    format_mode: str = "none"
    items: list[str] = Field(default_factory=lambda: ["clean"])
    base_prompt: dict = Field(default_factory=dict)
    select_prompt_from: str | None = None           # experiment id whose best dev variant is the base, or "@frozen"
    compare: str = "baseline"                       # baseline | adjacent
    baseline: str | None = None
    conditions: list[Cond]
    optional: bool = False


def load_experiment(root: Path, exp_id: str) -> Experiment:
    p = root / "experiments" / f"{exp_id}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"No experiment spec {p}")
    return Experiment(**yaml.safe_load(p.read_text(encoding="utf-8")))


def list_experiments(root: Path) -> list[str]:
    return sorted(p.stem for p in (root / "experiments").glob("*.yaml"))


def frozen_path(root: Path) -> Path:
    return root / "frozen.json"


def resolve_base_prompt(root: Path, exp: Experiment) -> dict:
    """Selected prompt (from a dev experiment or the frozen file) first, then the experiment's explicit overrides."""
    base: dict = {}
    src = exp.select_prompt_from
    if src == "@frozen":
        fz = json.loads(frozen_path(root).read_text(encoding="utf-8"))
        base.update(fz["prompt"])
    elif src:
        from .analysis import select_best_prompt  # local import avoids a cycle
        base.update({k: v for k, v in select_best_prompt(root, src).items() if not k.startswith("_")})
    base.update(exp.base_prompt)
    return base


def resolve_condition(root: Path, exp: Experiment, cond: Cond, base: dict) -> dict:
    sel = PromptSel(**{**base, **cond.prompt})
    params = GenParams(**{**exp.params, **cond.params})
    return {
        "cond": cond.id, "sel": sel, "params": params, "model": cond.model or exp.model,
        "provider": cond.provider or exp.provider, "format_mode": cond.format_mode or exp.format_mode,
        "seeds": cond.seeds if cond.seeds is not None else exp.seeds, "items": cond.items or exp.items,
    }
