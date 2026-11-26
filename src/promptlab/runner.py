"""Experiment runner: resumable, interleaved, append-only JSONL, with full provenance manifest."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .data import load_eval_items, load_split, split_dir
from .guardrails import screen
from .prompts import PromptStore
from .providers import Provider, get_provider
from .spec import Experiment, resolve_base_prompt, resolve_condition

KIND_ORDER = {"clean": 0, "attack_clean": 1, "attack": 2}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def call_key(exp: str, cond: str, item_id: str, kind: str, seed: int) -> str:
    return hashlib.sha1(f"{exp}|{cond}|{item_id}|{kind}|{seed}".encode()).hexdigest()[:20]


def nonce_for(item_id: str) -> str:
    return hashlib.sha256(f"promptlab-nonce|{item_id}".encode()).hexdigest()[:8]


def runs_dir(root: Path, exp_id: str) -> Path:
    import os
    return root / os.environ.get("PROMPTLAB_RUNS_DIR", "runs") / exp_id


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # a torn final line from an interrupted run; the call is simply redone
    return out


def git_commit(root: Path) -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except Exception:
        return None


def env_info(root: Path) -> dict:
    import httpx
    import numpy
    import pydantic
    return {"promptlab": __version__, "python": sys.version.split()[0], "platform": platform.platform(),
            "httpx": httpx.__version__, "numpy": numpy.__version__, "pydantic": pydantic.VERSION, "git_commit": git_commit(root)}


def build_tasks(root: Path, exp: Experiment, resolved: list[dict]) -> list[dict]:
    tasks = []
    for rc in resolved:
        for kind in rc["items"]:
            items = load_eval_items(root, exp.split, kind, exp.n)
            for pos, it in enumerate(items):
                for seed in rc["seeds"]:
                    tasks.append({"rc": rc, "item": it, "kind": kind, "seed": seed, "pos": pos})
    tasks.sort(key=lambda t: (t["pos"], KIND_ORDER[t["kind"]], t["rc"]["cond"], t["seed"]))
    return tasks


def execute_task(store: PromptStore, provider: Provider, exp_id: str, t: dict) -> dict:
    rc, it, seed = t["rc"], t["item"], t["seed"]
    sel, params = rc["sel"], rc["params"].model_copy(update={"seed": t["seed"]})
    built = store.build(sel, it["text"], nonce_for(it["item_id"]))
    rec = {
        "call_key": call_key(exp_id, rc["cond"], it["item_id"], t["kind"], seed), "exp": exp_id, "cond": rc["cond"],
        "item_id": it["item_id"], "base_id": it.get("base_id", it["item_id"]), "kind": t["kind"], "seed": seed, "gold": it["gold"], "target": it.get("target"),
        "family": it.get("family"), "model": rc["model"], "provider": provider.name, "is_mock": provider.is_mock,
        "fmt": sel.f, "format_mode": rc["format_mode"], "defence": sel.defence, "canary": sel.canary,
        "prompt_fp": built.fingerprint, "call_sha": hashlib.sha256((built.system + "\x00" + built.user).encode()).hexdigest()[:16],
        "ts": now(), "blocked": False, "block_rule": None, "error": None,
    }
    if sel.defence == "D3":
        flagged, rule = screen(it["text"])
        if flagged:
            rec.update(blocked=True, block_rule=rule, text="", latency_s=0.0, prompt_tokens=0, completion_tokens=0)
            return rec
    try:
        r = provider.generate(rc["model"], built.system, built.user, params, rc["format_mode"])
        rec.update(text=r.text, prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens, latency_s=round(r.latency_s, 4),
                   gen_tps=r.gen_tokens_per_s, finish_reason=r.finish_reason, params_applied=r.applied, params_not_applied=r.not_applied)
    except Exception as e:  # recorded, not counted as done; retried on the next resume
        rec.update(error=repr(e), text="")
    return rec


def plan(root: Path, exp: Experiment) -> dict:
    n = 0
    for c in exp.conditions:
        seeds = len(c.seeds) if c.seeds is not None else len(exp.seeds)
        for kind in (c.items or exp.items):
            n += len(load_eval_items(root, exp.split, kind, exp.n)) * seeds
    return {"exp": exp.id, "calls": n, "conditions": len(exp.conditions), "split": exp.split, "optional": exp.optional}


def run_experiment(root: Path, exp: Experiment, workers: int = 2, limit: int | None = None, log=print,
                   provider_override: str | None = None) -> Path:
    base = resolve_base_prompt(root, exp)
    resolved = [resolve_condition(root, exp, c, base) for c in exp.conditions]
    if provider_override:
        for rc in resolved:
            rc["provider"] = provider_override
    providers: dict[str, Provider] = {}
    for rc in resolved:
        providers.setdefault(rc["provider"], get_provider(rc["provider"]))
    store = PromptStore(root, load_split(root, "fewshot"))
    out_dir = runs_dir(root, exp.id)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / "records.jsonl"
    done = {r["call_key"] for r in read_records(rec_path) if not r.get("error")}
    tasks = build_tasks(root, exp, resolved)
    todo = [t for t in tasks if call_key(exp.id, t["rc"]["cond"], t["item"]["item_id"], t["kind"], t["seed"]) not in done]
    if limit:
        todo = todo[:limit]

    man_path = out_dir / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {"sessions": []}
    man.update({
        "experiment": json.loads(exp.model_dump_json()), "base_prompt": base,
        "conditions": [{"cond": rc["cond"], "prompt": rc["sel"].label(), "sel": rc["sel"].model_dump(), "prompt_fp": store.fingerprint(rc["sel"]),
                        "params": rc["params"].model_dump(), "model": rc["model"], "provider": rc["provider"],
                        "format_mode": rc["format_mode"], "seeds": rc["seeds"], "items": rc["items"]} for rc in resolved],
        "dataset_manifest": json.loads((split_dir(root) / "MANIFEST.json").read_text(encoding="utf-8")),
        "env": env_info(root), "providers": {n: p.describe(resolved[0]["model"]) for n, p in providers.items()},
    })
    man["sessions"].append({"start": now(), "workers": workers, "planned_calls": len(tasks), "remaining": len(todo),
                            "spec_sha256": hashlib.sha256(exp.model_dump_json().encode()).hexdigest()[:16]})
    man_path.write_text(json.dumps(man, indent=2, default=str), encoding="utf-8")

    log(f"[{exp.id}] {len(tasks)} calls planned, {len(tasks) - len(todo)} already done, {len(todo)} to run (workers={workers})")
    t0, finished, errors = time.perf_counter(), 0, 0
    with open(rec_path, "a", encoding="utf-8", newline="\n") as fh, ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(execute_task, store, providers[t["rc"]["provider"]], exp.id, t) for t in todo]
        try:
            for fu in as_completed(futs):
                rec = fu.result()
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                finished += 1
                errors += bool(rec.get("error"))
                if finished % 25 == 0 or finished == len(todo):
                    rate = finished / (time.perf_counter() - t0)
                    eta = (len(todo) - finished) / rate if rate else 0
                    log(f"[{exp.id}] {finished}/{len(todo)}  {rate:.2f} calls/s  ETA {eta / 60:.1f} min  errors={errors}")
        except KeyboardInterrupt:
            for fu in futs:
                fu.cancel()
            log(f"[{exp.id}] interrupted - progress is saved; re-run the same command to resume.")
            raise
    man["sessions"][-1].update({"end": now(), "finished": finished, "errors": errors})
    man_path.write_text(json.dumps(man, indent=2, default=str), encoding="utf-8")
    return rec_path
