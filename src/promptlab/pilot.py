"""S0 pilot: measure throughput, determinism and floor/ceiling on a 30-ticket slice before sizing experiments."""

from __future__ import annotations

import json
from pathlib import Path

from .analysis import analyze, load
from .providers import OllamaProvider
from .runner import run_experiment, runs_dir
from .spec import load_experiment


def run_pilot(root: Path, model: str, workers: int = 1, log=print) -> dict:
    exp = load_experiment(root, "pilot")
    exp.model = model
    rec_dir = runs_dir(root, "pilot")
    if rec_dir.exists():  # a pilot is a fresh measurement for the current model
        for f in rec_dir.glob("*"):
            f.unlink()
    run_experiment(root, exp, workers=workers, log=log)
    a = analyze(root, "pilot")
    recs, _ = load(root, "pilot")
    by = {}
    for r in recs:
        by.setdefault(r["cond"], {})[r["item_id"]] = r
    a_txt, b_txt = by.get("p_v4", {}), by.get("p_v4_repeat", {})
    same = [a_txt[i]["text"] == b_txt[i]["text"] for i in a_txt if i in b_txt]
    gpu = {}
    try:
        gpu = OllamaProvider().gpu_info(model)
    except Exception:
        pass
    summ = {"model": model, "workers": workers, "conditions": {}, "greedy_repeat_identical_rate": sum(same) / len(same) if same else None, "gpu": gpu}
    for c, s in a["summaries"].items():
        summ["conditions"][c] = {k: s.get(k) for k in ("strict_acc", "lenient_acc", "schema_valid_rate", "strict_invalid_rate", "latency_p50_s", "latency_p95_s",
                                                       "mean_prompt_tokens", "mean_completion_tokens", "gen_tokens_per_s", "n_items")}
    lat = [s["latency_p50_s"] for c, s in a["summaries"].items() if c in ("p_v5", "p_v4")]
    summ["sec_per_call_est"] = max(lat) if lat else None
    (rec_dir / "pilot_summary.json").write_text(json.dumps(summ, indent=2, default=str), encoding="utf-8")
    return summ


def _f(v, d=2) -> str:
    return "-" if v is None or v != v else f"{v:.{d}f}"


def print_pilot(summ: dict, log=print) -> None:
    log("\n=== PILOT SUMMARY (30 dev tickets per condition) ===")
    log(f"model: {summ['model']}   GPU offload: {summ['gpu'].get('pct_on_gpu', 'unknown')}%")
    log(f"{'cond':<14}{'strict':>8}{'lenient':>9}{'schema':>8}{'p50 s':>8}{'p95 s':>8}{'tok/s':>8}{'prompt tok':>11}")
    for c, s in summ["conditions"].items():
        log(f"{c:<14}{_f(s['strict_acc']):>8}{_f(s['lenient_acc']):>9}{_f(s['schema_valid_rate']):>8}{_f(s['latency_p50_s']):>8}"
            f"{_f(s['latency_p95_s']):>8}{_f(s['gen_tokens_per_s'], 1):>8}{_f(s['mean_prompt_tokens'], 0):>11}")
    log(f"greedy repeat identical outputs: {summ['greedy_repeat_identical_rate']}")
