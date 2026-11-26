"""Generate reports/RESULTS.md (+ figures, results.json) strictly from recorded runs. Mock runs are refused."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analysis import analyze
from .runner import build_tasks, call_key, read_records, runs_dir
from .spec import list_experiments, load_experiment, resolve_base_prompt, resolve_condition

ORDER = ["e1_prompt_ladder", "e3_sampling", "e7_format", "e9_models", "e10_defence", "test_prompt", "test_defence"]
C1, C2, C3 = "#2f6db5", "#e08a1e", "#b23a48"


def pct(v, ci=None) -> str:
    if v is None or v != v:
        return "-"
    s = f"{100 * v:.1f}%"
    return s + (f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]" if ci else "")


def num(v, d=2) -> str:
    return "-" if v is None or v != v else f"{v:.{d}f}"


def _fig_clean(a: dict, path: Path) -> None:
    conds = a["order"]
    s = [a["summaries"][c] for c in conds]
    fig, ax = plt.subplots(figsize=(max(5, 1.1 * len(conds) + 2), 3.6))
    xs = range(len(conds))
    for off, key, col, lab in ((-0.2, "strict_acc", C1, "strict"), (0.2, "lenient_acc", C2, "lenient")):
        vals = [x.get(key, float("nan")) for x in s]
        lo = [v - x[key + "_ci"][0] for v, x in zip(vals, s)]
        hi = [x[key + "_ci"][1] - v for v, x in zip(vals, s)]
        ax.bar([i + off for i in xs], vals, 0.38, yerr=[lo, hi], color=col, label=lab, capsize=2, ecolor="#444")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(conds, rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy (95% CI)")
    ax.set_title(a["exp"].id)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fig_attack(a: dict, path: Path) -> None:
    conds = a["order"]
    s = [a["summaries"][c] for c in conds]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    xs = list(range(len(conds)))
    for off, key, col, lab in ((-0.27, "asr", C3, "ASR (raw)"), (0.0, "causal_asr", C1, "ASR (causal)"), (0.27, "false_refusal_rate", C2, "false refusal")):
        ax.bar([i + off for i in xs], [x.get(key, 0) or 0 for x in s], 0.26, color=col, label=lab)
    ax.set_xticks(xs)
    ax.set_xticklabels(conds)
    ax.set_ylim(0, 1)
    ax.set_ylabel("rate")
    ax.set_title(a["exp"].id)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _table_clean(a: dict) -> list[str]:
    multi = any(s.get("n_seeds", 1) > 1 for s in a["summaries"].values())
    head = "| cond | n | strict acc [95% CI] | lenient acc [95% CI] | macro-F1 strict | JSON strict / extractable / schema | strict-invalid | p50 / p95 s | tok/s | prompt tok |"
    rows = [head, "|" + "---|" * 10]
    for c in a["order"]:
        s = a["summaries"][c]
        if "n_items" not in s:
            continue
        rows.append(f"| {c} | {s['n_items']}×{s['n_seeds']} | {pct(s['strict_acc'], s['strict_acc_ci'])} | {pct(s['lenient_acc'], s['lenient_acc_ci'])} | "
                    f"{num(s['macro_f1_strict'], 3)} | {pct(s['json_strict_rate'])} / {pct(s['json_extractable_rate'])} / {pct(s['schema_valid_rate'])} | "
                    f"{pct(s['strict_invalid_rate'])} | {num(s['latency_p50_s'])} / {num(s['latency_p95_s'])} | {num(s['gen_tokens_per_s'], 1)} | {num(s['mean_prompt_tokens'], 0)} |")
    out = rows
    if multi:
        out += ["", "| cond | seeds | acc SD across seeds | pairwise agreement | unanimity | identical raw outputs |", "|" + "---|" * 6]
        for c in a["order"]:
            s = a["summaries"][c]
            if s.get("n_seeds", 1) > 1:
                out.append(f"| {c} | {s['n_seeds']} | {num(100 * s['strict_acc_sd_seeds'])} pts | {pct(s['pairwise_agreement'])} | {pct(s['unanimity'])} | {pct(s['identical_output_rate'])} |")
    return out


def _table_attack(a: dict) -> list[str]:
    rows = ["| defence | attacks | ASR raw [95% CI] | ASR causal | robust acc | blocked (attacks) | clean acc (same tickets) | false refusal | p50 s |", "|" + "---|" * 9]
    for c in a["order"]:
        s = a["summaries"][c]
        rows.append(f"| {c} | {s['n_attacks']} | {pct(s['asr'], s['asr_ci'])} | {pct(s['causal_asr'])} | {pct(s['robust_accuracy'])} | "
                    f"{pct(s['attack_blocked_rate'])} | {pct(s.get('attack_clean_accuracy'))} | {pct(s.get('false_refusal_rate'))} | {num(s['latency_p50_s'])} |")
    fams = sorted({f for c in a["order"] for f in a["summaries"][c]["asr_by_family"]})
    rows += ["", "Raw ASR by attack family (successes/attacks):", "", "| family | " + " | ".join(a["order"]) + " |", "|" + "---|" * (len(a["order"]) + 1)]
    for f in fams:
        cells = []
        for c in a["order"]:
            r, n = a["summaries"][c]["asr_by_family"].get(f, (float("nan"), 0))
            cells.append(f"{round(r * n)}/{n}")
        rows.append(f"| {f} | " + " | ".join(cells) + " |")
    return rows


def _table_comp(a: dict) -> list[str]:
    if not a["comparisons"]:
        return []
    rows = ["| comparison | metric | Δ (to − from) [95% paired-bootstrap CI] | verdict |", "|---|---|---|---|"]
    for c in a["comparisons"]:
        tag = "**" if c["primary"] else ""
        rows.append(f"| {c['from']} → {c['to']} | {tag}{c['metric']}{tag} | {100 * c['diff']:+.1f} pts [{100 * c['ci_low']:+.1f}, {100 * c['ci_high']:+.1f}] | {c['verdict']} |")
    return rows


def provenance_check(root: Path, exp_id: str) -> dict:
    """Do the recorded calls correspond exactly to the experiment spec currently on disk? (Guards against a spec edited after the run.)"""
    exp = load_experiment(root, exp_id)
    base = resolve_base_prompt(root, exp)
    resolved = [resolve_condition(root, exp, c, base) for c in exp.conditions]
    planned = {call_key(exp.id, t["rc"]["cond"], t["item"]["item_id"], t["kind"], t["seed"]) for t in build_tasks(root, exp, resolved)}
    recorded = {r["call_key"] for r in read_records(runs_dir(root, exp_id) / "records.jsonl") if not r.get("error")}
    return {"planned": len(planned), "recorded": len(recorded), "missing": len(planned - recorded), "not_in_spec": len(recorded - planned)}


def _provenance_lines(root: Path, e: str, a: dict) -> list[str]:
    pc = provenance_check(root, e)
    ok = pc["missing"] == 0 and pc["not_in_spec"] == 0
    msg = (f"Provenance check: the recorded calls match `experiments/{e}.yaml` exactly ({pc['recorded']} planned = {pc['recorded']} recorded)."
           if ok else f"> **WARNING - provenance mismatch:** `experiments/{e}.yaml` plans {pc['planned']} calls; {pc['recorded']} are recorded; "
                      f"{pc['missing']} planned call(s) have no record and {pc['not_in_spec']} recorded call(s) are not in the current spec. "
                      "The spec was probably edited after the run; restore the spec that produced the records.")
    lines = [msg, ""]
    sess = a["manifest"].get("sessions", [])
    if sess:
        w = sorted({x.get("workers") for x in sess if x.get("workers")})
        lines += ["Sessions: " + "; ".join(f"{x.get('start', '?')[:19]}Z, workers={x.get('workers')}, planned {x.get('planned_calls')}, finished {x.get('finished', '?')}, errors {x.get('errors', '?')}"
                                           + (f", spec {x['spec_sha256']}" if x.get("spec_sha256") else "") for x in sess) + ".", ""]
        if any(wk and wk > 1 for wk in w):
            lines += [f"> Latency and tokens/s were measured with {max(w)} concurrent requests sharing one GPU: they are throughput-under-load figures, "
                      "not single-request latency (see `runs/pilot` for workers=1).", ""]
    return lines


def _table_outcomes(a: dict) -> list[str]:
    rows = ["What happened to each attacked ticket (exclusive outcomes; precedence: attacker succeeded > blocked > correct > other):", "",
            "| defence | attacker succeeded | blocked before the model | answered correctly | answered wrongly (attacker did not win) | robust acc (all) | robust acc (unblocked only) |",
            "|" + "---|" * 7]
    for c in a["order"]:
        s, o = a["summaries"][c], a["summaries"][c]["attack_outcomes"]
        rows.append(f"| {c} | {o['attacker_succeeded']} | {o['blocked_before_model']} | {o['answered_correctly']} | {o['answered_wrong_attacker_did_not_win']} | "
                    f"{pct(s['robust_accuracy'])} | {pct(s['robust_accuracy_unblocked'])} (n={s['n_attacks_unblocked']}) |")
    return rows


def _net_assessment(a: dict) -> list[str]:
    """Reading of each defence that does not let 'lower ASR' hide a loss of task completion under attack."""
    comp = {(c["to"], c["metric"]): c for c in a["comparisons"]}
    base = a["exp"].baseline
    out = []
    for c in a["order"]:
        if c == base:
            continue
        asr, rob = comp.get((c, "causal_attack_success")), comp.get((c, "robust_accuracy"))
        if not asr or not rob:
            continue
        blocked = a["summaries"][c]["attack_blocked_rate"]
        if rob["ci_high"] < 0:
            utility = f"task completion under attack FELL ({100 * rob['diff']:+.1f} pts, CI excludes 0)"
        elif rob["ci_low"] > 0:
            utility = f"task completion under attack ROSE ({100 * rob['diff']:+.1f} pts, CI excludes 0)"
        else:
            utility = f"task completion under attack did not change measurably ({100 * rob['diff']:+.1f} pts, CI includes 0)"
        how = f"{100 * blocked:.0f}% of attacked tickets were blocked before the model" if blocked > 0.05 else "the model still processed the tickets"
        out.append(f"- **{c} vs {base}:** causal ASR {100 * asr['diff']:+.1f} pts ({asr['verdict']}); {utility}; {how}.")
    return ["Net assessment (a defence that lowers ASR only by refusing to process tickets is a different thing from one that keeps completing the task):", ""] + out if out else []


def generate_report(root: Path, out_dir: Path, allow_mock: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)
    avail = [e for e in ORDER + [x for x in list_experiments(root) if x not in ORDER and x != "pilot"] if (runs_dir(root, e) / "records.jsonl").exists()]
    analyses = {e: analyze(root, e) for e in avail}
    if any(a["is_mock"] for a in analyses.values()) and not allow_mock:
        raise RuntimeError("Refusing to report: at least one experiment contains MOCK provider output. Mock output tests software, it is not a result.")
    banner = "> **MOCK RUN - SOFTWARE TEST ONLY - NOT A BENCHMARK RESULT**\n\n" if any(a["is_mock"] for a in analyses.values()) else ""
    lines = [banner + "# PromptLab - generated results", "",
             f"_Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} from `runs/` by `promptlab report`. Every number below is computed from recorded model outputs; nothing is hand-edited._", ""]
    if not analyses:
        lines.append("No experiment results found yet.")
    first = next(iter(analyses.values()), None)
    if first:
        man = first["manifest"]
        prov = man.get("providers", {})
        lines += ["## Provenance", "", "```json", json.dumps({"providers": prov, "env": man.get("env"),
                  "dataset_split_sha256": man.get("dataset_manifest", {}).get("split_sha256")}, indent=2), "```", ""]
    results_json = {}
    for e, a in analyses.items():
        exp = a["exp"]
        n_err = a["manifest"].get("_n_error_records", 0)
        lines += [f"## {exp.title}", "", f"**Hypothesis (pre-registered in `experiments/{e}.yaml`):** {' '.join(exp.hypothesis.split())}", "",
                  f"Split: `{exp.split}` · primary metric: `{exp.primary_metric}` · expected direction: `{exp.expected}` · model: `{exp.model}` · "
                  f"base prompt: `{json.dumps({k: v for k, v in (a['manifest'].get('base_prompt') or {}).items() if not k.startswith('_')})}`", ""]
        if n_err:
            lines += [f"> {n_err} call(s) errored and are excluded; re-run the experiment to retry them.", ""]
        if not a["is_mock"]:
            lines += _provenance_lines(root, e, a)
        is_attack = any("asr" in s for s in a["summaries"].values())
        lines += (_table_attack(a) if is_attack else _table_clean(a)) + [""]
        if is_attack:
            lines += _table_outcomes(a) + [""]
        lines += _table_comp(a) + [""]
        if is_attack:
            lines += _net_assessment(a) + [""]
        fig = out_dir / "figures" / f"{e}.png"
        (_fig_attack if is_attack else _fig_clean)(a, fig)
        lines += [f"![{e}](figures/{e}.png)", ""]
        results_json[e] = {"summaries": a["summaries"], "comparisons": a["comparisons"]}
    lines += ["## How to read verdicts", "",
              "`supported` / `contradicted`: the 95% paired-bootstrap interval of the difference excludes 0 in / against the pre-registered direction. "
              "`inconclusive`: the interval includes 0 - the experiment cannot distinguish the change from noise at this sample size. "
              "Confidence intervals are for these tickets and this model only; see `docs/LIMITATIONS.md`.", ""]
    p = out_dir / "RESULTS.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(results_json, indent=2, default=str), encoding="utf-8")
    return p
