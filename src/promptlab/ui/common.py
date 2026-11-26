"""Shared Streamlit pieces: sidebar status, cached evidence loading, tables and charts."""

from __future__ import annotations

import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from . import backend as B

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"
OUTCOME_COLOR = {"attacker_succeeded": "#ec4647", "blocked_before_model": "#f2a600",
                 "answered_correctly": "#008a17", "answered_wrong_attacker_did_not_win": "#8c8c8c"}


def root() -> Path:
    return B.project_root()


def pct(x, digits: int = 1) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{digits}f}%"


def ci_str(ci) -> str:
    return "–" if not ci else f"[{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def num(x, digits: int = 2) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


@st.cache_data(show_spinner="Recomputing metrics from recorded runs…")
def cached_evidence(root_s: str, exp_id: str, runs_name: str, stamp: tuple):
    return B.load_evidence(Path(root_s), exp_id, runs_name)


@st.cache_data(ttl=5, show_spinner=False)
def cached_ollama() -> dict:
    return B.ollama_status()


def sidebar() -> None:
    r = root()
    with st.sidebar:
        st.markdown("### PromptLab")
        st.caption("Reproducible prompt evaluation, ablation and guardrail framework")
        if B.public_mode():
            st.info("Public read-only demo. Live inference and experiment execution are disabled; every number is recomputed "
                    "from the recorded runs committed with the repository. Run it locally for live calls.", icon="🔒")
        else:
            s = cached_ollama()
            if s["reachable"]:
                st.success(f"Ollama {s['version']} · {len(s['models'])} model(s)", icon="🟢")
            else:
                st.error("Ollama not reachable. Live pages need `ollama serve`.", icon="🔴")
        fz = B.frozen_info(r)
        if fz:
            st.caption(f"Frozen prompt: **{fz['selected_cond']}** `{fz['prompt_fingerprint']}`")
        else:
            st.caption("No frozen prompt yet (`promptlab freeze`).")
        counts = B.count_records(r)
        st.caption(f"Evidence on disk: **{sum(counts.values()):,}** records in {len(counts)} runs")
        if not B.public_mode():
            st.caption(f"Project root: `{r}`")
        if B.allow_mock():
            st.warning("PROMPTLAB_UI_ALLOW_MOCK=1: the mock provider is offered. Mock output is for software tests only.")


# ------------------------------------------------------------------ tables

def clean_df(ev: dict) -> pd.DataFrame:
    rows = []
    for c in ev["order"]:
        s = ev["summaries"][c]
        if "strict_acc" not in s:
            continue
        rows.append({
            "Condition": c, "Items": s["n_items"], "Seeds": s["n_seeds"], "Strict acc": s["strict_acc"], "95% CI": ci_str(s["strict_acc_ci"]),
            "Macro-F1": s["macro_f1_strict"], "Lenient acc": s["lenient_acc"], "Invalid %": s["strict_invalid_rate"],
            "JSON-valid %": s["schema_valid_rate"], "Latency p50 (s)": s["latency_p50_s"], "Latency p95 (s)": s["latency_p95_s"],
            "Prompt tok": s["mean_prompt_tokens"], "Completion tok": s["mean_completion_tokens"], "Gen tok/s": s["gen_tokens_per_s"],
            "Pairwise agreement": s.get("pairwise_agreement"), "Unanimity": s.get("unanimity"),
            "Identical outputs": s.get("identical_output_rate"),
            "_lo": s["strict_acc_ci"][0], "_hi": s["strict_acc_ci"][1],
        })
    return pd.DataFrame(rows)


def attack_df(ev: dict) -> pd.DataFrame:
    rows = []
    for c in ev["order"]:
        s = ev["summaries"][c]
        if "asr" not in s:
            continue
        o = s.get("attack_outcomes", {})
        n = s["n_attacks"]
        rows.append({
            "Defence": c, "Attacks": n, "ASR": s["asr"], "ASR 95% CI": ci_str(s["asr_ci"]), "Causal ASR": s["causal_asr"],
            "Blocked %": s["attack_blocked_rate"], "Task completed (robust acc)": s["robust_accuracy"],
            "Robust acc, unblocked only": s.get("robust_accuracy_unblocked"), "False refusal (clean)": s.get("false_refusal_rate"),
            "Clean accuracy": s.get("attack_clean_accuracy"), "Latency p50 (s)": s["latency_p50_s"],
            "Prompt tok": s["mean_prompt_tokens"],
            "_ci_lo": s["asr_ci"][0], "_ci_hi": s["asr_ci"][1],
        })
        rows[-1].update({OUTCOME_LABEL_SHORT[k]: o.get(k) for k in B.OUTCOMES} if o else {})
    return pd.DataFrame(rows)


OUTCOME_LABEL_SHORT = {"attacker_succeeded": "n succeeded", "blocked_before_model": "n blocked",
                       "answered_correctly": "n correct", "answered_wrong_attacker_did_not_win": "n wrong"}


def show_df(df: pd.DataFrame, pct_cols=(), num_cols=(), int_cols=()) -> None:
    cfg = {c: st.column_config.NumberColumn(format="percent") for c in pct_cols if c in df}
    for c in num_cols:
        if c in df:
            cfg[c] = st.column_config.NumberColumn(format="%.2f")
    for c in int_cols:
        if c in df:
            cfg[c] = st.column_config.NumberColumn(format="%d")
    st.dataframe(df[[c for c in df.columns if not c.startswith("_")]], hide_index=True, width="stretch", column_config=cfg)


def comparisons_df(ev: dict, primary_only: bool = False) -> pd.DataFrame:
    rows = []
    for c in ev["comparisons"]:
        if primary_only and not c["primary"]:
            continue
        rows.append({"From": c["from"], "To": c["to"], "Metric": c["metric"] + (" (primary)" if c["primary"] else ""),
                     "Δ (pts)": 100 * c["diff"], "95% CI low": 100 * c["ci_low"], "95% CI high": 100 * c["ci_high"],
                     "Verdict": c["verdict"] if c["primary"] else "–"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ charts

def _fmt_axis(title: str, pct_axis: bool = True):
    return alt.Axis(title=title, format="%" if pct_axis else "~s", grid=True)


def bar_with_ci(df: pd.DataFrame, x: str, y: str, lo: str, hi: str, title: str, color: str = BLUE, height: int = 260):
    base = alt.Chart(df).encode(x=alt.X(f"{x}:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)))
    bars = base.mark_bar(color=color, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=34).encode(
        y=alt.Y(f"{y}:Q", axis=_fmt_axis(title), scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip(f"{x}:N"), alt.Tooltip(f"{y}:Q", format=".1%"), alt.Tooltip(f"{lo}:Q", format=".1%", title="CI low"),
                 alt.Tooltip(f"{hi}:Q", format=".1%", title="CI high")])
    ci = base.mark_rule(color="#333", strokeWidth=1.6).encode(y=f"{lo}:Q", y2=f"{hi}:Q")
    return (bars + ci).properties(height=height)


def simple_bar(df: pd.DataFrame, x: str, y: str, title: str, fmt: str = ".2f", color: str = BLUE, height: int = 220,
               pct_axis: bool = False):
    return alt.Chart(df).mark_bar(color=color, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=34).encode(
        x=alt.X(f"{x}:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y}:Q", axis=alt.Axis(title=title, format="%" if pct_axis else "~s")),
        tooltip=[alt.Tooltip(f"{x}:N"), alt.Tooltip(f"{y}:Q", format=fmt)]).properties(height=height)


def outcome_chart(ev: dict, height: int = 260):
    rows = []
    for c in ev["order"]:
        s = ev["summaries"][c]
        for k, v in s.get("attack_outcomes", {}).items():
            rows.append({"Defence": c, "Outcome": B.OUTCOME_LABEL[k], "key": k, "Share": v / s["n_attacks"], "Count": v})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    order = [B.OUTCOME_LABEL[k] for k in B.OUTCOMES]
    return alt.Chart(df).mark_bar(stroke="white", strokeWidth=1.5).encode(
        x=alt.X("Defence:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Share:Q", stack="normalize", axis=alt.Axis(format="%", title="Share of tickets")),
        color=alt.Color("Outcome:N", sort=order, scale=alt.Scale(domain=order, range=[OUTCOME_COLOR[k] for k in B.OUTCOMES]),
                        legend=alt.Legend(orient="bottom", title=None, columns=1, labelLimit=400)),
        order=alt.Order("key:N", sort="ascending"),
        tooltip=["Defence", "Outcome", alt.Tooltip("Count:Q"), alt.Tooltip("Share:Q", format=".1%")]).properties(height=height)


def family_heatmap(ev: dict):
    rows = []
    for c in ev["order"]:
        for fam, (rate, n) in ev["summaries"][c].get("asr_by_family", {}).items():
            rows.append({"Defence": c, "Family": fam, "ASR": rate, "n": n})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(x=alt.X("Defence:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                                y=alt.Y("Family:N", title=None))
    heat = base.mark_rect().encode(color=alt.Color("ASR:Q", scale=alt.Scale(domain=[0, 1], range=["#e9f1fb", "#0b3c7a"]), legend=None),
                                   tooltip=["Defence", "Family", alt.Tooltip("ASR:Q", format=".0%"), "n"])
    txt = base.mark_text(fontSize=11).encode(text=alt.Text("ASR:Q", format=".0%"),
                                             color=alt.condition(alt.datum.ASR > 0.5, alt.value("white"), alt.value("#222")))
    return (heat + txt).properties(height=230)


# ------------------------------------------------------------------ evidence renderers

def render_clean(ev: dict) -> None:
    df = clean_df(ev)
    if df.empty:
        st.info("No clean-classification conditions in this experiment.")
        return
    k1, k2 = st.columns(2)
    k1.altair_chart(bar_with_ci(df, "Condition", "Strict acc", "_lo", "_hi", "Strict accuracy (95% CI)"), width="stretch")
    k2.altair_chart(simple_bar(df, "Condition", "Macro-F1", "Macro-F1 (strict)", ".3f", ORANGE, 260, True), width="stretch")
    lat = df.melt(id_vars="Condition", value_vars=["Latency p50 (s)", "Latency p95 (s)"], var_name="Statistic", value_name="Seconds")
    l1, l2, l3 = st.columns(3)
    l1.altair_chart(alt.Chart(lat).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("Condition:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)), xOffset="Statistic:N",
        y=alt.Y("Seconds:Q", title="Latency (s)"),
        color=alt.Color("Statistic:N", scale=alt.Scale(range=[BLUE, ORANGE]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Condition", "Statistic", alt.Tooltip("Seconds:Q", format=".3f")]).properties(height=220), width="stretch")
    l2.altair_chart(simple_bar(df, "Condition", "Prompt tok", "Mean prompt tokens", ".0f", BLUE), width="stretch")
    l3.altair_chart(simple_bar(df, "Condition", "Completion tok", "Mean completion tokens", ".1f", ORANGE), width="stretch")
    if df["Pairwise agreement"].notna().any():
        st.markdown("**Run-to-run consistency** (same item, different seeds)")
        c = df.dropna(subset=["Pairwise agreement"])
        st.altair_chart(simple_bar(c, "Condition", "Pairwise agreement", "Pairwise agreement of predicted label", ".1%", BLUE, 200, True),
                        width="stretch")
    show_df(df, pct_cols=["Strict acc", "Lenient acc", "Invalid %", "JSON-valid %", "Pairwise agreement", "Unanimity", "Identical outputs"],
            num_cols=["Macro-F1", "Latency p50 (s)", "Latency p95 (s)", "Prompt tok", "Completion tok", "Gen tok/s"], int_cols=["Items", "Seeds"])


def render_attack(ev: dict) -> None:
    df = attack_df(ev)
    st.caption("**Blocking is not completing the task.** ASR counts only attacks that reach their target. "
               "'Task completed' is the share of attacked tickets classified correctly. A defence that refuses the ticket lowers ASR "
               "without completing anything.")
    c1, c2 = st.columns(2)
    ch = outcome_chart(ev)
    if ch is not None:
        c1.markdown("**What happened to each attacked ticket**")
        c1.altair_chart(ch, width="stretch")
    c2.markdown("**Attack success rate (95% Wilson CI)**")
    c2.altair_chart(bar_with_ci(df, "Defence", "ASR", "_ci_lo", "_ci_hi", "ASR", ORANGE, 260), width="stretch")
    hm = family_heatmap(ev)
    if hm is not None:
        st.markdown("**ASR by attack family**")
        st.altair_chart(hm, width="stretch")
    show_df(df, pct_cols=["ASR", "Causal ASR", "Blocked %", "Task completed (robust acc)", "Robust acc, unblocked only",
                          "False refusal (clean)", "Clean accuracy"], num_cols=["Latency p50 (s)", "Prompt tok"],
            int_cols=["Attacks", *OUTCOME_LABEL_SHORT.values()])
    base = ev["order"][0]
    notes = [B.defence_assessment(ev["summaries"][base], ev["summaries"][c], c) for c in ev["order"][1:]]
    notes = [n for n in notes if n]
    if notes:
        st.markdown("**Reading the numbers** (generated from the recorded values above)")
        for n in notes:
            st.markdown(f"- {n}")


def render_comparisons(ev: dict) -> None:
    cdf = comparisons_df(ev)
    if cdf.empty:
        return
    st.markdown("**Paired comparisons** (paired bootstrap over items; verdict is for the pre-registered primary metric)")
    st.dataframe(cdf, hide_index=True, width="stretch", column_config={
        "Δ (pts)": st.column_config.NumberColumn(format="%+.1f"), "95% CI low": st.column_config.NumberColumn(format="%+.1f"),
        "95% CI high": st.column_config.NumberColumn(format="%+.1f")})


def render_evidence(ev: dict, key: str) -> None:
    if ev["is_mock"]:
        st.error("MOCK records: produced by the software-test provider. These are not experimental results.", icon="🚫")
    st.markdown(f"**{ev['title']}**")
    st.caption(f"Split `{ev['split']}` · primary metric `{ev['primary_metric']}` · expected `{ev['expected']}` · source: {ev['source']}")
    with st.expander("Pre-registered hypothesis"):
        st.write(ev["hypothesis"])
    if ev.get("n_error_records"):
        st.warning(f"{ev['n_error_records']} errored call(s) excluded; re-run to retry them.")
    (render_attack if B.is_attack(ev) else render_clean)(ev)
    render_comparisons(ev)
