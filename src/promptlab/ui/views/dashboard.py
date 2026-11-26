"""Page 3 - Evaluation Dashboard: recorded dev and held-out results, recomputed from raw records."""

import pandas as pd
import streamlit as st

from promptlab.ui import backend as B
from promptlab.ui import common

root = common.root()
st.title("Evaluation Dashboard")
st.caption("Every number is recomputed from the recorded call records in `runs/` (or, if those are absent, read from the recorded `reports/results.json` and labelled as such).")

index = B.evidence_index(root)
if not index:
    st.warning("No recorded evidence found. Run experiments (`promptlab run-dev`) or restore `runs/` and `reports/results.json`.")
    st.stop()

evs = {}
for e in index:
    ev = common.cached_evidence(str(root), e["id"], B.EVIDENCE, B.stamp(root, e["id"]))
    if ev:
        evs[e["id"]] = ev
dev_ids = [i for i, v in evs.items() if v["split"] == "dev"]
test_ids = [i for i, v in evs.items() if v["split"] == "test"]
frozen = B.frozen_info(root)

tabs = st.tabs(["Overview", "Dev experiments", "Held-out test", "Dev vs held-out", "Provenance"])

with tabs[0]:
    counts = B.count_records(root)
    k = st.columns(4)
    k[0].metric("Call records on disk", f"{sum(counts.values()):,}")
    k[1].metric("Experiments with evidence", len(evs))
    k[2].metric("Held-out experiments", f"{len(test_ids)} / 2")
    k[3].metric("Frozen prompt", frozen["selected_cond"] if frozen else "–")
    tp = evs.get("test_prompt")
    if tp:
        st.markdown("#### Held-out headline (frozen prompt vs baseline)")
        s_b, s_f = tp["summaries"].get("baseline_v1"), tp["summaries"].get("frozen")
        cmp_ = next((c for c in tp["comparisons"] if c["primary"] and c["to"] == "frozen"), None)
        if s_b and s_f:
            h = st.columns(4)
            h[0].metric("Baseline strict accuracy", common.pct(s_b["strict_acc"]), help=f"n={s_b['n_items']}, 95% CI {common.ci_str(s_b['strict_acc_ci'])}")
            h[1].metric("Frozen strict accuracy", common.pct(s_f["strict_acc"]), f"{100 * (s_f['strict_acc'] - s_b['strict_acc']):+.1f} pts", help=f"n={s_f['n_items']}, 95% CI {common.ci_str(s_f['strict_acc_ci'])}")
            h[2].metric("Macro-F1", common.num(s_f["macro_f1_strict"], 3), f"{s_f['macro_f1_strict'] - s_b['macro_f1_strict']:+.3f}")
            h[3].metric("Paired Δ 95% CI (pts)", f"[{100 * cmp_['ci_low']:+.1f}, {100 * cmp_['ci_high']:+.1f}]" if cmp_ else "–", cmp_["verdict"] if cmp_ else None, delta_color="off")
    st.markdown("#### All experiments")
    st.dataframe(pd.DataFrame([{"Experiment": i, "Split": v["split"], "Conditions": len(v["order"]),
                                "Calls": sum(s["n_calls"] for s in v["summaries"].values()), "Source": v["source"].split(" ")[0],
                                "Mock": "YES" if v["is_mock"] else "no"} for i, v in evs.items()]), hide_index=True, width="stretch")

def _experiment_tab(ids, key):
    if not ids:
        st.info("No recorded experiments in this group.")
        return
    sel = st.selectbox("Experiment", ids, format_func=lambda i: evs[i]["title"], key=f"sel_{key}")
    common.render_evidence(evs[sel], key)
    d = common.clean_df(evs[sel]) if not B.is_attack(evs[sel]) else common.attack_df(evs[sel])
    st.download_button("Download this table (CSV)", d[[c for c in d.columns if not c.startswith("_")]].to_csv(index=False), f"{sel}.csv", "text/csv", key=f"dl_{key}")

with tabs[1]:
    _experiment_tab(dev_ids, "dev")
with tabs[2]:
    st.info("The held-out split was used once, with the prompt frozen beforehand (see Provenance).", icon="🔒")
    _experiment_tab(test_ids, "test")

with tabs[3]:
    st.markdown("#### Does the dev result replicate on held-out data?")
    rows = B.replication_pairs(evs.get("e1_prompt_ladder"), evs.get("test_prompt"), frozen)
    if rows:
        df = pd.DataFrame([{"Prompt": r["prompt"], "Split": s, "Items": r[f"{k}_n"], "Strict accuracy": r[f"{k}_acc"], "CI low": r[f"{k}_ci"][0], "CI high": r[f"{k}_ci"][1]}
                           for r in rows for s, k in (("dev", "dev"), ("held-out", "test"))])
        import altair as alt
        base = alt.Chart(df).encode(x=alt.X("Prompt:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="Split:N")
        bars = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            y=alt.Y("Strict accuracy:Q", title="Strict accuracy (95% CI)", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Split:N", scale=alt.Scale(domain=["dev", "held-out"], range=[common.BLUE, common.ORANGE]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Prompt", "Split", "Items", alt.Tooltip("Strict accuracy:Q", format=".1%")])
        rules = base.mark_rule(color="#333").encode(y=alt.Y("CI low:Q", title=None), y2="CI high:Q")
        st.altair_chart((bars + rules).properties(height=300), width="stretch")
        st.caption("Dev and held-out use different tickets; the intervals are 95% Wilson intervals. Dev n and held-out n differ, so the intervals differ in width.")
    else:
        st.info("Needs recorded `e1_prompt_ladder`, `test_prompt` and `frozen.json`.")
    dd, td = evs.get("e10_defence"), evs.get("test_defence")
    if dd and td:
        st.markdown("#### Defences: dev vs held-out (unseen attack wording)")
        rows = []
        for c in dd["order"]:
            for split, ev in (("dev", dd), ("held-out", td)):
                s = ev["summaries"].get(c)
                if s:
                    rows.append({"Defence": c, "Split": split, "Attacks": s["n_attacks"], "Causal ASR": s["causal_asr"], "Blocked": s["attack_blocked_rate"],
                                 "Task completed": s["robust_accuracy"], "False refusal (clean)": s.get("false_refusal_rate")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            k: st.column_config.NumberColumn(format="percent") for k in ("Causal ASR", "Blocked", "Task completed", "False refusal (clean)")})
        st.caption("A defence tuned on dev attack wording can look better on dev than on unseen wording; the held-out rows are the honest ones.")

with tabs[4]:
    st.markdown("#### Frozen configuration")
    st.json(frozen) if frozen else st.caption("No frozen.json.")
    log = root / "TEST_ACCESS_LOG.md"
    if log.exists():
        st.markdown("#### Held-out access log")
        st.markdown(log.read_text(encoding="utf-8"))
    for i, v in evs.items():
        with st.expander(f"{i}: sessions and environment"):
            st.caption(f"source: {v['source']}")
            if v.get("sessions"):
                st.dataframe(pd.DataFrame(v["sessions"]), hide_index=True, width="stretch")
            if v.get("env"):
                st.json(v["env"], expanded=False)
            if v.get("providers"):
                st.json(v["providers"], expanded=False)
