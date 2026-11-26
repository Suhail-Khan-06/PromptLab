"""Page 2 - Experiment Runner: configure and execute the project's DEV experiments in an isolated workspace (runs_ui/)."""

import time

import pandas as pd
import streamlit as st

from promptlab.spec import load_experiment
from promptlab.ui import backend as B
from promptlab.ui import common

root = common.root()
status = {"reachable": False, "models": []} if B.public_mode() else common.cached_ollama()

st.title("Experiment Runner")
st.caption("The pre-registered experiment specs." if B.public_mode() else "Runs a pre-registered experiment spec against a real model. Output goes to the separate workspace `runs_ui/`; "
           "the evidence in `runs/` is never written by this page.")

if B.public_mode():
    st.info("Public demo: experiment execution is disabled. Below are the pre-registered experiment specs and how many model calls each plans. "
            "Their recorded results are on the Evaluation Dashboard. Run PromptLab locally to execute them.", icon="🔒")
    rows = []
    for e in B.runnable(root):
        x = load_experiment(root, e["id"])
        rows.append({"experiment": e["id"], "split": e["split"], "conditions": len(x.conditions), "planned calls": B.planned_calls(root, {"exp_id": e["id"]}),
                     "primary metric": x.primary_metric, "hypothesis": " ".join(x.hypothesis.split())})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.stop()

exps = B.runnable(root)
dev = [e for e in exps if not e["locked"]]
locked = [e for e in exps if e["locked"]]

def _stop():
    p = st.session_state.get("job_proc")
    if p is not None and p.poll() is None:
        p.terminate()
        st.session_state.job_note = "Stopped. Progress is saved; start again with the same settings to resume."

top, side = st.columns([7, 5], gap="large")
with top:
    eid = st.selectbox("Experiment (dev split)", [e["id"] for e in dev], format_func=lambda i: next(e["title"] for e in dev if e["id"] == i) + ("  [optional]" if next(e["optional"] for e in dev if e["id"] == i) else ""))
    exp = load_experiment(root, eid)
    with st.expander("Pre-registered hypothesis, conditions and metric", expanded=False):
        st.write(" ".join(exp.hypothesis.split()))
        st.caption(f"primary metric `{exp.primary_metric}` · expected `{exp.expected}` · comparisons `{exp.compare}`")
        st.dataframe(pd.DataFrame([{"condition": c.id, "prompt override": str(c.prompt), "params override": str(c.params), "format": c.format_mode or exp.format_mode,
                                    "items": ",".join(c.items or exp.items)} for c in exp.conditions]), hide_index=True, width="stretch")
    c1, c2, c3 = st.columns(3)
    provs = B.provider_choices()
    prov = c1.selectbox("Provider", provs, index=provs.index(exp.provider) if exp.provider in provs else 0)
    models = status["models"] if status["reachable"] else []
    model = c2.selectbox("Model", models or [exp.model], index=(models.index(exp.model) if exp.model in models else 0)) if models else c2.text_input("Model", exp.model)
    n = c3.number_input("Items per condition (n)", 1, 2000, int(exp.n or 100), help=f"spec value: {exp.n}")
    c4, c5, c6 = st.columns(3)
    seeds_txt = c4.text_input("Seeds (comma separated)", ",".join(map(str, exp.seeds)), help="Conditions that define their own seeds in the spec use the seeds typed here only if you change this field.")
    workers = c5.selectbox("Parallel workers", [1, 2], help="1 keeps latency clean and greedy decoding deterministic; 2 is faster but was observed to change a few greedy outputs.")
    max_calls = c6.number_input("Max calls this session (0 = all)", 0, 100000, 0, help="A smoke-test limit. Runs are resumable.")
    try:
        seeds = [int(s) for s in seeds_txt.replace(" ", "").split(",") if s != ""]
    except ValueError:
        seeds = None
        st.error("Seeds must be integers.")
    job = {"exp_id": eid, "model": model, "provider": prov, "n": int(n), "seeds": seeds if seeds != exp.seeds else None,
           "workers": int(workers), "limit": int(max_calls)}
    modified = (model != exp.model) or (int(n) != (exp.n or 0)) or (seeds is not None and seeds != exp.seeds) or (prov != exp.provider)
    if modified:
        st.warning("This differs from the pre-registered spec, so the run is **exploratory**. It is kept in the UI workspace and does not replace any evidence.")
    total = B.planned_calls(root, job) if seeds is not None else 0
    ev_ref = B.load_evidence(root, eid) if (root / "runs" / eid / "records.jsonl").exists() else None
    est = ""
    if ev_ref and total:
        p50 = [s["latency_p50_s"] for s in ev_ref["summaries"].values() if s.get("latency_p50_s")]
        if p50:
            est = f" · recorded dev p50 latency ≈ {sum(p50) / len(p50):.2f} s/call → roughly {total * sum(p50) / len(p50) / 60 / int(workers):.0f} min at {workers} worker(s)"
    st.markdown(f"**Planned calls: {total:,}**{est}")

    ws = B.workspace_status(root, eid)
    stale = ws["job"] is not None and ws["records"] > 0 and B.job_signature(ws["job"]) != B.job_signature(job)
    if ws["records"]:
        st.caption(f"UI workspace already holds {ws['records']:,} completed call(s) for this experiment" + (f" and {ws['errors']} errored" if ws["errors"] else "") + ".")
    if stale:
        st.error("The workspace holds records made with a different model/n/seeds/provider. Resuming would silently mix configurations.")
        if st.button("Clear this experiment's UI workspace (evidence in runs/ is untouched)"):
            B.clear_workspace(root, eid)
            st.rerun()

    proc = st.session_state.get("job_proc")
    running = proc is not None and proc.poll() is None
    b1, b2 = st.columns(2)
    start = b1.button("Resume / start run" if ws["records"] else "Start run", type="primary", disabled=running or stale or seeds is None or (prov == "ollama" and not status["reachable"]), width="stretch")
    b2.button("Stop", on_click=_stop, disabled=not running, width="stretch")
    if prov == "ollama" and not status["reachable"]:
        st.error("Ollama is not reachable (`ollama serve`).")
    if start:
        st.session_state.job_proc, st.session_state.job_exp, st.session_state.job_total, st.session_state.job_note = B.start_job(root, job), eid, total, ""
        st.rerun()

with side:
    st.markdown("**Held-out test experiments (locked)**")
    for e in locked:
        st.markdown(f"- `{e['id']}` — {e['title']}")
    st.caption("They run once, against the frozen prompt, via `promptlab freeze` then `promptlab test`, which logs every access. "
               "The UI never executes or loads the held-out split; view their recorded results on the Evaluation Dashboard.")
    st.markdown("**Safety rules**")
    st.caption("• Runs execute in a separate process.\n\n• Resumable by call key: stop any time, press Start again.\n\n• Dev attack and dev ticket data only.")

proc = st.session_state.get("job_proc")
if proc is not None:
    jeid, jtotal = st.session_state.job_exp, max(st.session_state.job_total, 1)
    box, logbox = st.empty(), st.empty()
    while proc.poll() is None:
        done = B.job_progress(root, jeid)
        box.progress(min(done / jtotal, 1.0), text=f"{jeid}: {done:,} / {jtotal:,} calls recorded")
        logbox.code(B.tail_log(root, jeid) or "starting…", language=None)
        time.sleep(1.0)
    done = B.job_progress(root, jeid)
    box.progress(min(done / jtotal, 1.0), text=f"{jeid}: {done:,} / {jtotal:,} calls recorded")
    logbox.code(B.tail_log(root, jeid), language=None)
    if proc.returncode == 0:
        st.success("Run finished.")
    elif st.session_state.get("job_note"):
        st.info(st.session_state.job_note)
    else:
        st.error(f"The job exited with code {proc.returncode}. See the log above.")

ws = B.workspace_status(root, eid)
st.divider()
st.subheader("Results in the UI workspace")
if ws["records"]:
    ev = common.cached_evidence(str(root), eid, B.WORKSPACE, B.stamp(root, eid, B.WORKSPACE))
    if ev:
        st.info("Exploratory workspace results: recomputed from `runs_ui/` records with the same analysis code as the evidence. Partial runs show partial n.", icon="🧪")
        common.render_evidence(ev, "ui")
else:
    st.caption("No UI-workspace results for this experiment yet.")
