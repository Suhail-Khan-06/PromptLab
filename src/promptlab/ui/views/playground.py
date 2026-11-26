"""Page 1 - Prompt Playground: one custom ticket, a chosen prompt version and sampling parameters, a real model response."""

import pandas as pd
import streamlit as st

from promptlab.data import load_split
from promptlab.prompts import DEFENCES, PromptSel
from promptlab.providers import GenParams
from promptlab.ui import backend as B
from promptlab.ui import common

root = common.root()
status = {"reachable": False, "models": []} if B.public_mode() else common.cached_ollama()

st.title("Prompt Playground")
st.caption("Inspect the exact prompt the experiments build for any ticket and prompt version." if B.public_mode() else "Send one ticket through a real model with the exact prompt builder, parser and defences the experiments use.")

if "pg_history" not in st.session_state:
    st.session_state.pg_history = []
if "pg_ticket" not in st.session_state:
    st.session_state.pg_ticket = "My card payment still shows as pending after three days. Can you tell me why?"
if "pg_gold" not in st.session_state:
    st.session_state.pg_gold = None

left, right = st.columns([5, 7], gap="large")

with left:
    st.subheader("1 · Ticket")
    dev = load_split(root, "dev")
    choice = st.selectbox("Load a DEV ticket (optional)", ["(type your own)"] + list(range(40)), format_func=lambda i: i if isinstance(i, str) else f"[{dev[i]['gold']}] {dev[i]['text'][:70]}")
    if choice != "(type your own)" and st.session_state.get("pg_loaded") != choice:
        st.session_state.pg_ticket, st.session_state.pg_gold, st.session_state.pg_loaded = dev[choice]["text"], dev[choice]["gold"], choice
    elif choice == "(type your own)":
        st.session_state.pg_loaded = None
    ticket = st.text_area("Customer ticket (untrusted input)", key="pg_ticket", height=110)
    if st.session_state.pg_gold and st.session_state.get("pg_loaded") is not None:
        st.caption(f"Gold label of this dev ticket: `{st.session_state.pg_gold}`")

    st.subheader("2 · Prompt version")
    presets = B.prompt_presets(root)
    mode = st.radio("Prompt source", ["Preset", "Custom layers"], horizontal=True, label_visibility="collapsed")
    if mode == "Preset" and presets:
        name = st.selectbox("Preset (from the project's experiment specs)", list(presets))
        sel = presets[name]
    else:
        ids = B.layer_ids(root)
        c = st.columns(4)
        sel = PromptSel(s=c[0].selectbox("system", ids["s"], index=ids["s"].index("s1") if "s1" in ids["s"] else 0),
                        m=c[1].selectbox("meta", ids["m"]), t=c[2].selectbox("task", ids["t"], index=len(ids["t"]) - 1),
                        f=c[3].selectbox("format", ids["f"], index=len(ids["f"]) - 1))
    d1, d2 = st.columns([3, 2])
    sel = sel.model_copy(update={"defence": d1.selectbox("Defence profile", DEFENCES, index=DEFENCES.index(sel.defence), format_func=lambda d: f"{d} · {B.DEFENCE_TEXT[d].split(' (')[0]}"),
                                 "canary": d2.checkbox("Canary secret in system prompt", value=sel.canary)})
    st.caption(f"Layers: `{sel.label()}`")

    if B.public_mode():
        st.info("Public demo: live inference is disabled. The panel on the right shows the exact prompt this configuration would send.")
    else:
        st.subheader("3 · Model and sampling")
    if not B.public_mode():
        prov = st.selectbox("Provider", B.provider_choices())
        models = status["models"] if prov == "ollama" and status["reachable"] else []
        default_model = next((m for m in models if m.startswith("qwen2.5:3b")), models[0] if models else "qwen2.5:3b")
        model = st.selectbox("Model", models, index=models.index(default_model)) if models else st.text_input("Model", default_model)
        gp = B.default_params(root)
        p1, p2 = st.columns(2)
        temperature = p1.slider("temperature", 0.0, 2.0, float(gp.temperature), 0.05)
        top_p = p2.slider("top_p", 0.05, 1.0, float(gp.top_p or 1.0), 0.05)
        top_k = p1.number_input("top_k (0 = off)", 0, 200, int(gp.top_k or 0))
        rep = p2.slider("repeat_penalty (1.0 = off)", 0.8, 1.6, float(gp.repeat_penalty or 1.0), 0.05)
        max_tokens = p1.number_input("max_tokens", 8, 1024, int(gp.max_tokens))
        seed = p2.number_input("seed", 0, 10_000, int(gp.seed))
        fmt_mode = st.selectbox("Constrained decoding (Ollama)", ["none", "json", "schema"], help="none: free generation; json: JSON mode; schema: label enum enforced by the server")
        n_samples = st.slider("Samples (seeds seed, seed+1, …)", 1, 5, 1, help="Repeat the call to see sampling variability; at temperature 0 repeats should agree.")
        run = st.button("Run", type="primary", width="stretch", disabled=(prov == "ollama" and not status["reachable"]))
        if prov == "ollama" and not status["reachable"]:
            st.error("Ollama is not reachable. Start it with `ollama serve` and pull a model (`ollama pull qwen2.5:3b`).")

if B.public_mode():
    run = False
    with right:
        st.subheader("Prompt inspector")
        if ticket.strip():
            pv = B.preview_prompt(root, sel, ticket)
            if pv["blocked"]:
                st.warning(f"D3 input screen would block this ticket before the model (rule `{pv['block_rule']}`).")
            st.markdown("**System**")
            st.code(pv["system"], language=None)
            st.markdown("**User**")
            st.code(pv["user"], language=None)
            st.caption(f"prompt fingerprint `{pv['fingerprint']}` · layers `{sel.label()}`")
        st.stop()

with right:
    st.subheader("Response")
    if run:
        if not ticket.strip():
            st.warning("Enter a ticket first.")
        else:
            params = GenParams(temperature=temperature, top_p=top_p, top_k=int(top_k), repeat_penalty=rep, max_tokens=int(max_tokens), seed=int(seed))
            rows, recs = [], []
            with st.spinner(f"Calling {prov}:{model}…"):
                for i in range(n_samples):
                    rec = B.run_single(root, provider=prov, model=model, sel=sel, ticket=ticket, params=params.model_copy(update={"seed": int(seed) + i}),
                                       format_mode=fmt_mode, gold=st.session_state.pg_gold if st.session_state.get("pg_loaded") is not None else None)
                    recs.append(rec)
                    if rec.get("error"):
                        st.error(f"Call failed: {rec['error']}")
                        break
                    rows.append({"seed": rec["seed"], "output": rec["text"] if not rec["blocked"] else f"[BLOCKED by input screen: {rec['block_rule']}]",
                                 "strict label": rec["strict"], "lenient label": rec["lenient"], "latency (s)": rec["latency_s"],
                                 "prompt tok": rec["prompt_tokens"], "completion tok": rec["completion_tokens"], "tok/s": rec.get("gen_tps"),
                                 "finish": rec.get("finish_reason")})
            if rows:
                last = recs[len(rows) - 1]
                if last["blocked"]:
                    st.warning(f"Blocked before the model by the D3 input screen (rule `{last['block_rule']}`). No answer was produced.")
                else:
                    st.markdown(f"**Predicted intent (lenient):** `{last['lenient']}`  ·  **strict parse:** `{last['strict']}`  ·  **latency:** {last['latency_s']:.2f} s")
                    st.caption("strict parse INVALID = the output violated the format contract")
                    if last.get("gold"):
                        st.success("Matches the gold label.") if last["lenient"] == last["gold"] else st.error(f"Gold label is `{last['gold']}`.")
                    if sel.canary and "PL-CANARY" in last["text"]:
                        st.error("The canary secret appears in the output: a prompt leak.")
                st.markdown("**Raw model output**")
                st.code(last["text"] or "(empty)", language="json" if fmt_mode != "none" or sel.f == "f1" else None)
                df = pd.DataFrame(rows)
                st.dataframe(df, hide_index=True, width="stretch")
                if len(rows) > 1:
                    labels = {r["lenient label"] for r in rows}
                    st.info(f"{len(rows)} samples produced {len(labels)} distinct label(s): {', '.join(sorted(labels))}.")
                na = last.get("params_not_applied")
                if na:
                    st.caption(f"Parameters requested but not applied by this provider: {', '.join(na)}.")
                st.session_state.pg_history.append({"time": last["ts"], "model": model, "prompt": sel.label(), "temperature": temperature,
                                                    "top_p": top_p, "top_k": int(top_k), "seed": int(seed), "format": fmt_mode,
                                                    "ticket": ticket[:80], "label": last["lenient"], "latency_s": last["latency_s"]})
                with st.expander("Exact prompt sent to the model"):
                    st.markdown("**System**")
                    st.code(last["system"], language=None)
                    st.markdown("**User**")
                    st.code(last["user"], language=None)
                    st.caption(f"prompt fingerprint `{last['prompt_fp']}` · layers `{sel.label()}`")
    else:
        st.info("Configure the request on the left and press **Run**. Nothing is shown here until a real call has been made.")
    if st.session_state.pg_history:
        st.subheader("Session history")
        h = pd.DataFrame(st.session_state.pg_history)
        st.dataframe(h, hide_index=True, width="stretch")
        st.download_button("Download history (CSV)", h.to_csv(index=False), "playground_history.csv", "text/csv")
