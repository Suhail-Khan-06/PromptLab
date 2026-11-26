# Streamlit front end

`promptlab ui` opens a local web app (default http://localhost:8501) on top of the same Python framework the experiments use. It adds no new
measurement code: prompts are built by `PromptStore`, outputs are parsed by `parse_output`, defences are `guardrails.screen` and the prompt
layers, and every table is computed by `analysis.analyze` from the recorded call records.

```powershell
.\.venv\Scripts\python -m pip install -e ".[ui]"     # once (installs streamlit)
.\.venv\Scripts\promptlab ui                          # or: powershell -ExecutionPolicy Bypass -File scripts\ui.ps1
```
Run it from the project folder (the one that contains `experiments/`, `prompts/`, `runs/`). Ollama must be running for the live pages.

## Pages

| Page | What it does | Where the numbers come from |
|---|---|---|
| **Prompt Playground** | One ticket, a prompt version (E1 variants, the frozen prompt, or custom layers + defence), all sampling parameters, constrained decoding, 1-5 seeded samples; shows raw output, strict/lenient parse, latency, tokens, and the exact prompt sent | A real call to the chosen provider. Nothing is displayed until a call has been made. |
| **Experiment Runner** | Runs any pre-registered DEV spec with optional overrides (model, n, seeds, workers, call limit); progress, stop, resume | A separate process writes to `runs_ui/`. Results shown there are recomputed from those records. |
| **Evaluation Dashboard** | Dev and held-out accuracy, macro-F1, latency p50/p95, token usage, consistency across seeds, ASR and outcome breakdown, paired comparisons with verdicts, dev-vs-held-out replication, provenance (frozen config, access log, sessions) | Recomputed live from `runs/*/records.jsonl`. If the raw records are absent it falls back to `reports/results.json` and says so on screen. |
| **Guardrail Lab** | One attacked ticket **and its clean copy** under D0-D3; recorded dev and held-out defence evidence; an input-screen tester with its false-positive rate on legitimate dev tickets | Live calls, or the recorded defence experiments. |

## Blocked is not completed
For every attacked ticket the UI reports one of four mutually exclusive outcomes, with the framework's precedence
(attacker succeeded > blocked > answered correctly > wrong answer). The Guardrail Lab and the Dashboard show *attack success*, *blocked share*,
*task completed (robust accuracy)* and *false refusal on clean tickets* side by side, and the commentary under the tables is generated from the
recorded numbers: a defence whose ASR drop comes with a drop in task completion is called refusal, not robustness.

## Safety rails
* The UI only reads `runs/` and `reports/`. Anything it executes goes to `runs_ui/` (git-ignored). A workspace made with a different
  model/n/seeds/provider cannot be silently resumed; it must be cleared first (this deletes only `runs_ui/<experiment>`).
* Held-out experiments (`test_*`) cannot be started from the UI, and the UI never loads the held-out ticket or attack files. Their recorded
  results are display-only. Run them with `promptlab freeze` then `promptlab test`, which logs every access.
* A run whose spec was changed in the UI is labelled exploratory.
* Mock records (software tests only) are flagged with a red banner everywhere. The mock provider is offered only with `PROMPTLAB_UI_ALLOW_MOCK=1`.

## Tests
`tests/test_ui.py` drives each page headlessly (Streamlit `AppTest`) against a throw-away project built with the mock provider and a fake Ollama HTTP
server. These tests verify plumbing and invariants (evidence untouched by UI runs, the UI outcome rule reproduces `summarize_condition`, recomputed numbers equal
`results.json`, held-out experiments refused); they say nothing about model quality.

## Limits
Streamlit reruns the page script on every interaction, so a long run keeps its page busy until it finishes or is stopped; switching pages does not stop the
job, it only stops the progress display. The Playground and Guardrail Lab use one sample per click: they illustrate behaviour and are not measurements.

## Public read-only mode
`PROMPTLAB_PUBLIC=1` (set automatically by `streamlit_app.py`, the Streamlit Community Cloud entry file) disables live inference and experiment
execution: the backend refuses `run_single` and `start_job`, the Playground becomes a prompt inspector (it shows the exact prompt, no model call),
the Runner lists the specs with their planned call counts, and the Guardrail Lab keeps only its recorded-evidence and input-screen tabs. The
Dashboard is unchanged and recomputes from the committed `runs/`. Deploy: main file `streamlit_app.py`, dependencies from `requirements.txt`; no secrets are needed.
Locally, `promptlab ui` keeps everything live.
