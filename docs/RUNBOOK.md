# Runbook (Windows 10/11, PowerShell)

Prerequisites (one-time): Python 3.10+ (`winget install -e --id Python.Python.3.12`), Ollama (`winget install -e --id Ollama.Ollama`). Open a **new** PowerShell window after installing.

```powershell
# 1. setup + pilot (creates .venv, installs, runs tests, pulls qwen2.5:3b, runs a 150-call pilot)
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1

# 2. dev experiments E1, E3, E7, E10 (resumable: re-run the same command after any interruption)
.\.venv\Scripts\promptlab run-dev --workers 2

# 3. freeze the dev-selected prompt, run the held-out test ONCE, regenerate the report
.\.venv\Scripts\promptlab run-test --workers 2

# useful extras
.\.venv\Scripts\promptlab plan                     # call counts and time estimates
.\.venv\Scripts\promptlab select                   # which prompt the pre-registered rule picks from E1
.\.venv\Scripts\promptlab pull llama3.2:3b         # extra model for the optional E9
.\.venv\Scripts\promptlab run-dev --optional       # include E9 model comparison
.\.venv\Scripts\promptlab selftest                 # software test with the MOCK provider (no results)
.\.venv\Scripts\promptlab data verify              # dataset hashes
```

Optional hosted comparator (Groq free tier): copy `.env.example` to `.env`, put your key in it (never commit it), set it in the session (`$env:GROQ_API_KEY = "..."`) and use `provider: groq` in a spec. Note that Groq ignores `top_k`/`repeat_penalty`; the records say so.

Troubleshooting: `promptlab doctor` checks Ollama and the model; if the model is only partly on the GPU (pilot prints the percentage), close other GPU programs. `ollama ps` shows what is loaded.


## Front end
`pip install -e ".[ui]"` once, then `promptlab ui` (or `scripts\ui.ps1`). Details: docs/UI.md. UI-launched runs go to `runs_ui/`, never to `runs/`.
