"""PromptLab command line interface."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import typer

from . import __version__
from .analysis import analyze, select_best_prompt
from .data import download_raw, load_split, prepare_splits, split_dir
from .prompts import PromptSel, PromptStore
from .report import generate_report
from .runner import git_commit, read_records, run_experiment, runs_dir
from .runner import plan as plan_exp
from .spec import frozen_path, list_experiments, load_experiment

app = typer.Typer(add_completion=False, help="PromptLab: reproducible prompt evaluation, ablation and guardrail framework.")
data_app = typer.Typer(help="Dataset commands")
app.add_typer(data_app, name="data")

for _s in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path.cwd()


def root_opt() -> Path:
    return ROOT


@app.command()
def version() -> None:
    typer.echo(f"promptlab {__version__}")


@data_app.command("download")
def data_download() -> None:
    """Download the BANKING77 train/test CSVs into data/raw/."""
    download_raw(ROOT / "data" / "raw")
    typer.echo("downloaded to data/raw/")


@data_app.command("prepare")
def data_prepare() -> None:
    """Rebuild the splits from data/raw and compare with the committed MANIFEST (reproducibility check)."""
    old = None
    mp = split_dir(ROOT) / "MANIFEST.json"
    if mp.exists():
        old = json.loads(mp.read_text(encoding="utf-8"))
    m = prepare_splits(ROOT / "data" / "raw", split_dir(ROOT))
    typer.echo(json.dumps(m["counts"]))
    if old:
        same = old["split_sha256"] == m["split_sha256"]
        typer.echo("split files identical to the committed ones: " + ("YES" if same else "NO (raw data or code changed)"))


@data_app.command("verify")
def data_verify() -> None:
    """Check committed split files against MANIFEST hashes."""
    m = json.loads((split_dir(ROOT) / "MANIFEST.json").read_text(encoding="utf-8"))
    bad = []
    for name, h in m["split_sha256"].items():
        got = hashlib.sha256((split_dir(ROOT) / name).read_bytes()).hexdigest()
        if got != h:
            bad.append(name)
    typer.echo("OK: all split files match MANIFEST" if not bad else f"MISMATCH: {bad}")
    raise typer.Exit(1 if bad else 0)


@app.command()
def doctor(provider: str = "ollama", model: str = "qwen2.5:3b") -> None:
    """Check that the local setup works (Ollama reachable, model present, GPU offload)."""
    from .providers import OllamaProvider
    ok = True
    typer.echo(f"python OK; promptlab {__version__}")
    if provider == "ollama":
        p = OllamaProvider()
        d = p.describe(model)
        if "ollama_version" not in d:
            typer.echo("FAIL: cannot reach Ollama at " + p.host + ". Install it (winget install Ollama.Ollama) and start it.")
            raise typer.Exit(1)
        typer.echo(f"Ollama {d['ollama_version']} reachable at {p.host}")
        if "model_digest" not in d:
            typer.echo(f"FAIL: model {model} not pulled. Run: ollama pull {model}")
            ok = False
        else:
            typer.echo(f"model {model} present, digest {d['model_digest'][:12]}")
    raise typer.Exit(0 if ok else 1)


@app.command()
def pilot(model: str = "qwen2.5:3b", workers: int = 1) -> None:
    """S0 pilot: speed, determinism and floor/ceiling check on 30 dev tickets."""
    from .pilot import print_pilot, run_pilot
    s = run_pilot(ROOT, model, workers)
    print_pilot(s)
    typer.echo("\nSaved runs/pilot/pilot_summary.json - paste the table above back to your assistant.")


@app.command()
def plan() -> None:
    """Show the call counts of every experiment and a time estimate from the pilot (if available)."""
    sec = None
    ps = runs_dir(ROOT, "pilot") / "pilot_summary.json"
    if ps.exists():
        sec = json.loads(ps.read_text(encoding="utf-8")).get("sec_per_call_est")
    total = 0
    typer.echo(f"{'experiment':<22}{'split':<6}{'calls':>7}{'est. minutes':>14}")
    for e in list_experiments(ROOT):
        if e == "pilot":
            continue
        pl = plan_exp(ROOT, load_experiment(ROOT, e))
        est = f"{pl['calls'] * sec / 60:.0f}" if sec else "run pilot"
        typer.echo(f"{e:<22}{pl['split']:<6}{pl['calls']:>7}{est:>14}" + ("  (optional)" if pl["optional"] else ""))
        if not pl["optional"]:
            total += pl["calls"]
    if sec:
        typer.echo(f"\nTotal (non-optional): {total} calls ~ {total * sec / 60:.0f} min sequential (upper bound from the slowest pilot prompt, {sec:.2f}s/call; --workers 2 is usually faster).")


@app.command()
def run(experiment: str, workers: int = 2, limit: int = typer.Option(0, help="run only N calls (smoke test)"),
        provider: str = typer.Option("", help="override provider, e.g. mock for software tests only")) -> None:
    """Run a DEV experiment (resumable: re-run the same command after any interruption)."""
    exp = load_experiment(ROOT, experiment)
    if exp.split == "test":
        typer.echo("Test experiments must be run with `promptlab test` (requires a frozen configuration).")
        raise typer.Exit(2)
    run_experiment(ROOT, exp, workers=workers, limit=limit or None, provider_override=provider or None, log=typer.echo)


@app.command()
def select(experiment: str = "e1_prompt_ladder") -> None:
    """Show which prompt the pre-registered selection rule picks from a dev experiment."""
    typer.echo(json.dumps(select_best_prompt(ROOT, experiment), indent=2))


@app.command()
def freeze(source: str = "e1_prompt_ladder", allow_mock: bool = False) -> None:
    """Freeze the dev-selected prompt. After this, prompt files must not change before `promptlab test`."""
    a = analyze(ROOT, source)
    if a["is_mock"] and not allow_mock:
        typer.echo("Refusing to freeze from MOCK results.")
        raise typer.Exit(2)
    sel = select_best_prompt(ROOT, source)
    cond = sel.pop("_selected_cond")
    store = PromptStore(ROOT, load_split(ROOT, "fewshot"))
    s = a["summaries"][cond]
    fz = {"frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(ROOT),
          "source_experiment": source, "selected_cond": cond, "prompt": sel, "prompt_fingerprint": store.fingerprint(PromptSel(**sel)),
          "dev_evidence": {"strict_acc": s["strict_acc"], "strict_acc_ci": s["strict_acc_ci"], "lenient_acc": s["lenient_acc"], "n_items": s["n_items"]},
          "layer_files_sha256": {str(p.relative_to(ROOT / "prompts")): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / "prompts").rglob("*.yaml"))}}
    frozen_path(ROOT).write_text(json.dumps(fz, indent=2), encoding="utf-8")
    typer.echo(f"Frozen prompt {sel} (from {cond}). Dev strict accuracy {100 * s['strict_acc']:.1f}%.\nNow commit your work, then run: promptlab test")


@app.command()
def test(experiments: list[str] = typer.Argument(None), workers: int = 2, force: bool = False,
         provider: str = typer.Option("", help="mock only for software tests")) -> None:
    """Run the held-out TEST experiments once, against the frozen prompt. Every access is logged."""
    if not frozen_path(ROOT).exists():
        typer.echo("No frozen.json - run `promptlab freeze` first.")
        raise typer.Exit(2)
    fz = json.loads(frozen_path(ROOT).read_text(encoding="utf-8"))
    store = PromptStore(ROOT, load_split(ROOT, "fewshot"))
    if store.fingerprint(PromptSel(**fz["prompt"])) != fz["prompt_fingerprint"]:
        typer.echo("Prompt layers changed since freeze. Refusing: this would be tuning on the test set. Re-run dev experiments and re-freeze.")
        raise typer.Exit(2)
    for e in experiments or ["test_prompt", "test_defence"]:
        exp = load_experiment(ROOT, e)
        if exp.split != "test":
            typer.echo(f"{e} is not a test experiment")
            raise typer.Exit(2)
        pl = plan_exp(ROOT, exp)
        done = {r["call_key"] for r in read_records(runs_dir(ROOT, e) / "records.jsonl") if not r.get("error")}
        if len(done) >= pl["calls"] and not force:
            typer.echo(f"{e}: test already completed ({len(done)} calls). Refusing to re-run (use --force; it will be logged).")
            continue
        log = ROOT / "TEST_ACCESS_LOG.md"
        if not log.exists():
            log.write_text("# Test-set access log\n\nEvery run on the held-out test split is recorded here (appended automatically by `promptlab test`).\n\n", encoding="utf-8")
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"- {datetime.now(timezone.utc).isoformat(timespec='seconds')} | experiment `{e}` | frozen fingerprint `{fz['prompt_fingerprint']}` | git `{git_commit(ROOT)}` | planned calls {pl['calls']} | already done {len(done)} | force={force}\n")
        run_experiment(ROOT, exp, workers=workers, provider_override=provider or None, log=typer.echo)


@app.command()
def report(out: str = "reports", allow_mock: bool = False) -> None:
    """Generate reports/RESULTS.md from recorded runs (mock runs are refused)."""
    p = generate_report(ROOT, ROOT / out, allow_mock=allow_mock)
    typer.echo(f"wrote {p}")


def _ensure_ollama(log):
    """Reach the Ollama server, starting it if it is installed but not running."""
    import subprocess
    import time

    from .providers import OllamaProvider
    p = OllamaProvider()
    for attempt in range(2):
        if "ollama_version" in p.describe("x"):
            return p
        if attempt == 0:
            log("Ollama server not reachable - trying to start it ...")
            try:
                kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
                subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
            except FileNotFoundError:
                log("Ollama is not installed. Install it with:  winget install -e --id Ollama.Ollama   (then open a NEW PowerShell window)")
                raise typer.Exit(1)
            for _ in range(30):
                time.sleep(1)
                if "ollama_version" in p.describe("x"):
                    return p
    log("Could not reach Ollama at " + p.host)
    raise typer.Exit(1)


def _pull(p, model: str, log) -> None:
    import json as _json
    d = p.describe(model)
    if "model_digest" in d:
        log(f"model {model} already present")
        return
    log(f"pulling {model} (one-time download) ...")
    last = ""
    with p.client.stream("POST", f"{p.host}/api/pull", json={"model": model, "stream": True}, timeout=None) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            ev = _json.loads(line)
            if ev.get("error"):
                log("pull failed: " + ev["error"])
                raise typer.Exit(1)
            st = ev.get("status", "")
            if ev.get("total"):
                st += f" {100 * ev.get('completed', 0) / ev['total']:.0f}%"
            if st != last and (st.endswith("0%") or "success" in st or "verifying" in st or not ev.get("total")):
                log("  " + st)
            last = st


@app.command()
def pull(model: str) -> None:
    """Download a model into Ollama (starts Ollama if needed)."""
    p = _ensure_ollama(typer.echo)
    _pull(p, model, typer.echo)


@app.command()
def bootstrap(model: str = "qwen2.5:3b", workers: int = 1) -> None:
    """One-shot S0: verify data, start Ollama, pull the model, run the pilot, save pilot_output.txt."""
    from .pilot import print_pilot, run_pilot
    lines: list[str] = []

    def log(msg: str) -> None:
        typer.echo(msg)
        lines.append(str(msg))

    log(f"promptlab {__version__}")
    m = json.loads((split_dir(ROOT) / "MANIFEST.json").read_text(encoding="utf-8"))
    bad = [n for n, h in m["split_sha256"].items() if hashlib.sha256((split_dir(ROOT) / n).read_bytes()).hexdigest() != h]
    log("data splits: " + ("verified against MANIFEST" if not bad else f"MISMATCH {bad}"))
    p = _ensure_ollama(log)
    d = p.describe(model)
    log(f"Ollama {d.get('ollama_version')}")
    _pull(p, model, log)
    log("running pilot (about 2-6 minutes) ...")
    s = run_pilot(ROOT, model, workers, log=log)
    print_pilot(s, log=log)
    pct = (s.get("gpu") or {}).get("pct_on_gpu")
    if pct is not None and pct < 90:
        log(f"NOTE: only {pct}% of the model is on the GPU; runs will be slower (close other GPU apps).")
    Path(ROOT / "pilot_output.txt").write_text("\n".join(lines), encoding="utf-8")
    typer.echo("\nSaved pilot_output.txt")


@app.command("run-dev")
def run_dev(workers: int = 2, optional: bool = typer.Option(False, help="also run optional experiments (E9 model comparison)"),
            only: list[str] = typer.Option(None, help="run only these experiment ids")) -> None:
    """Run all DEV experiments in order (resumable), then write reports/RESULTS.md."""
    order = ["e1_prompt_ladder", "e3_sampling", "e7_format", "e10_defence"] + (["e9_models"] if optional else [])
    for e in (only or order):
        run_experiment(ROOT, load_experiment(ROOT, e), workers=workers, log=typer.echo)
    typer.echo(f"wrote {generate_report(ROOT, ROOT / 'reports')}")


@app.command("run-test")
def run_test(workers: int = 2) -> None:
    """Freeze the dev-selected prompt, run the held-out TEST experiments once, write the report."""
    if not frozen_path(ROOT).exists():
        freeze()
    test([], workers=workers, force=False, provider="")
    typer.echo(f"wrote {generate_report(ROOT, ROOT / 'reports')}")


@app.command()
def selftest() -> None:
    """End-to-end software test with the MOCK provider in a temp copy of the repo. Produces NO reportable results."""
    global ROOT
    tmp = Path(tempfile.mkdtemp(prefix="promptlab_selftest_"))
    for d in ("prompts", "experiments", "data/splits"):
        shutil.copytree(ROOT / d, tmp / d)
    old, ROOT = ROOT, tmp
    try:
        for e in ("e1_prompt_ladder", "e3_sampling", "e7_format", "e10_defence"):
            run_experiment(tmp, load_experiment(tmp, e), workers=2, provider_override="mock", log=lambda *_: None)
        sel = select_best_prompt(tmp, "e1_prompt_ladder")
        cond = sel.pop("_selected_cond")
        store = PromptStore(tmp, load_split(tmp, "fewshot"))
        frozen_path(tmp).write_text(json.dumps({"prompt": sel, "prompt_fingerprint": store.fingerprint(PromptSel(**sel))}), encoding="utf-8")
        for e in ("test_prompt", "test_defence"):
            run_experiment(tmp, load_experiment(tmp, e), workers=2, provider_override="mock", log=lambda *_: None)
        p = generate_report(tmp, tmp / "reports", allow_mock=True)
        typer.echo(f"selftest OK (selected {cond}); mock report at {p}")
        try:
            generate_report(tmp, tmp / "reports2", allow_mock=False)
            typer.echo("FAIL: mock report was not refused")
            raise typer.Exit(1)
        except RuntimeError:
            typer.echo("mock-report refusal: OK")
    finally:
        ROOT = old
        shutil.rmtree(tmp, ignore_errors=True)


@app.command()
def ui(port: int = typer.Option(8501, help="local port"), no_browser: bool = typer.Option(False, help="do not open a browser")) -> None:
    """Open the Streamlit front end (Playground, Experiment Runner, Evaluation Dashboard, Guardrail Lab) for THIS project folder."""
    try:
        import streamlit  # noqa: F401
    except ImportError:
        typer.echo('Streamlit is not installed. Run:  pip install -e ".[ui]"')
        raise typer.Exit(2)
    import os
    import subprocess
    import threading
    import webbrowser
    from importlib.resources import files

    app_py = str(files("promptlab.ui").joinpath("app.py"))
    env = {**os.environ, "PROMPTLAB_ROOT": str(ROOT)}
    url = f"http://localhost:{port}"
    typer.echo(f"PromptLab UI for {ROOT}\n{url}  (Ctrl+C to stop)")
    if not no_browser:
        threading.Timer(2.5, lambda: webbrowser.open(url)).start()
    cmd = [sys.executable, "-m", "streamlit", "run", app_py, "--server.port", str(port), "--server.headless", "true",
           "--browser.gatherUsageStats", "false", "--theme.primaryColor", "#257de0"]
    try:
        raise typer.Exit(subprocess.call(cmd, env=env, cwd=str(ROOT)))
    except KeyboardInterrupt:
        raise typer.Exit(0)


if __name__ == "__main__":
    app()
