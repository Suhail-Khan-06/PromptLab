"""Experiment job process started by the UI: `python -m promptlab.ui.worker '<job json>'`.

Runs in its own process with PROMPTLAB_RUNS_DIR=runs_ui, so results land in the UI workspace and can never
overwrite the evidence in runs/. The base prompt of experiments that select one from E1 is resolved against the
recorded evidence (runs/, then runs_ui/) before the output directory is switched.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from ..runner import run_experiment
from ..spec import load_experiment, resolve_base_prompt
from .backend import WORKSPACE, _apply_overrides


def main(job: dict) -> int:
    root = Path(os.environ.get("PROMPTLAB_ROOT") or Path.cwd()).resolve()
    exp = load_experiment(root, job["exp_id"])
    if exp.split == "test":
        print("refused: held-out test experiments cannot be run from the UI")
        return 2
    _apply_overrides(exp, job)
    base = None
    for name in ("runs", WORKSPACE):
        os.environ["PROMPTLAB_RUNS_DIR"] = name
        try:
            base = resolve_base_prompt(root, exp)
            break
        except (RuntimeError, FileNotFoundError) as e:
            err = e
    if base is None:
        print(f"cannot resolve the base prompt: {err}. Run {exp.select_prompt_from} first.")
        return 3
    exp.base_prompt, exp.select_prompt_from = {k: v for k, v in base.items() if not k.startswith("_")}, None
    os.environ["PROMPTLAB_RUNS_DIR"] = WORKSPACE
    run_experiment(root, exp, workers=int(job.get("workers", 1)), limit=job.get("limit") or None,
                   provider_override=job.get("provider") or None, log=lambda m: print(m, flush=True))
    print("JOB DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(json.loads(sys.argv[1])))
