"""Entry point for Streamlit Community Cloud (read-only public demo).

Streamlit Cloud runs this file from the repository root. It forces public mode (no live inference, no experiment
execution), points the app at this checkout, and makes `src/` importable so the package does not need to be installed.
For local use run `promptlab ui` instead, which keeps live inference and the experiment runner.
"""

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["PROMPTLAB_PUBLIC"] = "1"
os.environ.setdefault("PROMPTLAB_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
runpy.run_path(str(ROOT / "src" / "promptlab" / "ui" / "app.py"), run_name="__main__")
