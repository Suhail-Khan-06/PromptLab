import shutil

import pytest
from fake_ollama import start

from promptlab.pilot import run_pilot


@pytest.fixture()
def server(monkeypatch):
    srv = start()
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{srv.server_address[1]}")
    yield srv
    srv.shutdown()


@pytest.fixture()
def tmp_root(tmp_path, root):
    for d in ("prompts", "experiments", "data/splits"):
        shutil.copytree(root / d, tmp_path / d)
    return tmp_path


def test_pilot_over_http(server, tmp_root):
    s = run_pilot(tmp_root, "qwen2.5:3b", workers=2, log=lambda *_: None)
    assert s["gpu"]["pct_on_gpu"] == 100.0
    assert set(s["conditions"]) == {"p_v1", "p_v4", "p_v4_repeat", "p_v5", "p_v4_sampled"}
    assert s["greedy_repeat_identical_rate"] == 1.0
    assert s["conditions"]["p_v4"]["gen_tokens_per_s"] > 0


def test_manifest_records_model_digest(server, tmp_root):
    import json
    run_pilot(tmp_root, "qwen2.5:3b", log=lambda *_: None)
    man = json.loads((tmp_root / "runs/pilot/manifest.json").read_text())
    assert man["providers"]["ollama"]["model_digest"].startswith("sha256:")
    assert man["providers"]["ollama"]["ollama_version"]


def test_bootstrap_cli_end_to_end(server, tmp_root, monkeypatch):
    from typer.testing import CliRunner

    from promptlab import cli
    monkeypatch.chdir(tmp_root)
    monkeypatch.setattr(cli, "ROOT", tmp_root)
    res = CliRunner().invoke(cli.app, ["bootstrap"])
    assert res.exit_code == 0, res.output
    assert "PILOT SUMMARY" in res.output and (tmp_root / "pilot_output.txt").exists()
