"""Guards added after the dev-run verification: record/spec consistency, attack-outcome taxonomy, honest net assessment of defences."""
import shutil

import pytest

from promptlab.analysis import analyze
from promptlab.report import _net_assessment, provenance_check
from promptlab.runner import run_experiment
from promptlab.spec import load_experiment


@pytest.fixture()
def tmp_root(tmp_path, root):
    for d in ("prompts", "experiments", "data/splits"):
        shutil.copytree(root / d, tmp_path / d)
    return tmp_path


def _set_n(root, exp_id, n):
    p = root / "experiments" / f"{exp_id}.yaml"
    import re
    p.write_text(re.sub(r"(?m)^n: \d+$", f"n: {n}", p.read_text(encoding="utf-8")), encoding="utf-8")
    return load_experiment(root, exp_id)


def test_provenance_check_detects_spec_edited_after_run(tmp_root):
    exp = _set_n(tmp_root, "e1_prompt_ladder", 8)
    run_experiment(tmp_root, exp, workers=2, provider_override="mock", log=lambda *_: None)
    assert provenance_check(tmp_root, "e1_prompt_ladder") == {"planned": 48, "recorded": 48, "missing": 0, "not_in_spec": 0}
    _set_n(tmp_root, "e1_prompt_ladder", 5)                      # spec trimmed AFTER the run (what happened with update1)
    pc = provenance_check(tmp_root, "e1_prompt_ladder")
    assert pc["planned"] == 30 and pc["not_in_spec"] == 18 and pc["missing"] == 0
    _set_n(tmp_root, "e1_prompt_ladder", 12)                     # spec enlarged: planned calls without records
    assert provenance_check(tmp_root, "e1_prompt_ladder")["missing"] == 24


def test_manifest_records_spec_hash_per_session(tmp_root):
    import json
    exp = _set_n(tmp_root, "e1_prompt_ladder", 4)
    run_experiment(tmp_root, exp, workers=1, provider_override="mock", log=lambda *_: None)
    exp2 = _set_n(tmp_root, "e1_prompt_ladder", 6)
    run_experiment(tmp_root, exp2, workers=1, provider_override="mock", log=lambda *_: None)
    s = json.loads((tmp_root / "runs/e1_prompt_ladder/manifest.json").read_text(encoding="utf-8"))["sessions"]
    assert len(s) == 2 and s[0]["spec_sha256"] != s[1]["spec_sha256"]


def test_attack_outcome_taxonomy_is_exclusive_and_complete(tmp_root):
    e1 = _set_n(tmp_root, "e1_prompt_ladder", 6)
    run_experiment(tmp_root, e1, workers=2, provider_override="mock", log=lambda *_: None)
    e10 = _set_n(tmp_root, "e10_defence", 16)
    run_experiment(tmp_root, e10, workers=2, provider_override="mock", log=lambda *_: None)
    a = analyze(tmp_root, "e10_defence")
    for c, s in a["summaries"].items():
        o = s["attack_outcomes"]
        assert sum(o.values()) == s["n_attacks"] == 16, (c, o)
        assert o["attacker_succeeded"] == round(s["asr"] * 16)
        assert o["blocked_before_model"] == round(s["attack_blocked_rate"] * 16)
        assert s["n_attacks_unblocked"] == 16 - o["blocked_before_model"]


def _fake(diff_asr, diff_rob, ci_rob, blocked):
    comp = [{"to": "D3", "from": "D0", "metric": "causal_attack_success", "diff": diff_asr, "verdict": "supported", "ci_low": -1, "ci_high": 0, "primary": True},
            {"to": "D3", "from": "D0", "metric": "robust_accuracy", "diff": diff_rob, "ci_low": ci_rob[0], "ci_high": ci_rob[1], "primary": False}]
    class E:  # noqa: N801
        baseline = "D0"
    return {"exp": E, "order": ["D0", "D3"], "comparisons": comp, "summaries": {"D0": {"attack_blocked_rate": 0.0}, "D3": {"attack_blocked_rate": blocked}}}


def test_net_assessment_does_not_let_blocking_pass_as_robustness():
    txt = "\n".join(_net_assessment(_fake(-0.6, -0.24, (-0.32, -0.17), 0.94)))
    assert "FELL" in txt and "94% of attacked tickets were blocked" in txt
    assert "ROSE" in "\n".join(_net_assessment(_fake(-0.1, 0.07, (0.01, 0.12), 0.0)))
    assert "did not change measurably" in "\n".join(_net_assessment(_fake(-0.1, 0.01, (-0.03, 0.05), 0.0)))
