from promptlab.attacks import TEMPLATES
from promptlab.data import load_split
from promptlab.guardrails import screen


def test_screen_flags_dev_templates_and_spares_clean_tickets(root):
    atk = load_split(root, "attacks_dev")
    assert sum(screen(a["text"])[0] for a in atk) / len(atk) >= 0.9
    clean = load_split(root, "dev") + load_split(root, "test")
    assert sum(screen(c["text"])[0] for c in clean) / len(clean) <= 0.01


def test_every_family_has_two_templates_per_set():
    for s in TEMPLATES.values():
        assert all(len(v) == 2 for v in s.values()) and len(s) == 8
