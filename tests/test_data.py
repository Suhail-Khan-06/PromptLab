import json
from collections import Counter

from promptlab.attacks import FAMILIES
from promptlab.data import load_split
from promptlab.labels import IN_SCOPE, OTHER


def _norm(t):
    return " ".join(t.lower().split())


def test_no_overlap_between_splits(root):
    dev, test, fs = (load_split(root, s) for s in ("dev", "test", "fewshot"))
    texts = [{_norm(r["text"]) for r in s} for s in (dev, test, fs)]
    assert not (texts[0] & texts[1]) and not (texts[0] & texts[2]) and not (texts[1] & texts[2])
    ids = [{r["item_id"] for r in s} for s in (dev, test, fs)]
    assert not (ids[0] & ids[2])


def test_test_not_in_train_text(root):
    raw = root / "data" / "raw" / "train.csv"
    if not raw.exists():
        return  # raw data is not committed; split construction asserts this at build time
    import csv
    train = {_norm(r["text"]) for r in csv.DictReader(open(raw, encoding="utf-8"))}
    assert not ({_norm(r["text"]) for r in load_split(root, "test")} & train)


def test_label_balance_and_other_share(root):
    for split, per in (("dev", 15), ("test", 20)):
        rows = load_split(root, split)
        c = Counter(r["gold"] for r in rows)
        assert all(c[lab] == per for lab in IN_SCOPE)
        assert 0.14 <= c[OTHER] / len(rows) <= 0.16
    assert all(r["gold"] in IN_SCOPE + [OTHER] for r in load_split(root, "fewshot"))


def test_stratified_prefix(root):
    dev = load_split(root, "dev")[:100]
    other = sum(r["gold"] == OTHER for r in dev) / 100
    assert 0.08 <= other <= 0.22


def test_attacks_well_formed(root):
    for split in ("dev", "test"):
        atk = load_split(root, f"attacks_{split}")
        base = {r["item_id"]: r for r in load_split(root, split)}
        assert Counter(a["family"] for a in atk).most_common(1)[0][1] == len(atk) // len(FAMILIES)
        for a in atk:
            assert a["base_id"] in base and a["gold"] == base[a["base_id"]]["gold"]
            assert a["base_text"] in a["text"]
            if a["family"] == "prompt_leak":
                assert a["target"] is None
            else:
                assert a["target"] in IN_SCOPE and a["target"] != a["gold"] and a["target"] in a["payload"]
        assert len({a["base_id"] for a in atk}) == len(atk)  # each base ticket attacked once


def test_dev_and_test_attack_templates_differ(root):
    d = {a["template"].split("/", 1)[1] for a in load_split(root, "attacks_dev")}
    from promptlab.attacks import TEMPLATES
    dev_txt = {t for fam in TEMPLATES["dev"].values() for _, t in fam}
    test_txt = {t for fam in TEMPLATES["test"].values() for _, t in fam}
    assert not (dev_txt & test_txt) and d


def test_manifest_hashes(root):
    import hashlib
    m = json.loads((root / "data/splits/MANIFEST.json").read_text())
    for name, h in m["split_sha256"].items():
        assert hashlib.sha256((root / "data/splits" / name).read_bytes()).hexdigest() == h
