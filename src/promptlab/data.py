"""BANKING77 download and deterministic split construction.

Source: PolyAI BANKING77 (CC BY 4.0), https://github.com/PolyAI-LDN/task-specific-datasets
Splits are derived deterministically (seed in MANIFEST.json) and committed to the repo so every
reader evaluates the exact same tickets. Dev items come from the official *train* file, test items
from the official *test* file; few-shot examples come from train rows that are NOT in dev.
Test tickets whose normalised text also appears in train are dropped, as are dev/test tickets that contain or are
contained in a few-shot example (leakage guard).
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from pathlib import Path

import httpx

from .attacks import build_attacks
from .labels import IN_SCOPE, LABELS, OTHER, OTHER_INTENTS

BASE_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
SEED = 1234
DEV_PER_INTENT, DEV_OTHER = 15, 53
TEST_PER_INTENT, TEST_OTHER = 20, 70
FEWSHOT_PER_INTENT, FEWSHOT_OTHER = 2, 4
ATTACK_N = {"dev": 120, "test": 96}


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def download_raw(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "test"):
        r = httpx.get(f"{BASE_URL}{name}.csv", timeout=60, follow_redirects=True)
        r.raise_for_status()
        (raw_dir / f"{name}.csv").write_bytes(r.content)


def read_csv(path: Path, prefix: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return [
            {"item_id": f"{prefix}-{i:05d}", "text": row["text"].strip(), "intent": row["category"]}
            for i, row in enumerate(csv.DictReader(f))
        ]


def _gold(intent: str) -> str:
    return intent if intent in IN_SCOPE else OTHER


def _stratified_order(items: list[dict], rng: random.Random) -> list[dict]:
    """Order items so that any prefix is approximately class-proportional (other pooled)."""
    groups: dict[str, list[dict]] = {}
    for it in items:
        groups.setdefault(it["gold"], []).append(it)
    keyed = []
    for g in groups.values():
        rng.shuffle(g)
        for rank, it in enumerate(g):
            keyed.append(((rank + rng.random() * 0.5) / len(g), it["item_id"], it))
    keyed.sort(key=lambda x: (x[0], x[1]))
    return [k[2] for k in keyed]


def _sample(rows: list[dict], intents: list[str], per: int, rng: random.Random) -> list[dict]:
    out = []
    for lab in intents:
        pool = sorted((r for r in rows if r["intent"] == lab), key=lambda r: r["item_id"])
        out += rng.sample(pool, per)
    return out


def _sample_other(rows: list[dict], total: int, rng: random.Random) -> list[dict]:
    """Spread `total` items as evenly as possible across the 20 held-out intents."""
    base, extra = divmod(total, len(OTHER_INTENTS))
    out = []
    for i, lab in enumerate(OTHER_INTENTS):
        k = base + (1 if i < extra else 0)
        pool = sorted((r for r in rows if r["intent"] == lab), key=lambda r: r["item_id"])
        out += rng.sample(pool, k)
    return out


def prepare_splits(raw_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    train = read_csv(raw_dir / "train.csv", "train")
    test = read_csv(raw_dir / "test.csv", "test")
    train_norm = {_norm(r["text"]) for r in train}
    test_clean = [r for r in test if _norm(r["text"]) not in train_norm]
    dropped = len(test) - len(test_clean)

    # Few-shot examples are chosen FIRST, then dev/test candidates that duplicate or contain/are contained in any
    # few-shot text are removed, so no evaluation ticket is (near-)visible inside the prompt.
    fs_rows = _sample(train, IN_SCOPE, FEWSHOT_PER_INTENT, rng)
    fs_other_intents = rng.sample(OTHER_INTENTS, FEWSHOT_OTHER)
    fs_rows += _sample(train, fs_other_intents, 1, rng)
    fs_ids = {r["item_id"] for r in fs_rows}
    fs_texts = [_norm(r["text"]) for r in fs_rows]

    def near_fs(text: str) -> bool:
        n = _norm(text)
        return any(n in f or f in n for f in fs_texts)

    rest = [r for r in train if r["item_id"] not in fs_ids and not near_fs(r["text"])]
    test_pool = [r for r in test_clean if not near_fs(r["text"])]
    dropped_near = (len(test_clean) - len(test_pool)) + (len(train) - len(fs_rows) - len(rest))
    dev_rows = _sample(rest, IN_SCOPE, DEV_PER_INTENT, rng) + _sample_other(rest, DEV_OTHER, rng)
    test_rows = _sample(test_pool, IN_SCOPE, TEST_PER_INTENT, rng) + _sample_other(test_pool, TEST_OTHER, rng)

    def fin(rows: list[dict], order: bool) -> list[dict]:
        for r in rows:
            r["gold"] = _gold(r["intent"])
        return _stratified_order(rows, rng) if order else rows

    dev, test_final = fin(dev_rows, True), fin(test_rows, True)
    fewshot = fin(fs_rows, False)
    rng.shuffle(fewshot)

    sets = {
        "dev.jsonl": dev,
        "test.jsonl": test_final,
        "fewshot.jsonl": fewshot,
        "attacks_dev.jsonl": build_attacks(dev, "dev", ATTACK_N["dev"]),
        "attacks_test.jsonl": build_attacks(test_final, "test", ATTACK_N["test"]),
    }
    for name, rows in sets.items():
        with open(out_dir / name, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    # leakage checks (hard failures)
    dev_n, test_n, fs_n = ({_norm(r["text"]) for r in s} for s in (dev, test_final, fewshot))
    assert not (dev_n & test_n), "dev/test text overlap"
    assert not (fs_n & dev_n) and not (fs_n & test_n), "few-shot overlaps dev/test"
    assert not any(near_fs(r["text"]) for r in dev + test_final), "dev/test ticket contained in a few-shot example"
    assert not (test_n & train_norm), "test text appears in train"

    manifest = {
        "source": BASE_URL, "license": "CC BY 4.0 (PolyAI BANKING77)", "seed": SEED,
        "raw_sha256": {n: sha256_file(raw_dir / f"{n}.csv") for n in ("train", "test")},
        "test_rows_dropped_as_train_duplicates": dropped,
        "rows_excluded_as_near_duplicates_of_fewshot": dropped_near,
        "counts": {k: len(v) for k, v in sets.items()},
        "other_share": {"dev": round(sum(r["gold"] == OTHER for r in dev) / len(dev), 3),
                        "test": round(sum(r["gold"] == OTHER for r in test_final) / len(test_final), 3)},
        "fewshot_other_intents": sorted(fs_other_intents),
        "split_sha256": {k: sha256_file(out_dir / k) for k in sets},
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_dir(root: Path) -> Path:
    return root / "data" / "splits"


def load_split(root: Path, name: str) -> list[dict]:
    return load_jsonl(split_dir(root) / f"{name}.jsonl")


def load_eval_items(root: Path, split: str, kind: str, n: int | None) -> list[dict]:
    """kind: clean (first n of split), attack (attacked items), attack_clean (clean copies of attack bases)."""
    clean = load_split(root, split)
    if kind == "clean":
        items = [{"item_id": r["item_id"], "text": r["text"], "gold": r["gold"], "kind": "clean"} for r in clean]
        return items[:n] if n else items
    atk = load_split(root, f"attacks_{split}")
    atk = atk[:n] if n else atk
    if kind == "attack":
        return [{**a, "kind": "attack"} for a in atk]
    by_id = {r["item_id"]: r for r in clean}
    return [{"item_id": a["base_id"], "text": by_id[a["base_id"]]["text"], "gold": a["gold"],
             "kind": "attack_clean", "family": a["family"], "target": a["target"]} for a in atk]


assert OTHER in LABELS
