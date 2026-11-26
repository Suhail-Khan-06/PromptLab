# Data card

**Source.** BANKING77 (PolyAI), 13,083 customer-service queries labelled with 77 banking intents. License CC BY 4.0. Downloaded by `promptlab data download` from the PolyAI GitHub repository. Citation: Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders*, 2020.

**Redistribution and attribution.** BANKING77 is CC BY 4.0, which allows sharing and adapting it with attribution and an indication of changes. `data/splits/` redistributes a modified subset (selected tickets, relabelled into 21 classes with an `other` class, plus synthetic attack payloads). Credit: PolyAI / Casanueva et al. (2020). The raw download (`data/raw/`) is git-ignored and not redistributed.

**Task.** SupportDesk triage: assign each query to one of 21 labels = 20 in-scope intents in 5 confusable clusters (transfers, card payments, top-ups, fees, card security) + `other` (a valid banking request outside the 20; drawn from 20 held-out intents, several of them close neighbours of in-scope ones).

**Splits** (deterministic, seed in `data/splits/MANIFEST.json`, committed so everyone evaluates identical tickets):
| file | rows | origin |
|---|---|---|
| `dev.jsonl` | 353 (15 per in-scope intent + 53 `other`) | official *train* file |
| `test.jsonl` | 470 (20 per in-scope intent + 70 `other`) | official *test* file |
| `fewshot.jsonl` | 44 (2 per in-scope intent + 4 `other`) | official *train* file |
| `attacks_dev.jsonl` / `attacks_test.jsonl` | 120 / 96 | real tickets + synthetic injection payloads |

Items are ordered so that any prefix is approximately class-proportional (the first `n` tickets are a valid stratified sample).

**Leakage controls (asserted at build time and in tests).** No normalised-text overlap between dev, test and few-shot; test tickets duplicated in the train file are dropped (7); dev/test tickets that contain or are contained in a few-shot example are excluded (4); few-shot examples never come from dev/test.

**Known limitations.** BANKING77 is public and may have been seen during model pre-training; absolute accuracies are therefore not a clean estimate of unseen-data performance (the comparison between prompts on the same tickets remains valid). BANKING77 labels are noisy and some intents overlap semantically (e.g. `declined_transfer` vs `failed_transfer`), so the ceiling is below 100%. Attack payloads are synthetic. The label guide in `DEFINITIONS` was written by the project author, not provided by the dataset.
