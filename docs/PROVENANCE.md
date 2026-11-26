# Provenance of the development runs

## Timeline (all times from run manifests; IST = UTC+05:30)
| UTC | IST | Event |
|---|---|---|
| 14:54-14:57 | 20:24-20:27 | S0 pilot, 150 calls, workers=1 |
| 15:06-15:33 | 20:36-21:03 | **Development experiments ran to completion with the original (S0) specifications:** E1 1,200 · E3 1,600 · E7 600 · E10 960 calls, workers=2, 0 errors |
| 16:21-16:22 | 21:51-21:52 | `update1` (reduced E3/E7/E10 sample sizes) was applied and `run-dev` re-run: **0 calls made** (every call of the reduced plan already existed); manifests' `experiment`/`conditions` fields were rewritten with the reduced specs, `report` regenerated from the reduced specs |
| - | - | `update2` restores the original E3/E7/E10 specifications and adds a record/spec consistency check |

## Why update1 existed
update1 was issued before real throughput was known (it assumed ~4x slower inference than was measured). The full original design finished in ~27 minutes, so the reduction was unnecessary. It was applied after the runs, which created a mismatch between the specs on disk and the records.

## What is and is not recoverable
- **Records (`records.jsonl`) were never modified**: 4,360 dev records, unique call keys, timestamps all inside the first session window, none after the second session began.
- `sessions[]` in every manifest is append-only and preserved both sessions (planned 1,600 → 1,120 for E3, etc.).
- `experiment`, `conditions`, `env`, `providers`, `dataset_manifest` in a manifest are **overwritten by the latest `run_experiment`** call. Their values for session 1 are not stored; they are reconstructed here from the S0 specification (byte-for-byte what produced the records) and verified: all planned call keys == recorded call keys, every rebuilt prompt hash and every recorded sampling parameter matches. The model digest (`357c53fb...`) is identical in the pilot and in the E1 manifest.
- Dev runs have `git_commit: null` (no repository existed). Commit before the held-out run so the test manifests carry a commit.

## How it was corrected without inventing history
1. Restore the S0 `e3_sampling.yaml`, `e7_format.yaml`, `e10_defence.yaml`.
2. Re-run `promptlab run-dev --only e3_sampling e7_format e10_defence`: it plans 1,600 / 600 / 960 calls, finds all done, runs nothing, rewrites the manifest specs to the true ones and **appends a third session** (now with `spec_sha256`). The history list therefore reads: original run, reduced no-op, restored no-op.
3. Regenerate the report; it now prints a provenance check (planned call keys == recorded call keys) and the sessions.

## Pre-test amendment (written before any held-out run)
After seeing dev results for E10 the reporting was extended (not the experiment): the report now shows, for every defence, what happened to each attacked ticket (attacker succeeded / blocked before the model / answered correctly / answered wrongly) and a net assessment that states whether task completion under attack rose, fell or did not change. The pre-registered primary metric (causal ASR) and the test specifications are unchanged. Reason: dev showed that D3 lowers ASR by blocking 94% of attacked tickets, which an ASR-only verdict hides.
