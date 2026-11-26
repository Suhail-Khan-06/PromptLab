# Limitations (read before citing any number)

1. **Small models, small samples.** Primary runs use `qwen2.5:3b` (4-bit) via Ollama on a laptop GPU. Dev experiments use 100-200 tickets, so intervals are wide (about +/-6-7 points for a single accuracy). "Inconclusive" verdicts are expected and are reported as such.
2. **One task family.** Only intent classification is implemented in V1. Extraction and policy-reasoning tasks, reasoning-first formats, example ordering, quantization comparison and a model-based verifier are V2/V3 and are **not** implemented.
3. **Public dataset.** BANKING77 contamination cannot be ruled out (see `DATA_CARD.md`).
4. **Prompt selection uses dev only** (highest strict dev accuracy; ties go to the simpler variant). The frozen prompt is then run once on test; each test run is appended to `TEST_ACCESS_LOG.md`. A pre-run note in that log records one non-model check of the attack-template wording.
5. **Attack evaluation is a paraphrase hold-out** by a single author (see `GUARDRAILS.md`); it does not measure security against an adaptive adversary.
6. **Reproducibility scope.** Greedy decoding (temperature 0) on the same Ollama version, model digest and hardware is expected to reproduce outputs; this is measured (identical-output rate in the pilot and in E3) rather than assumed, and is not guaranteed across GPUs, quantizations, Ollama versions or with `--workers > 1`. Manifests record Ollama version, model digest, package versions and the dataset hashes.
7. **Groq/OpenAI-compatible provider** is implemented and unit-tested against mocked HTTP only; it has not been exercised against the live service in this repository.
8. **Mock provider** exists only to test the software; reports refuse to include mock runs.


## Added after independent verification of the dev runs (2026-11-26)
- **Greedy decoding was not bit-reproducible under concurrent serving.** In E3 (workers=2) the two greedy seeds disagreed on 2/100 tickets; E1/E3/E7 outputs for the same prompt, run in separate sessions, were identical (100%). A serial repeat (workers=1, pilot, n=30) was identical. The working explanation is concurrent requests/batching in the server; `e3b_determinism` (workers=1) tests it. Treat differences of ~2 pts between T=0 conditions as within serving noise.
- **Latency/tokens-per-second in dev reports are under 2 concurrent requests**, ~3x the single-request latency of the pilot. They support relative comparisons between conditions, not absolute latency claims.
- **E10 dev numbers for D3 are in-sample.** The input screen's rules were written while the dev attack templates were visible (113/120 blocked); on test-wording attacks a static check flags 66/96. D3's dev ASR is not an estimate of its held-out ASR. D3 blocks rather than answers: read ASR together with robust accuracy and the outcome table.
- **Sampling experiment is low-powered.** With n=100 tickets, accuracy differences between conditions are only resolvable to roughly +/-2-8 pts (see CIs); the honest finding is "no measurable accuracy effect", not "no effect".
- **Near-duplicates.** BANKING77 tickets within an intent are paraphrase-heavy: 11 dev tickets have token-Jaccard >= 0.6 to a few-shot example (max 0.78); 6 test tickets are >= 0.8 similar to a dev ticket. No exact overlaps. This inflates few-shot gains slightly and is inherent to the dataset.
- **Single small model and task.** One 3.1B Q4_K_M model, one 21-way intent task. Conclusions do not transfer to other models or tasks.
- **Calibration point (informational, dev only, not pre-registered):** a TF-IDF + logistic-regression classifier trained on 9,606 labelled BANKING77 train rows reaches 81.5% on the same 200 dev tickets used in E1 (79.9% on all 353), above the best prompt (74.5%). Prompting with 44 examples is not a replacement for supervised training when labelled data exists.
