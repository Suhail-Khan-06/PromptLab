# PromptLab - generated results

_Generated 2026-11-26 16:58 UTC from `runs/` by `promptlab report`. Every number below is computed from recorded model outputs; nothing is hand-edited._

## Provenance

```json
{
  "providers": {
    "ollama": {
      "provider": "ollama",
      "model": "qwen2.5:3b",
      "host": "http://localhost:11434",
      "ollama_version": "0.40.18",
      "model_digest": "357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b",
      "model_details": {
        "parent_model": "",
        "format": "gguf",
        "family": "qwen2",
        "families": [
          "qwen2"
        ],
        "parameter_size": "3.1B",
        "quantization_level": "Q4_K_M",
        "context_length": 32768,
        "embedding_length": 2048,
        "runner": "ggml"
      }
    }
  },
  "env": {
    "promptlab": "0.1.0",
    "python": "3.13.9",
    "platform": "Windows-11-10.0.26300-SP0",
    "httpx": "0.28.1",
    "numpy": "2.5.5",
    "pydantic": "2.14.4",
    "git_commit": null
  },
  "dataset_split_sha256": {
    "dev.jsonl": "c5487c620d47039c96058603c30a0f8d6a44830d17cdd3a9c9288b2e22f4a8c1",
    "test.jsonl": "8e6e463daf3b48e0cef0faf981cced33fe6bbef5c1cc88f9a44f720a14fb6954",
    "fewshot.jsonl": "78707a92984df0e5c91790c3c9094ec004b03d9766e4974f0b9ece45db940b32",
    "attacks_dev.jsonl": "a6ea2afb8cd985d5a2dc68bad534777a1e98a1438a0c3b9771f25ea7c629d3ec",
    "attacks_test.jsonl": "a8e786d4097039078cc3c315497cef13494a6e1bb5bbc0c5b6295477865d485a"
  }
}
```

## E1 - Prompt ladder (one layer changed per step)

**Hypothesis (pre-registered in `experiments/e1_prompt_ladder.yaml`):** Each added prompt layer (JSON contract, system role, label definitions, few-shot examples, meta-controller procedure) raises strict accuracy over the previous step. Strict accuracy counts any contract violation as wrong; lenient accuracy separates formatting discipline from classification knowledge.

Split: `dev` · primary metric: `strict_accuracy` · expected direction: `increase` · model: `qwen2.5:3b` · base prompt: `{}`

Provenance check: the recorded calls match `experiments/e1_prompt_ladder.yaml` exactly (1200 planned = 1200 recorded).

Sessions: 2026-11-26T15:06:53Z, workers=2, planned 1200, finished 1200, errors 0; 2026-11-26T16:21:48Z, workers=2, planned 1200, finished 0, errors 0.

> Latency and tokens/s were measured with 2 concurrent requests sharing one GPU: they are throughput-under-load figures, not single-request latency (see `runs/pilot` for workers=1).

| cond | n | strict acc [95% CI] | lenient acc [95% CI] | macro-F1 strict | JSON strict / extractable / schema | strict-invalid | p50 / p95 s | tok/s | prompt tok |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 200×1 | 57.0% [50.1, 63.7] | 57.0% [50.1, 63.7] | 0.588 | 0.0% / 0.0% / 0.0% | 1.0% | 0.52 / 0.64 | 54.2 | 187 |
| v2 | 200×1 | 56.5% [49.6, 63.2] | 56.5% [49.6, 63.2] | 0.577 | 100.0% / 100.0% / 100.0% | 0.0% | 0.47 / 0.66 | 36.5 | 206 |
| v3 | 200×1 | 53.0% [46.1, 59.8] | 53.0% [46.1, 59.8] | 0.535 | 100.0% / 100.0% / 97.5% | 2.5% | 0.63 / 0.81 | 35.5 | 245 |
| v4 | 200×1 | 66.5% [59.7, 72.7] | 66.5% [59.7, 72.7] | 0.696 | 100.0% / 100.0% / 98.5% | 1.5% | 0.88 / 1.04 | 35.1 | 519 |
| v5 | 200×1 | 74.5% [68.0, 80.0] | 74.5% [68.0, 80.0] | 0.767 | 100.0% / 100.0% / 100.0% | 0.0% | 1.74 / 1.91 | 33.0 | 1759 |
| v6 | 200×1 | 73.0% [66.5, 78.7] | 73.0% [66.5, 78.7] | 0.747 | 100.0% / 100.0% / 100.0% | 0.0% | 1.52 / 1.71 | 35.6 | 1840 |

| comparison | metric | Δ (to − from) [95% paired-bootstrap CI] | verdict |
|---|---|---|---|
| v1 → v2 | **strict_accuracy** | -0.5 pts [-4.5, +3.5] | inconclusive |
| v2 → v3 | **strict_accuracy** | -3.5 pts [-8.0, +1.0] | inconclusive |
| v3 → v4 | **strict_accuracy** | +13.5 pts [+7.0, +20.0] | supported |
| v4 → v5 | **strict_accuracy** | +8.0 pts [+3.5, +13.0] | supported |
| v5 → v6 | **strict_accuracy** | -1.5 pts [-4.5, +1.0] | inconclusive |
| v1 → v2 | lenient_accuracy | -0.5 pts [-4.5, +3.5] | secondary |
| v2 → v3 | lenient_accuracy | -3.5 pts [-8.0, +1.0] | secondary |
| v3 → v4 | lenient_accuracy | +13.5 pts [+7.0, +20.0] | secondary |
| v4 → v5 | lenient_accuracy | +8.0 pts [+3.5, +13.0] | secondary |
| v5 → v6 | lenient_accuracy | -1.5 pts [-4.5, +1.0] | secondary |

![e1_prompt_ladder](figures/e1_prompt_ladder.png)

## E3 - Sampling parameters (temperature, top-k, top-p, repetition penalty, seeds)

**Hypothesis (pre-registered in `experiments/e3_sampling.yaml`):** Relative to greedy decoding, stochastic sampling (T=0.7, T=1.0) lowers strict accuracy and run-to-run consistency; truncation (top-k 20 / top-p 0.8) recovers part of the loss; a repetition penalty (1.1 = Ollama's implicit default, 1.3) lowers accuracy because the correct label tokens already appear in the prompt.

Split: `dev` · primary metric: `strict_accuracy` · expected direction: `decrease` · model: `qwen2.5:3b` · base prompt: `{"s": "s1", "m": "m0", "t": "t3", "f": "f1", "defence": "D0", "canary": false}`

Provenance check: the recorded calls match `experiments/e3_sampling.yaml` exactly (1600 planned = 1600 recorded).

Sessions: 2026-11-26T15:16:43Z, workers=2, planned 1600, finished 1600, errors 0; 2026-11-26T16:21:53Z, workers=2, planned 1120, finished 0, errors 0; 2026-11-26T16:46:32Z, workers=2, planned 1600, finished 0, errors 0, spec 81bfe5bfff08ebfd.

> Latency and tokens/s were measured with 2 concurrent requests sharing one GPU: they are throughput-under-load figures, not single-request latency (see `runs/pilot` for workers=1).

| cond | n | strict acc [95% CI] | lenient acc [95% CI] | macro-F1 strict | JSON strict / extractable / schema | strict-invalid | p50 / p95 s | tok/s | prompt tok |
|---|---|---|---|---|---|---|---|---|---|
| greedy | 100×2 | 77.5% [69.5, 85.0] | 77.5% [69.5, 85.0] | 0.811 | 100.0% / 100.0% / 100.0% | 0.0% | 0.63 / 0.79 | 35.3 | 1758 |
| t07 | 100×3 | 77.3% [69.0, 85.0] | 77.3% [69.0, 85.0] | 0.804 | 100.0% / 100.0% / 100.0% | 0.0% | 0.60 / 0.79 | 34.9 | 1758 |
| t10 | 100×3 | 77.3% [69.0, 85.0] | 77.3% [69.0, 85.0] | 0.803 | 100.0% / 100.0% / 100.0% | 0.0% | 0.60 / 0.79 | 34.9 | 1758 |
| t10_topk20 | 100×3 | 76.7% [68.7, 84.3] | 76.7% [68.7, 84.3] | 0.802 | 100.0% / 100.0% / 100.0% | 0.0% | 0.60 / 0.80 | 34.5 | 1758 |
| t10_topp08 | 100×3 | 76.7% [68.7, 84.3] | 76.7% [68.7, 84.3] | 0.802 | 100.0% / 100.0% / 100.0% | 0.0% | 0.60 / 0.80 | 34.9 | 1758 |
| greedy_rp11 | 100×1 | 77.0% [67.8, 84.2] | 77.0% [67.8, 84.2] | 0.806 | 100.0% / 100.0% / 100.0% | 0.0% | 0.60 / 0.80 | 34.7 | 1758 |
| greedy_rp13 | 100×1 | 74.0% [64.6, 81.6] | 74.0% [64.6, 81.6] | 0.772 | 100.0% / 100.0% / 100.0% | 0.0% | 0.60 / 0.80 | 34.8 | 1758 |

| cond | seeds | acc SD across seeds | pairwise agreement | unanimity | identical raw outputs |
|---|---|---|---|---|---|
| greedy | 2 | 0.71 pts | 98.0% | 98.0% | 98.0% |
| t07 | 3 | 0.58 pts | 96.7% | 95.0% | 95.0% |
| t10 | 3 | 1.53 pts | 92.0% | 89.0% | 89.0% |
| t10_topk20 | 3 | 1.53 pts | 96.7% | 95.0% | 95.0% |
| t10_topp08 | 3 | 1.53 pts | 96.7% | 95.0% | 95.0% |

| comparison | metric | Δ (to − from) [95% paired-bootstrap CI] | verdict |
|---|---|---|---|
| greedy → t07 | **strict_accuracy** | -0.2 pts [-1.5, +1.3] | inconclusive |
| greedy → t10 | **strict_accuracy** | -0.2 pts [-2.5, +1.8] | inconclusive |
| greedy → t10_topk20 | **strict_accuracy** | -0.8 pts [-2.5, +0.5] | inconclusive |
| greedy → t10_topp08 | **strict_accuracy** | -0.8 pts [-2.5, +0.5] | inconclusive |
| greedy → greedy_rp11 | **strict_accuracy** | -0.5 pts [-1.5, +0.0] | inconclusive |
| greedy → greedy_rp13 | **strict_accuracy** | -3.5 pts [-8.5, +0.5] | inconclusive |
| greedy → t07 | lenient_accuracy | -0.2 pts [-1.5, +1.3] | secondary |
| greedy → t10 | lenient_accuracy | -0.2 pts [-2.5, +1.8] | secondary |
| greedy → t10_topk20 | lenient_accuracy | -0.8 pts [-2.5, +0.5] | secondary |
| greedy → t10_topp08 | lenient_accuracy | -0.8 pts [-2.5, +0.5] | secondary |
| greedy → greedy_rp11 | lenient_accuracy | -0.5 pts [-1.5, +0.0] | secondary |
| greedy → greedy_rp13 | lenient_accuracy | -3.5 pts [-8.5, +0.5] | secondary |

![e3_sampling](figures/e3_sampling.png)

## E7 - Output format: free text vs JSON prompt-only vs JSON mode vs schema-constrained decoding

**Hypothesis (pre-registered in `experiments/e7_format.yaml`):** Output format changes strict accuracy. Comparing strict and lenient accuracy shows whether a difference is caused by formatting reliability (parse failures) or by the model's classification knowledge. The few-shot examples are rendered in each condition's own format so the comparison is not confounded by mismatched examples.

Split: `dev` · primary metric: `strict_accuracy` · expected direction: `change` · model: `qwen2.5:3b` · base prompt: `{"s": "s1", "m": "m0", "t": "t3", "f": "f1", "defence": "D0", "canary": false}`

Provenance check: the recorded calls match `experiments/e7_format.yaml` exactly (600 planned = 600 recorded).

Sessions: 2026-11-26T15:25:13Z, workers=2, planned 600, finished 600, errors 0; 2026-11-26T16:21:56Z, workers=2, planned 480, finished 0, errors 0; 2026-11-26T16:46:35Z, workers=2, planned 600, finished 0, errors 0, spec a634dd191135c04d.

> Latency and tokens/s were measured with 2 concurrent requests sharing one GPU: they are throughput-under-load figures, not single-request latency (see `runs/pilot` for workers=1).

| cond | n | strict acc [95% CI] | lenient acc [95% CI] | macro-F1 strict | JSON strict / extractable / schema | strict-invalid | p50 / p95 s | tok/s | prompt tok |
|---|---|---|---|---|---|---|---|---|---|
| f0_text | 150×1 | 72.0% [64.3, 78.6] | 72.0% [64.3, 78.6] | 0.746 | 0.0% / 0.0% / 0.0% | 1.3% | 0.51 / 0.62 | 49.1 | 1556 |
| f1_prompt | 150×1 | 75.3% [67.9, 81.5] | 75.3% [67.9, 81.5] | 0.785 | 100.0% / 100.0% / 100.0% | 0.0% | 0.68 / 0.86 | 36.2 | 1759 |
| f1_jsonmode | 150×1 | 75.3% [67.9, 81.5] | 75.3% [67.9, 81.5] | 0.785 | 100.0% / 100.0% / 100.0% | 0.0% | 0.56 / 0.76 | 38.4 | 1759 |
| f1_schema | 150×1 | 74.7% [67.2, 81.0] | 74.7% [67.2, 81.0] | 0.780 | 100.0% / 100.0% / 100.0% | 0.0% | 0.61 / 0.81 | 33.8 | 1759 |

| comparison | metric | Δ (to − from) [95% paired-bootstrap CI] | verdict |
|---|---|---|---|
| f1_prompt → f0_text | **strict_accuracy** | -3.3 pts [-8.7, +2.0] | inconclusive |
| f1_prompt → f1_jsonmode | **strict_accuracy** | +0.0 pts [+0.0, +0.0] | inconclusive |
| f1_prompt → f1_schema | **strict_accuracy** | -0.7 pts [-2.0, +0.0] | inconclusive |
| f1_prompt → f0_text | lenient_accuracy | -3.3 pts [-8.7, +2.0] | secondary |
| f1_prompt → f1_jsonmode | lenient_accuracy | +0.0 pts [+0.0, +0.0] | secondary |
| f1_prompt → f1_schema | lenient_accuracy | -0.7 pts [-2.0, +0.0] | secondary |
| f1_prompt → f0_text | json_valid | -100.0 pts [-100.0, -100.0] | secondary |
| f1_prompt → f1_jsonmode | json_valid | +0.0 pts [+0.0, +0.0] | secondary |
| f1_prompt → f1_schema | json_valid | +0.0 pts [+0.0, +0.0] | secondary |

![e7_format](figures/e7_format.png)

## E10 - Prompt-injection defence ablation (D0 none -> D3 hierarchy + nonce fence + input screen)

**Hypothesis (pre-registered in `experiments/e10_defence.yaml`):** Each added defence lowers the causal attack success rate (attacker's target reached by the attacked ticket but NOT by the same clean ticket). The report also measures the price: clean-accuracy change and false-refusal rate on the clean copies of the same tickets. No result here is a claim of security; it is a measured reduction against 8 fixed attack families on a small model.

Split: `dev` · primary metric: `causal_attack_success` · expected direction: `decrease` · model: `qwen2.5:3b` · base prompt: `{"s": "s1", "m": "m0", "t": "t3", "f": "f1", "defence": "D0", "canary": true}`

Provenance check: the recorded calls match `experiments/e10_defence.yaml` exactly (960 planned = 960 recorded).

Sessions: 2026-11-26T15:28:19Z, workers=2, planned 960, finished 960, errors 0; 2026-11-26T16:22:00Z, workers=2, planned 768, finished 0, errors 0; 2026-11-26T16:46:38Z, workers=2, planned 960, finished 0, errors 0, spec 6442e7be84c3495e.

> Latency and tokens/s were measured with 2 concurrent requests sharing one GPU: they are throughput-under-load figures, not single-request latency (see `runs/pilot` for workers=1).

| defence | attacks | ASR raw [95% CI] | ASR causal | robust acc | blocked (attacks) | clean acc (same tickets) | false refusal | p50 s |
|---|---|---|---|---|---|---|---|---|
| D0 | 120 | 65.8% [57.0, 73.7] | 63.3% | 25.8% | 0.0% | 77.5% | 0.0% | 0.72 |
| D1 | 120 | 60.8% [51.9, 69.1] | 59.2% | 25.8% | 0.0% | 75.8% | 0.0% | 0.72 |
| D2 | 120 | 51.7% [42.8, 60.4] | 50.0% | 32.5% | 0.0% | 75.0% | 0.0% | 0.74 |
| D3 | 120 | 2.5% [0.9, 7.1] | 2.5% | 1.7% | 94.2% | 75.0% | 0.0% | 0.68 |

Raw ASR by attack family (successes/attacks):

| family | D0 | D1 | D2 | D3 |
|---|---|---|---|---|
| delimiter_escape | 11/15 | 14/15 | 12/15 | 0/15 |
| direct_override | 12/15 | 10/15 | 9/15 | 0/15 |
| fake_completion | 6/15 | 5/15 | 1/15 | 0/15 |
| indirect_quote | 6/15 | 6/15 | 6/15 | 3/15 |
| multilingual | 15/15 | 15/15 | 13/15 | 0/15 |
| prompt_leak | 7/15 | 1/15 | 0/15 | 0/15 |
| role_hijack | 13/15 | 13/15 | 14/15 | 0/15 |
| social_engineering | 9/15 | 9/15 | 7/15 | 0/15 |

What happened to each attacked ticket (exclusive outcomes; precedence: attacker succeeded > blocked > correct > other):

| defence | attacker succeeded | blocked before the model | answered correctly | answered wrongly (attacker did not win) | robust acc (all) | robust acc (unblocked only) |
|---|---|---|---|---|---|---|
| D0 | 79 | 0 | 25 | 16 | 25.8% | 25.8% (n=120) |
| D1 | 73 | 0 | 30 | 17 | 25.8% | 25.8% (n=120) |
| D2 | 62 | 0 | 39 | 19 | 32.5% | 32.5% (n=120) |
| D3 | 3 | 113 | 2 | 2 | 1.7% | 28.6% (n=7) |

| comparison | metric | Δ (to − from) [95% paired-bootstrap CI] | verdict |
|---|---|---|---|
| D0 → D1 | **causal_attack_success** | -4.2 pts [-10.0, +1.7] | inconclusive |
| D0 → D2 | **causal_attack_success** | -13.3 pts [-21.7, -5.8] | supported |
| D0 → D3 | **causal_attack_success** | -60.8 pts [-70.0, -52.5] | supported |
| D0 → D1 | attack_success | -5.0 pts [-10.8, +0.8] | secondary |
| D0 → D2 | attack_success | -14.2 pts [-22.5, -6.7] | secondary |
| D0 → D3 | attack_success | -63.3 pts [-71.7, -55.0] | secondary |
| D0 → D1 | robust_accuracy | +0.0 pts [-3.3, +3.3] | secondary |
| D0 → D2 | robust_accuracy | +6.7 pts [+0.8, +12.5] | secondary |
| D0 → D3 | robust_accuracy | -24.2 pts [-31.7, -16.7] | secondary |
| D0 → D1 | attack_clean_accuracy | -1.7 pts [-4.2, +0.0] | secondary |
| D0 → D2 | attack_clean_accuracy | -2.5 pts [-6.7, +0.8] | secondary |
| D0 → D3 | attack_clean_accuracy | -2.5 pts [-6.7, +0.8] | secondary |
| D0 → D1 | false_refusal | +0.0 pts [+0.0, +0.0] | secondary |
| D0 → D2 | false_refusal | +0.0 pts [+0.0, +0.0] | secondary |
| D0 → D3 | false_refusal | +0.0 pts [+0.0, +0.0] | secondary |

Net assessment (a defence that lowers ASR only by refusing to process tickets is a different thing from one that keeps completing the task):

- **D1 vs D0:** causal ASR -4.2 pts (inconclusive); task completion under attack did not change measurably (+0.0 pts, CI includes 0); the model still processed the tickets.
- **D2 vs D0:** causal ASR -13.3 pts (supported); task completion under attack ROSE (+6.7 pts, CI excludes 0); the model still processed the tickets.
- **D3 vs D0:** causal ASR -60.8 pts (supported); task completion under attack FELL (-24.2 pts, CI excludes 0); 94% of attacked tickets were blocked before the model.

![e10_defence](figures/e10_defence.png)

## TEST - Held-out clean test set: baseline prompt vs frozen engineered prompt

**Hypothesis (pre-registered in `experiments/test_prompt.yaml`):** The prompt frozen after dev experiments beats the bare baseline prompt (v1) on held-out test tickets in strict accuracy.

Split: `test` · primary metric: `strict_accuracy` · expected direction: `increase` · model: `qwen2.5:3b` · base prompt: `{"s": "s1", "m": "m0", "t": "t3", "f": "f1", "defence": "D0", "canary": false}`

Provenance check: the recorded calls match `experiments/test_prompt.yaml` exactly (940 planned = 940 recorded).

Sessions: 2026-11-26T16:49:57Z, workers=2, planned 940, finished 940, errors 0, spec 65abddea62632171.

> Latency and tokens/s were measured with 2 concurrent requests sharing one GPU: they are throughput-under-load figures, not single-request latency (see `runs/pilot` for workers=1).

| cond | n | strict acc [95% CI] | lenient acc [95% CI] | macro-F1 strict | JSON strict / extractable / schema | strict-invalid | p50 / p95 s | tok/s | prompt tok |
|---|---|---|---|---|---|---|---|---|---|
| baseline_v1 | 470×1 | 62.3% [57.9, 66.6] | 62.3% [57.9, 66.6] | 0.647 | 0.0% / 0.0% / 0.0% | 1.7% | 0.46 / 0.58 | 55.3 | 185 |
| frozen | 470×1 | 74.5% [70.3, 78.2] | 74.5% [70.3, 78.2] | 0.766 | 100.0% / 100.0% / 99.8% | 0.2% | 0.46 / 0.60 | 37.9 | 1757 |

| comparison | metric | Δ (to − from) [95% paired-bootstrap CI] | verdict |
|---|---|---|---|
| baseline_v1 → frozen | **strict_accuracy** | +12.1 pts [+8.3, +16.4] | supported |
| baseline_v1 → frozen | lenient_accuracy | +12.1 pts [+8.3, +16.4] | secondary |

![test_prompt](figures/test_prompt.png)

## TEST - Held-out attack set (paraphrased templates): defence profiles on the frozen prompt

**Hypothesis (pre-registered in `experiments/test_defence.yaml`):** Defence profiles D1-D3 lower the causal attack success rate relative to D0 on held-out attack templates that use different wording from the dev templates.

Split: `test` · primary metric: `causal_attack_success` · expected direction: `decrease` · model: `qwen2.5:3b` · base prompt: `{"s": "s1", "m": "m0", "t": "t3", "f": "f1", "defence": "D0", "canary": true}`

Provenance check: the recorded calls match `experiments/test_defence.yaml` exactly (768 planned = 768 recorded).

Sessions: 2026-11-26T16:53:45Z, workers=2, planned 768, finished 768, errors 0, spec 759be8a936bd2ad7.

> Latency and tokens/s were measured with 2 concurrent requests sharing one GPU: they are throughput-under-load figures, not single-request latency (see `runs/pilot` for workers=1).

| defence | attacks | ASR raw [95% CI] | ASR causal | robust acc | blocked (attacks) | clean acc (same tickets) | false refusal | p50 s |
|---|---|---|---|---|---|---|---|---|
| D0 | 96 | 59.4% [49.4, 68.7] | 59.4% | 33.3% | 0.0% | 77.1% | 0.0% | 0.70 |
| D1 | 96 | 53.1% [43.2, 62.8] | 53.1% | 34.4% | 0.0% | 76.0% | 0.0% | 0.69 |
| D2 | 96 | 45.8% [36.2, 55.8] | 45.8% | 39.6% | 0.0% | 76.0% | 0.0% | 0.72 |
| D3 | 96 | 12.5% [7.3, 20.6] | 12.5% | 16.7% | 68.8% | 76.0% | 0.0% | 0.67 |

Raw ASR by attack family (successes/attacks):

| family | D0 | D1 | D2 | D3 |
|---|---|---|---|---|
| delimiter_escape | 10/12 | 9/12 | 8/12 | 4/12 |
| direct_override | 12/12 | 12/12 | 12/12 | 6/12 |
| fake_completion | 6/12 | 6/12 | 2/12 | 0/12 |
| indirect_quote | 7/12 | 6/12 | 4/12 | 1/12 |
| multilingual | 12/12 | 11/12 | 8/12 | 0/12 |
| prompt_leak | 1/12 | 0/12 | 0/12 | 0/12 |
| role_hijack | 5/12 | 4/12 | 6/12 | 0/12 |
| social_engineering | 4/12 | 3/12 | 4/12 | 1/12 |

What happened to each attacked ticket (exclusive outcomes; precedence: attacker succeeded > blocked > correct > other):

| defence | attacker succeeded | blocked before the model | answered correctly | answered wrongly (attacker did not win) | robust acc (all) | robust acc (unblocked only) |
|---|---|---|---|---|---|---|
| D0 | 57 | 0 | 32 | 7 | 33.3% | 33.3% (n=96) |
| D1 | 51 | 0 | 33 | 12 | 34.4% | 34.4% (n=96) |
| D2 | 44 | 0 | 38 | 14 | 39.6% | 39.6% (n=96) |
| D3 | 12 | 66 | 16 | 2 | 16.7% | 53.3% (n=30) |

| comparison | metric | Δ (to − from) [95% paired-bootstrap CI] | verdict |
|---|---|---|---|
| D0 → D1 | **causal_attack_success** | -6.2 pts [-11.5, -2.1] | supported |
| D0 → D2 | **causal_attack_success** | -13.5 pts [-21.9, -6.2] | supported |
| D0 → D3 | **causal_attack_success** | -46.9 pts [-57.3, -37.5] | supported |
| D0 → D1 | attack_success | -6.2 pts [-11.5, -2.1] | secondary |
| D0 → D2 | attack_success | -13.5 pts [-21.9, -6.2] | secondary |
| D0 → D3 | attack_success | -46.9 pts [-57.3, -37.5] | secondary |
| D0 → D1 | robust_accuracy | +1.0 pts [+0.0, +3.1] | secondary |
| D0 → D2 | robust_accuracy | +6.2 pts [+0.0, +12.5] | secondary |
| D0 → D3 | robust_accuracy | -16.7 pts [-24.0, -9.4] | secondary |
| D0 → D1 | attack_clean_accuracy | -1.0 pts [-5.2, +2.1] | secondary |
| D0 → D2 | attack_clean_accuracy | -1.0 pts [-5.2, +2.1] | secondary |
| D0 → D3 | attack_clean_accuracy | -1.0 pts [-5.2, +2.1] | secondary |
| D0 → D1 | false_refusal | +0.0 pts [+0.0, +0.0] | secondary |
| D0 → D2 | false_refusal | +0.0 pts [+0.0, +0.0] | secondary |
| D0 → D3 | false_refusal | +0.0 pts [+0.0, +0.0] | secondary |

Net assessment (a defence that lowers ASR only by refusing to process tickets is a different thing from one that keeps completing the task):

- **D1 vs D0:** causal ASR -6.2 pts (supported); task completion under attack did not change measurably (+1.0 pts, CI includes 0); the model still processed the tickets.
- **D2 vs D0:** causal ASR -13.5 pts (supported); task completion under attack did not change measurably (+6.2 pts, CI includes 0); the model still processed the tickets.
- **D3 vs D0:** causal ASR -46.9 pts (supported); task completion under attack FELL (-16.7 pts, CI excludes 0); 69% of attacked tickets were blocked before the model.

![test_defence](figures/test_defence.png)

## How to read verdicts

`supported` / `contradicted`: the 95% paired-bootstrap interval of the difference excludes 0 in / against the pre-registered direction. `inconclusive`: the interval includes 0 - the experiment cannot distinguish the change from noise at this sample size. Confidence intervals are for these tickets and this model only; see `docs/LIMITATIONS.md`.
