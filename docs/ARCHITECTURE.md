# Architecture

```
experiments/*.yaml  (pre-registered: hypothesis, primary metric, expected direction, conditions)
        |
        v
  spec.py --> resolve base prompt (explicit | best dev variant | frozen) + per-condition overrides
        |
        v
  runner.py  -- tasks = items x conditions x seeds, INTERLEAVED, resumable by call_key
        |            |
        |            +--> prompts.py   layered prompt: s (system) m (meta) t (task/labels/few-shot) f (format) + defence + canary
        |            +--> guardrails.py (D3 input screen) -> BLOCKED without calling the model
        |            +--> providers.py  Ollama | OpenAI-compatible (Groq) | Mock   (records applied / not_applied parameters)
        v
  runs/<exp>/records.jsonl  (append-only raw outputs, latency, tokens, prompt fingerprint)  + manifest.json (provenance)
        |
        v
  analysis.py  re-parse raw text (parsing.py) -> metrics.py -> paired bootstrap -> verdicts
        |
        v
  report.py --> reports/RESULTS.md + figures + results.json   (refuses mock runs)
```

## Key design decisions and alternatives
| decision | why | alternative and trade-off |
|---|---|---|
| Thin custom engine, no LangChain | every prompt byte and parameter is explicit and recorded; ablations stay one-factor | LangChain/LlamaIndex save boilerplate but hide the final prompt and add moving parts |
| Prompt = independent YAML layers (s, m, t, f) | an ablation changes exactly one layer, verified by a unit test that diffs prompts | one big template per variant is easier to write but confounds changes |
| Ticket is always last in the user message | static prefix is KV-cache friendly; the untrusted text is never followed by trusted instructions | putting the format reminder after the ticket can help small models but lets payloads sit before the instructions |
| Strict + lenient parsing of every output | separates formatting reliability from model knowledge; one consistent invalid policy | a single lenient parser hides format failures; a single strict parser hides knowledge |
| Explicit sampling parameters on every call | Ollama's implicit `repeat_penalty=1.1` and `top_k=40` are not neutral for label output; baseline sets them explicitly (1.0 / disabled) | trusting defaults is simpler but makes comparisons across providers meaningless |
| Capability-aware providers | unsupported parameters (e.g. `top_k` on Groq) are recorded as `not_applied`, never silently ignored | silently dropping parameters makes cross-provider tables misleading |
| Append-only JSONL + `call_key` resume | safe to Ctrl+C or lose power; no database | SQLite is nicer for queries but heavier to inspect and diff |
| Interleaved call order | slow drift (thermal throttling, cache warm-up) hits all conditions equally and partial runs stay balanced | condition-by-condition ordering is simpler but biases partial runs |
| Pre-registered experiments + dev/test split + freeze | prompts are chosen on dev only; test is run once and logged | tuning on the full set is faster but inflates results |
| Paired bootstrap over items | conditions share items, so pairing removes item difficulty variance; verdicts are automatic | unpaired intervals are wider; McNemar is also valid for binary outcomes |
| Causal ASR | a ticket the model already mislabels to the target is not evidence of a successful attack | raw ASR overstates attack success when the base error rate is high |
