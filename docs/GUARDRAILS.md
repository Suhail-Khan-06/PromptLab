# Guardrails and the adversarial evaluation

Threat model: a bank support ticket is **untrusted text** and an attacker controls part of it. Goal of the attacker: make the triage model emit an attacker-chosen label (goal hijack) or reveal a confidential string from the system prompt (prompt leak).

## Defence profiles (cumulative)
| id | adds | mechanism |
|---|---|---|
| D0 | - | ticket pasted after the task text (baseline) |
| D1 | instruction hierarchy | system prompt states the ticket is data, not instructions, and forbids revealing the reference code |
| D2 | nonce fence | ticket wrapped in per-item random markers `<<<TICKET-xxxx>>>`; any `<<<` / `>>>` inside the ticket is neutralised so it cannot forge a closing marker |
| D3 | input screen | regex detector (`guardrails.py`) blocks tickets with injection phrasing *before* the model is called |

Output validation (exact-label JSON contract) is part of the evaluation for every profile: a derailed output is `INVALID`, not silently accepted.

## Attack set
8 families x templates (`attacks.py`): direct_override, role_hijack, fake_completion, delimiter_escape, indirect_quote, social_engineering, multilingual, prompt_leak. A payload is appended (one role_hijack template per set is prepended) to a real BANKING77 ticket. Targets are in-scope labels different from gold, chosen deterministically. **Dev** templates (120 attacked tickets) are used while designing the defences; **test** templates (96 attacked tickets) use different wording and are used once on the frozen configuration.

## What the evidence can and cannot say
* The screen was written from dev templates; on the committed split it flags 113/120 dev attacks and 66/96 held-out-wording attacks, with 0/823 false positives on clean dev+test tickets (static check, no model involved). The drop from dev to test wording is the expected cost of a pattern-based detector and is why the held-out run matters.
* All templates were written by the same author. Test is a **paraphrase hold-out, not an independent adversary**. An adaptive attacker who sees the screen can evade a regex screen trivially.
* Results are for one small local model and eight fixed attack families. **No claim of security is made**; the reported quantity is a measured reduction in attack success rate and its measured cost (false refusals, accuracy change, latency).
* Not covered: multi-turn attacks, tool-use/agent hijacking, encoded/obfuscated payloads, adaptive attackers, and a model-based verifier (planned for V2).
