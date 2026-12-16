# Experiment proposal

- Team / authors: student project; local preparation by primary implementation agent.
- Primary track: A, random initialization.
- One-sentence research question: Does causal pair-indexed PLE in layer 2 lower fixed-budget CE against stock and a layout-matched unigram control?
- Hypothesis and mechanism: two direct salted predecessor/current lookups supply local lexical history without more learned parameters; the capacity tradeoff may instead hurt.
- Primary metric and exact success criterion: ordinary full-vocabulary next-token CE on frozen 128x2048 validation, at 2,999,910,400 targets; hybrid must be lower than both controls. No score, effect-size/noise threshold or win is fabricated.
- Control and treatment: stock; split unigram32/current16/current16; hybrid unigram32/pair16/pair16 in layer index1. Other17 layers, contextual projections, scale, gate, FFN, optimizer, data and recipe unchanged. Split/hybrid initialization is bit-identical.
- Parameters: all three full CPU models total/trainable/deployed146,496,016, auxiliary0; expected peak VRAM unmeasured.
- Starting seed/checkpoint: seed1337, random weights, no supplied checkpoint initialization or inherited training.
- Data sources/revisions/tokenizer/splits: exact four reconstructed training-file hashes in REPORT.md, full metadata in the existing corpus; frozen Nanochat tokenizer and validation verified. Document/near-duplicate leakage audit is not newly established by a hash check; retain preparation provenance and resolve any leakage concerns before quality claims.
- Token budget/evaluation/schedule: 2,999,910,400 targets per planned arm, 163,840/update, context2048, validation every40,960,000 targets plus final, unchanged standard launcher WSD/mixture. No run count or token-budget increase authorized.
- GPU allocation/hours: no training allocation approved; the user authorized a narrow correctness check on existing stopped Vast.ai instance 64575398 (1x RTX 3090), pending confirmation that another job has finished and current resource/disk status and limits. Matched GPU-hours/cost not estimable yet; the user-supplied historical $0.2344/hour GPU rate is not a current quote, and stopped storage cost is unknown.
- Pilot/correctness/ablation: CPU suite and exact parameter counts pass. The two prepared CUDA hash/eager/compile/graph tests are authorized but deferred pending the stated preflight information. A training pilot requires separate approval and resource budget; it must preserve the full schedule and pause at the approved update.
- Stop gates/retention: stop on nonfinite loss/gradients, cache/hash divergence, OOM or required recipe change. Each scheduled CE retains a hashed full-state snapshot; approve capacity (over100GB/arm possible) before full runs. No snapshot produced here except tiny temporary unit fixtures.
- Final evaluation/untouched test: frozen full CE; full unlimited zero-shot HellaSwag acc_norm, PIQA acc, ARC-Easy acc, ARC-Challenge acc_norm; preserve raw/normalized keys; instructor-held-out confirmation remains unavailable.
- Primary references/revision: base01d09ab612d637fa39cc48d17b1344519b886582; fmix32 source smhasher07bb4de10a63e8cc2e1724865454eba635742383, linked in EXPERIMENT.md.
- Risks: hash collisions, reduced direct unigram capacity, gather/compiler overhead, unverified GPU paths, single-seed uncertainty, Windows symlink test privilege, unmatched control and no approved budget/provider.

## Experiment ledger
| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
| --- | --- | ---: | ---: | ---: | --- | --- |
| stock | Matched unchanged reference | 1337 planned | 0 executed | 0 | not started | prove valid control or approve its run |
| split | Layout-only ablation | 1337 planned | 0 executed | 0 | not started | authorized matched pilot |
| bigram | Pair-addressed lookup | 1337 planned | 0 executed | 0 | not started | authorized matched pilot |
| CPU preparation | correctness and train-only prefix census | fixtures / deterministic prefix | no optimizer training run | 0 | CPU gates pass across Windows and WSL; CUDA checks pending | conditional readiness review |

Authoritative state, permissions, commands, actual evidence and resource gates: EXPERIMENT.md. Describing a run does not authorize it.
