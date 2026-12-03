# Phase 1 results — cooldown shape under Muon + AdamW (Track A)

Development-set results on the public frozen validation set. Experiment and decision rule as pre-registered in [`proposal/PROPOSAL.md`](../../proposal/PROPOSAL.md) (v3, approved before launch).

## Decision

| Quantity | Value |
|---|---|
| Noise n = \|CE(A) − CE(A′)\| | 0.0000078 |
| Threshold max(2n, 0.001) | 0.001 |
| Effect Δ = CE(A) − CE(B) | **0.00171** |
| Predicted order CE(B′) > CE(A) > CE(B) | holds |
| **H1 (paired, same `stage1_end.pt`)** | **supported** |

## Final frozen validation CE

`scripts/evaluate_loss.py`, batch size 20, BF16 on CUDA, 128 × 2048 targets, full vocabulary.

| Run | Cooldown shape (p) | Final CE | Minus official target |
|---|---|---:|---:|
| B | 1 − √t (0.5) | **3.008294** | +0.000050 |
| A | linear (1.0), control | 3.010007 | +0.001763 |
| A′ | linear (1.0), repeat | 3.010015 | +0.001771 |
| B′ | 1 − t² (2.0) | 3.016675 | +0.008431 |
| Course assignment control (v1.1.0) | linear | 3.008244 | 0 |

## Benchmarks (zero-shot, %, full suite without `--limit`)

`scripts/evaluate.py`, batch size 8, pinned dataset revisions. Typical standard errors: ±0.47 (HellaSwag), ±1.1 (PIQA), ±1.0 (ARC-Easy), ±1.3 (ARC-Challenge).

| Run | HellaSwag acc_norm | PIQA acc | ARC-Easy acc | ARC-Challenge acc_norm |
|---|---:|---:|---:|---:|
| A | 32.54 | 63.49 | 52.53 | 25.43 |
| A′ | 32.60 | 63.44 | 52.90 | 25.26 |
| B | 32.60 | 64.25 | 52.95 | 25.43 |
| B′ | 32.79 | 63.17 | 52.74 | 25.51 |
| Course assignment control | 32.60 | 64.85 | 54.63 | 26.37 |

All differences between our four arms are within about one combined standard error (largest: B − A on PIQA, +0.76 with SE 1.58). The benchmarks do not resolve a 0.0017-nat difference.

## Figures

![Validation loss during the cooldown](figures/cooldown_validation.png)

![Difference from control A](figures/cooldown_difference.png)

## Observations

1. **Transient versus final effect.** B leads A by up to 0.036 nats mid-cooldown (update 14,250); the lead shrinks to 0.0017 at the end. B′ trails by up to 0.036 and ends 0.0067 behind. The shape mostly changes *when* the low-learning-rate benefit arrives; as every shape reaches zero, most of the gap closes.
2. **Cooldown noise is tiny.** A′ − A stays within ±0.001 at every validation point and ends at 0.0000078, although A′ resumed from the copied checkpoint on a different host and driver.
3. **Full-run variability is much larger.** With the same recipe, seed and verified data bytes, our control A ends 0.0018 above the course control. During the stable phase the two runs differ by −0.0047 to +0.0036 at matched validation points; during the cooldown the gap stays between +0.0013 and +0.0023. The stable-phase deviation is carried to the end.

## Limits

- One shared stable phase: the effect is measured from a single starting point. Whether it repeats from an independent stable phase is untested.
- Relative to the official target, B is not better (+0.00005): Δ is about the size of the full-run variability (0.0018). Track A states that a difference smaller than run-to-run variability is inconclusive against an independent control; our claim is restricted to the paired comparison.
- The practical effect is small: perplexity 20.29 → 20.25 (about −0.17%), not visible in the benchmarks.
- Public validation used for selection: development-set result.

## Provenance

| Run | Vast.ai instance / host | Driver (CUDA) | Training wall time | Median throughput |
|---|---|---|---:|---:|
| A | 63685708 / 151822 | 615.71.10 (13.4) | 10.55 h (full run) | 83.8k tok/s |
| B | 63746600 / 79869 | 580.126.09 (13.0) | 3.42 h (branch) | 75.3k tok/s |
| B′ | 63746622 / 34031 | 595.91.07 (13.2) | 3.41 h (branch) | 74.9k tok/s |
| A′ | 63746635 / 155125 | 580.173.02 (13.0) | 4.12 h (branch) | 62.5k tok/s |

- All arms: one RTX 3090 24 GB; Python 3.12; torch 2.8.0+cu128, flash-attn 2.8.3.post1, liger-kernel 0.8.4 (`runs/*/environment.txt`); code commit `5f47632` on `tommaso/cooldown-shape`.
- Data: all six canonical SHA256 checks passed on every instance.
- Branch checkpoint `stage1_end.pt` (saved after update 12,816) SHA256 `a9ddfcb98619c81f790d781c976bbb9decca6465a4bdf0b51fc7ca0e27b082d2`, re-verified on each branch instance; a copy is kept outside Git.
- Final-checkpoint SHA256s are in each `runs/*/validation.json`. The `.pt` files themselves were not kept.
- Billed GPU time includes setup, data download, evaluation and idle time; see the ledger for the totals.

## Commands

```bash
COOLDOWN_POWER=1.0 GPU_ID=0 OUT_DIR=runs/control_linear bash scripts/train.sh
COOLDOWN_POWER=$P GPU_ID=0 OUT_DIR=runs/$R bash scripts/train.sh --resume /workspace/branch/stage1_end.pt
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/evaluate_loss.py --checkpoint runs/$R/final_l3_mix.pt --data-dir baselines/validation --batch-size 20 --out runs/$R/validation.json
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/evaluate.py --checkpoint runs/$R/final_l3_mix.pt --data-dir baselines/validation --batch-size 8 --out runs/$R/evaluation.json
```

with (P, R) = (0.5, B_sqrt), (2.0, Bprime_square), (1.0, Aprime_linear). Rebuild the tables and figures with `python results/phase1_cooldown_shape/analyze.py` (needs matplotlib).

## Files

`runs/<run>/` holds the raw evidence copied from each instance: `metrics.jsonl`, `train.log`, `prepare.log`, `status`, `validation.json`, `evaluation.json`, `environment.txt`, `nvidia-smi.txt`, `git_commit.txt`. `summary.json` and `summary.csv` are generated by `analyze.py`.
