# ATM group — MiniPLE Challenge, Track A

Tommaso Montuori, Antonio De Santis, Matteo Adilardi (Fundamentals of Data Science, Sapienza, 2026/27).

**Track A (quality at a fixed token budget).** Final model: frozen validation CE **2.966139** at 2,999,910,400 tokens (reference 3.008244; perplexity 20.25 → 19.42).

- Report: [`report/MiniPLE_report.pdf`](report/MiniPLE_report.pdf) (LaTeX source in [`report/latex/`](report/latex/))
- Code of the final run: this branch, `integration/track-a-final`, commit `e34dda2`
- Final checkpoint: release [`track-a-final`](https://github.com/montuori2082323/miniple/releases/tag/track-a-final), file `final_run_l3_mix.pt`
  (1,337,078,279 bytes, SHA256 `feebbbab75f06c187a5f470f6a724ef4c23b6e7fb1eb0f4eb0c37269a9777a56`)

## Final recipe

| Change | Owner | Option in `scripts/train.sh` | Value |
|---|---|---|---|
| Peak learning rate × 2 (both optimizers) | T. Montuori | `LR`, `MUON_LR` | `1.2e-3`, `1.6e-3` |
| 2C attention layout, window 512 | A. De Santis | `ATTENTION_PATTERN`, `LOCAL_WINDOW` | `GLLLLLLLLGLLLLLLLG`, `512` |
| PLE 32 / FFN 3968 | M. Adilardi | `PLE_DIM`, `D_FF` | `32`, `3968` |

Every option is off by default: with all options unset the code trains the course baseline (verified bit-identical to `main` on a reduced CPU run). Total parameters: 147,158,992.

## Reproduce

Environment, data download and verification as in [`docs/SETUP.md`](docs/SETUP.md) (uv environment, `uv.lock`). Then, on one RTX 3090 (default seed 1337):

```bash
git checkout e34dda2
GPU_ID=0 OUT_DIR=runs/final \
LR=1.2e-3 MUON_LR=1.6e-3 \
ATTENTION_PATTERN=GLLLLLLLLGLLLLLLLG LOCAL_WINDOW=512 \
PLE_DIM=32 D_FF=3968 \
bash scripts/train.sh

CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_loss.py \
  --checkpoint runs/final/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 20 \
  --out runs/final/validation.json

CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py \
  --checkpoint runs/final/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 8 \
  --out runs/final/evaluation.json
```

To score the released checkpoint directly, download it from the release, check `shasum -a 256`, and run the two evaluation commands on it.

## Run ledger (full 3B-token runs, seed 1337, RTX 3090)

All runs reached 18,310 updates; CE is the frozen validation CE (`evaluate_loss.py`, batch 20). Raw logs, `metrics.jsonl`, `validation.json`, `evaluation.json`, environment and `nvidia-smi` are in each run folder.

| Run | Change vs. course recipe | CE | Checkpoint SHA256 | Folder |
|---|---|---|---|---|
| Control A | none (cooldown linear) | 3.010007 | `f977b991…` | `results/phase1_cooldown_shape/runs/control_linear` |
| A′ | none, cooldown branch from A (noise) | 3.010015 | `c2fdeae4…` | `results/phase1_cooldown_shape/runs/Aprime_linear` |
| B | cooldown 1−√u, branch from A | 3.008294 | `4a558f37…` | `results/phase1_cooldown_shape/runs/B_sqrt` |
| B′ | cooldown 1−u², branch from A | 3.016675 | `78c3a188…` | `results/phase1_cooldown_shape/runs/Bprime_square` |
| LR × 2/3 | `LR=4e-4 MUON_LR=5.33333e-4` | 3.030098 | `9dc49d9a…` | `results/phase2_lr_peak/runs/lr_minus` |
| LR × 3/2 | `LR=9e-4 MUON_LR=1.2e-3` | 2.997495 | `aa93a4cb…` | `results/phase2_lr_peak/runs/lr_plus` |
| LR × 2 | `LR=1.2e-3 MUON_LR=1.6e-3` | 2.989367 | `4662a69b…` | `results/phase2_lr_peak/runs/lr_x2` |
| LR × 2 + Clamp50 | as above + `RELU2_VARIANT=cap50` | 2.991676 | `4debcfaa…` | `results/phase3_x2_cap50/runs/x2_cap50` |
| **Final** | LR × 2 + 2C/W512 + PLE32/FFN3968 | **2.966139** | `feebbbab…` | `results/final_run/runs/final` |

Notes and known issues:
- Cooldown branches (A′, B, B′) restart from control A's checkpoint at update 12,816; their GPU time covers the cooldown only. See `results/phase1_cooldown_shape/README.md`.
- LR × 3/2 ran on a slow host (38.6k vs. ~82k tokens/s); this affects time, not tokens or loss.
- LR × 2: `git_commit.txt`, `environment.txt` and `nvidia-smi.txt` were collected after the run on the same machine and commit (`1783cc6`).
- LR × 2 + Clamp50: `environment.txt` lists system packages by mistake; `environment_venv.txt` holds the `.venv` packages, collected afterwards at the same commit (all equal to `uv.lock`).
- FFN activation probes (`ffn_*.json`, 16,384 tokens) show that with LR × 2 the FFN of layer 2 is almost inactive.
- A short diagnostic run (LR × 2 up to update 2,500, FFN probe only) is not a full run and is not listed.
- Attention (2C, W512) and PLE/FFN experiments of A. De Santis and M. Adilardi: see their branches and `experiments/`; their full runs at the course LR gave 3.0031 (2C) and 2.9900 (PLE32/FFN3968).
- Only one seed per configuration: all comparisons are preliminary.

## Compute

≈88 RTX 3090 GPU-hours (Vast.ai) for the cooldown study, the LR study, the Clamp50 combination and the final run (12.9 h), excluding setup and data preparation. Attention experiments: 24+ A10G hours and 21–22 RTX 3090 hours.

## Use of AI tools

T. Montuori used Claude (Anthropic) for code integration, analysis scripts and drafting. A. De Santis used ChatGPT (OpenAI) for experiment design, code, analysis and drafting. M. Adilardi used ChatGPT (OpenAI) for experiment analysis and drafting.
