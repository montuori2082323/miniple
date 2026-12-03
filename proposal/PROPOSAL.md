# Experiment proposal — Learning-rate schedule and optimizer settings in MiniPLE (Track A)

> Draft v4, prepared from the course template (`templates/PROPOSAL.md`). **Phase 1 is complete** (result below; raw evidence, tables and figures in [`results/phase1_cooldown_shape/`](../results/phase1_cooldown_shape/README.md)). Because its final effect is small, Phase 2 now starts with a peak-learning-rate bracket (H2), whose decision rule is **proposed** below and must be approved before launch. Items marked **TODO** are still open.

- **Team / authors:** Tommaso Montuori (learning-rate experiments), Matteo Adilardi, Antonio — TODO: full names and roles (to be completed later).
- **Primary track:** A — better quality at the exact 3B training-token budget, from random initialization.
- **One-sentence research question:** With everything else fixed, does a (1 − √t) learning-rate cooldown reach a lower frozen validation cross-entropy than the baseline's linear cooldown when MiniPLE is trained with the course's Muon + AdamW optimizer?

- **Hypothesis and mechanism (H1, primary):** The baseline's validation CE falls more during the cooldown (3.189 → 3.008 over the last 0.9B tokens) than during the preceding 0.6B tokens of the stable phase (3.258 → 3.189). This suggests that the cooldown's value comes from damping gradient-noise-driven "bouncing". A (1 − √t) shape spends more of the cooldown at a low learning rate: its mean LR factor is 1/3, against 1/2 for linear. We therefore predict a lower final CE. Mechanism test: the opposite shape (1 − t², mean factor 2/3) must be worse than linear, giving the predicted order CE(1 − t²) > CE(linear) > CE(1 − √t). Hägele et al. (arXiv:2405.18392v3, Section 3.2, Figure 4, Takeaway 2) report that (1 − √t) consistently beats linear decay, but with AdamW only; whether this transfers to the course's Muon-based recipe is untested here.

- **Primary metric and exact success criterion (approved):** Frozen full-vocabulary next-token cross-entropy (nats) on the first 128 × 2048 = 262,144 targets of `baselines/validation/val_l2.bin`, measured with `scripts/evaluate_loss.py`, batch size 20, BF16 on CUDA (the reference settings). Let Δ = CE(linear) − CE(1 − √t), and n = |CE(linear, run a) − CE(linear, run b)| from two identical linear branches. H1 is **supported** if Δ > max(2·n, 0.001) **and** the predicted three-way order holds; otherwise it is **rejected**. The 0.001-nat floor guards against a single repeat underestimating run-to-run variability. Phase 2 and Phase 3 use the same rule against their own control, with thresholds confirmed before they launch.

- **Phase 1 result (3 Dec 2026):** CE(B, 1 − √t) = 3.008294, CE(A, linear) = 3.010007, CE(A′, linear repeat) = 3.010015, CE(B′, 1 − t²) = 3.016675. n = 0.0000078, so the threshold is the 0.001 floor; Δ = 0.00171 > 0.001 and the order holds: **H1 is supported in the paired comparison**. Limits: (i) a single shared stable phase; (ii) our control ends 0.0018 above the course control (3.008244) with the same recipe, seed and data bytes, so full-run variability is about the size of Δ and B only matches the official target (+0.00005); (iii) mid-cooldown B leads by up to 0.036 nats, but the lead mostly closes as every shape reaches zero, so cooldown shape yields small final gains at this budget; (iv) benchmarks do not resolve the difference. Details: `results/phase1_cooldown_shape/README.md`.

- **Hypothesis H2 (Phase 2, proposed):** the course's peak learning rates are not optimal for this exact budget. As a function of a global LR multiplier the final CE is expected to be U-shaped, so one run on each side of the current values shows where the optimum lies. Treatment: both groups scaled together, keeping the Muon/AdamW ratio 4/3 — **L−** = ×2/3 (AdamW 4e-4, Muon 5.33333e-4) and **L+** = ×3/2 (AdamW 9e-4, Muon 1.2e-3); warmup, schedule shape and everything else unchanged. Control: run A (same software stack); the official target is also reported.
- **H2 decision rule (proposed, to approve before launch):** δ = CE(A) − CE(variant), unpaired full runs. A variant is an improvement only if **δ ≥ 0.005** nats, about 2.8 times the full-run gap measured in Phase 1 (0.0018). If L− or L+ reaches it, refine the multiplier in that direction; if neither does, conclude that the peak LR is close to its optimum at this budget, record the negative result and close the learning-rate line.

- **Control and treatment:**
  - **Code path:** `train.py --cooldown-power p` (launcher variable `COOLDOWN_POWER`), with LR factor 1 − frac^p during the cooldown, where frac = (update − 12,817) / 5,492. p = 1 is bit-identical to the original linear schedule (verified by unit test); p = 0.5 is the treatment; p = 2 is the ablation.
  - **Optimizer (unchanged in Phase 1):** the course's `MuonAdamW` uses both optimizers at every update, for the whole run, under the same schedule factor (Muon/AdamW LR ratio 4/3 throughout).
    - Muon: 87,736,320 hidden-matrix parameters; peak LR 8e-4, weight decay 0.1, Nesterov momentum 0.95, 5 Newton–Schulz steps.
    - AdamW: 58,759,696 parameters (token and PLE embedding tables, norms); peak LR 6e-4, weight decay 0, betas 0.9/0.95.
  - **Held fixed in all Phase 1 runs:** architecture and parameter count, optimizer and all its settings, data bytes, order and mixture boundaries, tokenizer, seed 1337, token budget, batch geometry, warmup, cooldown start and length, gradient clipping 1.0, the sampled/full-softmax switch, and evaluation.

- **Parameters:** 146,496,016 total = trainable; 0 auxiliary. The change adds no parameters (dense model, unchanged from the reference). Expected peak VRAM ≈ 19.2 GiB, as in the reference run (19.16 GiB).

- **Starting seed or checkpoint:** Random initialization, seed 1337; inherited training budget 0. Cooldown variants resume from the control run's `stage1_end.pt` (saved after update 12,816), so all Phase 1 arms share one identical stable phase. The instructor has confirmed that branching from `stage1_end.pt` is acceptable. Each `stage1_end.pt` SHA256 is recorded, and re-verified after copying it to another instance.

- **Data sources, tokenizer, splits, mixture, planned repeat exposure:**
  - Prepared 3B corpus from the course data release `data-3b-v1` (`scripts/download_data.py`), verified against `baselines/3b/data.sha256` on every instance; reconstruction with `prepare_data.py` only as a fallback.
  - Sources: Ultra-FineWeb (L2) and Ultra-FineWeb-L3 QA and style subsets, at the revisions recorded in the course manifests.
  - Tokenizer SHA256 `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`; validation SHA256 `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`.
  - Mixture unchanged: L2 only until 1.5B tokens, then 75 / 12.5 / 12.5 (L2 / QA / style), and 50 / 25 / 25 during the cooldown. No planned repeat exposure.
  - The working branch includes the current course revision (`spindro/miniple-challenge` `99aa2da`).

- **Training token budget, evaluation grid, learning-rate schedule:** Exactly 2,999,910,400 tokens = 18,310 updates × 163,840 (20 × 2048 × 4). Validation every 250 updates (40,960,000 tokens) plus the final update. Warmup 62 updates (10,158,080 tokens); stable until update 12,816 (2,099,937,280 tokens); cooldown over the final 5,493 updates (899,973,120 tokens) with shape 1 − frac^p.

- **Phases and runs:**

  | Phase | Run | Change from the course recipe | Type | GPU-h |
  |---|---|---|---|---:|
  | 1 | A — control | none (linear cooldown) | full run, saves `stage1_end.pt` | ~10.6 |
  | 1 | B — candidate | cooldown 1 − √t | branch from A | ~3.3 |
  | 1 | B′ — ablation | cooldown 1 − t² | branch from A | ~3.3 |
  | 1 | A′ — noise repeat | none (linear), separate instance | branch from A | ~3.3 |
  | 2 | L− — peak LR ×2/3 | `LR=4e-4 MUON_LR=5.33333e-4` | full run vs A | ~10.6 |
  | 2 | L+ — peak LR ×3/2 | `LR=9e-4 MUON_LR=1.2e-3` | full run vs A | ~10.6 |
  | 2 (later) | Other optimizer settings, one change per run | e.g. Muon weight decay or momentum, AdamW betas; only after H2 is decided. TODO: values | full runs vs A | ~10.6 each |
  | 3 | Cosine cooldown (exploratory, on hold) | 0.5 (1 + cos π·frac) | branch from A | ~3.3 |
  | 3 | Warmup length (exploratory) | `WARMUP_TOKENS`. TODO: value | full run vs A | ~10.6 |

  - **Phase 2 rationale:** the course recipe uses Muon for the hidden matrices and AdamW for embeddings and norms; we keep this split and ask whether the values of their settings are already optimal at this scale. The peak learning rate acts on every update, unlike the cooldown shape, which acts only on the last 30% and mostly changes when the low-LR benefit arrives (Phase 1, observation 1). Settings that act during the stable phase change the whole trajectory, so each one needs a full run and cannot branch from A. The two bracket runs are independent and run in parallel. Launcher variables `LR` and `MUON_LR` (default 6e-4 and 8e-4) are added on branch `tommaso/lr-peak-bracket`.
  - **Phase 3:** the cosine shape has the same mean LR factor as linear (1/2). If the mean LR is what matters (H1's mechanism), we expect CE(cosine) ≈ CE(linear). On hold: Phase 1 shows that cooldown-shape changes give small final gains at this budget.
  - **Combinations:** any combination of winning changes (convergence branch) is a new configuration. It is confirmed with additional seeds, or on an instructor-held-out test set, before any claim.

- **GPU model and allocation, estimated GPU-hours:** Every run uses exactly one RTX 3090 (24 GB), rented and paid by Tommaso Montuori. Independent runs may execute in parallel on separate rented instances; no run is split across GPUs.
  - Estimate: Phase 1 ≈ 20.5 h; Phase 2 ≈ 10.6 h per setting tested (bracket: 2 runs in parallel, about 11 h of calendar time); Phase 3 ≈ 3.3 h plus 10.6 h per full-run variant; plus about 1–2 h per instance for setup, data download and evaluation.
  - Phase 1 actual training wall time: 10.55 h (A) + 3.42 h (B) + 3.41 h (B′) + 4.12 h (A′) = 21.5 GPU-hours; calendar time about 15 h. Billed time and cost: TODO (from the Vast.ai billing page).

- **Pilot, correctness check, and ablation:**
  - **CPU correctness (done):** `tests/test_cooldown_power.py`, 5 tests. p = 1 is bit-identical to the original at all 18,310 updates; only the cooldown changes for p ∈ {0.5, 2}; the cooldown starts at the peak, ends at 0 and never rises; halfway values are 0.2929 / 0.5 / 0.75 in the right order; the resume guard accepts `stage1_end.pt` and rejects a mid-cooldown checkpoint. With the course update merged, the full suite (49 tests) and `scripts/check_starter.py` pass.
  - **GPU pilots:**
    - the first ~30 minutes of every full run: loss falling, no errors, memory and throughput as expected;
    - the first logged updates of every branch: `lr` and `muon_lr` in `metrics.jsonl` match peak × (1 − frac^p);
    - Phase 2 bracket: at update 10 `lr` must be 10/62 of the new AdamW peak (6.45e-5 for L−, 1.45e-4 for L+), and no loss spikes or non-finite values in the first 1,000 updates.
  - **Phase 2 correctness check:** `tests/test_lr_overrides.py` runs the real launcher with a stub Python and checks that `LR`/`MUON_LR` reach `train.py` and that the defaults stay 6e-4/8e-4.
  - **Ablations:** 1 − t² (H1 mechanism) and, in Phase 3, the equal-mean cosine shape.

- **Stopping conditions and target-checkpoint saving:** Track A uses the exact budget: every arm runs to update 18,310, with no early stopping. Abort and log as a failed attempt on any of these: a non-finite loss, a data or checkpoint hash mismatch, a pilot LR mismatch, or a resume-guard error. Target-checkpoint saving does not apply to Track A; the deliverable is each arm's exact-budget `final_l3_mix.pt` with its SHA256.

- **Final evaluation / untouched test plan:** For each final checkpoint: frozen CE as above, plus the full zero-shot four-task suite without `--limit` (HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`). All checkpoints are evaluated with identical evaluator settings. Public-validation results are reported as development-set results. If the instructor provides a held-out test set, the final comparisons are repeated there once.

- **Primary references and code revisions:**
  - Hägele, Bakouch, Kosson, Ben Allal, Von Werra, Jaggi, *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*, arXiv:2405.18392v3 (17 Oct 2024).
  - Liu et al. (Kimi Team), *Muon is Scalable for LLM Training*, arXiv:2502.16982v1 (24 Feb 2025): background on Muon versus AdamW, and the reason we keep Muon for the matrices.
  - Muon: K. Jordan, https://kellerjordan.github.io/posts/muon/ (as cited in `muon.py`).
  - Course source `spindro/miniple-challenge` `99aa2da` (v1.1.0 baseline plus the `data-3b-v1` data release), merged into `montuori2082323/miniple` branch `tommaso/dev`, which also carries the cooldown option (commit `318b12b`). Phase 1 runs from the experiment branch `tommaso/cooldown-shape`.

- **Known risks or uncertainties:**
  1. The effect may be smaller than the noise. Hägele et al. find that the advantage of (1 − √t) grows with training length, and our run is short (3B tokens).
  2. The setup differs from the paper: a different optimizer (Muon), and a cooldown of 30% of updates instead of their default 20%.
  3. All Phase 1 arms share a single stable trajectory and seed, so the result is preliminary unless more seeds are run.
  4. The cooldown start coincides with the data-mixture switch and the full-softmax switch. These are identical across arms, but they shape how the cooldown behaves.
  5. BF16 numerics: the same checkpoint scores 3.0077 on CPU FP32 and 3.0082 on GPU BF16, so identical evaluator settings are mandatory.
  6. Parallel instances may differ in host hardware and drivers. Every instance uses the same software versions (recorded), and the noise repeat runs on a different instance from its arm, so that host variation is part of n.
  7. Repeated selection on the public development set inflates gains, so Phase 2/3 winners and any combination stay preliminary until confirmed.
  8. The resume path is now exercised on GPU (Phase 1 branches); A′ reproduced A to 0.0000078 after resuming on another host.
  9. Full-run variability measured in Phase 1 (0.0018 between our control and the course control) sets the scale of the H2 threshold; a single run per arm cannot resolve smaller effects.
  10. L+ may be unstable with the 62-update warmup; a divergence or spike is recorded as a result, not hidden.

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| impl-01 | Add `--cooldown-power` (p = 1 = baseline); no training | — | 0 | 0 | Done: 5 new tests OK; commit `318b12b` | Merge the course update |
| sync-01 | Merge course revision `99aa2da` into `tommaso/dev` | — | 0 | 0 | Verified on a copy: clean merge, 49 tests OK, `check_starter` PASS (18 files) | Create `tommaso/cooldown-shape`, rent the GPU |
| A | Linear cooldown, full run (control) | 1337 | 2,999,910,400 | 10.55 | Done: CE 3.010007 (+0.0018 vs course control); `stage1_end.pt` SHA256 `a9ddfcb9…082d2` | Control for H1 and H2 |
| B | 1 − √t, branch from A | 1337 | 2,999,910,400 (shared stable) | 3.42 | Done: CE 3.008294, Δ = 0.00171 | H1 supported (paired) |
| B′ | 1 − t², branch from A | 1337 | 2,999,910,400 (shared stable) | 3.41 | Done: CE 3.016675 (+0.0067 vs A) | Order holds |
| A′ | Linear, repeat branch from A, other instance | 1337 | 2,999,910,400 (shared stable) | 4.12 | Done: CE 3.010015, n = 0.0000078 | Threshold = 0.001 floor |
| infra | Instance attempts outside the plan | — | 0 | <0.5 | One instance with the wrong GPU model (rented by mistake, deleted after about 1 min); one host with a DNS failure (deleted while loading) | Check GPU model and debug logs before setup |
| Phase 1 | Billed total | — | — | TODO | TODO: billed GPU-hours and cost from Vast.ai billing | — |
| impl-02 | Launcher variables `LR`, `MUON_LR` (defaults unchanged); no training | — | 0 | 0 | Done on `tommaso/lr-peak-bracket`: new test, full suite and `check_starter` pass | Approve the H2 rule |
| L− | Peak LR ×2/3 (H2) | 1337 | 2,999,910,400 | ~10.6 | Planned; rule proposed | H2 |
| L+ | Peak LR ×3/2 (H2) | 1337 | 2,999,910,400 | ~10.6 | Planned; rule proposed | H2 |
| Phase 2 (later) | Other optimizer settings, one per run | 1337 | 2,999,910,400 each | ~10.6 each | On hold, values TBD | After H2 |
| Phase 3 | Cosine cooldown, warmup length | 1337 | per run | see table | On hold (cooldown shape gives small final gains) | After H2 |
