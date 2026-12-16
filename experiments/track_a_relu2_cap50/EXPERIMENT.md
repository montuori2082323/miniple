# Experiment: Track A ReLU² Cap 50 Pilot

## Metadata

- Experiment ID: `track-a-relu2-cap50-pilot`
- Date: 2026-12-07 (Europe/Rome)
- Status: PILOT COMPLETE; EXPLORATORY ONLY
- Experiment branch: `madilardi/dev_relu2-clamp`
- Base branch: `madilardi/dev`
- Base commit SHA: `01d09ab612d637fa39cc48d17b1344519b886582`
- Owner: Adila Madilardi
- Related task or specification: user request dated 2026-12-07; Track A
- Experiment worktree: `C:\Users\adila\AppData\Local\Temp\relu2-cap50`
- Initial primary workspace and base state: clean on `madilardi/dev`; local base matched `origin/madilardi/dev` (0 ahead, 0 behind); preserved
- Authorization: the user explicitly authorized CUDA probes and the matched stock/cap50 pilot on the already-rented Vast.ai instance `64575398` at `$0.2344/hour`, with the protocol's absolute stop at 250 updates per run. No full-budget run, threshold change, new GPU provisioning/rental, checkpoint download, merge, or integration is authorized.

## 1. Objective

Execute a reproducible matched stock-versus-cap-50 pilot that can determine whether bounding positive FFN ReLU² outputs reduces the observed extremes and whether the early learning signal warrants a full Track A comparison.

## 2. Motivation

The existing stock checkpoint analysis at 18,310 updates found ReLU² values above 50 in layers 15–18 in both prefixed panels, with a relative L2 norm removed by cap 50 of at least 1% in each layer/panel. Some layer-local `fc2` outputs changed substantially under the counterfactual cap. These are CPU FP32 forward measurements; they establish neither a training benefit nor final validation improvement. Initialization reports show no values above 50 in those panels. Sparse positive counts in a few channels do not establish persistent dead neurons.

The local read-only reports are `docs/idea/ffn_diagnostics_artifacts/stock_init_cpu.json` and `stock_18310_cpu.json` in the preserved primary workspace. Their inputs are the two fixed panels `0–3` and `100256–100259` from the prepared `stage1_l2.bin`; panel token SHA256 values are recorded in those reports. The stock report at 18,310 updates is not a new measurement from this experiment branch.

## 3. Hypothesis

Applying `min(ReLU(x) ** 2, 50)` after the square will bound the positive activation tail and reduce its contribution to the local `fc2` output. This mechanism may improve or preserve learning, but the available forward diagnostics do not establish that. The hypothesis is rejected if the candidate does not materially change the targeted activation statistics, or if matched training shows a repeatable validation CE regression. A 250-update pilot is a stability/feasibility screen only and cannot establish the Track A outcome.

## 4. Baseline

- Stock activation: `F.relu(z).square()` in `model.py`; default semantics must remain unchanged for old checkpoints and commands.
- Expected total parameters: 146,496,016; the cap adds no parameters.
- Historical frozen full-vocabulary CE target: 3.0081611946225166, evaluated on the frozen 128 × 2048 protocol. This is a historical reference, not the expected 250-update CE.
- Existing initialization CPU FP32 panels: no values above 50 in layers 15–18.
- Existing stock checkpoint CPU FP32 panels at 18,310 updates:

| Layer | Fraction > 50 (panel 0–3 / panel 100256–100259) | Relative activation L2 removed (same order) | Maximum (same order) | Counterfactual `fc2` relative L2 change (same order) |
|---:|---:|---:|---:|---:|
| 15 | 1.4146e-5 / 4.8081e-5 | 0.1728 / 0.2211 | 483.42 / 498.18 | 0.2928 / 0.3057 |
| 16 | 4.1803e-5 / 3.6558e-5 | 0.0753 / 0.1017 | 142.17 / 179.25 | 0.0778 / 0.0960 |
| 17 | 1.8215e-4 / 2.8312e-4 | 0.1440 / 0.2185 | 197.54 / 324.09 | 0.1398 / 0.2057 |
| 18 | 1.0837e-3 / 1.1410e-3 | 0.4467 / 0.4241 | 318.96 / 326.39 | 0.4240 / 0.3690 |

- Measurements at initialization and 250 updates for both matched pilot arms: PENDING.
- Matched final-budget Track A control/candidate comparison and frozen validation CE: PENDING; outside this pilot.

## 5. Experimental design

- Variants under evaluation: stock ReLU² (control); ReLU² capped at 50 after squaring (candidate). No cap-15 training variant.
- Independent variable: `relu2_variant` only.
- Controlled variables: seed 1337; random initialization; same four prepared training streams and order; tokenizer; frozen validation; context 2048; microbatch 20; accumulation 4; same Muon/AdamW settings, warmup, curriculum, sampled-softmax phases, BF16, FlashAttention, Liger, compile settings, evaluation and save cadence; same allocated single GPU and software environment for the pair.
- Pilot budget: absolute stop after 250 completed updates (40,960,000 target-token exposures under the stock 163,840 tokens/update geometry). The original schedule remains intact; no schedule is shortened or retimed.
- Primary pilot metric: frozen full-vocabulary next-token validation CE at update 250, using the existing 128 × 2048 evaluation. Secondary: loss/update, throughput, gradient norm, peak VRAM, and matched FFN probes at initialization and update 250.
- Seed/replication: one matched seed 1337 pair for screening; not enough to claim a robust learning-quality gain.
- Success screen: candidate probe must show the expected cap effect in the targeted layers, with finite training/evaluation and valid pause/resume. A CE difference is exploratory only. A repeatable candidate regression greater than 0.10 nat at update 250 is a stop signal for the candidate pilot; reevaluate both checkpoints with the same frozen evaluator before acting on that signal.
- Falsification/stop criteria: data, tokenizer, validation, schedule, or sampler mismatch; non-finite loss/gradient/probe; persistent OOM with the prescribed recipe; invalid pause/checkpoint/resume state; or repeatable >0.10 nat CE regression versus matched stock. Preserve failed logs and checkpoints.

## 6. Procedure

1. Verify the four prepared stream hashes, tokenizer/validation hashes, and data provenance; validate the prepared corpus without invoking the preparation/download path.
2. Save an input SHA256 manifest and the branch/base/diff identity before each run. Use the same frozen data directory for both arms.
3. Run stock first from random initialization with seed 1337 and stop at absolute update 250. Preserve all run artifacts.
4. Run cap 50 from a fresh random initialization with the same seed, data, schedule, and GPU/software settings; stop at absolute update 250.
5. Run matched eager/eval/inference FFN probes at initialization and on each `latest.pt` checkpoint using the same two fixed panels and precision/backend for comparisons. Record diagnostic input IDs/hashes; do not save activation tensors.
6. Compare the CPU FP32 historical diagnostic only with CPU FP32 probes. If GPU probes use BF16, report them separately and compare stock versus cap 50 within that BF16 environment.
7. Do not start the full Track A budget from a positive pilot alone. Decide after the pilot whether to authorize a complete matched control and candidate comparison to 2,999,910,400 tokens, with the frozen final CE and benchmark suite.

## 7. Data and provenance

- Data directory expected by the standard launcher: `data/ultrafineweb_3b` or one shared absolute path supplied as `DATA_DIR`.
- Four stream roles/files: `stage1_l2.bin`, `decay_l2.bin`, `decay_l3_qa.bin`, `decay_l3_style.bin`; metadata provenance and source revisions are in the prepared corpus `metadata.json`.
- Tokenizer: `baselines/validation/tokenizer.json`; expected SHA256 `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`.
- Frozen validation: `baselines/validation/val_l2.bin`; expected SHA256 `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`.
- Existing local prepared data is present in the primary workspace and is ignored by Git; it is not copied into the experiment worktree. Its four stream hashes must be recomputed and recorded on the execution host before the pilot. No preparation or download is performed here.
- Read-only local SHA256 calculation and `train.py --validate-data-only` on the existing primary-workspace corpus passed during preparation. The verified bytes were:

| Input | SHA256 |
|---|---|
| `stage1_l2.bin` | `9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454` |
| `decay_l2.bin` | `138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007` |
| `decay_l3_qa.bin` | `1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c` |
| `decay_l3_style.bin` | `4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de` |
| `tokenizer.json` | `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` |
| `val_l2.bin` | `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` |
- Metadata provenance: `openbmb/Ultra-FineWeb` revision `02c85641e3d19a854be2e09139c25adaa9518063` (split `en`, field `content`); `openbmb/Ultra-FineWeb-L3` revision `bc3b1ba986fcaef6871b9790a413b16267c2de0f` (QA and Multi-Style Synthetic configs, field `content`). Prepared with seed 1337 and `datasets==5.0.1`.
- Validation rows, tokenizer, targets, context, loss normalization, and benchmark examples remain untouched.

## 8. Configuration and reproduction

The commands below assume the repository's documented Linux/NVIDIA environment, an already prepared and validated corpus, and the user's allocated single GPU. The preflight source and shared corpus are staged at `/workspace/miniple-relu2-cap50` on Vast.ai. Run commands that allocate CUDA or start training only after explicit user authorization; the current request stopped after CPU conformity checks.

```bash
# Set this to the existing prepared corpus on the execution host if it is outside the worktree.
export DATA_DIR="${DATA_DIR:-data/ultrafineweb_3b}"

# Before the runs: write and verify one shared manifest; retain it with the experiment outputs.
mkdir -p runs
sha256sum "$DATA_DIR/stage1_l2.bin" \
  "$DATA_DIR/decay_l2.bin" \
  "$DATA_DIR/decay_l3_qa.bin" \
  "$DATA_DIR/decay_l3_style.bin" \
  baselines/validation/tokenizer.json baselines/validation/val_l2.bin \
  > runs/relu2_cap50_input_hashes.sha256
sha256sum -c runs/relu2_cap50_input_hashes.sha256
python train.py --data-dir "$DATA_DIR" --validate-data-only

# Initialization probes use the same seed and panels as the update-250 probes.
python scripts/probe_ffn.py --tokens "$DATA_DIR/stage1_l2.bin" \
  --rows 0 1 2 3 --rows 100256 100257 100258 100259 \
  --seed 1337 --relu2-variant stock --device cuda --dtype bf16 \
  --out runs/relu2_cap50_stock_s1337/ffn_init_bf16.json
python scripts/probe_ffn.py --tokens "$DATA_DIR/stage1_l2.bin" \
  --rows 0 1 2 3 --rows 100256 100257 100258 100259 \
  --seed 1337 --relu2-variant cap50 --device cuda --dtype bf16 \
  --out runs/relu2_cap50_cap50_s1337/ffn_init_bf16.json

# Control first; start in a fresh output directory.
GPU_ID=0 DATA_DIR="$DATA_DIR" OUT_DIR=runs/relu2_cap50_stock_s1337 \
STOP_AFTER_UPDATES=250 RELU2_VARIANT=stock bash scripts/train.sh

# Candidate second; fresh random initialization and a fresh output directory.
GPU_ID=0 DATA_DIR="$DATA_DIR" OUT_DIR=runs/relu2_cap50_cap50_s1337 \
STOP_AFTER_UPDATES=250 RELU2_VARIANT=cap50 bash scripts/train.sh

# After each run pauses, probe its saved checkpoint with identical rows/backend/dtype.
python scripts/probe_ffn.py --tokens "$DATA_DIR/stage1_l2.bin" \
  --rows 0 1 2 3 --rows 100256 100257 100258 100259 \
  --checkpoint runs/relu2_cap50_stock_s1337/latest.pt --device cuda --dtype bf16 \
  --out runs/relu2_cap50_stock_s1337/ffn_update250_bf16.json
python scripts/probe_ffn.py --tokens "$DATA_DIR/stage1_l2.bin" \
  --rows 0 1 2 3 --rows 100256 100257 100258 100259 \
  --checkpoint runs/relu2_cap50_cap50_s1337/latest.pt --device cuda --dtype bf16 \
  --out runs/relu2_cap50_cap50_s1337/ffn_update250_bf16.json
sha256sum runs/relu2_cap50_stock_s1337/latest.pt \
  runs/relu2_cap50_cap50_s1337/latest.pt > runs/relu2_cap50_checkpoint_hashes.sha256
```

At update 250, the trainer runs scheduled full-vocabulary validation, atomically writes `latest.pt`, and records `paused`. This checkpoint stores the effective model configuration, optimizer, RNG, data loaders/sampler, and schedule; it is resumable later with matching data and variant. Do not extend the pilot after the successful pause. Since the periodic save interval is 1,000 updates, an interruption before update 250 has no intermediate recovery checkpoint; preserve the failed run and restart it as a new attempt. Expected output files are `status`, `train.log`, `metrics.jsonl`, `prepare.log` (launcher validation output), `latest.pt`, and the separately generated FFN JSON reports.

## 9. Measurements and artifacts

Run logs must include or be accompanied by: branch/commit and dirty patch identity; effective model configuration and variant; run ID/output directory; seed; Python, PyTorch, CUDA runtime, GPU/driver, dtype, attention/loss backends, compile and thread settings; four stream hashes, tokenizer/validation hashes and data provenance; update/token counts; LR, loss, pre-clipping gradient norm, elapsed time/throughput and peak VRAM; frozen validation CE; pause/resume status and checkpoint hash. The training metrics JSONL is the source for update and validation curves; `latest.pt` is the atomic resume artifact.

For both panels (`0 1 2 3` and `100256 100257 100258 100259`), the probe records per-layer positive-preactivation frequency, strict fractions above 15 and 50, per-sequence p99.9, maximum, relative activation L2 removed at cap 50, and counterfactual `fc2` output difference. Activation-tail statistics are computed from the pre-cap ReLU² values reconstructed from `fc1`, including for a cap50 checkpoint; this keeps the candidate's would-be tail visible. The `fc2` comparison is uncapped output versus its cap-50 counterfactual using that checkpoint's weights. Probe JSON records model/checkpoint or init identity, diagnostic input token hashes, rows, precision, backend, and runtime versions. Retain statistics and IDs only; do not store raw activations. Run probes separately in eager eval/inference mode; compiled training does not depend on diagnostic hooks.

## 10. Environment and resource limits

- Authorized and completed: matched initialization and update-250 CUDA probes plus one stock and one cap50 run, each stopped at update 250, on the existing single-GPU instance. No new rental/provisioning.
- Not authorized: any run beyond 250 updates per arm, the full token budget, a changed threshold, checkpoint download, merge, or integration.
- User-reported allocation: Vast.ai instance `64575398`, one RTX 3090, `$0.2344/hour`; live read showed `running` with image tag `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel`.
- Access: WSL agent fingerprint matched the user-provided `SHA256:1rcC5PXPkGIpDNeYVsjBfnjWaKhevjNX+u+O+MPh1Ww`. SSH connected to the provider-returned `1.34.114.64:62565`; no private key was copied and agent forwarding was not enabled.
- Training processes ran for 34.076 min (stock, including cold compile, evaluation and save) and 29.893 min (cap50, including its compile, evaluation and save): 63.969 min total on one GPU. Probe durations and total instance billing time were not separately measured. After the pilot, the user asked to pause the instance; `vastai stop instance 64575398` completed and provider readback showed `actual_status=exited`, `cur_state=stopped`, and `intended_status=stopped`. Vast states that stopped instances preserve data; GPU charges stop while storage charges continue. No change was made to power settings and no other jobs were stopped.
- Remote root: `/workspace/miniple-relu2-cap50`. Source bundle HEAD `3f086a642a941c7a5bf896a67082886b1cc4eccb`; worktree patch SHA256 is the empty-file digest `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`. Source tarball SHA256: `7d325cb1b64ed49f58a8eacf9479bae651160ae09d8b05d5fe5392830b72f186`.
- Data: the four training-stream hashes, metadata, data tokenizer/validation, and bundled frozen tokenizer/validation all passed the transferred SHA256 manifest. The 3B checkpoint was omitted because both arms start from random initialization. The remote container image digest was not available from the instance listing; only the image tag is recorded.
- Environment measured during the preflight: uv 0.13.5; managed Python 3.12.15; PyTorch 2.8.0+cu128; CUDA runtime 12.8; FlashAttention 2.8.3.post1; Liger 0.8.4; RTX 3090 UUID `GPU-d160c5f5-3d16-e8ee-96c9-35826c09c0f9`, driver 610.57.04, 24,576 MiB VRAM. Provider listing reported 16 vCPUs; container quota was 1,536,000/100,000 (15.36 CPUs), while `nproc` exposed 128 host logical CPUs. At the final preflight inspection, 79 GiB disk was free and no GPU compute process or training output directory existed.
- The preflight used `nvidia-smi` inventory, `torch.cuda.is_available()`, and a CPU-only FlashAttention import. After authorization, the pre-run check found the RTX 3090 idle (1 MiB used, 0% utilization, no compute process), the corpus present, and both pilot output directories absent. Both arms are now paused at update 250, and all four BF16 CUDA probes completed. A few Triton autotune candidates reported resource-limit errors and were skipped by Inductor; compilation and both runs completed without a CUDA OOM or non-finite value.
- Local evidence copy: `runs/relu2_cap50_remote_preflight/`; its `SHA256SUMS` verifies all copied artifacts. Remote preflight logs remain under `runs/track_a_remote_preflight/`.
- Output, diagnostic reports, logs and checkpoints stay under ignored `runs/` paths and are not committed.

## 11. Results

Both runs used seed 1337, the same data fingerprint/sampler schedule and 163,840 tokens per update, with 146,496,016 parameters. Each stopped at exactly 250 updates (40,960,000 target-token exposures) and ran full-vocabulary frozen validation over 128 × 2048 targets.

| Variant | Status | Update-250 train loss / pre-clip grad norm | Frozen validation CE / PPL | Mean logged throughput at steps 10–250 | Peak allocated / reserved VRAM | Start-to-pause wall time |
|---|---|---:|---:|---:|---:|---:|
| stock | `paused` | 5.116255 / 0.343529 | 5.436931 / 229.735958 | 24,647 tokens/s | 19.170 / 19.393 GiB | 34.076 min |
| cap50 | `paused` | 5.116733 / 0.360877 | 5.434013 / 229.066565 | 24,509 tokens/s | 19.172 / 19.471 GiB | 29.893 min |

- Candidate minus stock validation CE: **−0.002918 nat**. This is far below the preregistered 0.10-nat regression stop threshold and is too small, with one seed and 250 updates, to establish a quality benefit.
- Logged throughput averaged across update windows from step 10 onward; cap50 was about 0.56% lower. The first stock run paid the cold compile/autotune cost while cap50 followed it with a warm compiler cache, so start-to-pause times are not a matched speed comparison.
- Checkpoint SHA256: stock `f1d55441671a4034fe25b51b8dd74ae461432d4989583080fb6f7ab3af52c3e8`; cap50 `ad53d502dca9c32766d94b390eee7ba7e005294e730a19da681ebceb1f2f516b`.
- BF16 CUDA probes used identical rows and token hashes in both panels. Initialization reports (stock/cap50) had no values above 50 in layers 15–18 and identical measured activations from the matched seed. At update 250, the report reconstructs **pre-cap** ReLU² values; it does not report the effective post-cap tensor. Layer 15 had no values above 50 in either arm. Across layers 16–18 and both panels, the maximum pre-cap fraction above 50 was 3.81e-6 (stock) and 4.73e-6 (cap50); relative activation L2 removed by cap 50 ranged 0.0033–0.0297 (stock) and 0.0020–0.0357 (cap50). Counterfactual local `fc2` relative L2 changes ranged 0.0035–0.0308 and 0.0019–0.0374, respectively. Directions vary by layer/panel, so these tail diagnostics do not establish an overall reduction or training benefit.
- Probe report SHA256: stock init `1ad54c6e1df12dda4087cbfde691fca9dc22f4aba70ce71f8f0a0d204321707e`, cap50 init `4ee94a91968e99f9bfb4902795fcc83f014c357f8a41c0aa1e9058902046bd27`, stock update 250 `1fe0c3400d1c0e55a5885730126fb00884ef22d01d21574b84a7cf95d9f96e52`, cap50 update 250 `60289dc76244d6544f3a3aecbed4b6b7e03fd99b6f644ba3db1cbfbeec132c67`.
- The remote artifact manifest passed for every run file; the copied checkpoint hashes also passed locally. The complete local evidence is under `runs/relu2_cap50_stock_s1337/`, `runs/relu2_cap50_cap50_s1337/`, with `runs/relu2_cap50_checkpoint_hashes.sha256` and `runs/relu2_cap50_remote_preflight/relu2_cap50_pilot_artifacts.sha256`.

Conclusion: the pilot demonstrated that both variants train stably through the bounded screen and checkpoint correctly. Cap50 validation CE is marginally lower in this single pair, while the probe summaries show no consistent directional change in pre-cap tails across panels. The evidence is **inconclusive about learning quality** and does not justify a full-budget claim. The 2,999,910,400-token matched Track A comparison remains unstarted and requires a separate decision.

Remote preflight on 2026-12-07 (Vast.ai instance `64575398`):

- Source bundle and shared corpus were transferred to `/workspace/miniple-relu2-cap50`; the source tarball and all nine data/reference hash entries passed on the remote host. An initial manifest check was retried after correcting Windows CRLF line endings; the retry passed without data mismatches. The local verified copies are in `runs/relu2_cap50_remote_preflight/`.
- `uv sync --locked --python 3.12` -> PASS with Python 3.12.15, Torch 2.8.0+cu128, FlashAttention 2.8.3.post1, and Liger 0.8.4.
- `python3 scripts/check_starter.py` -> PASS.
- `python scripts/verify_artifacts.py --checkpoints none` -> PASS; no checkpoint was downloaded.
- `CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -v` -> 38 tests, all PASS.
- `CUDA_VISIBLE_DEVICES='' python train.py --data-dir data/ultrafineweb_3b --validate-data-only` -> PASS.
- Final `nvidia-smi` check showed no compute processes; no training run directory was present. A first host-profile capture ended when a fresh SSH shell lacked `/root/.local/bin` on `PATH`; that partial file is preserved beside the successful retry profile in the evidence bundle.

Preparation checks on 2026-12-07:

- `wsl.exe -d Ubuntu --cd /mnt/c/Users/adila/AppData/Local/Temp/relu2-cap50 --exec bash -c "python3 -B -X utf8 scripts/check_starter.py"` -> PASS. It exercised launcher shell syntax, stock defaults, cap50 forwarding, invalid-variant rejection, resume/pause guards, and CPU preflight using inert stand-ins.
- `C:\Users\adila\Downloads\Master Degree Data Science\FDS\final_project\.venv\Scripts\python.exe -m unittest discover -s tests -p test_relu2_cap.py -v` -> PASS (4 tests); `... -p test_probe_ffn.py -v` -> PASS (4 tests); `... -p test_training_pause.py -v` -> PASS (1 test), using the existing Windows Python 3.12 / PyTorch 2.8 environment with `CUDA_VISIBLE_DEVICES` empty.
- `C:\Users\adila\Downloads\Master Degree Data Science\FDS\final_project\.venv\Scripts\python.exe -m unittest discover -s tests -v` -> 38 tests run, 36 passed, 2 environment errors. `test_full_vocabulary_loss_is_independent_of_microbatch_and_restores_state` fails while Windows removes a still-open memmap fixture (`WinError 32`); `test_paths_and_record_checks_apply_even_to_unselected_entries` cannot create its symlink (`WinError 1314`). The first was also exercised in the WSL suite but WSL lacked NumPy and PyTorch; no dependencies were installed. These failures are not in the changed code paths.
- `C:\Users\adila\Downloads\Master Degree Data Science\FDS\final_project\.venv\Scripts\python.exe scripts/verify_artifacts.py --checkpoints none` -> PASS for the frozen reference manifest; no checkpoint download was attempted.
- `C:\Users\adila\Downloads\Master Degree Data Science\FDS\final_project\.venv\Scripts\python.exe train.py --data-dir C:\Users\adila\Downloads\Master Degree Data Science\FDS\final_project\data\ultrafineweb_3b --validate-data-only` -> PASS. The four local stream hashes and frozen tokenizer/validation hashes are recorded above. The dataset was read only and was not copied into this worktree.

## 12. Interpretation and decision

The existing FP32 forward measurements justified testing the mechanism but did not show training benefit. This 250-update pair found no stability failure or material CE regression; the −0.002918-nat candidate difference is exploratory and cannot establish final learning quality. Retain the negative/inconclusive probe and one-seed evidence. The matched full-budget Track A comparison is still a separate, unauthorized decision. Do not claim a Track A win without the frozen final CE comparison against the same-data stock control and the protocol's remaining evidence.

## 13. References

- `README.md`, `docs/PROTOCOL.md`, `docs/TRACKS.md` (Track A), and `docs/SETUP.md` at base `01d09ab612d637fa39cc48d17b1344519b886582`.
- Local read-only diagnostics in the preserved primary workspace: `docs/idea/ffn_diagnostics_artifacts/stock_init_cpu.json`, `stock_18310_cpu.json`, and `SHA256SUMS`.
- Historical experiment proposal: `docs/idea/TRACK_A_EXPERIMENT_PLAN.md` in the preserved primary workspace; claims above are restricted to the locally inspected diagnostic evidence.
