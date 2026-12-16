# Experiment: Track A Bigram PLE

## Metadata
- Experiment ID: track-a-bigram-ple; date: 2026-12-07 (Europe/Rome).
- Status: PREPARED_WITH_ENVIRONMENT_LIMITATIONS. Training: NOT STARTED.
- Owner: primary implementation agent, acting on the user's preparation request and continuation.
- Branch: madilardi/dev_bigram_ple.
- Base branch/SHA: madilardi/dev, 01d09ab612d637fa39cc48d17b1344519b886582.
- Worktree: C:/Users/adila/AppData/Local/Temp/miniple-bigram-ple.
- Primary checkout: C:/Users/adila/Downloads/Master Degree Data Science/FDS/final_project.
- Initial primary HEAD: same as base; tracked, staged and untracked status clean.
- Existing clamp worktree: C:/Users/adila/AppData/Local/Temp/relu2-cap50, madilardi/dev_relu2-clamp, 3f086a642a941c7a5bf896a67082886b1cc4eccb. Not modified.
- Existing ignored primary paths: .venv/, __pycache__/, audit/, baselines/3b/final_l3_mix.pt, data/, docs/idea/, scripts/__pycache__/, tests/__pycache__/, wiki/. Not imported or modified.
- No requested-branch collision existed; target directory was absent. Worktree was created from the exact base SHA.
- Initial record commit: c96aea8e637763479ce63819ef3c4c9bf9c132c2.

## 1. Objective
Prepare code, CPU correctness checks and post-run tools for a later training decision. This preparation does not establish a quality benefit or approve compute.

## 2. Motivation
A direct predecessor/current lookup may improve local prediction without additional parameters. The user's ignored local TRACK_A_BIGRAM_PLE_ANALYSIS.md and TRACK_A_IMPLEMENTATION_BLUEPRINTS.md supplied the design; the reproducible design is recorded here rather than depending on ignored notes.

## 3. Hypothesis
At exactly 2,999,910,400 ordinary next-token targets, hybrid frozen full-vocabulary CE is lower than both stock and split-unigram control. Failure to beat both rejects the quality claim. A small single-seed difference remains preliminary; no improvement threshold is invented from unmeasured noise.

## 4. Baseline
All three arms start from random weights, seed 1337. Historical CE 3.0081611946225166 is a reference, not a causal control on reconstructed bytes. No matched completed stock run has been accepted here.

## 5. Experimental design
| Arm / ple_mode | Static lookup in layer index 1 | Other layers |
| --- | --- | --- |
| stock | Original packed unigram64 | Original packed unigram64 |
| split | unigram32 + current-ID16a + current-ID16b | Packed unigram64 |
| bigram | unigram32 + pair-hash16a + pair-hash16b | Packed unigram64 |

The split/hybrid share initialization order, bit-identical seeded initial state and optimizer grouping. The compact unigram table is [32768,1120], plus two dense-gradient nn.Embedding tables [32768,16]. Projection, scaling by 1/sqrt(2), gate, PLE matrices, FFN, tied head and next-token scoring remain unchanged. Actual CPU counts for each arm: total/trainable 146,496,016; Muon 87,736,320; AdamW 58,759,696.

Config serializes ple_mode, ple_layer, ple_unigram_dim, ple_head_dim, ple_bos_id, hash version and salts. Legacy checkpoints missing new fields default to stock, retaining state-dict keys/shapes. The trainer rejects mode mismatches, including same-shaped split versus hybrid, and experiment-ID mismatches. Existing optimizer/data/schedule/RNG guards remain.

Pair key: 32768*previous_id + current_id. fmix32(key XOR salt), modulo 2^32, salts 0x9e3779b9 and 0x85ebca6b; select high 15 bits. Every shift sees nonnegative masked int64. Multipliers use signed 32-bit representatives (-2048144789, -1028477387), so int64 products do not overflow. Reference source inspected: https://github.com/aappleby/smhasher/blob/07bb4de10a63e8cc2e1724865454eba635742383/src/MurmurHash3.cpp (fmix32).

First row token and current BOS (32759) use current ID in both heads. (BOS,next token) is valid. Rows/sessions are independent. Previous-document changes cannot affect BOS lookup; stock attention can still see the previous document. Cached inference carries a device int64 predecessor per row, uses pre-update lengths to select fallback and updates predecessor in place before sampled-token replacement. Full prefill chunks, eager partial tails, decode and generator reuse share that state.

Controlled recipe: seed 1337, context 2048, logical microbatch20 x accumulation4, same source order, mixture, optimizer and WSD schedule, fixed tokenizer/validation, no pretrained weights. Opt-in experiment runs enforce the exact token and validation/batch protocol and a completed nonprogressive corpus. Per-run exposure lower bounds and replay are retained separately.

## 6. Success criteria and stop gates
- CPU implementation checks: deterministic hash, literal collisions, lookup boundaries, no future dependence, gradients, CPU counts/grouping, split initialization, serialization, optimizer restore, incompatible-mode rejection, full/cached frontiers, partial prefill and session reset.
- Runtime pilot: additionally verify real CUDA hash, eager/compiled/cache/graph paths on an exclusively allocated authorized GPU, finite updates, unchanged geometry, VRAM and matched throughput. Stop on OOM, nonfinite gradients/loss, mismatch or required recipe change.
- Full-run readiness: valid same-corpus stock control or an explicit budget covering stock, split and hybrid; matched throughput and disk capacity; no unresolved correctness failures. No such budget is currently approved.
- Frozen CE: first 128x2048 targets, unchanged alignment/normalization, every 250 updates and final exact budget. Four benchmarks without --limit: HellaSwag acc_norm, PIQA acc, ARC-Easy acc, ARC-Challenge acc_norm; preserve both raw and normalized results when returned.

## 7. Execution procedure and permissions
Authorized: isolated branch, necessary source/test/tool changes, CPU checks/diagnostics and local commits. The user later authorized only the prepared CUDA correctness test on the existing Vast.ai instance (instance 64575398); this does not authorize training, a pilot, benchmarks, provisioning, or any increase in the experiment budget. Execution is deferred until the user confirms the clamp job has finished and supplies the promised current resource/disk status and limits. No start, provider, or GPU command has been issued for this test. Push/merge/cherry-pick and frozen asset/lockfile/instruction edits remain forbidden. Synthetic existing unit tests exercise tiny CPU fixtures; no training CLI was launched. The only train.py invocation was --validate-data-only.

Ruling: continue with the primary agent after the user's completion instruction resolved the orchestration stall; no substitute worker model was spawned. No independent-agent review is claimed.

Windows CPU commands use the already installed interpreter (python3 is a nonfunctional Store alias):
```powershell
$py = 'C:/Users/adila/Downloads/Master Degree Data Science/FDS/final_project/.venv/Scripts/python.exe'
$env:CUDA_VISIBLE_DEVICES = ''
$env:PYTHONUTF8 = '1'
$env:PATH = 'C:\Program Files\Git\bin;' + $env:PATH
& $py -X utf8 scripts/check_starter.py
& $py -X utf8 scripts/verify_artifacts.py --checkpoints none
& $py -X utf8 -m unittest discover -s tests -v
& $py -X utf8 train.py --data-dir 'C:/Users/adila/Downloads/Master Degree Data Science/FDS/final_project/data/ultrafineweb_3b' --validate-data-only
```

Future Linux commands below are parser/launcher-verified specifications, NOT training authorization. Require prepared, hash-matched data, exclusive GPU allocation, an approved pilot stop/budget, and fresh directories before running:
```bash
# Substitute ARM with stock, split or bigram; use identical full schedules.
EXPERIMENT_ID=track-a-bigram-ple PLE_MODE=ARM OUT_DIR=runs/track_a_ARM_s1337 DATA_DIR=/verified/corpus GPU_ID=0 STOP_AFTER_UPDATES=250 bash scripts/train.sh
# Resume only the same arm/experiment/corpus/recipe. Never edit fingerprints.
EXPERIMENT_ID=track-a-bigram-ple PLE_MODE=ARM OUT_DIR=runs/track_a_ARM_s1337 DATA_DIR=/verified/corpus GPU_ID=0 bash scripts/train.sh --resume runs/track_a_ARM_s1337/latest.pt
```
The stop preserves the full schedule. Removing the stop starts/resumes the full run and requires its separate approved resources. The launcher retains locks, overwrite checks, mandatory references, CPU validation before GPU access and existing job waiting. Direct trainer entry retains fresh-output checks; use the standard launcher for its lock.

Offline CPU diagnostics (fresh output directory, no validation input):
```bash
python scripts/bigram_diagnostics.py --tokens /verified/corpus/stage1_l2.bin /verified/corpus/decay_l2.bin /verified/corpus/decay_l3_qa.bin /verified/corpus/decay_l3_style.bin --max-rows 1024 --out-dir /fresh/diagnostics
# --max-rows 0 selects every complete canonical row; first approve CPU/disk capacity.
python scripts/analyze_bigram.py runs/track_a_bigram_s1337 --out-dir /fresh/analysis
# Optionally associate independently generated evaluator JSON reports:
python scripts/analyze_bigram.py runs/track_a_bigram_s1337 --out-dir /fresh/analysis-with-eval --evaluation /reports/validation.json /reports/benchmarks.json
```
Existing evaluation/generation parsers reconstruct config from checkpoints; no architecture adapter changes scoring. evaluate_loss supports --device cpu --dtype fp32; the benchmark/generation commands remain those in docs/SETUP.md. GPU runs and real benchmark datasets were not executed here.

For the separately authorized CUDA correctness check, first verify that the clamp job is finished, the instance is available exclusively, free disk is sufficient for a fresh source/test snapshot and logs, and the current resource limit is acceptable. Re-read instance status/rate and SSH endpoint; confirm GPU/process health, software, corpus hashes and free disk without touching the old clamp run directories. Use a newly verified empty directory such as `/workspace/miniple-bigram-cuda-20261207` and capture the output outside Git. Run only the existing focused test module with `CUDA_VISIBLE_DEVICES=0 MINIPLE_TEST_CUDA=1 .venv/bin/python -m unittest discover -s tests -p test_bigram_ple.py -v`. This exercises the 100,000-key CUDA hash comparison plus real CUDA eager, compiled decode, CUDA Graph, chunked prefill and generator-reuse parity tests alongside the module's CPU tests. It does not invoke train.py, evaluate quality, or measure training throughput. Preserve the log and exact environment/source SHA, then stop (do not destroy) the instance. Do not execute until the stated preconditions are confirmed.

## 8. Execution log
Raw CPU outputs and SQLite/prefix reports are outside Git under C:/Users/adila/AppData/Local/Temp/miniple-bigram-evidence-20261207. Retain them: Temp is not durable storage.
- Initially python3 failed (Store alias); installed Python was reused without installation/lock changes.
- Initial starter failed on cp1252, then system WSL Bash. Starter now reads UTF-8, resolves Bash explicitly and runs Windows-safe inert launcher fixtures using installed Git Bash. No global setting changed; all original launcher checks remain, plus three-arm forwarding checks.
- Initial full suite had memmap cleanup and symlink errors. Test fixture now releases its read-only memmap before Windows cleanup; its numerical assertions remain. Symlink privilege test is unchanged and still errors with WinError 1314.
- Baseline/variant test cycle, CPU model instantiation/counting, trusted in-memory checkpoint/optimizer roundtrip, mock launcher checks and train-only prefix census executed. No training process or GPU job started.

## 9. Results
- Starter: PASS. Frozen bundled artifacts (--checkpoints none): PASS. Prepared data --validate-data-only: PASS.
- All Bigram CPU-specific tests pass; CUDA tests are explicitly skipped. Full suite has one explained pre-existing environment error: test_paths_and_record_checks_apply_even_to_unselected_entries cannot create a symlink because Windows lacks the privilege. It was not skipped or weakened.
- Full CPU instances of all arms have 146,496,016 trainable/total parameters and identical optimizer group counts, as above.
- Prefix: first 1024 canonical 2048-token rows in each of four train files; 4096 rows, 8,388,608 input positions, 8,373,348 valid pair exposures, 15,260 fallbacks, 1,936,175 distinct valid pairs. Both heads occupy all 32768 buckets. Combined pair/fallback distinct-load P50/P95/max: head A 59/72/93; head B 59/72/89. Exact for these declared rows, not a full-corpus estimate with random-sampling guarantees. Initial census took 42.07 seconds including full source-file hashing on this CPU; this is not GPU throughput or training overhead.
- No CE, benchmark quality, GPU timing, pilot loss or speedup measured. No negative training result was discarded because no run was started.
- The user supplied a handoff for stopped Vast.ai instance 64575398: 1x RTX 3090, previously observed GPU price $0.2344/hour while running, and storage charges continue while stopped. These are historical user-provided facts, not a current quote or verified status. The clamp corpus hashes/environment in that handoff are for the existing clamp work and are not assumed to define the Bigram experiment. Await the user's completion notice, current resource/disk status, and explicit limits before the authorized correctness check.

## 10. Analysis and logging
Provenance is opt-in via --experiment-id and enabled identically for all three planned arms. A new manifest per process segment stores branch/commit/diff and code-file hashes (including untracked new code), command, timezone timestamp, complete args/config/schedule, seed, source/tokenizer/validation hashes, data metadata/provenance, parameter groups, Python/packages/CUDA/driver/GPU identity and precision/compiler/thread/cache settings. The cache's actual cold/warm status requires an explicit ledger observation; it is not guessed.

metrics.jsonl retains start/resume segments, arm/experiment identity, nominal and segment tokens, stages, candidate-aware loss names/ranges, per-group LR, preclip norm, Muon diagnostics, scaler/overflow, update time and first-update lazy-compile inclusion, throughput, memory peaks, checkpoint SHA/step/tokens, validation CE, checkpoint/evaluation/logging costs, pauses/completion and normal CLI exceptions/interrupts. SIGKILL/power loss cannot emit a final event. Compile cost is bundled in the marked first update, not independently measured. Update timing is process-host time at synchronized log points; no GPU timing claim is made here.

Collision diagnostics run offline only, so no per-microbatch collision overhead is hidden. SQLite aggregates distinct pair types on disk with bounded chunk/RAM use. It records denominators, both head loads, weighted collisions, joint-head coincidences, fallback occupancy, pure valid-pair statistics, file hashes, row scope, sample/full status and elapsed time. Full-corpus census was not executed: up to 2^30 pair keys and disk aggregation/sort costs exceed the bounded preparation evidenced here. This leaves corpus-wide collision behavior pending. Canonical row-grid statistics do not equal sampled/resumed training exposures.

The analyzer exports all segment curves to CSV and separate PNG/SVG plots through the existing plotter. It retains restart/replay points and computes conservative observed exposure/replay lower bounds. Partial malformed JSONL lines are listed rather than silently certified. Compatible result.json keeps unverified final CE null and accepts evaluator evidence only with matching checkpoint hash, step and token events and frozen CE invariants. Raw/normalized benchmark keys are preserved. Logs and raw checkpoints are not committed.

Every scheduled validation retains a full checkpoint for reproducibility. This materially increases future disk and write cost: FP32 parameters plus Muon momentum plus two AdamW moments alone are about 1.41 GB per full-state snapshot, excluding RNG/loader/serialization overhead. About 74 scheduled validation snapshots imply over 100 GB per arm, plus recovery/milestone/final checkpoints. Disk capacity/retention must be approved before full runs; no such files were produced here.

## 11. Conclusion
CPU readiness checks and Bigram CPU correctness tests pass. The full 49-test suite passed 46 tests on Windows, skipped the two opt-in CUDA tests and encountered the Windows symlink privilege error; the unchanged artifact-verifier module, including that symlink protection, then passed all three tests under Ubuntu WSL. The full suite was not run as one command under Linux because WSL has no PyTorch. No unexplained CPU correctness failures remain. Real CUDA/FlashAttention, compilation and graph replay remain unverified. No empirical model-quality claim is supported.

## 12. Recommendation
- Technically ready for a pilot: CONDITIONAL on passing the prepared CUDA runtime checks on an authorized exclusive allocation. The user authorized only that correctness check on the existing stopped instance; execution awaits confirmation that the clamp job has finished and current resource/disk status and limits. This does not authorize a training pilot.
- Ready for full runs: NO. Matched throughput/VRAM, approved run/retention budget and accepted stock control are absent.
- Cost/provider approved: NO. No quote, provider choice, credits, rental or cost approval exists.
- Rental decision: CONDITIONAL, not an instruction to rent. GPU-hours/cost: not estimable with current matched evidence.

A clamp stock control can be reused only after proving commit plus exact source diff, byte-identical corpus/tokenizer/validation, seed, full config, optimizer/schedule, data order and geometry, exposure accounting, scoring and matched environment/instrumentation, with checkpoint SHA and all restart/replay costs. No clamp control has been accepted for reuse.

## 13. Integration proposal
None authorized. Retain this branch/worktree, do not push, merge, cherry-pick or integrate. The user's continuation authorizes completion of local preparation only.

## 14. Evidence and artifacts
- This record is authoritative. PROPOSAL.md and REPORT.md apply the repository templates; result.json is a compatible preparation-status result with training/evaluation fields unmeasured.
- External evidence directory contains parameters.jsonl, starter.log, artifacts.log, data-preflight.log, unittest logs, collisions logs and train-prefix*/collisions.json plus SQLite counts. Sanitized sample totals and source-file hashes are recorded in REPORT.md.
- Final delivery records exact local commits, full-suite count and final source checks. baselines/, uv.lock and repository instructions remain unchanged. Primary checkout and base ref must remain at their initial state.
- Review: primary-agent self-review and simplification checks; no independent reviewer or worker review was performed. Fixed findings include explicit SQLite close on Windows, real serialized optimizer roundtrip (avoids shared live state in the test), exposure accounting across checkpoint-only frontiers, memory peak capture before reset and mixed-candidate loss-window labels. No generic diagnostics framework, periodic collision hooks, new dependencies or speculative hash options were added.


### Final delivery verification
Implementation/test commit: b7e4ba9502951c97445147326961be6db35051a5. Bigram-specific suite: 13 CPU passed, 2 explicit CUDA skips. Full Windows suite: 49 tests, 46 passed, 2 CUDA skips and 1 WinError 1314. Then Ubuntu WSL ran all 3 artifact-verifier tests, including the symlink escape test, successfully; starter and frozen artifact checks also pass in WSL. Bigram-specific CPU suite: 13 passed, 2 CUDA skips under Windows PyTorch. Combined, every CPU test passes across these environments; the 49-test suite was not run as one command in WSL because that distro lacks PyTorch. No unexplained or failing Bigram CPU correctness test remains. git diff --check passed; baselines/, uv.lock and AGENTS.md have no diff against the base. No independent-agent review is claimed. Final documentation commit is discoverable in git log; source revision is fixed above.

### Concurrent activity observed at final Git inspection
The primary checkout remains clean at the unchanged base SHA. Outside this task, the final worktree inventory now also contains madilardi/dev_cooldown-1-sqrt at C:/Users/adila/AppData/Local/Temp/miniple-cooldown-1-sqrt, based at 01d09ab612d637fa39cc48d17b1344519b886582. The existing clamp worktree HEAD is now c62b9010eec53903e73cf1921dd4805f2681d6d0 rather than its initial 3f086a642a941c7a5bf896a67082886b1cc4eccb. This agent issued no write, commit, switch or integration command in either worktree. These observations are concurrent external activity, not changes made by Bigram preparation; they were preserved without intervention.

