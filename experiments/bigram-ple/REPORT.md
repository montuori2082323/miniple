# Bigram PLE preparation report

## Question and claim
Track A, random initialization. Does replacing half the static layer-2 unigram memory with two salted pair lookups improve equal-token frozen CE against stock and a split-layout unigram control? No training-quality evidence is available. CPU implementation and diagnostics have been prepared with the environment limitations recorded below.

## Method
See the authoritative EXPERIMENT.md for treatment, fixed seed/budget/geometry, scalar hash arithmetic, boundary semantics, cache state, optimizer/resume protections, provenance, sample definitions and future gates. All three full CPU models have 146,496,016 parameters: Muon 87,736,320; AdamW 58,759,696. No auxiliary parameters or inherited pretraining budget.

## Reproduction
Use commands and permissions in EXPERIMENT.md. No GPU/training command has been executed. CPU evidence is outside Git in C:/Users/adila/AppData/Local/Temp/miniple-bigram-evidence-20261207. Python: 3.12.4; PyTorch: 2.8.0+cu128; host: Windows-11-10.0.26300-SP0. The primary installed environment was reused, without installation or lock changes.

## Results
| Arm | Total/trainable | Actual training targets | Frozen CE | GPU-hours |
| --- | ---: | ---: | --- | ---: |
| stock | 146,496,016 | 0 | not measured | 0 |
| split | 146,496,016 | 0 | not measured | 0 |
| bigram | 146,496,016 | 0 | not measured | 0 |

No benchmark or training run occurred. Synthetic CPU unit fixtures are correctness evidence, not learning experiments or measured training scores.

The final deterministic train-only prefix census scanned 4096 canonical rows / 8,388,608 input positions, 8373348 valid pair exposures, 15260 boundary fallbacks and 1936175 distinct valid pairs. Both heads occupy all 32768 buckets. Joint collisions between distinct valid pairs: 1750. Exact for declared prefixes, not whole corpus and not a random sample. Final census elapsed 42.223 CPU seconds including hashing; SQLite file size 35729408 bytes. These measurements do not estimate GPU-hours or training throughput.

| Train file | SHA256 (entire file) |
| --- | --- |
| stage1_l2.bin | `9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454` |
| decay_l2.bin | `138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007` |
| decay_l3_qa.bin | `1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c` |
| decay_l3_style.bin | `4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de` |

Frozen validation/tokenizer hashes are independently verified by the bundled manifest and data preflight. The prefix report includes source identity, denominators, head loads, weighted collisions, pure-pair and fallback-inclusive statistics. Raw SQLite and JSON outputs stay outside Git.

## Interpretation
CPU tests cover unsigned hash semantics and literal collisions; seeded layout equivalence; channel reassembly; full parameter/group counts; finite gradients; causal future perturbation; BOS/row boundaries; trusted model/optimizer serialization; incompatible-mode rejection; dense/cache logits via an independent CPU attention oracle; partial prefill, generator reuse and CPU eager-backend compilation of lookup. This does not certify the actual FlashAttention kernel or CUDA graph replay. Two opt-in GPU tests are prepared and skipped.

Starter and frozen verification pass. The full Windows suite had one environment error because its symlink test lacked privilege (WinError 1314). The entire test_verify_artifacts.py module was rerun under active Ubuntu WSL; all three tests, including the symlink escape protection, pass. This closes the platform-specific check without changing the test. The complete 49-test suite was not rerun as one command under Linux because WSL has no PyTorch installation; its 13 Bigram CPU tests passed under the installed Windows PyTorch environment. No guard was bypassed, symlink test weakened or dependency installed. Initial memmap fixture cleanup was corrected by releasing its loader before Windows cleanup.

## Cost and limitations
Rental verdict: CONDITIONAL. CPU checks pass across Windows and Ubuntu WSL; the full suite was not run as one command under Linux because WSL lacks PyTorch. The two real CUDA tests remain pending. The user authorized only those correctness tests on existing stopped Vast.ai instance 64575398; execution awaits confirmation that the clamp job has finished and current resource/disk status and limits. This is not authorization for training or a pilot. Full-run readiness: NO. Cost/provider approval for training: NO. GPU-hours and money: not estimable with current matched evidence. No valid matched stock/clamp control was accepted. Full-corpus collisions, GPU throughput/VRAM, compile/graph correctness and quality remain pending. Scheduled checkpoint retention can exceed 100 GB per arm; capacity and full-run budget require an explicit later decision.

## Artifact index and references
EXPERIMENT.md is authoritative; PROPOSAL.md preregisters the comparison; result.json is a compatible preparation record with null unmeasured metrics. Raw evidence path above is temporary and must be retained elsewhere before deleting Temp. MurmurHash3 fmix32 source inspected at 07bb4de10a63e8cc2e1724865454eba635742383; no paper quality/speed claims were used. No push or integration.


### Final delivery verification
Implementation/test commit: b7e4ba9502951c97445147326961be6db35051a5. Bigram-specific suite: 13 CPU passed, 2 explicit CUDA skips. Full Windows suite: 49 tests, 46 passed, 2 CUDA skips and 1 WinError 1314. Then Ubuntu WSL ran all 3 artifact-verifier tests, including the symlink escape test, successfully; starter and frozen artifact checks also pass in WSL. Bigram-specific CPU suite: 13 passed, 2 CUDA skips under Windows PyTorch. Combined, every CPU test passes across these environments; the 49-test suite was not run as one command in WSL because that distro lacks PyTorch. No unexplained or failing Bigram CPU correctness test remains. git diff --check passed; baselines/, uv.lock and AGENTS.md have no diff against the base. No independent-agent review is claimed. Final documentation commit is discoverable in git log; source revision is fixed above.
