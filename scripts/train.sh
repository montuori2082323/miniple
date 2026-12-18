#!/usr/bin/env bash
# Default 3B-token single-GPU recipe. Use STOP_AFTER_UPDATES to pause, --resume PATH to continue.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
out_dir="${OUT_DIR:-runs/baseline_3b}"
data_dir="${DATA_DIR:-data/ultrafineweb_3b}"
gpu_id="${GPU_ID:-0}"
stage1_tokens="${STAGE1_TOKENS:-2100000000}"
decay_tokens="${DECAY_TOKENS:-900000000}"
mix_start_tokens="${MIX_START_TOKENS:-1500000000}"
warmup_tokens="${WARMUP_TOKENS:-10000000}"
# Cooldown LR shape exponent: 1.0 = linear baseline, 0.5 = 1-sqrt, 2.0 = 1-frac^2
cooldown_power="${COOLDOWN_POWER:-1.0}"
# Peak learning rates: AdamW group (embeddings, norms) and Muon group (hidden matrices).
# Defaults are the course recipe; scale both together to keep their 4/3 ratio.
lr="${LR:-6e-4}"
muon_lr="${MUON_LR:-8e-4}"
relu2_variant="${RELU2_VARIANT:-}"
# Attention layout: one L (local) or G (global) per layer, and the local window in tokens.
# Empty means the course model (GGLLLGLLLGLLLGLLLG, 256).
attention_args=()
if [[ -n "${ATTENTION_PATTERN:-}" ]]; then
  if [[ ! "$ATTENTION_PATTERN" =~ ^[LG]+$ ]]; then
    echo "ATTENTION_PATTERN must contain only L and G" >&2
    exit 2
  fi
  attention_args+=(--attention-pattern "$ATTENTION_PATTERN")
fi
if [[ -n "${LOCAL_WINDOW:-}" ]]; then
  if [[ ! "$LOCAL_WINDOW" =~ ^[1-9][0-9]*$ ]]; then
    echo "LOCAL_WINDOW must be a positive integer" >&2
    exit 2
  fi
  attention_args+=(--local-window "$LOCAL_WINDOW")
fi
# Width split between per-layer embeddings and FFN (empty means the course model: 64, 3072).
for var in PLE_DIM D_FF; do
  value="${!var:-}"
  [[ -z "$value" ]] && continue
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "$var must be a positive integer" >&2
    exit 2
  fi
  flag="--$(tr 'A-Z_' 'a-z-' <<<"$var")"
  attention_args+=("$flag" "$value")
done
stop_args=()
relu2_args=()
experiment_args=()
if [[ -n "${EXPERIMENT_ID:-}" ]]; then
  experiment_args=(--experiment-id "$EXPERIMENT_ID" --ple-mode "${PLE_MODE:-stock}")
elif [[ "${PLE_MODE:-stock}" != stock ]]; then
  echo "PLE_MODE split/bigram requires EXPERIMENT_ID" >&2
  exit 2
fi
end_status=complete
if [[ -n "$relu2_variant" ]]; then
  if [[ "$relu2_variant" != stock && "$relu2_variant" != cap50 ]]; then
    echo "RELU2_VARIANT must be stock or cap50" >&2
    exit 2
  fi
  relu2_args=(--relu2-variant "$relu2_variant")
fi
if [[ -n "${STOP_AFTER_UPDATES:-}" ]]; then
  if [[ ! "$STOP_AFTER_UPDATES" =~ ^0*[1-9][0-9]*$ ]]; then
    echo "STOP_AFTER_UPDATES must be a positive integer" >&2
    exit 2
  fi
  stop_args=(--stop-after-updates "$STOP_AFTER_UPDATES")
  end_status=paused
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export PYTHONUNBUFFERED=1

mkdir -p "$out_dir"
exec 9>"$out_dir/job.lock"
flock -n 9 || { echo "A job already owns $out_dir" >&2; exit 1; }
resume=0
if (( $# > 0 )); then
  if (( $# == 2 )) && [[ "$1" == --resume ]]; then
    resume=1
    [[ -f "$2" ]] || { echo "Checkpoint not found: $2" >&2; exit 1; }
  elif (( $# == 1 )) && [[ "$1" == --resume=* ]]; then
    resume=1
    [[ -f "${1#--resume=}" ]] || { echo "Checkpoint not found: ${1#--resume=}" >&2; exit 1; }
  else
    echo "Usage: GPU_ID=0 OUT_DIR=runs/my_run bash scripts/train.sh [--resume CHECKPOINT]" >&2
    exit 2
  fi
fi
if (( ! resume )) && [[ -e "$out_dir/metrics.jsonl" || -e "$out_dir/latest.pt" ]]; then
  echo "Output directory already contains training. Use OUT_DIR for a fresh run or --resume PATH." >&2
  exit 1
fi
trap 'code=$?; if (( code != 0 )); then printf "failed (exit %s)\n" "$code" >"$out_dir/status"; fi' EXIT

for reference in baselines/validation/val_l2.bin baselines/validation/tokenizer.json; do
  [[ -f "$reference" ]] || { echo "Missing frozen course reference: $reference" >&2; exit 1; }
done
if [[ ! -f "$data_dir/metadata.json" ]]; then
  printf '%s\n' preparing_data >"$out_dir/status"
  prepare_args=(--out-dir "$data_dir"
    --stage1-tokens "$stage1_tokens" --decay-tokens "$decay_tokens"
    --mix-start-tokens "$mix_start_tokens" --val-tokens 5000000
    --validation-reference baselines/validation/val_l2.bin
    --tokenizer-json baselines/validation/tokenizer.json)
  "$python_bin" -u prepare_data.py "${prepare_args[@]}" \
    2>&1 | tee -a "$out_dir/prepare.log"
fi
printf '%s\n' validating_data >"$out_dir/status"
CUDA_VISIBLE_DEVICES="" "$python_bin" -u train.py --data-dir "$data_dir" --validate-data-only \
  2>&1 | tee -a "$out_dir/prepare.log"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$gpu_id" --query-gpu=uuid --format=csv,noheader)"
printf '%s\n' waiting_for_gpu >"$out_dir/status"
while [[ -n "$(nvidia-smi -i "$gpu_id" --query-compute-apps=pid --format=csv,noheader)" ]]; do
  echo "$(date -Is) Waiting for GPU $gpu_id" >>"$out_dir/job.log"
  sleep 60
done
printf '%s\n' training >"$out_dir/status"
source_revision="${EXPERIMENT_SOURCE_REVISION:-}"
source_diff_sha256="${EXPERIMENT_SOURCE_DIFF_SHA256:-}"
if git rev-parse --verify HEAD >/dev/null 2>&1; then
  source_revision="$(git rev-parse HEAD)"
  source_diff_sha256="$(git diff --binary HEAD -- model.py train.py scripts/train.sh scripts/probe_ffn.py | sha256sum | cut -d' ' -f1)"
fi
source_revision="${source_revision:-unknown}"
source_diff_sha256="${source_diff_sha256:-unknown}"
gpu_info="$(nvidia-smi -i "$gpu_id" --query-gpu=name,uuid,driver_version --format=csv,noheader)"
printf '%s GPU %s\n' "$(date -Is)" "$gpu_info" >>"$out_dir/job.log"
export EXPERIMENT_SOURCE_REVISION="$source_revision"
export EXPERIMENT_SOURCE_DIFF_SHA256="$source_diff_sha256"
"$python_bin" -u train.py --data-dir "$data_dir" --out-dir "$out_dir" \
  --stage1-tokens "$stage1_tokens" --decay-tokens "$decay_tokens" \
  --mix-start-tokens "$mix_start_tokens" \
  --micro-batch 20 --grad-accum 4 --seq-len 2048 \
  --lr "$lr" --muon-lr "$muon_lr" --warmup-tokens "$warmup_tokens" \
  --cooldown-power "$cooldown_power" \
  --attn flash --loss-backend liger --dtype bf16 \
  --sampled-softmax pr360 --full-softmax-at-decay \
  --compile --compile-mode max-autotune-no-cudagraphs \
  --log-interval 10 --eval-interval 250 --eval-sequences 128 --save-interval 1000 --seed 1337 \
  "${relu2_args[@]}" "${attention_args[@]}" "${experiment_args[@]}" "${stop_args[@]}" "$@" 2>&1 | tee -a "$out_dir/train.log"
printf '%s\n' "$end_status" >"$out_dir/status"
