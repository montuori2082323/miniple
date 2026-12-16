#!/usr/bin/env bash
# Tested on Linux x86_64, Python 3.12, and RTX 3090.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
uv sync
.venv/bin/python -c 'import torch,flash_attn; from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss; assert torch.cuda.is_available(); print(torch.__version__, flash_attn.__version__, torch.cuda.get_device_name(0))'
