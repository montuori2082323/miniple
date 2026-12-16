"""Measure MiniPLE FFN activations on fixed rows of a packed uint16 token file."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import MiniPLE, MiniPLEConfig
from train import autocast_context, choose_dtype


def activation_stats(activation: torch.Tensor) -> dict:
    values = activation.flatten().float()
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite FFN activation")
    return {
        "p99_9": values.kthvalue(math.ceil(0.999 * values.numel())).values.item(),
        "maximum": values.max().item(),
        "above_15": (values > 15).sum().item(),
        "above_50": (values > 50).sum().item(),
        "sum_squares": torch.linalg.vector_norm(values, dtype=torch.float64).item() ** 2,
        "removed_sum_squares": torch.linalg.vector_norm(
            (values - 50).clamp_min_(0), dtype=torch.float64).item() ** 2,
    }


@torch.inference_mode()
def probe_ffn(model: MiniPLE, sequences: list[torch.Tensor], device: torch.device, dtype: torch.dtype) -> list[dict]:
    """Summarize one panel, with an exact nearest-rank p99.9 for each sequence."""
    positive_counts = [torch.zeros(model.cfg.d_ff, dtype=torch.int64, device=device) for _ in model.blocks]
    records = [[] for _ in model.blocks]
    fc2_impacts = [[] for _ in model.blocks]
    raw_activations = [None for _ in model.blocks]

    def count_positive(_module, _args, preactivation, layer):
        if not torch.isfinite(preactivation).all():
            raise ValueError(f"Non-finite preactivation in FFN layer {layer + 1}")
        positive_counts[layer].add_((preactivation > 0).sum(dim=(0, 1)))
        activation = F.relu(preactivation).square()
        records[layer].append(activation_stats(activation))
        raw_activations[layer] = activation

    def measure_fc2(module, _args, _output, layer):
        activation = raw_activations[layer]
        unclipped = F.linear(activation, module.weight, module.bias).float()
        clipped = F.linear(activation.clamp_max(50), module.weight, module.bias).float()
        fc2_impacts[layer].append((
            torch.linalg.vector_norm(unclipped, dtype=torch.float64).item() ** 2,
            torch.linalg.vector_norm(clipped - unclipped, dtype=torch.float64).item() ** 2,
        ))

    was_training = model.training
    model.eval()
    handles = []
    try:
        for i, block in enumerate(model.blocks):
            handles.append(block.mlp.fc1.register_forward_hook(
                lambda module, args, output, layer=i: count_positive(module, args, output, layer)))
            handles.append(block.mlp.fc2.register_forward_hook(
                lambda module, args, output, layer=i: measure_fc2(module, args, output, layer)))
        for sequence in sequences:
            with autocast_context(device, dtype):
                model._decoder(sequence.to(device))
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    positions = sum(sequence.numel() for sequence in sequences)
    total = positions * model.cfg.d_ff
    layers = []
    for i, (counts, stats, impacts) in enumerate(zip(positive_counts, records, fc2_impacts), start=1):
        sum_squares = sum(row["sum_squares"] for row in stats)
        removed = sum(row["removed_sum_squares"] for row in stats)
        fc2_base, fc2_delta = zip(*impacts)
        base_sum = sum(fc2_base)
        delta_sum = sum(fc2_delta)
        layers.append({
            "layer": i,
            "positions": positions,
            "positive_counts": counts.tolist(),
            "fraction_positive_preactivation": counts.sum().item() / total,
            "p99_9_by_sequence": [row["p99_9"] for row in stats],
            "maximum": max(row["maximum"] for row in stats),
            "fraction_above_15": sum(row["above_15"] for row in stats) / total,
            "fraction_above_50": sum(row["above_50"] for row in stats) / total,
            "clip_50_relative_l2": math.sqrt(removed / sum_squares) if sum_squares else None,
            "fc2_base_rms": math.sqrt(base_sum / (positions * model.cfg.d_model)),
            "fc2_clip_50_delta_rms": math.sqrt(delta_sum / (positions * model.cfg.d_model)),
            "fc2_clip_50_relative_l2": math.sqrt(delta_sum / base_sum) if base_sum else None,
        })
    return layers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=Path, required=True, help="Packed little-endian uint16 token file")
    parser.add_argument("--rows", type=int, nargs="+", action="append", required=True,
                        help="Zero-based context rows. Repeat to report separate panels.")
    parser.add_argument("--checkpoint", type=Path,
                        help="Full instructor/self-produced checkpoint. Only load trusted files.")
    parser.add_argument("--seed", type=int, default=1337, help="Seed for scratch initialization")
    parser.add_argument("--relu2-variant", choices=("stock", "cap50"), default=None,
                        help="Variant for an initialization probe; checkpoint probes use saved config")
    parser.add_argument("--device", type=torch.device, default=torch.device("cpu"), help="cpu or cuda[:index]")
    parser.add_argument("--dtype", choices=["auto", "fp32", "bf16"], default="auto")
    parser.add_argument("--out", type=Path, required=True, help="New JSON report path")
    args = parser.parse_args()
    device = args.device
    if device.type not in {"cpu", "cuda"}:
        parser.error("--device must be cpu or cuda[:index]")
    if device.type == "cpu" and args.dtype == "bf16":
        parser.error("CPU probe supports --dtype auto or fp32")
    if device.type == "cuda" and args.dtype == "fp32":
        parser.error("CUDA probe uses FlashAttention and supports --dtype auto or bf16")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    dtype = choose_dtype(args.dtype, device)
    rows = [row for panel in args.rows for row in panel]
    if min(rows) < 0 or len(set(rows)) != len(rows):
        parser.error("--rows must be non-negative and distinct across panels")
    if args.out.exists():
        parser.error(f"Report already exists: {args.out}")

    torch.manual_seed(args.seed)
    state = None
    report = {"checkpoint": None, "checkpoint_sha256": None,
              "seed": args.seed, "completed_updates": 0}
    if args.checkpoint is None:
        cfg = MiniPLEConfig(relu2_variant=args.relu2_variant or "stock")
    else:
        with args.checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            state = torch.load(stream, map_location="cpu", weights_only=False)
        cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
        if args.relu2_variant is not None and args.relu2_variant != cfg.relu2_variant:
            parser.error("--relu2-variant must match the checkpoint model config")
        report.update(checkpoint=str(args.checkpoint), checkpoint_sha256=digest,
                      seed=state.get("args", {}).get("seed"), completed_updates=int(state["step"]) + 1)
    row_bytes = cfg.max_seq_len * 2
    size = args.tokens.stat().st_size
    if size % 2 or (max(rows) + 1) * row_bytes > size:
        parser.error("--tokens must contain complete uint16 tokens and every requested context row")
    cfg.attn_backend = "sdpa" if device.type == "cpu" else "flash"
    model = MiniPLE(cfg)
    if state is not None:
        model.load_state_dict(state["model"], strict=True)
    del state
    model.to(device).eval()

    panels = []
    with args.tokens.open("rb") as stream:
        for panel in args.rows:
            digest = hashlib.sha256()
            sequences = []
            for row in panel:
                stream.seek(row * row_bytes)
                data = stream.read(row_bytes)
                if len(data) != row_bytes:
                    raise ValueError(f"Incomplete context row {row}")
                digest.update(data)
                ids = np.frombuffer(data, dtype="<u2").astype(np.int64)
                if ids.max() >= cfg.vocab_size:
                    raise ValueError(f"Token ID outside the model vocabulary in row {row}")
                sequences.append(torch.from_numpy(ids).unsqueeze(0))
            panels.append({"rows": panel, "token_sha256": digest.hexdigest(),
                           "layers": probe_ffn(model, sequences, device, dtype)})

    report.update(run_id=args.checkpoint.parent.name if args.checkpoint else f"init_seed_{args.seed}",
                  model_config=asdict(cfg), relu2_variant=cfg.relu2_variant,
                  tokens=str(args.tokens), sequence_length=cfg.max_seq_len, device=str(device),
                  dtype=str(dtype), attention_backend=cfg.attn_backend, torch_version=torch.__version__,
                  python_version=platform.python_version(), numpy_version=np.__version__,
                  cuda_version=torch.version.cuda, parameters=model.num_parameters(), panels=panels)
    identity = {key: report[key] for key in (
        "checkpoint_sha256", "seed", "completed_updates", "model_config", "device", "dtype",
        "attention_backend", "panels")}
    report["diagnostic_id"] = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload = json.dumps(report, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(f"Saved FFN statistics for {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
