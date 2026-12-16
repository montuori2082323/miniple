"""Opt-in experiment provenance; called outside the timed update loop."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import uuid

import torch

from validation_reference import sha256_file


def source_identity(root: Path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], timeout=15)
    files = sorted({*root.glob("*.py"), *(root / "scripts").glob("*.py"),
                    *(root / "tests").glob("*.py"), root / "pyproject.toml",
                    *(root / "scripts").glob("*.sh"), root / "uv.lock"})
    hashes = {p.relative_to(root).as_posix(): sha256_file(p) for p in files}
    return {"branch": git("branch", "--show-current").decode().strip(),
            "commit": git("rev-parse", "HEAD").decode().strip(),
            "diff_sha256": hashlib.sha256(git("diff", "HEAD", "--binary")).hexdigest(),
            "files": hashes,
            "code_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}


def write_manifest(args, model, optimizer, meta, schedule, device):
    started = time.perf_counter()
    root = Path(__file__).resolve().parent
    packages = {}
    for name in ("torch", "numpy", "flash-attn", "liger-kernel", "datasets", "lm_eval", "tokenizers"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpu = None
    if device.type == "cuda":
        gpu = {"name": torch.cuda.get_device_name(device),
               "properties": str(torch.cuda.get_device_properties(device))}
        try:
            gpu["driver_uuid_power_clocks"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=uuid,driver_version,power.limit,clocks.max.sm",
                 "--format=csv,noheader"], timeout=10).decode().strip()
        except (OSError, subprocess.SubprocessError) as error:
            gpu["query_error"] = type(error).__name__
    segment = uuid.uuid4().hex
    manifest = {
        "schema_version": 1, "experiment_id": args.experiment_id, "arm": model.cfg.ple_mode,
        "segment_id": segment, "timestamp": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv, "source": source_identity(root),
        "args": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
        "data_provenance": meta, "data_sha256": {
            name: sha256_file(args.data_dir / name)
            for name in (*meta["files"], "tokenizer.json", "metadata.json")},
        "model_config": vars(model.cfg), "schedule": schedule,
        "parameters": {"total": model.num_parameters(), "trainable": model.num_parameters(),
                       "groups": [{"kind": g["kind"], "count": sum(p.numel() for p in g["params"]),
                                   "names": g["param_names"]} for g in optimizer.param_groups]},
        "environment": {"python": sys.version, "platform": platform.platform(), "packages": packages,
                        "cuda_runtime": torch.version.cuda, "gpu": gpu, "device": str(device),
                        "threads": torch.get_num_threads(),
                        "tf32": torch.backends.cuda.matmul.allow_tf32,
                        "matmul_precision": torch.get_float32_matmul_precision()},
        "compile_cache_policy": "Record TORCHINDUCTOR_CACHE_DIR and cold/warm status in the run ledger; not inferred",
        "resume_sha256": sha256_file(args.resume) if args.resume else None,
        "provenance_seconds": time.perf_counter() - started,
    }
    import os
    manifest["environment"]["flags"] = {key: os.environ.get(key) for key in (
        "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS", "TORCHINDUCTOR_CACHE_DIR")}
    path = args.out_dir / f"manifest-{segment}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
    return {"segment_id": segment, "manifest": str(path), "manifest_sha256": sha256_file(path),
            "experiment_id": args.experiment_id, "arm": model.cfg.ple_mode,
            "provenance_seconds": manifest["provenance_seconds"]}
