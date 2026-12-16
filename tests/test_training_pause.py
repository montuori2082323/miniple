from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train
import validation_reference
from model import MiniPLEConfig


class TinyConfig(MiniPLEConfig):
    def __init__(self, **config):
        defaults = dict(n_layers=1, d_model=8, d_ff=16, n_heads=2, n_kv_heads=1,
                        head_dim=4, local_window=4, attention_pattern="G", ple_dim=4)
        super().__init__(**(defaults | config))


class TrainingPauseTests(unittest.TestCase):
    def test_pause_validation_checkpoint_and_resume_match_continuous_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {
                "stage1_l2.bin": 33, "decay_l2.bin": 41, "decay_l3_qa.bin": 13,
                "decay_l3_style.bin": 13, "val_l2.bin": 9,
            }
            for i, (name, count) in enumerate(files.items()):
                np.arange(i * 100, i * 100 + count, dtype=np.uint16).tofile(root / name)
            tokenizer = b"fixture tokenizer"
            (root / "tokenizer.json").write_bytes(tokenizer)
            (root / "metadata.json").write_text(json.dumps({
                "format_version": 2,
                "vocab_size": 32768,
                "packing": {"split_documents_across_output_files": False},
                "tokenizer": {"sha256": hashlib.sha256(tokenizer).hexdigest()},
                "files": files,
                "mix_start_tokens": 32,
                "curriculum": {
                    "stable_l3_mix": dict(zip(
                        ("Ultra-FineWeb L2", "Ultra-FineWeb-L3 English QA Synthetic",
                         "Ultra-FineWeb-L3 English Multi-Style Synthetic"), (0.75, 0.125, 0.125))),
                    "decay_l3_mix": dict(zip(
                        ("Ultra-FineWeb L2", "Ultra-FineWeb-L3 English QA Synthetic",
                         "Ultra-FineWeb-L3 English Multi-Style Synthetic"), (0.5, 0.25, 0.25))),
                },
            }), encoding="utf-8")
            cli = ["train.py", "--data-dir", str(root), "--device", "cpu", "--dtype", "fp32",
                   "--attn", "sdpa", "--loss-backend", "chunked", "--micro-batch", "1",
                   "--grad-accum", "4", "--seq-len", "4", "--stage1-tokens", "64",
                   "--decay-tokens", "32", "--mix-start-tokens", "32", "--warmup-tokens", "32",
                   "--eval-interval", "2", "--eval-sequences", "2", "--save-interval", "0",
                   "--log-interval", "1"]

            def run(path, *options):
                with patch.object(sys, "argv", [*cli, "--out-dir", str(path), *options]), redirect_stdout(io.StringIO()):
                    train.main()

            def events(path):
                return [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]

            def read(path):
                return torch.load(path, map_location="cpu", weights_only=False)

            threads = torch.get_num_threads()
            torch.set_num_threads(1)
            self.addCleanup(torch.set_num_threads, threads)
            full = root / "continuous"
            split = root / "split"
            latest = split / "latest.pt"
            final_name = "final_l3_mix.pt"
            with (
                patch.object(train, "MiniPLEConfig", TinyConfig),
                patch.object(train, "VALIDATION_TOKENS", 9),
                patch.object(validation_reference, "VALIDATION_TOKENS", 9),
                patch.object(validation_reference, "TOKENIZER_SHA256", hashlib.sha256(tokenizer).hexdigest()),
                patch.object(validation_reference, "VALIDATION_SHA256", train.sha256_file(root / "val_l2.bin")),
            ):
                run(full)
                run(split, "--stop-after-updates", "2", "--log-interval", "10")
                self.assertEqual([(e["event"], e["step"]) for e in events(split)],
                                 [("start", 0), ("train", 1), ("train", 2), ("validation", 2), ("paused", 2)])
                self.assertFalse((split / final_name).exists())
                self.assertFalse(latest.with_suffix(".pt.tmp").exists())
                saved = read(latest)
                self.assertEqual(saved["step"], 1)
                self.assertEqual(saved["schedule"]["total_steps"], 6)
                self.assertGreater(saved["loader_states"]["sampled_softmax"]["sweep_offset"], 0)
                self.assertEqual(events(split)[-1]["tokens"], 32)
                with self.assertRaisesRegex(ValueError, "stop-after-updates"):
                    run(split, "--resume", str(latest), "--stop-after-updates", "2")
                self.assertEqual(events(split)[-1]["event"], "paused")
                run(split, "--resume", str(latest))

            self.assertEqual([(e["step"], e["lr"], e["stage"], e["candidate_max"], e["loss"])
                              for e in events(split) if e["event"] == "train"],
                             [(e["step"], e["lr"], e["stage"], e["candidate_max"], e["loss"])
                              for e in events(full) if e["event"] == "train"])
            self.assertEqual(events(split)[-1]["event"], "complete")
            self.assertEqual(events(split)[-1]["step"], 6)
            self.assertEqual([(e["step"], e["loss"]) for e in events(split) if e["event"] == "validation"],
                             [(e["step"], e["loss"]) for e in events(full) if e["event"] == "validation"])
            expected, actual = read(full / final_name), read(split / final_name)
            self.assertEqual(actual["schedule"], expected["schedule"])
            self.assertEqual(actual["loader_states"], expected["loader_states"])
            for name, weight in expected["model"].items():
                torch.testing.assert_close(actual["model"][name], weight, rtol=0, atol=0)
