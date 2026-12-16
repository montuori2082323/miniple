from contextlib import redirect_stderr
from dataclasses import asdict
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from model import MiniPLE, MiniPLEConfig
from scripts.probe_ffn import activation_stats, main, probe_ffn


class ProbeFFNTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1337)
        self.model = MiniPLE(MiniPLEConfig(
            vocab_size=32, max_seq_len=4, n_layers=1, d_model=8, d_ff=3,
            n_heads=2, n_kv_heads=1, head_dim=4, local_window=4,
            attention_pattern="G", ple_dim=4, attn_backend="sdpa"))

    def test_statistics_use_strict_thresholds_and_finite_values(self):
        values = torch.tensor([0., 15., 16., 50., 51., 81.])
        stats = activation_stats(values)
        self.assertEqual((stats["above_15"], stats["above_50"]), (4, 2))
        self.assertEqual((stats["p99_9"], stats["maximum"]), (81., 81.))
        self.assertAlmostEqual(stats["sum_squares"], float(values.square().sum()))
        self.assertAlmostEqual(stats["removed_sum_squares"], 1. + 31. ** 2)
        large = activation_stats(torch.tensor([0., 1e20]))
        self.assertTrue(math.isfinite(large["sum_squares"]))
        self.assertTrue(math.isfinite(large["removed_sum_squares"]))
        for value in (float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Non-finite"):
                activation_stats(torch.tensor([value]))

    def test_counts_and_logits_with_hooks(self):
        mlp = self.model.blocks[0].mlp
        pre = torch.tensor([[[-1., 0., 4.], [1., 0., 8.], [-2., 3., 0.], [0., -3., 8.]]])
        ids = torch.tensor([[0, 1, 2, 3]])
        with torch.no_grad():
            mlp.fc2.weight.fill_(0.25)
        self.model.cfg.relu2_variant = "cap50"
        self.model.eval()
        with patch.object(mlp.fc1, "forward", return_value=pre), torch.inference_mode():
            expected = self.model(ids)["logits"]
            observed_logits = []
            original_decoder = self.model._decoder

            def inspect_decoder(x):
                hidden = original_decoder(x)
                observed_logits.append(torch.nn.functional.linear(hidden, self.model.token_embedding.weight))
                return hidden

            with patch.object(self.model, "_decoder", side_effect=inspect_decoder):
                layer, = probe_ffn(self.model, [ids], ids.device, torch.float32)
            torch.testing.assert_close(observed_logits[0], expected, rtol=0, atol=0)
            self.assertEqual(layer["positive_counts"], [1, 1, 3])
            self.assertEqual(layer["positions"], 4)
            self.assertAlmostEqual(layer["fraction_positive_preactivation"], 5 / 12)
            self.assertEqual(layer["fraction_above_15"], 3 / 12)
            self.assertEqual(layer["fraction_above_50"], 2 / 12)
            self.assertAlmostEqual(
                layer["clip_50_relative_l2"], math.sqrt(2 * 14**2 / (1 + 9**2 + 16**2 + 2 * 64**2)))
            self.assertGreater(layer["fc2_clip_50_delta_rms"], 0)
            self.assertGreater(layer["fc2_clip_50_relative_l2"], 0)
            with patch.object(mlp.fc1, "forward", return_value=torch.full_like(pre, float("nan"))):
                with self.assertRaisesRegex(ValueError, "Non-finite preactivation"):
                    probe_ffn(self.model, [ids], ids.device, torch.float32)
            self.assertFalse(mlp.fc1._forward_hooks)
            self.assertFalse(mlp.fc2._forward_pre_hooks)
            self.assertFalse(mlp.fc2._forward_hooks)

    def test_cli_reads_checkpoint_and_reports_distinct_panels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokens, checkpoint, out = (root / name for name in ("tokens.bin", "state.pt", "report.json"))
            np.arange(8, dtype="<u2").tofile(tokens)
            self.model.cfg.relu2_variant = "cap50"
            torch.save({"model_config": asdict(self.model.cfg), "model": self.model.state_dict(), "step": 1},
                       checkpoint)
            command = ["scripts/probe_ffn.py", "--tokens", str(tokens),
                       "--checkpoint", str(checkpoint), "--rows", "0", "--rows", "1", "--out", str(out)]
            with patch.object(sys, "argv", command):
                main()
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["completed_updates"], 2)
            self.assertEqual((report["dtype"], report["attention_backend"]), ("torch.float32", "sdpa"))
            self.assertEqual(report["relu2_variant"], "cap50")
            self.assertEqual(len(report["diagnostic_id"]), 64)
            self.assertEqual([panel["rows"] for panel in report["panels"]], [[0], [1]])
            self.assertNotEqual(report["panels"][0]["token_sha256"], report["panels"][1]["token_sha256"])
            self.assertTrue(all("fraction_positive_preactivation" in layer
                                for panel in report["panels"] for layer in panel["layers"]))
            self.assertTrue(all("raw_activations" not in layer
                                for panel in report["panels"] for layer in panel["layers"]))
            stderr = io.StringIO()
            with patch.object(sys, "argv", command), redirect_stderr(stderr), self.assertRaises(SystemExit):
                main()
            self.assertIn("already exists", stderr.getvalue())
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), report)

    def test_cli_rejects_incompatible_device_dtype(self):
        command = ["scripts/probe_ffn.py", "--tokens", "unused",
                   "--rows", "0", "--out", "unused", "--device", "cuda", "--dtype", "fp32"]
        stderr = io.StringIO()
        with patch.object(sys, "argv", command), redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("FlashAttention", stderr.getvalue())
