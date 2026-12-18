"""Antonio's attention layout (2C) as an option of train.py."""
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402

PATTERN_2C = "GLLLLLLLLGLLLLLLLG"


class AttentionLayoutTest(unittest.TestCase):
    def parse(self, *extra):
        with patch.object(sys, "argv", ["train.py", "--data-dir", "data", "--out-dir", "runs/x", *extra]):
            return train.parse_args()

    def test_defaults_leave_the_course_model(self):
        args = self.parse()
        self.assertIsNone(args.attention_pattern)
        self.assertIsNone(args.local_window)
        cfg = MiniPLEConfig()
        self.assertEqual((cfg.attention_pattern, cfg.local_window), ("GGLLLGLLLGLLLGLLLG", 256))

    def test_2c_layout_builds_the_expected_model(self):
        args = self.parse("--attention-pattern", PATTERN_2C, "--local-window", "512")
        self.assertEqual((args.attention_pattern, args.local_window), (PATTERN_2C, 512))
        torch.manual_seed(1337)
        stock = MiniPLE(MiniPLEConfig(attn_backend="sdpa", loss_backend="chunked"))
        torch.manual_seed(1337)
        model = MiniPLE(MiniPLEConfig(attn_backend="sdpa", loss_backend="chunked",
                                      attention_pattern=PATTERN_2C, local_window=512))
        # Same parameter count and identical initial weights: only the attention masks change
        self.assertEqual(model.num_parameters(), 146_496_016)
        a, b = stock.state_dict(), model.state_dict()
        self.assertEqual(a.keys(), b.keys())
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        glob = [i + 1 for i, block in enumerate(model.blocks) if not block.attn.is_local]
        self.assertEqual(glob, [1, 10, 18])
        # A local layer at position 2048 sees exactly 512 tokens, never the future
        self.assertEqual(int(model.local_mask.sum(1)[-1]), 512)
        self.assertFalse(bool(torch.triu(model.local_mask, 1).any()))

    def test_layout_survives_a_checkpoint_round_trip(self):
        cfg = MiniPLEConfig(attention_pattern=PATTERN_2C, local_window=512)
        again = MiniPLEConfig.from_checkpoint(asdict(cfg))
        self.assertEqual((again.attention_pattern, again.local_window), (PATTERN_2C, 512))

    def test_ple32_ffn3968_widths(self):
        # Matteo's PLE/FFN reconciliation: capacity moves from embeddings (AdamW) to FFN (Muon)
        args = self.parse("--ple-dim", "32", "--d-ff", "3968")
        self.assertEqual((args.ple_dim, args.d_ff), (32, 3968))
        model = MiniPLE(MiniPLEConfig(attn_backend="sdpa", loss_backend="chunked",
                                      attention_pattern=PATTERN_2C, local_window=512,
                                      ple_dim=32, d_ff=3968))
        self.assertEqual(model.num_parameters(), 147_158_992)
        self.assertTrue(131_850_000 <= model.num_parameters() <= 161_150_000)
        self.assertEqual(tuple(model.blocks[0].mlp.fc1.weight.shape), (3968, 640))
        self.assertEqual(tuple(model.ple_embedding.weight.shape), (32768, 18 * 32))
        ids = torch.randint(0, 32759, (1, 64))
        with torch.no_grad():
            self.assertEqual(tuple(model._decoder(ids).shape), (1, 64, 640))
        cfg = MiniPLEConfig.from_checkpoint(asdict(model.cfg))
        self.assertEqual((cfg.ple_dim, cfg.d_ff), (32, 3968))

    def test_invalid_layout_is_refused(self):
        with self.assertRaises(ValueError):
            MiniPLEConfig(attention_pattern="GLL").validate()
        with self.assertRaises(ValueError):
            MiniPLEConfig(local_window=0).validate()


if __name__ == "__main__":
    unittest.main()
