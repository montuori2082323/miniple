import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch


class BigramToolTests(unittest.TestCase):
    def test_streaming_counts_boundaries_collisions_and_refuses_validation(self):
        from scripts.bigram_diagnostics import scan_corpus
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "stage1_l2.bin"
            # Two independent four-token input rows, plus one final target.
            np.array([1,2,32759,3, 1,2,4,5, 6], dtype=np.uint16).tofile(path)
            out = root / "stats"
            result = scan_corpus([path], out, seq_len=4, max_rows=0, chunk_rows=1)
            self.assertEqual(result["valid_pair_exposures"], 5)
            self.assertEqual(result["fallback_exposures"], 3)
            self.assertEqual(result["distinct_valid_pairs"], 4)
            self.assertTrue(result["exact_for_declared_rows"])
            self.assertEqual(result["rows"], 2)
            self.assertEqual(result["heads"][0]["exposures"], 8)
            with self.assertRaises(FileExistsError):
                scan_corpus([path], out, seq_len=4)
            with self.assertRaises(ValueError):
                scan_corpus([root / "val_l2.bin"], root / "bad")

    def test_postrun_preserves_replay_segments_and_loss_kinds(self):
        from scripts.analyze_bigram import analyze
        records = [
            {"event":"start", "step":0, "time_unix":1, "model_config":{"ple_mode":"bigram"},
             "args":{"seed":1337}, "schedule":{"tokens_per_step":10}},
            {"event":"train", "step":2, "tokens":20, "loss":2, "candidate_min":12, "candidate_max":12},
            {"event":"start", "step":1, "time_unix":4, "schedule":{"tokens_per_step":10}},
            {"event":"train", "step":3, "tokens":30, "loss":3, "candidate_min":32768, "candidate_max":32768},
            {"event":"validation", "step":3, "tokens":30, "loss":4, "full_vocabulary":True},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in records)+"\n")
            result = analyze(root, root / "analysis")
            self.assertEqual(result["data"]["replayed_tokens"], 10)
            self.assertEqual(result["data"]["nonpadding_token_exposures"], 40)
            self.assertIsNone(result["evaluation"]["final_ce"])
            self.assertEqual(result["training"]["arm"], "bigram")
            self.assertTrue((root / "analysis" / "curves.csv").exists())
            unrelated = root/"unrelated.json"
            unrelated.write_text(json.dumps({"checkpoint_sha256":"0"*64,"step":3,"training_tokens":30}))
            with self.assertRaisesRegex(ValueError,"matching checkpoint"):
                analyze(root,root/"invalid-analysis",[unrelated])

    def test_manifest_has_hashes_and_serializable_environment(self):
        from run_metadata import source_identity
        result = source_identity(Path(__file__).resolve().parents[1])
        self.assertEqual(len(result["commit"]), 40)
        self.assertEqual(len(result["code_sha256"]), 64)
        self.assertIn("model.py", result["files"])
        json.dumps(result, allow_nan=False)

    def test_manifest_and_checkpoint_logging_without_training(self):
        from run_metadata import write_manifest
        from model import MiniPLE, MiniPLEConfig
        from muon import MuonAdamW
        from train import save_checkpoint
        m = MiniPLE(MiniPLEConfig(vocab_size=32,max_seq_len=8,n_layers=1,d_model=8,d_ff=16,
                                 n_heads=2,n_kv_heads=1,head_dim=4,attention_pattern="G",ple_dim=4))
        opt = MuonAdamW(m,lr=.001,muon_lr=.001,weight_decay=.1,betas=(.9,.95))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("stage1_l2.bin","tokenizer.json","metadata.json"):
                (root/name).write_bytes(b"fixture")
            args = SimpleNamespace(experiment_id="fixture",data_dir=root,out_dir=root,resume=None)
            info = write_manifest(args,m,opt,{"files":{"stage1_l2.bin":3}}, {"tokens_per_step":4},torch.device("cpu"))
            self.assertEqual(len(info["manifest_sha256"]),64)
            state = save_checkpoint(root/"fixture.pt",m,opt,0,{},args,{"tokens_per_step":4},
                                    torch.amp.GradScaler("cpu",enabled=False))
            self.assertEqual(len(state["checkpoint_sha256"]),64)
            record = json.loads((root/"metrics.jsonl").read_text())
            self.assertEqual(record["tokens"],4)
            self.assertIn("timestamp",record)
