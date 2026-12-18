"""Check that the launcher passes the peak learning rates through LR / MUON_LR, with unchanged defaults.

The real scripts/train.sh runs in a temporary tree where python, nvidia-smi and flock are
inert stubs, so no data, GPU or third-party package is needed.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Launcher variables that must not leak in from the caller's shell
LAUNCHER_VARS = ("PYTHON", "OUT_DIR", "DATA_DIR", "STAGE1_TOKENS", "DECAY_TOKENS", "MIX_START_TOKENS",
                 "WARMUP_TOKENS", "GPU_ID", "COOLDOWN_POWER", "LR", "MUON_LR", "RELU2_VARIANT",
                 "PLE_MODE", "EXPERIMENT_ID", "STOP_AFTER_UPDATES", "ATTENTION_PATTERN",
                 "LOCAL_WINDOW", "PLE_DIM", "D_FF")


class LearningRateOverrideTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="miniple-lr-check-")
        self.root = Path(self.tmp.name)
        (self.root / "scripts").mkdir()
        shutil.copy2(ROOT / "scripts/train.sh", self.root / "scripts/train.sh")
        # Mandatory frozen references only need to exist for the launcher's checks
        reference = self.root / "baselines/validation"
        reference.mkdir(parents=True)
        (reference / "val_l2.bin").touch()
        (reference / "tokenizer.json").touch()
        bindir = self.root / ".venv/bin"
        bindir.mkdir(parents=True)
        # Stub python: record its arguments and succeed
        (bindir / "python").write_text(
            f"#!{sys.executable}\nimport json, os, sys\n"
            "with open(os.environ['CALL_LOG'], 'a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')\n")
        # Stub nvidia-smi: report a fake GPU and no running processes
        (bindir / "nvidia-smi").write_text(
            '#!/bin/bash\nif [[ "$*" == *"--query-gpu=uuid"* ]]; then echo GPU-MOCK; fi\n')
        (bindir / "flock").write_text("#!/bin/bash\nexit 0\n")
        for file in bindir.iterdir():
            file.chmod(0o755)
        self.bindir = bindir

    def tearDown(self):
        self.tmp.cleanup()

    def train_args(self, out_dir, **overrides):
        # Run the launcher and return the argument list of its training call
        log = self.root / f"{out_dir}.jsonl"
        env = {k: v for k, v in os.environ.items() if k not in LAUNCHER_VARS}
        env.update(PATH=str(self.bindir) + os.pathsep + env["PATH"], CALL_LOG=str(log),
                   OUT_DIR=f"runs/{out_dir}", **overrides)
        subprocess.run(["bash", str(self.root / "scripts/train.sh")], env=env, check=True,
                       capture_output=True, text=True)
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        train = [c for c in calls if c[:2] == ["-u", "train.py"] and "--validate-data-only" not in c]
        self.assertEqual(len(train), 1)
        return train[0]

    @staticmethod
    def value(args, flag):
        return args[args.index(flag) + 1]

    def test_defaults_are_the_course_recipe(self):
        args = self.train_args("default")
        self.assertEqual(self.value(args, "--lr"), "6e-4")
        self.assertEqual(self.value(args, "--muon-lr"), "8e-4")

    def test_bracket_values_reach_train_py(self):
        for name, lr, muon_lr in [("lower", "4e-4", "5.33333e-4"), ("upper", "9e-4", "1.2e-3")]:
            with self.subTest(name=name):
                args = self.train_args(name, LR=lr, MUON_LR=muon_lr)
                self.assertEqual(self.value(args, "--lr"), lr)
                self.assertEqual(self.value(args, "--muon-lr"), muon_lr)
                # Only the learning rates change: the rest of the recipe stays fixed
                self.assertEqual(self.value(args, "--warmup-tokens"), "10000000")
                self.assertEqual(self.value(args, "--cooldown-power"), "1.0")
                self.assertEqual(self.value(args, "--seed"), "1337")

    def test_bracket_keeps_the_muon_to_adamw_ratio(self):
        for lr, muon_lr in [("4e-4", "5.33333e-4"), ("9e-4", "1.2e-3")]:
            self.assertAlmostEqual(float(muon_lr) / float(lr), 4 / 3, places=4)

    def test_group_experiment_options_combine(self):
        # All options from the merged experiment branches must reach train.py in a single run
        args = self.train_args("combined_bigram", LR="1.2e-3", MUON_LR="1.6e-3", COOLDOWN_POWER="0.5",
                               RELU2_VARIANT="cap50", PLE_MODE="bigram", EXPERIMENT_ID="combined")
        expected = {"--lr": "1.2e-3", "--muon-lr": "1.6e-3", "--cooldown-power": "0.5",
                    "--relu2-variant": "cap50", "--ple-mode": "bigram", "--experiment-id": "combined"}
        for flag, value in expected.items():
            self.assertEqual(args.count(flag), 1, flag)
            self.assertEqual(self.value(args, flag), value)
        # Without variables, the architecture options are not passed at all: train.py keeps the stock model
        default = self.train_args("combined_default")
        for flag in ("--relu2-variant", "--ple-mode", "--experiment-id",
                     "--attention-pattern", "--local-window", "--ple-dim", "--d-ff"):
            self.assertNotIn(flag, default)

    def test_attention_layout_options(self):
        # Antonio's 2C layout: 3 global layers (1, 10, 18) and a 512-token local window
        args = self.train_args("attention_2c", LR="1.2e-3", MUON_LR="1.6e-3",
                               ATTENTION_PATTERN="GLLLLLLLLGLLLLLLLG", LOCAL_WINDOW="512")
        self.assertEqual(self.value(args, "--attention-pattern"), "GLLLLLLLLGLLLLLLLG")
        self.assertEqual(self.value(args, "--local-window"), "512")
        self.assertEqual(self.value(args, "--lr"), "1.2e-3")

    def test_final_recipe_options_combine(self):
        # x2 learning rate + Antonio's attention + Matteo's PLE/FFN widths in one launch
        args = self.train_args("final", LR="1.2e-3", MUON_LR="1.6e-3",
                               ATTENTION_PATTERN="GLLLLLLLLGLLLLLLLG", LOCAL_WINDOW="512",
                               PLE_DIM="32", D_FF="3968")
        expected = {"--lr": "1.2e-3", "--muon-lr": "1.6e-3",
                    "--attention-pattern": "GLLLLLLLLGLLLLLLLG", "--local-window": "512",
                    "--ple-dim": "32", "--d-ff": "3968"}
        for flag, value in expected.items():
            self.assertEqual(args.count(flag), 1, flag)
            self.assertEqual(self.value(args, flag), value)

    def test_invalid_attention_layout_is_refused(self):
        for key, value in (("ATTENTION_PATTERN", "GLLX"), ("LOCAL_WINDOW", "0"),
                           ("PLE_DIM", "-32"), ("D_FF", "39x")):
            env = {k: v for k, v in os.environ.items() if k not in LAUNCHER_VARS}
            env.update(PATH=str(self.bindir) + os.pathsep + env["PATH"],
                       CALL_LOG=str(self.root / "bad.jsonl"), OUT_DIR="runs/bad_attention",
                       **{key: value})
            result = subprocess.run(["bash", str(self.root / "scripts/train.sh")], env=env,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, key)
            self.assertIn(key, result.stderr)


if __name__ == "__main__":
    unittest.main()
