"""CPU checks for the --cooldown-power learning-rate shape (Track A experiment)."""
from __future__ import annotations

import math
import unittest

from train import check_cooldown_power_resume, wsd_lr

# Real 3B schedule: 18,310 updates, cooldown from update 12,817, 62 warmup updates.
TOTAL, STAGE1, WARMUP = 18_310, 12_817, 62


def original_wsd_lr(step: int, total_steps: int, stage1_steps: int,
                    base_lr: float, warmup_steps: int) -> float:
    """Verbatim copy of the unmodified baseline schedule, used as the reference."""
    warmup_steps = max(1, int(warmup_steps))
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if step < stage1_steps:
        return base_lr
    decay_steps = max(1, total_steps - stage1_steps)
    decay_index = step - stage1_steps
    if decay_steps == 1:
        return 0.0
    frac = min(1.0, decay_index / (decay_steps - 1))
    return base_lr * (1.0 - frac)


def factors(power: float) -> list[float]:
    return [wsd_lr(s, TOTAL, STAGE1, 1.0, WARMUP, cooldown_power=power) for s in range(TOTAL)]


class CooldownPowerTest(unittest.TestCase):
    def test_power_one_is_bit_identical_to_the_baseline(self):
        # The control arm must reproduce the original schedule exactly, at every update.
        for step in range(TOTAL):
            self.assertEqual(wsd_lr(step, TOTAL, STAGE1, 1.0, WARMUP, cooldown_power=1.0),
                             original_wsd_lr(step, TOTAL, STAGE1, 1.0, WARMUP), step)
        # Callers that do not pass the new argument also get the baseline.
        self.assertEqual(wsd_lr(15_000, TOTAL, STAGE1, 1.0, WARMUP),
                         original_wsd_lr(15_000, TOTAL, STAGE1, 1.0, WARMUP))

    def test_shape_changes_only_the_cooldown(self):
        baseline = factors(1.0)
        for power in (0.5, 2.0):
            shaped = factors(power)
            self.assertEqual(shaped[:STAGE1], baseline[:STAGE1], power)  # warmup + stable untouched

    def test_cooldown_starts_at_peak_ends_at_zero_and_never_rises(self):
        for power in (0.5, 1.0, 2.0):
            cooldown = factors(power)[STAGE1:]
            self.assertEqual(cooldown[0], 1.0)
            self.assertEqual(cooldown[-1], 0.0)
            self.assertTrue(all(a >= b for a, b in zip(cooldown, cooldown[1:])), power)

    def test_halfway_values_match_the_formula_and_order(self):
        middle = STAGE1 + (TOTAL - STAGE1 - 1) // 2  # frac = 0.5 exactly
        values = {p: wsd_lr(middle, TOTAL, STAGE1, 1.0, WARMUP, cooldown_power=p)
                  for p in (0.5, 1.0, 2.0)}
        self.assertAlmostEqual(values[0.5], 1.0 - math.sqrt(0.5))  # 0.2929
        self.assertAlmostEqual(values[1.0], 0.5)
        self.assertAlmostEqual(values[2.0], 0.75)
        self.assertLess(values[0.5], values[1.0])
        self.assertLess(values[1.0], values[2.0])

    def test_resume_guard(self):
        # Same shape: always allowed.
        check_cooldown_power_resume(1.0, 1.0, checkpoint_step=15_000, stage1_steps=STAGE1)
        # Branching from stage1_end.pt (saved after update STAGE1 - 1): allowed.
        check_cooldown_power_resume(1.0, 0.5, checkpoint_step=STAGE1 - 1, stage1_steps=STAGE1)
        # A mid-cooldown checkpoint with a different shape would mix two schedules: refused.
        with self.assertRaises(ValueError):
            check_cooldown_power_resume(1.0, 0.5, checkpoint_step=STAGE1, stage1_steps=STAGE1)


if __name__ == "__main__":
    unittest.main()
