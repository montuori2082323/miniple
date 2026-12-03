#!/usr/bin/env python3
"""Rebuild the Phase 1 summary (final CE, noise, effect, benchmarks) and its two figures.

Usage, from the repository root:
    python results/phase1_cooldown_shape/analyze.py

Reads only the files in this folder and the frozen course baseline in baselines/3b/.
Writes summary.json, summary.csv and figures/*.png next to this script.
"""

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE_DIR = ROOT / "baselines" / "3b"
OFFICIAL_TARGET = 3.0082439556717873  # course assignment control, v1.1.0

# Run folder -> (label, cooldown power p)
RUNS = {
    "control_linear": ("A (linear, control)", 1.0),
    "Aprime_linear": ("A' (linear, repeat)", 1.0),
    "B_sqrt": ("B (1 - sqrt t)", 0.5),
    "Bprime_square": ("B' (1 - t^2)", 2.0),
}
# Benchmark -> metric reported by the course
TASKS = {
    "hellaswag": "acc_norm,none",
    "piqa": "acc,none",
    "arc_easy": "acc,none",
    "arc_challenge": "acc_norm,none",
}


def read_jsonl(path):
    # One JSON record per non-empty line
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def benchmarks(path):
    # Headline score and standard error, both in percentage points
    results = json.loads(path.read_text())["results"]
    out = {}
    for task, key in TASKS.items():
        stderr_key = key.replace(",none", "_stderr,none")
        out[task] = {"score": 100 * results[task][key], "stderr": 100 * results[task][stderr_key]}
    return out


def validation_curve(path):
    # Map optimizer step -> full-vocabulary validation loss logged during training
    return {r["step"]: r["loss"] for r in read_jsonl(path) if r.get("event") == "validation"}


def main():
    summary = {"official_target": OFFICIAL_TARGET, "runs": {}}
    curves = {}
    for name, (label, power) in RUNS.items():
        run_dir = HERE / "runs" / name
        val = json.loads((run_dir / "validation.json").read_text())
        summary["runs"][name] = {
            "label": label,
            "cooldown_power": power,
            "final_ce": val["loss"],
            "step": val["step"],
            "checkpoint_sha256": val["checkpoint_sha256"],
            "benchmarks": benchmarks(run_dir / "evaluation.json"),
        }
        curves[name] = validation_curve(run_dir / "metrics.jsonl")
    summary["course_baseline_benchmarks"] = benchmarks(BASELINE_DIR / "evaluation.json")
    curves["course_baseline"] = validation_curve(BASELINE_DIR / "metrics.jsonl")

    # Pre-registered decision rule: Delta > max(2n, 0.001) and order B' > A > B
    ce = {name: summary["runs"][name]["final_ce"] for name in RUNS}
    noise = abs(ce["control_linear"] - ce["Aprime_linear"])
    delta = ce["control_linear"] - ce["B_sqrt"]
    threshold = max(2 * noise, 0.001)
    order_holds = ce["Bprime_square"] > ce["control_linear"] > ce["B_sqrt"]
    summary["decision"] = {
        "noise_n": noise,
        "delta": delta,
        "threshold": threshold,
        "order_holds": order_holds,
        "h1_supported": delta > threshold and order_holds,
        "control_minus_official_target": ce["control_linear"] - OFFICIAL_TARGET,
        "candidate_minus_official_target": ce["B_sqrt"] - OFFICIAL_TARGET,
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    with open(HERE / "summary.csv", "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["run", "cooldown_power", "final_ce"] + list(TASKS))
        for name, row in summary["runs"].items():
            writer.writerow([name, row["cooldown_power"], f"{row['final_ce']:.6f}"]
                            + [f"{row['benchmarks'][t]['score']:.2f}" for t in TASKS])
        writer.writerow(["course_baseline", 1.0, f"{OFFICIAL_TARGET:.6f}"]
                        + [f"{summary['course_baseline_benchmarks'][t]['score']:.2f}" for t in TASKS])

    plot(curves)
    d = summary["decision"]
    print(f"n={d['noise_n']:.7f} delta={d['delta']:.5f} threshold={d['threshold']:.4f} "
          f"order={d['order_holds']} H1={d['h1_supported']}")


def plot(curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Validated categorical slots 1-3 (blue, orange, aqua); the course baseline is neutral gray
    colors = {"linear": "#257de0", "B_sqrt": "#f47230", "Bprime_square": "#00b894", "course": "#8a8a8a"}
    steps = [s for s in sorted(curves["B_sqrt"]) if s >= 13000]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: validation loss during the cooldown
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    series = [
        ("course_baseline", "Course baseline", colors["course"], (0, (4, 3))),
        ("control_linear", "A (linear)", colors["linear"], "-"),
        ("Aprime_linear", "A' (linear repeat)", colors["linear"], (0, (1, 2))),
        ("B_sqrt", "B (1 - sqrt t)", colors["B_sqrt"], "-"),
        ("Bprime_square", "B' (1 - t^2)", colors["Bprime_square"], "-"),
    ]
    for key, label, color, style in series:
        ax.plot(steps, [curves[key][s] for s in steps], color=color, linestyle=style, linewidth=2,
                label=label)
    # Direct labels at the right end of each distinct line
    for key, label, color in [("B_sqrt", "B", colors["B_sqrt"]),
                              ("control_linear", "A, A'", colors["linear"]),
                              ("Bprime_square", "B'", colors["Bprime_square"])]:
        ax.annotate(f"{label} {curves[key][steps[-1]]:.4f}", (steps[-1], curves[key][steps[-1]]),
                    xytext=(6, {"B_sqrt": -7, "control_linear": 5, "Bprime_square": 12}[key]),
                    textcoords="offset points", fontsize=9, color="#3d3d3d", va="center")
    ax.set_xlabel("Optimizer update")
    ax.set_ylabel("Validation cross-entropy (nats)")
    ax.set_title("Validation loss during the cooldown (all arms share stage1_end.pt)")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.legend(frameon=False, loc="upper right")
    ax.set_xlim(steps[0], steps[-1] + 900)
    ax.set_ylim(2.995, 3.17)  # leave room below the lowest end label
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "cooldown_validation.png")
    plt.close(fig)

    # Figure 2: difference from control A at each validation step
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.axhline(0, color="#9c9c9c", linewidth=1)
    for key, label, color, style in [
        ("B_sqrt", "B - A (1 - sqrt t)", colors["B_sqrt"], "-"),
        ("Bprime_square", "B' - A (1 - t^2)", colors["Bprime_square"], "-"),
        ("Aprime_linear", "A' - A (noise)", colors["linear"], (0, (1, 2))),
    ]:
        ax.plot(steps, [curves[key][s] - curves["control_linear"][s] for s in steps], color=color,
                linestyle=style, linewidth=2, label=label)
    ax.set_xlabel("Optimizer update")
    ax.set_ylabel("Validation CE minus control A (nats)")
    ax.set_title("Advantage of each cooldown shape over linear, step by step")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "cooldown_difference.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
