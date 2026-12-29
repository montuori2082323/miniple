# Plot the frozen validation CE of the final run against consumed tokens
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PATH = "/home/claude/data/runs/final/metrics.jsonl"
pts = {}
for line in open(PATH):
    r = json.loads(line)
    if r.get("event") == "validation":
        pts[r["step"]] = (r["tokens"] / 1e9, r["loss"])  # last value per step wins
t, l = zip(*[pts[k] for k in sorted(pts)])

plt.rcParams.update({"font.size": 7, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(3.3, 1.55))
ax.plot(t, l, color="#c0392b", lw=1.0)
ax.axhline(3.008244, color="k", lw=0.6, ls="--")
ax.text(0.52, 3.018, "reference 3.0082", fontsize=6)
for x in (1.5, 2.1):
    ax.axvline(x, color="k", lw=0.5, ls=":")
ax.annotate(f"final {l[-1]:.4f}", (t[-1], l[-1]), xytext=(-62, -9),
            textcoords="offset points", fontsize=6, color="#c0392b")
ax.set_xlim(0.5, 3.0); ax.set_ylim(2.93, 3.35)
ax.set_xlabel("Training tokens (billions)")
ax.set_ylabel("Validation CE")
ax.grid(alpha=0.25, lw=0.4)
fig.tight_layout(pad=0.3)
fig.savefig(sys.argv[1])
print(len(t), t[-1], l[-1])
