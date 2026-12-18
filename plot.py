import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)
ink = "#142C42"
blue = "#116E75"
red = "#A23F21"
mute = "#47596B"
grid = "#D6E1E2"
out = Path("results")
with open("results/pilot.csv") as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.93))
fig.subplots_adjust(left=0.126, right=0.97, top=0.83, bottom=0.19, wspace=0.21)
for j, (ax, key, title) in enumerate(
    zip(
        axes,
        ["agreement", "bidirectional"],
        ["Agreement across descriptions", "Two-way support against the source"],
    )
):
    for i, k in enumerate(["faithful", "flip", "omit", "add"]):
        vals = [float(r[key]) for r in rows if r["kind"] == k]
        color = [blue, red, red, red][i]
        ax.scatter(
            vals,
            3 - i + np.tile([-0.08, 0.08], 12),
            color=color,
            s=16,
            alpha=0.48,
            linewidths=0,
        )
        ax.plot(np.mean(vals), 3 - i, "D", mec="white", mfc=ink, ms=6, lw=0.65)
    ax.set_ylim(-0.51, 3.51)
    ax.set_xlim(0.4, 1.02)
    ax.axvline(0.7, ls="--", c=mute, lw=1)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_yticks(
        [3, 2, 1, 0],
        ["Faithful", "Reversal", "Omission", "Addition"] if j == 0 else [""] * 4,
    )
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=ink)
    ax.set_title(title, fontsize=11, color=ink, weight="bold")
plt.savefig(out / "pilot.pdf")
plt.close()
