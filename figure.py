"""Render the PR figure from the local study output."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).parent
data = json.loads((root / "results.json").read_text())
ink, muted, orange, blue = "#152636", "#506070", "#ac480f", "#006e78"
fig = plt.figure(figsize=(10, 4.35), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(0, 100))
ax.axis("off")


def text(x, y, label, size=12, color=ink, weight="normal", align="left"):
    ax.text(x, y, label, fontsize=size, color=color, va="center", ha=align, weight=weight)


text(4, 92, "Two encoder channels, one sample clock", 20, weight="bold")
text(4, 83, "Example at step k   /   20 ms per step   /   delays drawn from 0, 1 or 2 steps", 12, muted)
for x, name, col, selected in [(4, "Independent draws", orange, (0, 2)), (53, "Shared draw", blue, (1, 1))]:
    text(x, 71, name, 14, col, "bold")
    for j, label in enumerate(["k − 2", "k − 1", "k"]):
        xpos = x + 15 + 12*j
        text(xpos, 62, label, 11, muted, align="center")
        for y, i in [(54, 0), (46, 1)]:
            ax.plot(xpos, y, "o", ms=11, mec=col if j == selected[i] else "#b4c1cb",
                    mfc=col if j == selected[i] else "white", mew=1.5)
    text(x, 54, "Left")
    text(x, 46, "Right")
    text(x, 37, "40 ms apart" if x == 4 else "Same step", 12, col, "bold")
ax.axhline(31, .04, .96, color="#bfccd3", lw=1)
for x, h in zip([4, 46, 65, 88], ["4,096 environments", "Independent", "Shared", "Packed"]):
    text(x, 25, h, 11, muted, "bold", "left" if x == 4 else "center")
text(4, 16, "Different sample steps")
text(4, 8, "Median time per update")
for i, (x, key) in enumerate(zip([46, 65, 88], ["independent", "shared", "packed"])):
    text(x, 16, f"{np.mean(data['mismatch'], axis=0)[i]:.1%}", 13, weight="bold", align="center")
    text(x, 8, f"{np.median([b[key][0] for b in data['benchmark']]):.0f} µs", align="center")
fig.savefig(root / "packet.png", dpi=200)
fig.savefig(root / "preview.png", dpi=80)
