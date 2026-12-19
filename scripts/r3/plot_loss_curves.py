"""Plot ACT training loss curves of every cup-stacking model from the training logs.

LeRobot prints one "step:... loss:..." line every log_freq (200) steps; the step
counter is rounded (e.g. "12K"), so the step is taken from the line order instead.
Usage: python scripts/r3/plot_loss_curves.py
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG_FREQ = 200
RUNS = [  # (label, log file, success rate on the 50 eval episodes)
    ("r1 (23 ep)", "logs/train-cup-act-r1.log", "10%"),
    ("r1r2 (50 ep)", "logs/train-cup-act-r1r2.log", "40%"),
    ("r1r2r3a (88 ep)", "logs/m4.log", "34%"),
    ("r1r2r3ac2, control (125 ep)", "logs/d5b.log", "38%"),
    ("r1r2r3ab, HG-DAgger it1 (118 ep)", "logs/m5m6.log", "82%"),
    ("r1r2r3abb2, HG-DAgger it2 (148 ep)", "logs/it2.log", "92%"),
]
LINE = re.compile(r"ot_train\.py:\d+ step:\S+ .*? loss:([0-9.]+)")

def read_losses(path):
    text = Path(path).read_text(errors="ignore").replace("\r", "\n")
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return [float(m.group(1)) for m in LINE.finditer(text)]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for label, path, sr in RUNS:
    losses = read_losses(path)
    steps = [LOG_FREQ * (i + 1) for i in range(len(losses))]
    print(f"{label:38s} {len(losses)} points, final loss {losses[-1]:.3f}, success {sr}")
    for ax in axes:
        ax.plot(steps, losses, label=f"{label}: {sr}", linewidth=1)
axes[0].set_yscale("log")
axes[0].set_title("ACT training loss (log scale)")
axes[1].set_xlim(50_000, 100_000)
axes[1].set_ylim(0.02, 0.06)
axes[1].set_title("Last 50k steps")
for ax in axes:
    ax.set_xlabel("training step")
    ax.set_ylabel("loss")
    ax.grid(alpha=0.3)
axes[1].legend(fontsize=7, title="data: rollout success", title_fontsize=7)
fig.tight_layout()
out = Path("my_notes/figures/r3/loss_curves.png")
fig.savefig(out, dpi=150)
print("saved", out)
