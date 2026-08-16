import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

SPREADS = [
    ("SpreadsTreinoUpdated",               "Price Spreads (with Hurst)"),
    ("SpreadsWithoutHurstUpdated",         "Price Spreads (without Hurst)"),
    ("LogSpreadsTreinoUpdated",            "Log Price Spreads (with Hurst)"),
    ("LogSpreadsWithoutHurstTreinoUpdated","Log Price Spreads (without Hurst)"),
]

CLASS_LABELS = [">=4","[3,4)","[2,3)","[1,2)","[0,1)","[-1,0)","[-2,-1)","[-3,-2)","[-4,-3)","<-4"]
CLASSES = list(range(10))

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
axes = axes.flatten()

for ax, (folder, title) in zip(axes, SPREADS):
    path = Path("Spreads") / folder
    files = list(path.glob("*.parquet"))
    counts = np.zeros(10, dtype=np.int64)

    for i, f in enumerate(files):
        if i % 5000 == 0:
            print(f"  {title}: {i}/{len(files)}")
        df = pd.read_parquet(f, columns=["target"])
        for c in CLASSES:
            counts[c] += (df["target"] == c).sum()

    total = counts.sum()
    print(f"{title}: total={total:,}  {counts.tolist()}")

    bars = ax.bar(CLASSES, counts, color="steelblue", edgecolor="white", linewidth=0.5)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Class (z-score)", fontsize=10)
    ax.set_ylabel("Number of points", fontsize=10)
    ax.set_xticks(CLASSES)
    ax.set_xticklabels(CLASS_LABELS, fontsize=8, rotation=30, ha="right")
    ax.yaxis.get_major_formatter().set_scientific(False)
    ax.set_ylim(0, counts.max() * 1.15)

    for bar, cnt in zip(bars, counts):
        pct = cnt / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.003,
            f"{pct:.1f}%",
            ha="center", va="bottom", fontsize=7,
        )

plt.suptitle("Class (Target) Distribution by Spread Type", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
out = "distribuicao_classes_spreads.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nGuardado em {out}")
