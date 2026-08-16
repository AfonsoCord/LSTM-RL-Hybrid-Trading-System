"""
Plot number of active pairs over time for each spread type.
Files are named {date}_{stockA}_{stockB}.parquet — count per date.
"""
import os
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

SPREADS_DIR = r"c:\Users\afons\PycharmProjects\pythonProject1\Tese\Spreads"
OUT = r"c:\Users\afons\PycharmProjects\pythonProject1\Tese\imagens\num_pairs_over_time.png"

SPREADS = [
    ("SpreadsTreinoUpdated",                "Spread (with Hurst)"),
    ("LogSpreadsTreinoUpdated",             "Log-Spread (with Hurst)"),
    ("SpreadsWithoutHurstUpdated",          "Spread (without Hurst)"),
    ("LogSpreadsWithoutHurstTreinoUpdated", "Log-Spread (without Hurst)"),
]

DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_")
COLOR = "#1f77b4"


def count_pairs_by_month(folder):
    path = os.path.join(SPREADS_DIR, folder)
    if not os.path.isdir(path):
        return pd.Series(dtype=int)
    counts = defaultdict(int)
    for fname in os.listdir(path):
        if not fname.endswith(".parquet"):
            continue
        m = DATE_RE.match(fname)
        if m:
            counts[m.group(1)] += 1
    if not counts:
        return pd.Series(dtype=int)
    s = pd.Series(counts)
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    # Resample to monthly mean to smooth daily noise
    return s.resample("MS").sum()


print("Counting pairs per month...")
series = []
for folder, label in SPREADS:
    print(f"  {label}...")
    s = count_pairs_by_month(folder)
    series.append((s, label))
    print(f"    {len(s)} months, max={s.max() if not s.empty else 0}")

# Shared y-limit
global_max = max(s.max() for s, _ in series if not s.empty)
ylim = global_max * 1.15

fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=True, sharex=False)
axes = axes.flatten()

for ax, (s, label) in zip(axes, series):
    if s.empty:
        ax.set_visible(False)
        continue
    ax.fill_between(s.index, s.values, alpha=0.25, color=COLOR)
    ax.plot(s.index, s.values, color=COLOR, lw=1.2)
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Pairs", fontsize=9)
    ax.set_ylim(0, ylim)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(OUT, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {OUT}")
