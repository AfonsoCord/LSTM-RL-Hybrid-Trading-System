import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import os
import re
from collections import defaultdict
from datetime import datetime

plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'figure.facecolor': 'white',
})

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "TodosComputedFeatures")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imagens")
PATTERN = re.compile(r"^[^_]+__(\d{4}-\d{2}-\d{2})_")

COLOR_TRAIN = "#2196F3"
COLOR_TEST  = "#FF5722"


def count_by_date(teste_dir):
    counts = defaultdict(lambda: {"train": 0, "val": 0, "test": 0})
    for split in ["train", "val", "test"]:
        split_dir = os.path.join(teste_dir, split)
        if not os.path.isdir(split_dir):
            continue
        for fname in os.listdir(split_dir):
            if not fname.endswith(".json"):
                continue
            m = PATTERN.match(fname)
            if m:
                counts[m.group(1)][split] += 1
    return counts


def plot_from_data(teste_name, date_counts, out_name):
    dates_sorted = sorted(date_counts.keys())
    dates = [datetime.strptime(d, "%Y-%m-%d") for d in dates_sorted]

    train_pcts = []
    for d in dates_sorted:
        c = date_counts[d]
        train_n = c["train"] + c["val"]
        test_n = c["test"]
        total = train_n + test_n
        train_pcts.append(train_n / total * 100 if total > 0 else 100)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(dates, 0, train_pcts, step='mid', alpha=0.7, color=COLOR_TRAIN, label="Train Set (70%)")
    ax.fill_between(dates, train_pcts, 100, step='mid', alpha=0.7, color=COLOR_TEST, label="Test Set (30%)")
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of Samples")
    ax.set_xlabel("Date")
    ax.legend(loc='upper right', fontsize=10)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.grid(axis='both', alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, out_name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


def plot_chronological(out_name):
    start = datetime(2007, 1, 1)
    cutoff = datetime(2020, 6, 1)
    end = datetime(2024, 9, 1)
    dates = [start, cutoff, cutoff, end]
    train_pcts = [100, 100, 0, 0]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(dates, 0, train_pcts, alpha=0.7, color=COLOR_TRAIN, label="Train Set (70%)")
    ax.fill_between(dates, train_pcts, 100, alpha=0.7, color=COLOR_TEST, label="Test Set (30%)")
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of Samples")
    ax.set_xlabel("Date")
    ax.legend(loc='upper right', fontsize=10)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.grid(axis='both', alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, out_name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# Teste 1, 2, 4: from actual data
for teste, fname in [("Teste1", "teste1_global_random_split.png"),
                      ("Teste2", "teste2_monthly_random_split.png"),
                      ("Teste4", "teste4_bull_bear_regime_split.png")]:
    print(f"Counting {teste}...")
    dc = count_by_date(os.path.join(BASE, teste))
    plot_from_data(teste, dc, fname)

# Teste 3: clean chronological split without Jun 2020 label
print("Generating Teste3...")
plot_chronological("teste3_chronological_split.png")

print("Done.")
