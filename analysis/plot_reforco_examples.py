import numpy as np
import json
import os
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

BASE = r"c:\Users\afons\PycharmProjects\pythonProject1\Tese\TodosComputedFeatures\Teste3\test"
OUT_DIR = r"c:\Users\afons\PycharmProjects\pythonProject1\Tese\imagens"

ENTRY_Z = 2.0
REINFORCE_Z = 3.0
STOPLOSS_Z = 4.0
SEQ_LEN = 30


def load_pair(prefix):
    npy = np.load(f"{BASE}/{prefix}.npy").astype(np.float32)
    npy = np.delete(npy, [24, 25], axis=1)
    npy = np.nan_to_num(npy, nan=0.0, posinf=0.0, neginf=0.0)
    with open(f"{BASE}/{prefix}.json") as f:
        meta = json.load(f)
    return npy, meta


def find_trade_events(z, direction, start=SEQ_LEN):
    events = {}
    position = 0

    for s in range(start, len(z)):
        zn, zp = float(z[s]), float(z[s - 1])
        if not (np.isfinite(zn) and np.isfinite(zp)):
            continue

        if position == 0:
            if direction == "neg":
                if zn <= -ENTRY_Z and zp > -ENTRY_Z:
                    position = -1
                    events["entry"] = s
            else:
                if zn >= ENTRY_Z and zp < ENTRY_Z:
                    position = 1
                    events["entry"] = s

        elif abs(position) == 1 and "reinforce" not in events:
            if direction == "neg":
                if zn <= -REINFORCE_Z and zp > -REINFORCE_Z:
                    position = -2
                    events["reinforce"] = s
                elif zn >= 0:
                    events["exit"] = s
                    break
                elif zn >= STOPLOSS_Z or zn <= -STOPLOSS_Z:
                    events["exit"] = s
                    break
            else:
                if zn >= REINFORCE_Z and zp < REINFORCE_Z:
                    position = 2
                    events["reinforce"] = s
                elif zn <= 0:
                    events["exit"] = s
                    break
                elif zn <= -STOPLOSS_Z or zn >= STOPLOSS_Z:
                    events["exit"] = s
                    break

        elif abs(position) == 2:
            if direction == "neg":
                if zn >= 0 or zn <= -STOPLOSS_Z:
                    events["exit"] = s
                    break
            else:
                if zn <= 0 or zn >= STOPLOSS_Z:
                    events["exit"] = s
                    break

    return events


def plot_single(prefix, direction, pnl, filename):
    npy, meta = load_pair(prefix)
    z = npy[:, 0]
    dates_str = meta["dates"]
    dates = [datetime.strptime(d, "%Y-%m-%d") for d in dates_str]
    t1, t2 = meta["ticker1"], meta["ticker2"]
    p1 = np.nan_to_num(np.array(meta["prices"][f"Close_{t1}"], dtype=np.float32), nan=1.0)
    p2 = np.nan_to_num(np.array(meta["prices"][f"Close_{t2}"], dtype=np.float32), nan=1.0)

    events = find_trade_events(z, direction)
    print(f"{prefix}: {events}")

    color_pnl = "#2ca02c" if pnl > 0 else "#d62728"

    fig, (ax_z, ax_p) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # --- Z-score ---
    ax_z.plot(dates, z, color="steelblue", linewidth=2.2, zorder=2)

    thresholds = [
        (ENTRY_Z, "green", "--"),
        (REINFORCE_Z, "purple", "--"),
        (STOPLOSS_Z, "red", "--"),
    ]
    for val, col, ls in thresholds:
        ax_z.axhline(val, color=col, linestyle=ls, alpha=0.5, linewidth=0.8)
        ax_z.axhline(-val, color=col, linestyle=ls, alpha=0.5, linewidth=0.8)
    ax_z.axhline(0, color="gray", linestyle=":", alpha=0.4, linewidth=0.8)

    entry_marker = "v" if direction == "pos" else "^"

    if "entry" in events and "exit" in events:
        e, x = events["entry"], events["exit"]
        ax_z.axvspan(dates[e], dates[x], alpha=0.08, color=color_pnl)

        ax_z.scatter([dates[e]], [z[e]], color="green", s=120, marker=entry_marker,
                     edgecolors="black", linewidths=0.8, zorder=5, label="Entry")

        if "reinforce" in events:
            r = events["reinforce"]
            ax_z.scatter([dates[r]], [z[r]], color="purple", s=100, marker="D",
                         edgecolors="black", linewidths=0.8, zorder=5, label="Reinforce")

        ax_z.scatter([dates[x]], [z[x]], color="black", s=120, marker="x",
                     linewidths=1.5, zorder=5, label="Exit")

    ax_z.set_ylabel("Z-score", fontsize=11)
    ax_z.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax_z.grid(True, alpha=0.25)

    # --- Prices ---
    ax_p.plot(dates, p1, color="tab:blue", linewidth=2.2, label="Stock A")
    ax_p.plot(dates, p2, color="tab:orange", linewidth=2.2, label="Stock B")

    if "entry" in events and "exit" in events:
        e, x = events["entry"], events["exit"]
        ax_p.axvspan(dates[e], dates[x], alpha=0.08, color=color_pnl)
        ax_p.axvline(dates[e], color="green", linestyle="-", alpha=0.5, linewidth=1)
        ax_p.scatter([dates[e]], [p1[e]], color="green", s=120, marker=entry_marker,
                     edgecolors="black", linewidths=0.8, zorder=5)
        ax_p.scatter([dates[e]], [p2[e]], color="green", s=120, marker=entry_marker,
                     edgecolors="black", linewidths=0.8, zorder=5)
        if "reinforce" in events:
            r = events["reinforce"]
            ax_p.axvline(dates[r], color="purple", linestyle="-", alpha=0.5, linewidth=1)
            ax_p.scatter([dates[r]], [p1[r]], color="purple", s=100, marker="D",
                         edgecolors="black", linewidths=0.8, zorder=5)
            ax_p.scatter([dates[r]], [p2[r]], color="purple", s=100, marker="D",
                         edgecolors="black", linewidths=0.8, zorder=5)
        ax_p.axvline(dates[x], color="black", linestyle="-", alpha=0.5, linewidth=1)
        ax_p.scatter([dates[x]], [p1[x]], color="black", s=120, marker="x",
                     linewidths=1.5, zorder=5)
        ax_p.scatter([dates[x]], [p2[x]], color="black", s=120, marker="x",
                     linewidths=1.5, zorder=5)

    ax_p.set_ylabel("Price ($)", fontsize=11)
    ax_p.set_xlabel("Date", fontsize=11)
    ax_p.legend(loc="best", fontsize=9, framealpha=0.9)
    ax_p.grid(True, alpha=0.25)
    ax_p.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax_p.tick_params(axis="x", rotation=45, labelsize=8)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, filename)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


os.makedirs(OUT_DIR, exist_ok=True)

plot_single(
    prefix="LogSpreadsTreinoUpdated__2018-02-01_BIIB_IQV",
    direction="neg",
    pnl=-3238.79,
    filename="benchmark_reforco_mau_BIIB_IQV.png",
)

plot_single(
    prefix="LogSpreadsTreinoUpdated__2021-12-01_EMR_GE",
    direction="pos",
    pnl=2733.27,
    filename="benchmark_reforco_bom_EMR_GE.png",
)
