import numpy as np
import json
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

BASE = r"c:\Users\afons\PycharmProjects\pythonProject1\Tese\TodosComputedFeatures\Teste3\test"
OUT = r"c:\Users\afons\PycharmProjects\pythonProject1\Tese\imagens\comparacao_MGM_NCLH_classico_vs_RL.png"

ENTRY_Z = 2.0
REINFORCE_Z = 3.0
STOPLOSS_Z = 4.0

PREFIX = "LogSpreadsTreinoUpdated__2023-09-01_MGM_NCLH"


def load_pair(prefix):
    npy = np.load(f"{BASE}/{prefix}.npy").astype(np.float32)
    with open(f"{BASE}/{prefix}.json") as f:
        meta = json.load(f)
    return npy, meta


def plot_col(ax_z, ax_p, npy, meta, dates, trades, col_title):
    z = npy[:, 0]
    t1, t2 = meta["ticker1"], meta["ticker2"]
    p1 = np.nan_to_num(np.array(meta["prices"][f"Close_{t1}"], dtype=np.float32), nan=1.0)
    p2 = np.nan_to_num(np.array(meta["prices"][f"Close_{t2}"], dtype=np.float32), nan=1.0)

    # --- Z-score panel ---
    ax_z.plot(dates, z, color="steelblue", linewidth=1.8, zorder=2)
    for val, col in [(ENTRY_Z, "green"), (REINFORCE_Z, "orange"), (STOPLOSS_Z, "red")]:
        ax_z.axhline(val, color=col, linestyle="--", alpha=0.5, linewidth=0.8)
        ax_z.axhline(-val, color=col, linestyle="--", alpha=0.5, linewidth=0.8)
    ax_z.axhline(0, color="gray", linestyle=":", alpha=0.4, linewidth=0.8)

    for tr in trades:
        e, x = tr["entry_step"], tr["exit_step"]
        color = "#2ca02c" if tr["pnl"] > 0 else "#d62728"
        ax_z.axvspan(dates[e], dates[x], alpha=0.15, color=color)
        ax_z.axvline(dates[e], color=color, linewidth=1.3, alpha=0.8)
        ax_z.axvline(dates[x], color=color, linewidth=1.3, alpha=0.8)
        ax_z.scatter([dates[e]], [z[e]], color=color, s=90, marker="^",
                     edgecolors="black", linewidths=0.7, zorder=5)
        ax_z.scatter([dates[x]], [z[x]], color=color, s=90, marker="v",
                     edgecolors="black", linewidths=0.7, zorder=5)
        mid = dates[(e + x) // 2]
        ax_z.annotate(f"{tr['label']}\n{tr['pnl']:+.0f}$ ({tr['ret']:+.1%})",
                      xy=(dates[x], z[x]), xytext=(0, 14 if tr["pnl"] > 0 else -30),
                      textcoords="offset points", ha="center", fontsize=8.5,
                      fontweight="bold", color=color)

    ax_z.set_ylabel("Z-score", fontsize=11)
    ax_z.set_title(col_title, fontsize=13, fontweight="bold")
    ax_z.grid(True, alpha=0.3)
    ax_z.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax_z.tick_params(axis="x", rotation=45)

    # --- Price panel ---
    ax_p.plot(dates, p1, color="tab:blue", linewidth=1.6, label=t1)
    ax_p.plot(dates, p2, color="tab:red", linewidth=1.6, label=t2)
    for tr in trades:
        e, x = tr["entry_step"], tr["exit_step"]
        color = "#2ca02c" if tr["pnl"] > 0 else "#d62728"
        ax_p.axvspan(dates[e], dates[x], alpha=0.15, color=color)
        ax_p.axvline(dates[e], color=color, linewidth=1.3, alpha=0.8)
        ax_p.axvline(dates[x], color=color, linewidth=1.3, alpha=0.8)
    ax_p.set_ylabel("Preço ($)", fontsize=11)
    ax_p.set_xlabel("Data", fontsize=11)
    ax_p.legend(loc="upper left", fontsize=9)
    ax_p.grid(True, alpha=0.3)
    ax_p.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax_p.tick_params(axis="x", rotation=45)


npy, meta = load_pair(PREFIX)
dates = [datetime.strptime(d, "%Y-%m-%d") for d in meta["dates"]]

fig, axes = plt.subplots(2, 2, figsize=(18, 10), sharex=False)
fig.suptitle("MGM vs NCLH — Benchmark Clássico (falha) vs Agente RL (mesmo período)",
             fontsize=15, fontweight="bold", y=0.98)

# Benchmark Clássico: entra 2024-09-19, aguenta até stop-loss 2024-10-15
plot_col(
    axes[0, 0], axes[1, 0], npy, meta, dates,
    trades=[dict(entry_step=42, exit_step=60, pnl=-2735.34, ret=-0.27353,
                 label="Benchmark (stop-loss)")],
    col_title="Benchmark Clássico — Perda (−$2,735 / −27.4%)",
)

# Agente RL: sai antes da queda final (2024-10-07)
plot_col(
    axes[0, 1], axes[1, 1], npy, meta, dates,
    trades=[dict(entry_step=39, exit_step=54, pnl=812.31, ret=0.08123,
                 label="RL Agent")],
    col_title="Agente RL — Ganho (+$812 / +8.1%)",
)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(OUT, dpi=150, bbox_inches="tight")
plt.close()
print(f"Guardado em: {OUT}")
