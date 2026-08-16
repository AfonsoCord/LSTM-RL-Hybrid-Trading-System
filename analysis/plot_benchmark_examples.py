import numpy as np
import json
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

BASE = r"c:\Users\afons\PycharmProjects\pythonProject1\Tese\TodosComputedFeatures\Teste3\test"

ENTRY_Z = 2.0
REINFORCE_Z = 3.0
STOPLOSS_Z = 4.0
EXIT_Z = 0.0
SEQ_LEN = 30

def load_pair(prefix):
    npy = np.load(f"{BASE}/{prefix}.npy").astype(np.float32)
    npy = np.delete(npy, [24, 25], axis=1)
    npy = np.nan_to_num(npy, nan=0.0, posinf=0.0, neginf=0.0)
    with open(f"{BASE}/{prefix}.json") as f:
        meta = json.load(f)
    return npy, meta


def plot_trade(prefix, trade_entry_step, trade_exit_step, trade_tipo, trade_pnl, title, ax_title, axes):
    npy, meta = load_pair(prefix)
    z_scores = npy[:, 0]
    dates_str = meta["dates"]
    dates = [datetime.strptime(d, "%Y-%m-%d") for d in dates_str]
    t1, t2 = meta["ticker1"], meta["ticker2"]
    prices1 = np.nan_to_num(np.array(meta["prices"][f"Close_{t1}"], dtype=np.float32), nan=1.0)
    prices2 = np.nan_to_num(np.array(meta["prices"][f"Close_{t2}"], dtype=np.float32), nan=1.0)

    ax_z, ax_p = axes

    # --- Z-score panel ---
    ax_z.plot(dates, z_scores, color="steelblue", linewidth=1.5, label="Z-score")
    ax_z.axhline(ENTRY_Z, color="green", linestyle="--", alpha=0.5, label=f"Entry (±{ENTRY_Z})")
    ax_z.axhline(-ENTRY_Z, color="green", linestyle="--", alpha=0.5)
    ax_z.axhline(REINFORCE_Z, color="orange", linestyle="--", alpha=0.5, label=f"Reforço (±{REINFORCE_Z})")
    ax_z.axhline(-REINFORCE_Z, color="orange", linestyle="--", alpha=0.5)
    ax_z.axhline(STOPLOSS_Z, color="red", linestyle="--", alpha=0.5, label=f"Stop-loss (±{STOPLOSS_Z})")
    ax_z.axhline(-STOPLOSS_Z, color="red", linestyle="--", alpha=0.5)
    ax_z.axhline(EXIT_Z, color="gray", linestyle=":", alpha=0.5, label="Exit (0)")

    color_pnl = "green" if trade_pnl > 0 else "red"
    ax_z.axvspan(dates[trade_entry_step], dates[trade_exit_step],
                 alpha=0.15, color=color_pnl, label=f"Trade ({trade_pnl:+.0f}$)")
    ax_z.axvline(dates[trade_entry_step], color=color_pnl, linestyle="-", alpha=0.7, linewidth=1.5)
    ax_z.axvline(dates[trade_exit_step], color=color_pnl, linestyle="-", alpha=0.7, linewidth=1.5)

    ax_z.scatter([dates[trade_entry_step]], [z_scores[trade_entry_step]],
                 color=color_pnl, zorder=5, s=80, marker="^", edgecolors="black", label="Entrada")
    ax_z.scatter([dates[trade_exit_step]], [z_scores[trade_exit_step]],
                 color=color_pnl, zorder=5, s=80, marker="v", edgecolors="black", label="Saída")

    ax_z.set_ylabel("Z-score", fontsize=11)
    ax_z.set_title(ax_title, fontsize=13, fontweight="bold")
    ax_z.legend(loc="upper left", fontsize=7, ncol=2)
    ax_z.grid(True, alpha=0.3)
    ax_z.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax_z.tick_params(axis="x", rotation=45)

    # --- Prices panel ---
    ax_p.plot(dates, prices1, color="tab:blue", linewidth=1.2, label=t1)
    ax_p.plot(dates, prices2, color="tab:red", linewidth=1.2, label=t2)

    ax_p.axvspan(dates[trade_entry_step], dates[trade_exit_step],
                 alpha=0.15, color=color_pnl)
    ax_p.axvline(dates[trade_entry_step], color=color_pnl, linestyle="-", alpha=0.7, linewidth=1.5)
    ax_p.axvline(dates[trade_exit_step], color=color_pnl, linestyle="-", alpha=0.7, linewidth=1.5)

    ax_p.set_ylabel("Preço ($)", fontsize=11)
    ax_p.set_xlabel("Data", fontsize=11)
    ax_p.legend(loc="upper left", fontsize=9)
    ax_p.grid(True, alpha=0.3)
    ax_p.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax_p.tick_params(axis="x", rotation=45)


fig, axes = plt.subplots(2, 2, figsize=(18, 10), sharex=False)
fig.suptitle("Benchmark Clássico — Exemplo de Trade com Perda vs. Trade com Ganho",
             fontsize=15, fontweight="bold", y=0.98)

# Bad trade: DAL_HII
plot_trade(
    prefix="LogSpreadsTreinoUpdated__2024-02-01_DAL_HII",
    trade_entry_step=51, trade_exit_step=56,
    trade_tipo="DOUBLE_SHORT2_LONG1", trade_pnl=-3531.98,
    title="DAL_HII", ax_title="DAL vs HII — Perda (−$3,532 / −35.3%)",
    axes=(axes[0, 0], axes[1, 0]),
)

# Good trade: PRGO_UAA
plot_trade(
    prefix="LogSpreadsTreinoUpdated__2019-03-01_PRGO_UAA",
    trade_entry_step=46, trade_exit_step=86,
    trade_tipo="DOUBLE_SHORT2_LONG1", trade_pnl=2945.82,
    title="PRGO_UAA", ax_title="PRGO vs UAA — Ganho (+$2,946 / +29.5%)",
    axes=(axes[0, 1], axes[1, 1]),
)

plt.tight_layout(rect=[0, 0, 1, 0.95])
out_path = r"c:\Users\afons\PycharmProjects\pythonProject1\Tese\benchmark_examples.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Guardado em: {out_path}")
