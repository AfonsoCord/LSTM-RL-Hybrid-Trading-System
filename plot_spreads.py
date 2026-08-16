import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import json
import os
import random
from datetime import datetime

FEATURES_DIR = os.path.join("TodosComputedFeatures", "Teste3")
SPREAD_TYPE  = "LogSpreadsTreinoUpdated"
SPLIT        = "train"   # "train" | "val" | "test"
N_PLOTS      = 5
SEQ_LEN      = 30
SEED         = None      # None = aleatório a cada execução; int para reprodutível


def load_random_pairs(split, spread_type, features_dir, n, seed=None):
    if seed is not None:
        random.seed(seed)
    split_dir = os.path.join(features_dir, split)
    prefix    = f"{spread_type}__"
    npy_files = [f for f in os.listdir(split_dir)
                 if f.endswith(".npy") and f.startswith(prefix)]
    selected  = random.sample(npy_files, min(n, len(npy_files)))

    pairs = []
    for npy_file in selected:
        key       = npy_file[:-4]
        meta_path = os.path.join(split_dir, f"{key}.json")
        npy_path  = os.path.join(split_dir, npy_file)
        if not os.path.exists(meta_path):
            continue
        with open(meta_path) as f:
            meta = json.load(f)
        pairs.append({
            "meta":   meta,
            "static": np.load(npy_path, mmap_mode="r"),
        })
    return pairs


def _parse_dates(date_strs):
    return [datetime.strptime(d, "%Y-%m-%d") for d in date_strs]


def plot_spreads(pairs, split, spread_type):
    n   = len(pairs)
    fig, axes = plt.subplots(n, 2, figsize=(16, n * 3.2))
    if n == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle(
        f"{n} Pares Aleatórios — {spread_type}  [{split}]",
        fontsize=13, fontweight="bold", y=1.002,
    )

    for i, pair in enumerate(pairs):
        meta    = pair["meta"]
        static  = pair["static"]
        t1      = meta["ticker1"]
        t2      = meta["ticker2"]
        dates   = _parse_dates(meta["dates"])
        p1      = np.array(meta["prices"][f"Close_{t1}"],  dtype=np.float64)
        p2      = np.array(meta["prices"][f"Close_{t2}"],  dtype=np.float64)
        z       = static[:, 0].astype(np.float64)

        # usar só a janela de trading (após SEQ_LEN)
        sl      = slice(SEQ_LEN, None)
        d_plot  = dates[SEQ_LEN:]
        z_plot  = z[sl]
        p1_plot = p1[sl]
        p2_plot = p2[sl]

        # normalizar preços a base 100 no primeiro step visível
        p1_norm = p1_plot / p1_plot[0] * 100
        p2_norm = p2_plot / p2_plot[0] * 100

        date_range = f"{d_plot[0].strftime('%b %Y')} → {d_plot[-1].strftime('%b %Y')}"

        # ── Painel esquerdo: Z-score ──────────────────────────────────────────
        ax1 = axes[i, 0]
        ax1.plot(d_plot, z_plot, color="steelblue", lw=1.4, zorder=3)
        ax1.fill_between(d_plot, z_plot, 0,
                         where=(z_plot > 0), alpha=0.12, color="red")
        ax1.fill_between(d_plot, z_plot, 0,
                         where=(z_plot < 0), alpha=0.12, color="green")
        for level, color, ls in [
            ( 2.0, "red",   "--"),
            (-2.0, "green", "--"),
            ( 1.0, "orange", ":"),
            (-1.0, "orange", ":"),
            ( 0.0, "black",  "-"),
        ]:
            ax1.axhline(level, color=color, lw=0.8, ls=ls, alpha=0.7)

        ax1.set_title(f"{t1} / {t2}   [{date_range}]", fontsize=9)
        ax1.set_ylabel("Z-score", fontsize=8)
        ax1.set_ylim(-4.5, 4.5)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
        ax1.tick_params(axis="both", labelsize=7)
        ax1.grid(alpha=0.25)

        # ── Painel direito: Preços normalizados ───────────────────────────────
        ax2 = axes[i, 1]
        ax2.plot(d_plot, p1_norm, color="tab:blue",   lw=1.3, label=t1)
        ax2.plot(d_plot, p2_norm, color="tab:orange",  lw=1.3, label=t2)
        ax2.axhline(100, color="black", lw=0.6, ls="--", alpha=0.4)
        ax2.set_title(f"{t1} / {t2}  — Preços (base 100)", fontsize=9)
        ax2.set_ylabel("Preço normalizado", fontsize=8)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
        ax2.tick_params(axis="both", labelsize=7)
        ax2.legend(fontsize=8, loc="best")
        ax2.grid(alpha=0.25)

    plt.tight_layout()
    out = f"plot_spreads_{split}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Guardado em: {out}")
    plt.show()


if __name__ == "__main__":
    pairs = load_random_pairs(SPLIT, SPREAD_TYPE, FEATURES_DIR, N_PLOTS, seed=SEED)
    print(f"Carregados {len(pairs)} pares do split '{SPLIT}'")
    plot_spreads(pairs, SPLIT, SPREAD_TYPE)
