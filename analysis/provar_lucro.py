"""
Estratégia de threshold simples sobre um par aleatório.
Prova que o ambiente e os dados permitem lucro com a lógica de mean-reversion.

Estratégia:
  - Entrar short spread (ação 1) quando z_score > ENTRY_THRESHOLD
  - Entrar long spread (ação 2) quando z_score < -ENTRY_THRESHOLD
  - Fechar quando |z_score| < EXIT_THRESHOLD
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime
import random
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
from pair_trading_env_teste3 import (
    PairTradingEnvTeste3,
    load_datasets_from_precomputed,
    SEQ_LEN,
)
from sb3_contrib.common.wrappers import ActionMasker

# ── Configuração ───────────────────────────────────────────────────────────────
FEATURES_DIR     = os.path.join("TodosComputedFeatures", "Teste3")
SPREAD_TYPE      = "LogSpreadsTreinoUpdated"
SPLIT            = "train"
N_PAIRS          = 10        # pares a testar; o plot mostra o mais lucrativo
ENTRY_THRESHOLD  = 1.5       # |z| para entrar
EXIT_THRESHOLD   = 0.3       # |z| para sair
SEED             = None      # None = aleatório


# ── Estratégia de threshold ────────────────────────────────────────────────────

def action_threshold(z_score: float, position: int, masks: np.ndarray) -> int:
    """Regra simples de mean-reversion baseada em z-score."""
    if position == 0:
        if z_score > ENTRY_THRESHOLD and masks[1]:
            return 1   # short spread
        if z_score < -ENTRY_THRESHOLD and masks[2]:
            return 2   # long spread
        return -1      # ficar flat (sem ação possível → será ignorado)
    else:
        if abs(z_score) < EXIT_THRESHOLD and masks[0]:
            return 0   # fechar
        # manter posição: usar ação da mesma direção (hold)
        if position == -1 and masks[1]:
            return 1
        if position == 1 and masks[2]:
            return 2
        if position == -2 and masks[3]:
            return 3
        if position == 2 and masks[4]:
            return 4
        return 0       # fallback: fechar


def correr_par(key, dataset):
    env = PairTradingEnvTeste3(datasets={key: dataset})
    obs, _ = env.reset()
    inner = env.unwrapped

    history = {
        "z": [], "equity": [], "position": [],
        "dates": inner._dates[SEQ_LEN:],
    }
    trades = []

    done = False
    while not done:
        step_idx = min(inner.current_step, inner.end_step)
        z = float(inner.z_scores_full[step_idx])
        p1, p2 = inner._preco(step_idx)
        equity = inner.balance + inner.compute_unrealized(p1, p2)

        history["z"].append(z)
        history["equity"].append(equity)
        history["position"].append(inner.position)

        masks = np.array([True, True, True, False, False], dtype=bool)  # flat masks
        if inner.position == -1:
            masks = np.array([True, True, False, True, False], dtype=bool)
        elif inner.position == 1:
            masks = np.array([True, False, True, False, True], dtype=bool)
        elif inner.position == -2:
            masks = np.array([True, False, False, True, False], dtype=bool)
        elif inner.position == 2:
            masks = np.array([True, False, False, False, True], dtype=bool)

        action = action_threshold(z, inner.position, masks)
        if action == -1:
            action = 0 if masks[0] else int(np.argmax(masks))

        obs, reward, done, truncated, _ = env.step(action)
        if truncated:
            break

    env.close()

    # métricas
    eq = np.array(history["equity"])
    ret = np.diff(eq) / np.where(eq[:-1] > 0, eq[:-1], 1.0)
    pnl_total = eq[-1] - eq[0]
    pnl_pct   = pnl_total / eq[0] * 100

    n_trades = len(inner.trade_history)
    wins  = sum(1 for t in inner.trade_history if t["pnl"] > 0)
    wr    = wins / max(n_trades, 1)
    avg_h = np.mean([t["holding_steps"] for t in inner.trade_history]) if n_trades else 0

    excess = ret - 0.02 / 252
    downside_std = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    sortino = float(np.mean(excess) / downside_std * np.sqrt(252)) if downside_std > 1e-8 else 0.0

    return {
        "key": key,
        "ticker1": inner.ticker1,
        "ticker2": inner.ticker2,
        "pnl_total": pnl_total,
        "pnl_pct": pnl_pct,
        "sortino": sortino,
        "n_trades": n_trades,
        "win_rate": wr,
        "avg_hold": avg_h,
        "history": history,
        "trade_history": inner.trade_history,
        "initial_balance": inner.initial_balance,
    }


# ── Plot ───────────────────────────────────────────────────────────────────────

def plot_par(result):
    hist  = result["history"]
    dates = [datetime.strptime(d, "%Y-%m-%d") for d in hist["dates"]]
    z     = np.array(hist["z"])
    eq    = np.array(hist["equity"])
    pos   = np.array(hist["position"])

    n = min(len(dates), len(z), len(eq), len(pos))
    dates, z, eq, pos = dates[:n], z[:n], eq[:n], pos[:n]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    t1, t2 = result["ticker1"], result["ticker2"]
    fig.suptitle(
        f"{t1} / {t2}  —  Estratégia Threshold  (entry |z|>{ENTRY_THRESHOLD}, exit |z|<{EXIT_THRESHOLD})\n"
        f"PnL={result['pnl_pct']:+.2f}%  |  Sortino={result['sortino']:+.3f}  |  "
        f"Trades={result['n_trades']}  |  WR={result['win_rate']:.0%}  |  AvgHold={result['avg_hold']:.1f} steps",
        fontsize=11, fontweight="bold",
    )

    # ── Z-score ──────────────────────────────────────────────────────────────
    ax1 = axes[0]
    ax1.plot(dates, z, color="steelblue", lw=1.3, zorder=3)
    ax1.fill_between(dates, z, 0, where=(z > 0), alpha=0.1, color="red")
    ax1.fill_between(dates, z, 0, where=(z < 0), alpha=0.1, color="green")
    for lvl, col, ls in [(ENTRY_THRESHOLD, "red", "--"), (-ENTRY_THRESHOLD, "green", "--"),
                          (EXIT_THRESHOLD, "gray", ":"), (-EXIT_THRESHOLD, "gray", ":"),
                          (0, "black", "-")]:
        ax1.axhline(lvl, color=col, lw=0.8, ls=ls, alpha=0.7)

    # marcadores de entrada/saída
    for trade in result["trade_history"]:
        idx_e = trade["step_entrada"] - SEQ_LEN
        idx_s = trade["step_saida"]   - SEQ_LEN
        if 0 <= idx_e < n:
            color_e = "red" if trade["tipo"].startswith("SHORT1") else "green"
            ax1.axvline(dates[idx_e], color=color_e, lw=0.7, alpha=0.5)
        if 0 <= idx_s < n:
            color_s = "lime" if trade["pnl"] > 0 else "tomato"
            ax1.scatter(dates[idx_s], z[idx_s], marker="x", s=60,
                        color=color_s, zorder=5, linewidths=1.5)

    ax1.set_ylabel("Z-score", fontsize=9)
    ax1.set_ylim(-4.5, 4.5)
    ax1.grid(alpha=0.25)

    # ── Posição ───────────────────────────────────────────────────────────────
    ax2 = axes[1]
    ax2.step(dates, pos, color="purple", lw=1.2, where="post")
    ax2.fill_between(dates, pos, 0, step="post", alpha=0.15, color="purple")
    ax2.axhline(0, color="black", lw=0.6)
    ax2.set_ylabel("Posição", fontsize=9)
    ax2.set_yticks([-2, -1, 0, 1, 2])
    ax2.set_yticklabels(["−2 (dbl short)", "−1 (short)", "0", "+1 (long)", "+2 (dbl long)"], fontsize=7)
    ax2.grid(alpha=0.25)

    # ── Equity ────────────────────────────────────────────────────────────────
    ax3 = axes[2]
    color_eq = "darkgreen" if eq[-1] >= eq[0] else "crimson"
    ax3.plot(dates, eq, color=color_eq, lw=1.4)
    ax3.axhline(result["initial_balance"], color="black", lw=0.7, ls="--", alpha=0.5)
    ax3.fill_between(dates, eq, result["initial_balance"],
                     where=(eq >= result["initial_balance"]), alpha=0.15, color="green")
    ax3.fill_between(dates, eq, result["initial_balance"],
                     where=(eq < result["initial_balance"]),  alpha=0.15, color="red")
    ax3.set_ylabel("Equity ($)", fontsize=9)
    ax3.grid(alpha=0.25)

    legend = [
        mpatches.Patch(color="red",   alpha=0.6, label="Entrada short spread"),
        mpatches.Patch(color="green", alpha=0.6, label="Entrada long spread"),
        plt.Line2D([0], [0], marker="x", color="lime",  lw=0, markersize=8, label="Fecho lucrativo"),
        plt.Line2D([0], [0], marker="x", color="tomato", lw=0, markersize=8, label="Fecho com perda"),
    ]
    ax1.legend(handles=legend, fontsize=7, loc="upper right")

    plt.tight_layout()
    out = f"provar_lucro_{t1}_{t2}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Guardado em: {out}")
    plt.show()


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if SEED is not None:
        random.seed(SEED)

    datasets = load_datasets_from_precomputed(
        split=SPLIT, spread_type=SPREAD_TYPE, features_dir=FEATURES_DIR
    )
    keys = random.sample(list(datasets.keys()), min(N_PAIRS, len(datasets)))

    print(f"\nA testar {len(keys)} pares com estratégia threshold...\n")
    resultados = []
    for key in keys:
        r = correr_par(key, datasets[key])
        resultados.append(r)
        sign = "+" if r["pnl_pct"] > 0 else "-"
        print(
            f"  [{sign}] {r['ticker1']:5s}/{r['ticker2']:5s}  "
            f"PnL={r['pnl_pct']:+6.2f}%  Sortino={r['sortino']:+.3f}  "
            f"Trades={r['n_trades']:2d}  WR={r['win_rate']:.0%}  AvgHold={r['avg_hold']:.1f}steps"
        )

    lucrativos = [r for r in resultados if r["pnl_pct"] > 0]
    print(f"\nResultado: {len(lucrativos)}/{len(resultados)} pares lucrativos")
    print(f"PnL médio: {np.mean([r['pnl_pct'] for r in resultados]):+.2f}%")
    print(f"Sortino médio: {np.mean([r['sortino'] for r in resultados]):+.3f}")

    # plot do par com melhor PnL
    melhor = max(resultados, key=lambda r: r["pnl_pct"])
    print(f"\nA plotar melhor par: {melhor['ticker1']}/{melhor['ticker2']} ({melhor['pnl_pct']:+.2f}%)")
    plot_par(melhor)
