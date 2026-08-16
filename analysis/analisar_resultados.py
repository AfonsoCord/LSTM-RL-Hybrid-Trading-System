import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

RESULTS_RL_DIR   = "resultadosRLfinal2"
RESULTS_BM_DIR   = "BenchmarkResults"
OUTPUT_DIR       = "AnaliseResultados"
INITIAL_AMOUNT   = 10_000.0

def _f(v, default: float = 0.0) -> float:
    """Converte para float, substituindo None/NaN por default."""
    if v is None:
        return default
    try:
        r = float(v)
        return r if np.isfinite(r) else default
    except (TypeError, ValueError):
        return default

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Métricas (igual a treinar_modelo_longo.py) ─────────────────────────────────

def sortino(rets: np.ndarray, ann: float = 1.0) -> float:
    if len(rets) < 2:
        return 0.0
    ds = float(np.sqrt(np.mean(np.minimum(rets, 0.0) ** 2)))
    if ds < 1e-8:
        return float(np.mean(rets) * np.sqrt(ann)) if np.mean(rets) > 0 else 0.0
    return float(np.mean(rets) / ds * np.sqrt(ann))


def sharpe(rets: np.ndarray, ann: float = 1.0) -> float:
    if len(rets) < 2:
        return 0.0
    std = float(np.std(rets))
    return float(np.mean(rets) / std * np.sqrt(ann)) if std > 1e-8 else 0.0


def max_drawdown(equity: np.ndarray) -> float:
    if len(equity) < 2:
        return 0.0
    roll_max = np.maximum.accumulate(equity)
    dd = (equity - roll_max) / np.where(roll_max > 0, roll_max, 1.0)
    return float(np.min(dd))


def var_cvar(rets: np.ndarray, conf: float = 0.95):
    if len(rets) < 2:
        return 0.0, 0.0
    threshold = np.percentile(rets, (1 - conf) * 100)
    var  = float(-threshold)
    tail = rets[rets <= threshold]
    cvar = float(-np.mean(tail)) if len(tail) > 0 else var
    return var, cvar


def cagr_from_roi(avg_roi: float, avg_steps: float) -> float:
    avg_years = avg_steps / 252.0
    if avg_years > 1e-4 and (1 + avg_roi) > 0:
        return (1 + avg_roi) ** (1 / avg_years) - 1
    return -1.0 if avg_years > 1e-4 else 0.0


# ── Carregar resultados RL ─────────────────────────────────────────────────────

def carregar_rl(base_dir: str) -> list[dict]:
    runs = []
    for folder in sorted(Path(base_dir).iterdir()):
        json_path = folder / "resultados.json"
        if not json_path.exists():
            continue
        with open(json_path) as f:
            data = json.load(f)
        folds = data["walk_forward"]["folds"]
        agg   = data["walk_forward"]["aggregate"]
        final = data.get("final_model", {})
        run = {
            "nome":         folder.name,
            "spread_type":  data.get("spread_type", ""),
            "teste_id":     data.get("teste_id", ""),
            "n_folds":      data["wf_n_folds"],
            "timesteps":    data["wf_timesteps"],
            "folds":        folds,
            # WF aggregate
            "wf_sortino_mean": _f(agg.get("sortino_val_mean", 0)),
            "wf_sortino_std":  _f(agg.get("sortino_val_std",  0)),
            "wf_sharpe_mean":  _f(agg.get("sharpe_val_mean",  0)),
            "wf_mdd_mean":     _f(agg.get("mdd_val_mean",     0)),
            "wf_mdd_std":      _f(agg.get("mdd_val_std",      0)),
            "wf_cagr_mean":    _f(agg.get("cagr_val_mean",    0)),
            "wf_calmar_mean":  _f(agg.get("calmar_val_mean",  0)),
            # Test — nan_to_num protege contra JSON NaN de runs antigos
            "test_sortino":  _f(final.get("sortino_test",       0)),
            "test_sharpe":   _f(final.get("sharpe_test",        0)),
            "test_mdd":      _f(final.get("mdd_test",           0)),
            "test_roi":      _f(final.get("roi_test",           0)),
            "test_cagr":     _f(final.get("cagr_test",          0)),
            "test_calmar":   _f(final.get("calmar_test",        0)),
            "test_wr":       _f(final.get("wr_test",            0)),
            "test_var95":    _f(final.get("var_95_test",        0)),
            "test_cvar95":   _f(final.get("cvar_95_test",       0)),
            "test_trades":   int(final.get("total_trades_test", 0) or 0),
            "test_avghol":   _f(final.get("avg_hold_test",      0)),
            "test_forced":   _f(final.get("pct_forced_test",    0)),
            "test_avg_win":  _f(final.get("avg_win_test",       0)),
            "test_avg_loss": _f(final.get("avg_loss_test",      0)),
        }
        runs.append(run)
    return runs


# ── Carregar benchmark ─────────────────────────────────────────────────────────

def _metricas_benchmark(trades_json: dict) -> dict:
    """Calcula métricas do benchmark a partir do JSON de trades."""
    all_rets, pnl_list = [], []
    wins = losses = 0
    monthly_profits: dict[str, float] = {}

    for data, pares in trades_json.items():
        m_profit = 0.0
        for par, trade_dict in pares.items():
            for tid, detalhes in trade_dict.items():
                for label, val in detalhes.items():
                    ret = val / INITIAL_AMOUNT
                    all_rets.append(ret)
                    pnl_list.append(val)
                    m_profit += val
                    if val > 0:
                        wins += 1
                    else:
                        losses += 1
        monthly_profits[data] = m_profit

    if not all_rets:
        return {}

    rets = np.array(all_rets, dtype=np.float64)
    total = wins + losses
    wr    = wins / max(total, 1)

    # Sortino/Sharpe per-trade (aprox. 252/avg_hold anualização; sem avg_hold usamos 252)
    ann = 252.0
    s   = sortino(rets, ann)
    sh  = sharpe(rets, ann)

    # Equity curve mensal
    df_m = pd.Series(monthly_profits, dtype=float).sort_index()
    df_m.index = pd.to_datetime(df_m.index)
    equity = df_m.cumsum() + INITIAL_AMOUNT
    mdd    = max_drawdown(equity.values)

    avg_pnl = float(np.mean(pnl_list))
    avg_win = float(np.mean([p for p in pnl_list if p > 0])) if wins > 0 else 0.0
    avg_los = float(np.mean([p for p in pnl_list if p <= 0])) if losses > 0 else 0.0
    var95, cvar95 = var_cvar(rets)

    roi  = float((equity.iloc[-1] - INITIAL_AMOUNT) / INITIAL_AMOUNT)
    n_months = max(len(df_m), 1)
    cagr = cagr_from_roi(roi, n_months * 21)  # ~21 dias úteis/mês

    return {
        "sortino": s, "sharpe": sh, "mdd": abs(mdd),
        "wr": wr, "total_trades": total,
        "avg_win": avg_win, "avg_loss": avg_los,
        "var95": var95, "cvar95": cvar95,
        "roi": roi, "cagr": cagr,
        "calmar": s / max(abs(mdd), 1e-8),
    }


def carregar_benchmarks(base_dir: str) -> list[dict]:
    bms = []
    for fname in sorted(os.listdir(base_dir)):
        if not fname.endswith("_trades.json"):
            continue
        nome = fname.replace("_trades.json", "")
        with open(os.path.join(base_dir, fname)) as f:
            data = json.load(f)
        m = _metricas_benchmark(data)
        if m:
            bms.append({"nome": nome, **m})
    return bms


# ── Tabelas ────────────────────────────────────────────────────────────────────

def tabela_rl_wf(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        rows.append({
            "Run":            r["nome"],
            "Spread":         r["spread_type"],
            "Folds":          r["n_folds"],
            "Sortino_WF_μ":   f"{r['wf_sortino_mean']:+.3f}",
            "Sortino_WF_σ":   f"{r['wf_sortino_std']:.3f}",
            "Sharpe_WF_μ":    f"{r['wf_sharpe_mean']:+.3f}",
            "MDD_WF_μ":       f"{r['wf_mdd_mean']:.1%}",
            "CAGR_WF_μ":      f"{r['wf_cagr_mean']:+.2%}",
            "Calmar_WF_μ":    f"{r['wf_calmar_mean']:.3f}",
        })
    return pd.DataFrame(rows)


def tabela_rl_test(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        rows.append({
            "Run":        r["nome"],
            "Spread":     r["spread_type"],
            "Sortino":    f"{r['test_sortino']:+.3f}",
            "Sharpe":     f"{r['test_sharpe']:+.3f}",
            "MDD":        f"{r['test_mdd']:.1%}",
            "WR":         f"{r['test_wr']:.1%}",
            "CAGR":       f"{r['test_cagr']:+.2%}",
            "Calmar":     f"{r['test_calmar']:.3f}",
            "VaR95":      f"{r['test_var95']:.2%}",
            "CVaR95":     f"{r['test_cvar95']:.2%}",
            "Trades":     r["test_trades"],
            "AvgHold":    f"{r['test_avghol']:.1f}",
            "Forced%":    f"{r['test_forced']:.1%}",
            "Avg Win":    f"{r['test_avg_win']:+.2f}",
            "Avg Loss":   f"{r['test_avg_loss']:+.2f}",
        })
    return pd.DataFrame(rows)


def tabela_benchmark(bms: list[dict]) -> pd.DataFrame:
    rows = []
    for b in bms:
        rows.append({
            "Benchmark":   b["nome"],
            "Sortino":     f"{b['sortino']:+.3f}",
            "Sharpe":      f"{b['sharpe']:+.3f}",
            "MDD":         f"{b['mdd']:.1%}",
            "WR":          f"{b['wr']:.1%}",
            "CAGR":        f"{b['cagr']:+.2%}",
            "Calmar":      f"{b['calmar']:.3f}",
            "VaR95":       f"{b['var95']:.2%}",
            "CVaR95":      f"{b['cvar95']:.2%}",
            "Trades":      b["total_trades"],
            "Avg Win":     f"{b['avg_win']:+.2f}",
            "Avg Loss":    f"{b['avg_loss']:+.2f}",
        })
    return pd.DataFrame(rows)


# ── Plots ──────────────────────────────────────────────────────────────────────

def plot_wf_folds(runs: list[dict], output_dir: str):
    for run in runs:
        folds = run["folds"]
        anos  = [f["label"].split("val=")[1][:4] for f in folds]
        sortinos = [f["sortino_val"] for f in folds]
        mdds     = [f["mdd_val"] * 100 for f in folds]
        cagrs    = [f.get("cagr_val", 0) * 100 for f in folds]

        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        fig.suptitle(f"Walk-Forward: {run['nome']}", fontsize=13)

        ax = axes[0]
        colors = ["green" if s > 0 else "red" for s in sortinos]
        ax.bar(anos, sortinos, color=colors, alpha=0.8)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axhline(np.mean(sortinos), color="navy", linestyle="--", linewidth=1.2,
                   label=f"Média {np.mean(sortinos):.2f}")
        ax.set_ylabel("Sortino")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

        ax = axes[1]
        ax.bar(anos, mdds, color="darkorange", alpha=0.8)
        ax.axhline(np.mean(mdds), color="navy", linestyle="--", linewidth=1.2,
                   label=f"Média {np.mean(mdds):.1f}%")
        ax.set_ylabel("MDD (%)")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

        ax = axes[2]
        colors_c = ["green" if c > 0 else "red" for c in cagrs]
        ax.bar(anos, cagrs, color=colors_c, alpha=0.8)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel("CAGR (%)")
        ax.set_xlabel("Ano de validação")
        ax.grid(axis="y", alpha=0.3)

        plt.xticks(rotation=45)
        plt.tight_layout()
        fname = os.path.join(output_dir, f"{run['nome']}_wf_folds.png")
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Guardado: {fname}")


def plot_comparacao_rl_bm(runs: list[dict], bms: list[dict], output_dir: str):
    if not runs or not bms:
        return

    metricas = ["sortino", "sharpe", "mdd", "wr", "cagr", "calmar"]
    labels_m  = ["Sortino", "Sharpe", "MDD", "Win Rate", "CAGR", "Calmar"]

    # Construir dados
    rl_vals = {m: [] for m in metricas}
    rl_nomes = []
    for r in runs:
        rl_nomes.append(r["nome"].replace("Teste3_", "").replace("_wf", ""))
        rl_vals["sortino"].append(r["test_sortino"])
        rl_vals["sharpe"].append(r["test_sharpe"])
        rl_vals["mdd"].append(r["test_mdd"])
        rl_vals["wr"].append(r["test_wr"])
        rl_vals["cagr"].append(r["test_cagr"])
        rl_vals["calmar"].append(r["test_calmar"])

    bm_vals = {m: [] for m in metricas}
    bm_nomes = []
    for b in bms:
        bm_nomes.append(b["nome"])
        bm_vals["sortino"].append(b["sortino"])
        bm_vals["sharpe"].append(b["sharpe"])
        bm_vals["mdd"].append(b["mdd"])
        bm_vals["wr"].append(b["wr"])
        bm_vals["cagr"].append(b["cagr"])
        bm_vals["calmar"].append(b["calmar"])

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("RL vs Benchmark — Test Set", fontsize=14)

    for ax, m, label in zip(axes.flat, metricas, labels_m):
        x = np.arange(len(rl_nomes))
        w = 0.35

        # Normalizar MDD/WR/CAGR para % visível
        scale = 100 if m in ("mdd", "wr", "cagr") else 1
        rv = [v * scale for v in rl_vals[m]]
        bv = [v * scale for v in bm_vals[m]]

        ax.bar(x - w/2, rv, w, label="RL", color="steelblue", alpha=0.85)
        # Benchmark: mostrar como linha horizontal (média)
        for i, (bname, bval) in enumerate(zip(bm_nomes, bv)):
            ax.axhline(bval, linestyle="--", alpha=0.7, linewidth=1.2, label=bname)

        ax.set_title(label + ("%" if m in ("mdd", "wr", "cagr") else ""))
        ax.set_xticks(x)
        ax.set_xticklabels(rl_nomes, rotation=30, ha="right", fontsize=8)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fname = os.path.join(output_dir, "rl_vs_benchmark.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Guardado: {fname}")


def plot_sortino_scatter(runs: list[dict], output_dir: str):
    """Sortino WF (validação) vs Sortino Test — overfitting check."""
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(8, 6))
    for r in runs:
        ax.scatter(r["wf_sortino_mean"], r["test_sortino"],
                   s=80, zorder=3,
                   label=r["nome"].replace("Teste3_", "").replace("_wf", ""))
        ax.annotate(r["nome"].replace("Teste3_", "").replace("_wf", ""),
                    (r["wf_sortino_mean"], r["test_sortino"]),
                    fontsize=8, xytext=(4, 4), textcoords="offset points")

    lims = [ax.get_xlim(), ax.get_ylim()]
    mn = min(lims[0][0], lims[1][0])
    mx = max(lims[0][1], lims[1][1])
    ax.plot([mn, mx], [mn, mx], "k--", alpha=0.4, label="Val = Test")
    ax.set_xlabel("Sortino WF Médio (Validação)")
    ax.set_ylabel("Sortino Test")
    ax.set_title("Overfitting Check: WF Validação vs Test")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fname = os.path.join(output_dir, "sortino_scatter.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Guardado: {fname}")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Análise de Resultados ===\n")

    print("A carregar resultados RL...")
    runs = carregar_rl(RESULTS_RL_DIR)
    print(f"  {len(runs)} run(s) encontrado(s): {[r['nome'] for r in runs]}")

    print("A carregar benchmarks...")
    bms = carregar_benchmarks(RESULTS_BM_DIR)
    print(f"  {len(bms)} benchmark(s): {[b['nome'] for b in bms]}")

    # ── Tabelas ──────────────────────────────────────────────────────────────
    print("\n--- Walk-Forward (Validação) ---")
    df_wf = tabela_rl_wf(runs)
    print(df_wf.to_string(index=False))
    df_wf.to_csv(os.path.join(OUTPUT_DIR, "wf_summary.csv"), index=False)

    print("\n--- Test Set (RL) ---")
    df_test = tabela_rl_test(runs)
    print(df_test.to_string(index=False))
    df_test.to_csv(os.path.join(OUTPUT_DIR, "test_summary.csv"), index=False)

    print("\n--- Benchmark ---")
    df_bm = tabela_benchmark(bms)
    print(df_bm.to_string(index=False))
    df_bm.to_csv(os.path.join(OUTPUT_DIR, "benchmark_summary.csv"), index=False)

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\nA gerar plots...")
    plot_wf_folds(runs, OUTPUT_DIR)
    plot_comparacao_rl_bm(runs, bms, OUTPUT_DIR)
    plot_sortino_scatter(runs, OUTPUT_DIR)

    print(f"\nAnálise concluída. Resultados em: {OUTPUT_DIR}/")
