import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_OUTPUT_DIR = "GraficosBenchmark"
INITIAL_AMOUNT = 10_000.0

FIXED = "Fixed Sizing"
LSTM  = "LSTM Sizing"
COLOR_FIXED = "#2196F3"
COLOR_LSTM  = "#FF9800"

SPREAD_LABELS = {
    "LogSpreadsTreinoUpdated":              "LogSpread\n+Hurst",
    "LogSpreadsWithoutHurstTreinoUpdated":  "LogSpread\n-Hurst",
    "SpreadsTreinoUpdated":                 "Spread\n+Hurst",
    "SpreadsWithoutHurstUpdated":           "Spread\n-Hurst",
}

SPREAD_ORDER = list(SPREAD_LABELS.keys())

TESTES = ["Teste1", "Teste2", "Teste3", "Teste4"]


# ── Load data ─────────────────────────────────────────────────────────────────

def load_metrics(base_dir: str) -> dict[str, dict]:
    result = {}
    for f in Path(base_dir).glob("*_metrics.json"):
        with open(f) as fh:
            m = json.load(fh)
        result[m["spread_type"]] = m
    return result


def load_trades(base_dir: str) -> dict[str, list[dict]]:
    result = {}
    for f in Path(base_dir).glob("*_trades.json"):
        with open(f) as fh:
            trades = json.load(fh)
        stype = trades[0]["spread_type"] if trades else f.stem.replace("_test_trades", "")
        result[stype] = trades
    return result


# ── Equity helpers ────────────────────────────────────────────────────────────

def build_equity_monthly(trades: list[dict]) -> pd.Series:
    df = pd.DataFrame(trades)
    df["data_saida"] = pd.to_datetime(df["data_saida"])
    df["month"] = df["data_saida"].dt.to_period("M")
    monthly_pnl = df.groupby("month")["pnl"].sum()
    monthly_pnl.index = monthly_pnl.index.to_timestamp()
    return monthly_pnl.cumsum() + INITIAL_AMOUNT


def build_equity_daily(trades: list[dict]) -> pd.Series:
    df = pd.DataFrame(trades)
    df["data_saida"] = pd.to_datetime(df["data_saida"])
    daily_pnl = df.groupby("data_saida")["pnl"].sum()
    return daily_pnl.cumsum() + INITIAL_AMOUNT


# ── 1. Metrics Comparison ────────────────────────────────────────────────────

def plot_metrics_comparison(fixed: dict, lstm: dict, output_dir: str, teste_id: str):
    metrics_list = [
        ("sortino", "Sortino", 1),
        ("sharpe",  "Sharpe",  1),
        ("mdd",     "Max Drawdown (%)", 100),
        ("wr",      "Win Rate (%)",     100),
        ("roi",     "ROI (%)",          100),
        ("var_95",  "VaR 95% (%)",      100),
        ("cvar_95", "CVaR 95% (%)",     100),
    ]

    spreads = [s for s in SPREAD_ORDER if s in fixed and s in lstm]
    x = np.arange(len(spreads))
    w = 0.3

    fig, axes = plt.subplots(3, 3, figsize=(18, 14))
    fig.suptitle(f"Metrics Comparison - {teste_id} - {FIXED} vs {LSTM}",
                 fontsize=14, fontweight="bold")

    for idx, (key, label, scale) in enumerate(metrics_list):
        ax = axes.flat[idx]
        vals_f = [fixed[s].get(key, 0) * scale for s in spreads]
        vals_l = [lstm[s].get(key, 0) * scale for s in spreads]

        bars_f = ax.bar(x - w/2, vals_f, w, label=FIXED, color=COLOR_FIXED, alpha=0.85)
        bars_l = ax.bar(x + w/2, vals_l, w, label=LSTM, color=COLOR_LSTM, alpha=0.85)

        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([SPREAD_LABELS[s] for s in spreads], fontsize=8)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.3)

        for bars in [bars_f, bars_l]:
            for bar in bars:
                h = bar.get_height()
                fmt = f"{h:.1f}" if abs(h) >= 1 else f"{h:.3f}"
                ax.annotate(fmt, xy=(bar.get_x() + bar.get_width()/2, h),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", fontsize=6, rotation=45)

    # Avg Win
    ax = axes.flat[7]
    vals_f = [fixed[s].get("avg_win", 0) for s in spreads]
    vals_l = [lstm[s].get("avg_win", 0) for s in spreads]
    ax.bar(x - w/2, vals_f, w, label=FIXED, color=COLOR_FIXED, alpha=0.85)
    ax.bar(x + w/2, vals_l, w, label=LSTM, color=COLOR_LSTM, alpha=0.85)
    ax.set_title("Avg Win ($)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([SPREAD_LABELS[s] for s in spreads], fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)

    # Avg Loss
    ax = axes.flat[8]
    vals_f = [fixed[s].get("avg_loss", 0) for s in spreads]
    vals_l = [lstm[s].get("avg_loss", 0) for s in spreads]
    ax.bar(x - w/2, vals_f, w, label=FIXED, color=COLOR_FIXED, alpha=0.85)
    ax.bar(x + w/2, vals_l, w, label=LSTM, color=COLOR_LSTM, alpha=0.85)
    ax.set_title("Avg Loss ($)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([SPREAD_LABELS[s] for s in spreads], fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fname = os.path.join(output_dir, "metrics_comparison.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


# ── 2. Equity Curves ─────────────────────────────────────────────────────────

def plot_equity_curves(trades_fixed: dict, trades_lstm: dict, output_dir: str, teste_id: str):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(f"Monthly Equity Curves - {teste_id} - {FIXED} vs {LSTM}",
                 fontsize=14, fontweight="bold")

    for idx, stype in enumerate(SPREAD_ORDER):
        ax = axes.flat[idx]
        label = SPREAD_LABELS[stype].replace("\n", " ")

        if stype in trades_fixed:
            eq_f = build_equity_monthly(trades_fixed[stype])
            ax.plot(eq_f.index, eq_f.values, label=FIXED, color=COLOR_FIXED, linewidth=1.5)

        if stype in trades_lstm:
            eq_l = build_equity_monthly(trades_lstm[stype])
            ax.plot(eq_l.index, eq_l.values, label=LSTM, color=COLOR_LSTM, linewidth=1.5)

        ax.axhline(INITIAL_AMOUNT, color="gray", linestyle="--", alpha=0.5, label="Initial Capital")
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylabel("Equity ($)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    fname = os.path.join(output_dir, "equity_curves_monthly.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


# ── 3. PnL Distribution ─────────────────────────────────────────────────────

def plot_pnl_distribution(trades_fixed: dict, trades_lstm: dict, output_dir: str, teste_id: str):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(f"PnL Distribution per Trade - {teste_id} - {FIXED} vs {LSTM}",
                 fontsize=14, fontweight="bold")

    for idx, stype in enumerate(SPREAD_ORDER):
        ax = axes.flat[idx]
        label = SPREAD_LABELS[stype].replace("\n", " ")

        if stype in trades_fixed:
            pnls_f = [t["pnl"] for t in trades_fixed[stype]]
            ax.hist(pnls_f, bins=100, alpha=0.6, color=COLOR_FIXED, label=FIXED, density=True)

        if stype in trades_lstm:
            pnls_l = [t["pnl"] for t in trades_lstm[stype]]
            ax.hist(pnls_l, bins=100, alpha=0.6, color=COLOR_LSTM, label=LSTM, density=True)

        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xlabel("PnL ($)")
        ax.set_ylabel("Density")
        ax.axvline(0, color="red", linestyle="--", alpha=0.7)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_xlim(-1500, 1500)

    plt.tight_layout()
    fname = os.path.join(output_dir, "pnl_distribution.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


# ── 4. Monthly Profit ────────────────────────────────────────────────────────

def plot_monthly_profit(trades_fixed: dict, trades_lstm: dict, output_dir: str, teste_id: str):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(f"Monthly Profit - {teste_id} - {FIXED} vs {LSTM}",
                 fontsize=14, fontweight="bold")

    for idx, stype in enumerate(SPREAD_ORDER):
        ax = axes.flat[idx]
        label = SPREAD_LABELS[stype].replace("\n", " ")

        if stype in trades_fixed:
            df_f = pd.DataFrame(trades_fixed[stype])
            df_f["data_saida"] = pd.to_datetime(df_f["data_saida"])
            df_f["month"] = df_f["data_saida"].dt.to_period("M")
            monthly_f = df_f.groupby("month")["pnl"].sum()
            monthly_f.index = monthly_f.index.to_timestamp()
            colors_f = [COLOR_FIXED if v >= 0 else "#F44336" for v in monthly_f.values]
            ax.bar(monthly_f.index, monthly_f.values, width=20, alpha=0.6,
                   color=colors_f, label=FIXED)

        if stype in trades_lstm:
            df_l = pd.DataFrame(trades_lstm[stype])
            df_l["data_saida"] = pd.to_datetime(df_l["data_saida"])
            df_l["month"] = df_l["data_saida"].dt.to_period("M")
            monthly_l = df_l.groupby("month")["pnl"].sum()
            monthly_l.index = monthly_l.index.to_timestamp()
            ax.plot(monthly_l.index, monthly_l.values, color=COLOR_LSTM,
                    linewidth=1.2, alpha=0.8, marker=".", markersize=3, label=LSTM)

        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylabel("Profit ($)")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    fname = os.path.join(output_dir, "monthly_profit.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


# ── 5. Drawdown ──────────────────────────────────────────────────────────────

def plot_drawdown(trades_fixed: dict, trades_lstm: dict, output_dir: str, teste_id: str):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(f"Annual Max Drawdown (%) - {teste_id} - {FIXED} vs {LSTM}",
                 fontsize=14, fontweight="bold")

    global_min = 0.0
    dd_data = {}

    for stype in SPREAD_ORDER:
        dd_yearly = {}
        for trades_dict, name, color in [
            (trades_fixed, FIXED, COLOR_FIXED),
            (trades_lstm, LSTM, COLOR_LSTM),
        ]:
            if stype not in trades_dict:
                continue
            df = pd.DataFrame(trades_dict[stype])
            df["data_saida"] = pd.to_datetime(df["data_saida"])
            df["year"] = df["data_saida"].dt.year
            yearly_mdd = {}
            for year, grp in df.groupby("year"):
                daily_pnl = grp.groupby("data_saida")["pnl"].sum()
                eq = daily_pnl.cumsum() + INITIAL_AMOUNT
                roll_max = np.maximum.accumulate(eq.values)
                dd = (eq.values - roll_max) / np.where(roll_max > 0, roll_max, 1.0)
                yearly_mdd[str(year)] = float(np.min(dd)) * 100
            dd_yearly[name] = (yearly_mdd, color)

        dd_data[stype] = dd_yearly
        for _, (mdd_dict, _) in dd_yearly.items():
            for v in mdd_dict.values():
                global_min = min(global_min, v)

    for idx, stype in enumerate(SPREAD_ORDER):
        ax = axes.flat[idx]
        label = SPREAD_LABELS[stype].replace("\n", " ")
        dd_yearly = dd_data.get(stype, {})

        all_years = sorted(set(
            y for _, (mdd_dict, _) in dd_yearly.items() for y in mdd_dict
        ))
        x = np.arange(len(all_years))
        w = 0.35

        for i, (name, (mdd_dict, color)) in enumerate(dd_yearly.items()):
            vals = [mdd_dict.get(y, 0) for y in all_years]
            offset = -w/2 if i == 0 else w/2
            bars = ax.bar(x + offset, vals, w, label=name, color=color, alpha=0.85)
            for j, v in enumerate(vals):
                ax.annotate(f"{v:.1f}%", xy=(x[j] + offset, v),
                            xytext=(0, -10 if v < 0 else 3),
                            textcoords="offset points", ha="center", fontsize=5.5, rotation=90)

        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylabel("Max Drawdown (%)")
        ax.set_xticks(x)
        ax.set_xticklabels(all_years, fontsize=8, rotation=45)
        ax.set_ylim(global_min * 1.15, 5)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fname = os.path.join(output_dir, "drawdown.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


# ── 6. Trades per Fold (Year) ─────────────────────────────────────────────────

def plot_trades_per_fold(trades_fixed: dict, trades_lstm: dict, output_dir: str, teste_id: str):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(f"Total Trades per Year - {teste_id}",
                 fontsize=14, fontweight="bold")

    for idx, stype in enumerate(SPREAD_ORDER):
        ax = axes.flat[idx]
        label = SPREAD_LABELS[stype].replace("\n", " ")

        counts = {}
        src = trades_fixed if stype in trades_fixed else trades_lstm
        if stype in src:
            for t in src[stype]:
                y = t.get("ano", "?")
                counts[y] = counts.get(y, 0) + 1

        years = sorted(counts.keys())
        x = np.arange(len(years))
        vals = [counts.get(y, 0) for y in years]

        ax.bar(x, vals, 0.5, color=COLOR_FIXED, alpha=0.85)

        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xlabel("Year")
        ax.set_ylabel("Number of Trades")
        ax.set_xticks(x)
        ax.set_xticklabels(years, fontsize=8, rotation=45)
        ax.grid(axis="y", alpha=0.3)

        for i, v in enumerate(vals):
            ax.annotate(f"{v:,}", xy=(i, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=7)

    plt.tight_layout()
    fname = os.path.join(output_dir, "trades_per_fold.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


# ── 7. Radar ─────────────────────────────────────────────────────────────────

def plot_radar(fixed: dict, lstm: dict, output_dir: str, teste_id: str):
    categories = ["Sortino", "Sharpe", "Win Rate", "1-MDD", "ROI"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12), subplot_kw=dict(polar=True))
    fig.suptitle(f"Radar Chart - {teste_id} - {FIXED} vs {LSTM}",
                 fontsize=14, fontweight="bold")

    for idx, stype in enumerate(SPREAD_ORDER):
        ax = axes.flat[idx]
        label = SPREAD_LABELS[stype].replace("\n", " ")

        vals_sources = []
        for source, name, color in [(fixed, FIXED, COLOR_FIXED), (lstm, LSTM, COLOR_LSTM)]:
            m = source.get(stype, {})
            if not m:
                continue
            vals = [
                m.get("sortino", 0),
                m.get("sharpe", 0),
                m.get("wr", 0),
                1 - m.get("mdd", 0),
                m.get("roi", 0) + 1,
            ]
            vals_sources.append((vals, name, color))

        if not vals_sources:
            continue

        all_vals = [v for vs, _, _ in vals_sources for v in vs]
        vmin = min(all_vals) - 0.1
        vmax = max(all_vals) + 0.1

        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]

        for vals, name, color in vals_sources:
            normed = [(v - vmin) / (vmax - vmin) if vmax > vmin else 0.5 for v in vals]
            normed += normed[:1]
            ax.fill(angles, normed, alpha=0.2, color=color)
            ax.plot(angles, normed, color=color, linewidth=1.5, label=name)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=8)
        ax.set_title(label, fontsize=11, fontweight="bold", pad=20)
        ax.legend(fontsize=7, loc="upper right")

    plt.tight_layout()
    fname = os.path.join(output_dir, "radar.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


# ── 7. Summary Table ─────────────────────────────────────────────────────────

def print_summary_table(fixed: dict, lstm: dict, output_dir: str, teste_id: str):
    rows = []
    for stype in SPREAD_ORDER:
        label = SPREAD_LABELS[stype].replace("\n", " ")
        for source, name in [(fixed, FIXED), (lstm, LSTM)]:
            m = source.get(stype, {})
            if not m:
                continue
            rows.append({
                "Spread":   label,
                "Model":    name,
                "Sortino":  f"{m.get('sortino', 0):+.3f}",
                "Sharpe":   f"{m.get('sharpe', 0):+.3f}",
                "MDD":      f"{m.get('mdd', 0):.1%}",
                "WR":       f"{m.get('wr', 0):.1%}",
                "ROI":      f"{m.get('roi', 0):+.2%}",
                "VaR95":    f"{m.get('var_95', 0):.2%}",
                "CVaR95":   f"{m.get('cvar_95', 0):.2%}",
                "Trades":   m.get("total_trades", "?"),
                "Avg Win":  f"{m.get('avg_win', 0):.1f}",
                "Avg Loss": f"{m.get('avg_loss', 0):.1f}",
            })

    df = pd.DataFrame(rows)
    print(f"\n{'='*90}")
    print(f"SUMMARY - {teste_id}")
    print(f"{'='*90}")
    print(df.to_string(index=False))
    df.to_csv(os.path.join(output_dir, "summary.csv"), index=False)
    print(f"  CSV saved: {output_dir}/summary.csv")


# ── Process one test ──────────────────────────────────────────────────────────

def process_test(teste_id: str):
    bm_fixed_dir = os.path.join("BenchmarkClassico", teste_id)
    bm_lstm_dir  = os.path.join("BenchmarkLSTMSizing", teste_id)

    if not os.path.isdir(bm_fixed_dir) or not os.path.isdir(bm_lstm_dir):
        print(f"  SKIP {teste_id}: folder(s) not found")
        return

    output_dir = os.path.join(BASE_OUTPUT_DIR, teste_id)
    if os.path.isdir(output_dir):
        for f in os.listdir(output_dir):
            os.remove(os.path.join(output_dir, f))
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n  Loading metrics...")
    metrics_fixed = load_metrics(bm_fixed_dir)
    metrics_lstm  = load_metrics(bm_lstm_dir)
    print(f"    {FIXED}: {list(metrics_fixed.keys())}")
    print(f"    {LSTM}:  {list(metrics_lstm.keys())}")

    if not metrics_fixed or not metrics_lstm:
        print(f"  SKIP {teste_id}: no metrics")
        return

    print(f"  Loading trades...")
    trades_fixed = load_trades(bm_fixed_dir)
    trades_lstm  = load_trades(bm_lstm_dir)
    print(f"    {FIXED}: {list(trades_fixed.keys())}")
    print(f"    {LSTM}:  {list(trades_lstm.keys())}")

    print(f"  Generating plots...")
    plot_metrics_comparison(metrics_fixed, metrics_lstm, output_dir, teste_id)
    plot_equity_curves(trades_fixed, trades_lstm, output_dir, teste_id)
    plot_pnl_distribution(trades_fixed, trades_lstm, output_dir, teste_id)
    plot_monthly_profit(trades_fixed, trades_lstm, output_dir, teste_id)
    plot_drawdown(trades_fixed, trades_lstm, output_dir, teste_id)
    plot_trades_per_fold(trades_fixed, trades_lstm, output_dir, teste_id)
    plot_radar(metrics_fixed, metrics_lstm, output_dir, teste_id)

    print_summary_table(metrics_fixed, metrics_lstm, output_dir, teste_id)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Benchmark Plots ===\n")

    for teste_id in TESTES:
        print(f"\n{'#'*70}")
        print(f"  {teste_id}")
        print(f"{'#'*70}")
        process_test(teste_id)

    print(f"\n=== Plots saved in: {BASE_OUTPUT_DIR}/<TesteN>/ ===")
