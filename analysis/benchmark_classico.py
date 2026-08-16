"""
Benchmark clássico de pairs trading sobre os mesmos pares pré-computados do RL.

Regras:
  - Entrada:    |z| cruza 2.0 (SHORT1_LONG2 se z>2, SHORT2_LONG1 se z<-2)
  - Reforço:    |z| cruza 3.0 na mesma direcção (dobra a posição)
  - Saída:      z reverte para 0 (ou muda de sinal)
  - Stop-loss:  |z| atinge 4.0
  - Sizing:     igual ao RL — initial_balance / (price1 + beta × price2)
  - TC:         0.1% do valor da posição por perna
"""

import numpy as np
import pandas as pd
import json
import os
import time
import functools
from pathlib import Path

# ── Configuração ───────────────────────────────────────────────────────────────
TESTE_ID         = "Teste3"   # substituído pelo argparse
FEATURES_DIR     = os.path.join("TodosComputedFeatures", TESTE_ID)
RESULTS_DIR      = "BenchmarkClassico"
DATA_DIR         = "data"
INITIAL_BALANCE  = 10_000.0
TC_PCT           = 0.001

ENTRY_Z          = 2.0
REINFORCE_Z      = 3.0
STOPLOSS_Z       = 4.0
EXIT_Z           = 0.0     # fechar quando z reverte para 0

SEQ_LEN          = 30      # warmup — igual ao RL

SPREAD_TYPES = [
    "LogSpreadsTreinoUpdated",
    "LogSpreadsWithoutHurstTreinoUpdated",
    "SpreadsTreinoUpdated",
    "SpreadsWithoutHurstUpdated",
]

os.makedirs(RESULTS_DIR, exist_ok=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _contracts(price1, price2, hedge_ratio):
    beta = max(hedge_ratio, 0.01)
    n1   = INITIAL_BALANCE / (price1 + beta * price2)
    n2   = n1 * beta
    return n1, n2


def _tc(n1, n2, p1, p2):
    return TC_PCT * (n1 * p1 + n2 * p2)


def _sortino(rets: np.ndarray, ann: float) -> float:
    if len(rets) < 2:
        return 0.0
    ds = float(np.sqrt(np.mean(np.minimum(rets, 0.0) ** 2)))
    if ds < 1e-8:
        return float(np.mean(rets) * np.sqrt(ann)) if np.mean(rets) > 0 else 0.0
    return float(np.mean(rets) / ds * np.sqrt(ann))


def _sharpe(rets: np.ndarray, ann: float) -> float:
    if len(rets) < 2:
        return 0.0
    std = float(np.std(rets))
    return float(np.mean(rets) / std * np.sqrt(ann)) if std > 1e-8 else 0.0


def _mdd(equity: np.ndarray) -> float:
    if len(equity) < 2:
        return 0.0
    roll_max = np.maximum.accumulate(equity)
    dd = (equity - roll_max) / np.where(roll_max > 0, roll_max, 1.0)
    return float(np.min(dd))


def _var_cvar(rets: np.ndarray, conf: float = 0.95):
    if len(rets) < 2:
        return 0.0, 0.0
    threshold = np.percentile(rets, (1 - conf) * 100)
    var  = float(-threshold)
    tail = rets[rets <= threshold]
    cvar = float(-np.mean(tail)) if len(tail) > 0 else var
    return var, cvar


# ── Simulação de um par ────────────────────────────────────────────────────────

@functools.lru_cache(maxsize=None)
def _load_csv_close(ticker: str) -> pd.Series:
    path = os.path.join(DATA_DIR, f"{ticker}.csv")
    if not os.path.exists(path):
        return pd.Series(dtype=np.float32)
    df = pd.read_csv(path, index_col=0, skiprows=[1, 2, 3], parse_dates=True)
    df.index.name = "Date"
    return pd.to_numeric(df["Close"], errors="coerce").astype(np.float32)


def _zscore_rolling(meta: dict, hl_mult: float) -> np.ndarray:
    """Z-scores com janela rolling k×HL; lookback = k×HL dias úteis do CSV."""
    hl      = int(meta.get("half_life", 0))
    window  = max(20, int(round(hl_mult * hl)))
    beta    = float(meta.get("hedge_ratio", 1.0))
    use_log = "Log" in meta.get("spread_type", "")
    t1, t2  = meta["ticker1"], meta["ticker2"]
    dates   = meta["dates"]

    s1_full = _load_csv_close(t1)
    s2_full = _load_csv_close(t2)
    if s1_full.empty or s2_full.empty:
        return np.zeros(len(dates), dtype=np.float32)

    end_date   = pd.Timestamp(dates[-1])
    # lookback = k×HL dias úteis → ~1.5× em calendário para cobrir fins-de-semana/feriados
    lookback_cal = int(window * 1.5) + 10
    start_date   = pd.Timestamp(dates[0]) - pd.Timedelta(days=lookback_cal)

    p1 = s1_full.loc[start_date:end_date].dropna()
    p2 = s2_full.loc[start_date:end_date].dropna()
    idx = p1.index.intersection(p2.index)
    if len(idx) < 5:
        return np.zeros(len(dates), dtype=np.float32)

    v1 = p1.reindex(idx).values.astype(np.float64)
    v2 = p2.reindex(idx).values.astype(np.float64)

    s1 = np.log(np.clip(v1, 1e-8, None)) if use_log else v1
    s2 = np.log(np.clip(v2, 1e-8, None)) if use_log else v2
    spread = s1 - beta * s2

    ser       = pd.Series(spread, index=idx)
    roll_mean = ser.rolling(window, min_periods=20).mean()
    roll_std  = ser.rolling(window, min_periods=20).std()
    z_ser     = (ser - roll_mean) / roll_std.clip(lower=1e-8)

    test_idx = pd.DatetimeIndex([pd.Timestamp(d) for d in dates])
    result   = z_ser.reindex(test_idx).values
    return np.nan_to_num(result, nan=0.0).astype(np.float32)


def _simular_par(npy_path: str, meta: dict, hl_mult: float = None) -> list:
    """Devolve lista de trades no formato idêntico ao RL."""
    static = np.load(npy_path).astype(np.float32)
    static = np.delete(static, [24, 25], axis=1)  # remover pair_z_mean, pair_z_std
    static = np.nan_to_num(static, nan=0.0, posinf=0.0, neginf=0.0)

    hl = int(meta.get("half_life", 0))
    if hl_mult is not None and hl > 0:
        z_raw = _zscore_rolling(meta, hl_mult)
        n_npy = static.shape[0]
        if len(z_raw) >= n_npy:
            z_scores = z_raw[-n_npy:]
        else:
            z_scores = np.concatenate([np.zeros(n_npy - len(z_raw), dtype=np.float32), z_raw])
    else:
        z_scores = static[:, 0]
    prices1   = np.nan_to_num(np.array(meta["prices"][f"Close_{meta['ticker1']}"], dtype=np.float32), nan=1.0, posinf=1.0, neginf=1.0)
    prices2   = np.nan_to_num(np.array(meta["prices"][f"Close_{meta['ticker2']}"],   dtype=np.float32), nan=1.0, posinf=1.0, neginf=1.0)
    dates     = meta["dates"]
    beta      = float(meta.get("hedge_ratio", 1.0))
    boundaries = set(meta.get("block_boundaries", []))
    n_steps   = len(z_scores)

    balance   = INITIAL_BALANCE
    position  = 0   # 0=flat, -1=short1/long2, 1=short2/long1, -2=double -1, 2=double 1
    n1 = n2 = n1d = n2d = 0.0
    ep1 = ep2 = ep1d = ep2d = 0.0   # entry prices
    trades    = []
    trade_open = None

    def open_trade(step, pos, p1, p2, tipo):
        nonlocal position, n1, n2, n1d, n2d, ep1, ep2, ep1d, ep2d, balance, trade_open
        _n1, _n2 = _contracts(p1, p2, beta)
        cost = _tc(_n1, _n2, p1, p2)
        balance -= cost
        if abs(pos) == 1:
            n1, n2 = _n1, _n2
            ep1, ep2 = p1, p2
        else:
            n1d, n2d = _n1, _n2
            ep1d, ep2d = p1, p2
        position = pos
        trade_open = {
            "par":          f"{meta['ticker1']}_{meta['ticker2']}",
            "spread_type":  meta["spread_type"],
            "tipo":         tipo,
            "posicao":      pos,
            "data_entrada": dates[step] if step < len(dates) else str(step),
            "step_entrada": step,
            "preco_entrada_ticker1": float(p1),
            "preco_entrada_ticker2": float(p2),
            "z_entrada":    round(float(z_scores[step]), 4),
        }

    def close_trade(step, p1, p2, forcado=False):
        nonlocal position, n1, n2, n1d, n2d, ep1, ep2, ep1d, ep2d, balance, trade_open
        if position == -1:
            pnl = n1 * (ep1 - p1) + n2 * (p2 - ep2)
            pnl -= _tc(n1, n2, p1, p2)
        elif position == 1:
            pnl = n1 * (p1 - ep1) + n2 * (ep2 - p2)
            pnl -= _tc(n1, n2, p1, p2)
        elif position == -2:
            pnl = (n1 * (ep1 - p1) + n2 * (p2 - ep2)
                 + n1d * (ep1d - p1) + n2d * (p2 - ep2d))
            pnl -= _tc(n1 + n1d, n2 + n2d, p1, p2)
        elif position == 2:
            pnl = (n1 * (p1 - ep1) + n2 * (ep2 - p2)
                 + n1d * (p1 - ep1d) + n2d * (ep2d - p2))
            pnl -= _tc(n1 + n1d, n2 + n2d, p1, p2)
        else:
            return

        balance += pnl
        if trade_open is not None:
            trade = {
                **trade_open,
                "data_saida":          dates[step] if step < len(dates) else str(step),
                "step_saida":          step,
                "preco_saida_ticker1": float(p1),
                "preco_saida_ticker2": float(p2),
                "pnl":                 round(float(pnl), 4),
                "ret_pct":             round(float(pnl) / INITIAL_BALANCE, 6),
                "holding_steps":       step - trade_open["step_entrada"],
                "forcado":             forcado,
                "z_saida":             round(float(z_scores[min(step, n_steps-1)]), 4),
                "ano":                 (dates[step][:4] if step < len(dates) else ""),
            }
            trades.append(trade)
        position = 0
        n1 = n2 = n1d = n2d = 0.0
        trade_open = None

    for step in range(SEQ_LEN, n_steps):
        p1 = float(prices1[step])
        p2 = float(prices2[step])
        z  = float(z_scores[step])

        if not (np.isfinite(p1) and np.isfinite(p2) and np.isfinite(z)):
            if position != 0:
                close_trade(step, p1, p2, forcado=True)
            continue

        # Fim de bloco com posição aberta — continua (igual ao RL)
        if step in boundaries and position != 0:
            pass  # mantém posição

        # ── Lógica de saída ────────────────────────────────────────────────
        if position == -1:
            if z >= STOPLOSS_Z:
                close_trade(step, p1, p2, forcado=True)
            elif z <= REINFORCE_Z and z_scores[step - 1] > REINFORCE_Z and n1d == 0:
                open_trade(step, -2, p1, p2, "DOUBLE_SHORT1_LONG2")
            elif z <= EXIT_Z and z_scores[step - 1] > EXIT_Z:
                close_trade(step, p1, p2)

        elif position == 1:
            if z <= -STOPLOSS_Z:
                close_trade(step, p1, p2, forcado=True)
            elif z >= -REINFORCE_Z and z_scores[step - 1] < -REINFORCE_Z and n1d == 0:
                open_trade(step, 2, p1, p2, "DOUBLE_SHORT2_LONG1")
            elif z >= EXIT_Z and z_scores[step - 1] < EXIT_Z:
                close_trade(step, p1, p2)

        elif position == -2:
            if z >= STOPLOSS_Z:
                close_trade(step, p1, p2, forcado=True)
            elif z <= EXIT_Z and z_scores[step - 1] > EXIT_Z:
                close_trade(step, p1, p2)

        elif position == 2:
            if z <= -STOPLOSS_Z:
                close_trade(step, p1, p2, forcado=True)
            elif z >= EXIT_Z and z_scores[step - 1] < EXIT_Z:
                close_trade(step, p1, p2)

        # ── Lógica de entrada (só quando flat) ────────────────────────────
        if position == 0:
            if step in boundaries:
                pass  # não entrar mesmo passo que o boundary reset
            elif z <= ENTRY_Z and z_scores[step - 1] > ENTRY_Z:
                open_trade(step, -1, p1, p2, "SHORT1_LONG2")
            elif z >= -ENTRY_Z and z_scores[step - 1] < -ENTRY_Z:
                open_trade(step, 1, p1, p2, "SHORT2_LONG1")

    # Fechar posição em aberto no fim dos dados
    if position != 0:
        p1 = float(prices1[n_steps - 1])
        p2 = float(prices2[n_steps - 1])
        close_trade(n_steps - 1, p1, p2, forcado=True)

    return trades


# ── Avaliar um split ───────────────────────────────────────────────────────────

def avaliar_split(spread_type: str, split: str = "test", features_dir: str = None, hl_mult: float = None) -> dict:
    split_dir = os.path.join(features_dir or FEATURES_DIR, split)
    prefix    = f"{spread_type}__"
    npy_files = [f for f in os.listdir(split_dir) if f.endswith(".npy") and f.startswith(prefix)]

    all_trades, all_rets, all_mdd_list = [], [], []
    holding_list, pnl_list, forced_list = [], [], []
    wins = losses = 0
    roi_list, steps_list = [], []
    t0 = time.time()

    for npy_file in npy_files:
        key       = npy_file[:-4]
        meta_path = os.path.join(split_dir, f"{key}.json")
        npy_path  = os.path.join(split_dir, npy_file)
        if not os.path.exists(meta_path):
            continue
        with open(meta_path) as f:
            meta = json.load(f)

        trades = _simular_par(npy_path, meta, hl_mult=hl_mult)

        # equity curve simplificada (saldo final = INITIAL_BALANCE + sum(pnl))
        ep_pnl  = sum(t["pnl"] for t in trades)
        equity_final = INITIAL_BALANCE + ep_pnl
        roi = ep_pnl / INITIAL_BALANCE
        n_ep_steps = len(meta.get("dates", [])) - SEQ_LEN

        if n_ep_steps > 0 and np.isfinite(equity_final):
            roi_list.append(roi)
            steps_list.append(n_ep_steps)
            # MDD aproximado: não temos equity step-a-step aqui, usamos
            # apenas as trades para uma estimativa rápida
            eq = np.array([INITIAL_BALANCE] + [INITIAL_BALANCE + sum(t["pnl"] for t in trades[:i+1])
                                                for i in range(len(trades))], dtype=np.float64)
            if np.all(np.isfinite(eq)):
                all_mdd_list.append(_mdd(eq))

        for t in trades:
            ret = t["pnl"] / INITIAL_BALANCE
            all_trades.append(t)
            all_rets.append(ret)
            holding_list.append(t["holding_steps"])
            pnl_list.append(t["pnl"])
            forced_list.append(t["forcado"])
            if t["pnl"] > 0:
                wins += 1
            else:
                losses += 1

    if not all_rets:
        return {"sortino": 0.0, "sharpe": 0.0, "mdd": 0.0, "wr": 0.0,
                "total_trades": 0, "trades": []}

    rets            = np.array(all_rets, dtype=np.float64)
    rets            = rets[np.isfinite(rets)]
    avg_hold        = float(np.mean(holding_list)) if holding_list else 1.0
    total_steps     = sum(steps_list) if steps_list else 252
    n_trades_per_yr = len(rets) / max(total_steps / 252.0, 1e-8)
    ann             = n_trades_per_yr
    mdd             = abs(float(np.min(all_mdd_list))) if all_mdd_list else 0.0
    wr       = wins / max(wins + losses, 1)
    var95, cvar95 = _var_cvar(rets)

    avg_roi   = float(np.mean(roi_list)) if roi_list else 0.0
    avg_steps = float(np.mean(steps_list)) if steps_list else 252.0
    avg_years = avg_steps / 252.0
    cagr = ((1 + avg_roi) ** (1 / avg_years) - 1) if avg_years > 1e-4 and (1 + avg_roi) > 0 else -1.0
    calmar = cagr / mdd if mdd > 1e-8 else 0.0

    wins_pnl  = [p for p in pnl_list if p > 0]
    losses_pnl = [p for p in pnl_list if p <= 0]
    avg_win  = float(np.mean(wins_pnl))   if wins_pnl   else 0.0
    avg_loss = float(np.mean(losses_pnl)) if losses_pnl else 0.0
    elapsed  = time.time() - t0

    print(f"\n  [{split} | {spread_type}]")
    print(f"  Sortino={_sortino(rets, ann):+.3f} Sharpe={_sharpe(rets, ann):+.3f} "
          f"MDD={mdd:.4%} WR={wr:.1%} AvgHold={avg_hold:.1f}steps "
          f"TotalTrades={wins+losses}  ({elapsed/60:.1f}min)")
    print(f"  ROI={avg_roi:+.4%} CAGR={cagr:+.4%} Calmar={calmar:+.3f} "
          f"VaR95={var95:.4%} CVaR95={cvar95:.4%}")
    print(f"  PnL: avg_win={avg_win:+.2f}$ avg_loss={avg_loss:+.2f}$ "
          f"forced={sum(forced_list)/max(len(forced_list),1):.1%}")

    return {
        "spread_type":   spread_type,
        "split":         split,
        "sortino":       _sortino(rets, ann),
        "sharpe":        _sharpe(rets, ann),
        "mdd":           mdd,
        "wr":            wr,
        "total_trades":  wins + losses,
        "avg_hold":      avg_hold,
        "roi":           avg_roi,
        "cagr":          cagr,
        "calmar":        calmar,
        "var_95":        var95,
        "cvar_95":       cvar95,
        "avg_win":       avg_win,
        "avg_loss":      avg_loss,
        "pct_forced":    sum(forced_list) / max(len(forced_list), 1),
        "trades":        all_trades,
    }


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--split",        default="test",
                        help="Split a avaliar: train, val ou test")
    parser.add_argument("--spread-type",  default=None,
                        help="Spread type específico (omitir para todos)")
    parser.add_argument("--teste-id",     default="Teste3",
                        help="Teste ID: Teste1, Teste2 ou Teste3")
    parser.add_argument("--features-dir", default=None,
                        help="Directório de features (substitui o default TodosComputedFeatures/{teste_id})")
    parser.add_argument("--results-dir",  default=None,
                        help="Directório de resultados (substitui o default BenchmarkClassico/{teste_id})")
    parser.add_argument("--hl-mult",      type=float, default=None,
                        help="Fechar posições ao fim de k×HL passos (omitir = sem limite por HL)")
    args = parser.parse_args()

    FEATURES_DIR = args.features_dir or os.path.join("TodosComputedFeatures", args.teste_id)
    results_dir  = args.results_dir  or os.path.join(RESULTS_DIR, args.teste_id)
    os.makedirs(results_dir, exist_ok=True)

    spreads = [args.spread_type] if args.spread_type else SPREAD_TYPES
    all_results = {}

    hl_label = f"HL×{args.hl_mult}" if args.hl_mult is not None else "sem limite HL"
    print(f"Benchmark Clássico | Teste: {args.teste_id} | Split: {args.split} | {hl_label}")
    print(f"Thresholds: entrada={ENTRY_Z}s | reforco={REINFORCE_Z}s | "
          f"stoploss={STOPLOSS_Z}s | saida={EXIT_Z}s")

    for spread in spreads:
        print(f"\n{'='*60}")
        print(f"{spread}")
        print(f"{'='*60}")

        result = avaliar_split(spread, args.split, features_dir=FEATURES_DIR, hl_mult=args.hl_mult)
        all_results[spread] = result

        trades_path  = os.path.join(results_dir, f"{spread}_{args.split}_trades.json")
        metrics_path = os.path.join(results_dir, f"{spread}_{args.split}_metrics.json")

        with open(trades_path, "w") as f:
            json.dump(result["trades"], f)

        metrics = {k: v for k, v in result.items() if k != "trades"}
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        print(f"  Guardado: {metrics_path}")

    print(f"\n{'='*60}")
    print(f"RESUMO — {args.teste_id} | {args.split}")
    print(f"{'='*60}")
    for spread, r in all_results.items():
        print(f"  {spread:<45} Sortino={r['sortino']:+.3f} Sharpe={r['sharpe']:+.3f} "
              f"MDD={r['mdd']:.1%} WR={r['wr']:.1%} Trades={r['total_trades']}")
