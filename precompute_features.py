import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import os
import re
import json
import random
import functools
from collections import defaultdict
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import yfinance as yf
from scipy.stats import linregress
from statsmodels.tsa.stattools import adfuller
from hurst import compute_Hc

PASTA_PARA_MODELOS = {
    "SpreadsTreinoUpdated": {
        "unweighted": "models/SpreadsTreino_unweighted_teste3.pt",
        "weighted":   "models/SpreadsTreino_weighted_teste3.pt",
    },
    "SpreadsWithoutHurstUpdated": {
        "unweighted": "models/SpreadsWithoutHurst_unweighted_teste3.pt",
        "weighted":   "models/SpreadsWithoutHurst_weighted_teste3.pt",
    },
    "LogSpreadsTreinoUpdated": {
        "unweighted": "models/LogSpreadsTreino_unweighted_teste3.pt",
        "weighted":   "models/LogSpreadsTreino_weighted_teste3.pt",
    },
    "LogSpreadsWithoutHurstTreinoUpdated": {
        "unweighted": "models/LogSpreadsWithoutHurstTreino_unweighted_teste3.pt",
        "weighted":   "models/LogSpreadsWithoutHurstTreino_weighted_teste3.pt",
    },
}

PASTA_PARA_DADOS = {
    "SpreadsTreinoUpdated":                "SpreadsTreinoUpdated",
    "SpreadsWithoutHurstUpdated":          "SpreadsWithoutHurstUpdated",
    "LogSpreadsTreinoUpdated":             "LogSpreadsTreinoUpdated",
    "LogSpreadsWithoutHurstTreinoUpdated": "LogSpreadsWithoutHurstTreinoUpdated",
}

SEQ_LEN = 30
ATR_PERIOD = 14
N_CLASSES_LSTM = 10
RANDOM_SEED = 42

# Mapeamento fixo GICS — estável entre sessões Python
_SECTOR_MAP = {
    "Energy": 0,
    "Materials": 1,
    "Industrials": 2,
    "Consumer Discretionary": 3,
    "Consumer Staples": 4,
    "Health Care": 5,
    "Financials": 6,
    "Information Technology": 7,
    "Communication Services": 8,
    "Utilities": 9,
    "Real Estate": 10,
}
N_SECTORS = len(_SECTOR_MAP)  # 11

TRAIN_END = pd.Timestamp("2019-01-01")

SP500_START = "2007-01-01"
SP500_END   = "2024-12-31"

DATA_DIR = "Spreads"
DATA_PRICES_DIR = "data"
JSON_BASE_DIR = "Spreads"
BATCH_SIZE = 2048
N_WORKERS = max(1, multiprocessing.cpu_count() - 1)


class SpreadsLSTM(nn.Module):
    def __init__(self, hidden_size=64, num_layers=2, dropout=0.0,
                 dense_units=32, output_size=10):
        super().__init__()
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(1, hidden_size, num_layers,
                            batch_first=True, dropout=lstm_dropout,
                            bidirectional=False)
        self.fc1 = nn.Linear(hidden_size, dense_units)
        self.layernorm = nn.LayerNorm(dense_units)
        self.relu = nn.ReLU()
        self.dropout_layer = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dense_units, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        x = self.fc1(out)
        x = self.layernorm(x)
        x = self.relu(x)
        x = self.dropout_layer(x)
        return self.fc2(x)


def _carregar_modelo(caminho: str, device: torch.device) -> nn.Module:
    checkpoint = torch.load(caminho, map_location=device, weights_only=False)
    params = checkpoint.get("hyperparams", {})
    model = SpreadsLSTM(
        hidden_size=params.get("hidden_size", 64),
        num_layers=params.get("num_layers", 2),
        dropout=params.get("dropout", 0.0),
        dense_units=params.get("dense_units", 32),
        output_size=N_CLASSES_LSTM,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _inferir_batch(model: nn.Module, z: np.ndarray,
                   device: torch.device, batch_size: int = BATCH_SIZE) -> np.ndarray:
    n = len(z)
    probs = np.zeros((n, N_CLASSES_LSTM), dtype=np.float32)
    valid_indices = np.arange(SEQ_LEN, n)

    for start in range(0, len(valid_indices), batch_size):
        idx = valid_indices[start:start + batch_size]
        rows = idx - SEQ_LEN
        seqs = np.stack([z[r:r + SEQ_LEN] for r in rows])
        x = torch.from_numpy(seqs).unsqueeze(-1).to(device)
        with torch.no_grad():
            p = torch.softmax(model(x), dim=-1).cpu().numpy()
        probs[idx] = p

    return probs


def _calcular_atr(z: np.ndarray, period: int = ATR_PERIOD) -> np.ndarray:
    n = len(z)
    tr = np.abs(np.diff(z))
    tr = np.concatenate([[tr[0]], tr])
    atr = np.empty(n)
    atr[:] = np.nan
    if n < period + 1:
        atr[:] = np.nanmean(tr)
        return atr.astype(np.float32)
    atr[period] = tr[1:period + 1].mean()
    for i in range(period + 1, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    atr[:period] = atr[period]
    return atr.astype(np.float32)


def _hurst_exponent(log_p1: np.ndarray, log_p2: np.ndarray) -> float:
    """Hurst via R/S analysis (hurst library) on the log-price OLS spread.
    Always uses log prices — matching tratamentodados.ipynb apply_hurst_filter_robust."""
    try:
        slope, intercept, _, _, _ = linregress(log_p2, log_p1)
        spread = log_p1 - slope * log_p2 - intercept
        H, _, _ = compute_Hc(spread, kind="price", simplified=True)
        return float(H) if not np.isnan(H) else 0.5
    except Exception:
        return 0.5


def _calcular_rolling(z: np.ndarray, window: int = 20):
    s = pd.Series(z)
    mean = s.rolling(window, min_periods=window).mean()
    std = s.rolling(window, min_periods=window).std()
    fvm = mean.dropna().iloc[0] if not mean.dropna().empty else 0.0
    fvs = std.dropna().iloc[0] if not std.dropna().empty else 1.0
    return mean.fillna(fvm).values.astype(np.float32), std.fillna(fvs).values.astype(np.float32)


def _parse_parquet_name(fname: str):
    base = os.path.splitext(os.path.basename(fname))[0]
    parts = base.split("_")
    if len(parts) < 3:
        return None, None, None
    try:
        pd.Timestamp(parts[0])
    except Exception:
        return None, None, None
    return parts[0], parts[1], parts[2]


@functools.lru_cache(maxsize=None)
def _carregar_preco_raw(ticker: str, prices_dir: str = DATA_PRICES_DIR) -> pd.Series:
    path = os.path.join(prices_dir, f"{ticker}.csv")
    if not os.path.exists(path):
        return pd.Series(dtype=np.float32)
    df = pd.read_csv(path, index_col=0, skiprows=[1, 2, 3], parse_dates=True)
    df.index.name = "Date"
    return pd.to_numeric(df["Close"], errors="coerce").astype(np.float32)


def _carregar_preco_ticker(ticker: str, index: pd.DatetimeIndex,
                           prices_dir: str = DATA_PRICES_DIR) -> pd.Series:
    close = _carregar_preco_raw(ticker, prices_dir)
    if close.empty:
        return pd.Series(np.nan, index=index, dtype=np.float32)
    return close.reindex(index).ffill().bfill().astype(np.float32)


def _carregar_json(json_dir: str, date_str: str, t1: str, t2: str) -> dict:
    path = os.path.join(json_dir, f"{date_str}_{t1}_{t2}.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


# ── Regime detection (Pagan-Sossounov) ────────────────────────────────────────

def _download_sp500_monthly(start: str = SP500_START, end: str = SP500_END) -> pd.Series:
    daily = yf.download("^GSPC", start=start, end=end, auto_adjust=True, progress=False)["Close"]
    monthly = daily.resample("ME").last().squeeze()
    monthly.index = pd.to_datetime(monthly.index).to_period("M")
    return monthly


def _detect_bull_bear_ps(
    monthly_prices: pd.Series,
    window: int = 6,
    min_phase: int = 4,
    amplitude: float = 0.20,
) -> pd.Series:
    log_prices = np.log(monthly_prices)
    n = len(monthly_prices)

    peaks, troughs = [], []
    for i in range(window, n - window):
        w = log_prices.iloc[i - window: i + window + 1]
        if log_prices.iloc[i] == w.max():
            peaks.append(i)
        if log_prices.iloc[i] == w.min():
            troughs.append(i)

    turning_points = sorted(
        [(i, "peak") for i in peaks] + [(i, "trough") for i in troughs],
        key=lambda x: x[0],
    )

    def enforce_alternation(tps):
        result = []
        for tp in tps:
            if not result:
                result.append(tp)
                continue
            last = result[-1]
            if last[1] == tp[1]:
                keep = tp if (
                    (tp[1] == "peak" and log_prices.iloc[tp[0]] > log_prices.iloc[last[0]])
                    or (tp[1] == "trough" and log_prices.iloc[tp[0]] < log_prices.iloc[last[0]])
                ) else last
                result[-1] = keep
            else:
                result.append(tp)
        return result

    def apply_censoring(tps):
        result = []
        for i, tp in enumerate(tps):
            if i < len(tps) - 1:
                phase_len = tps[i + 1][0] - tp[0]
                move = abs(log_prices.iloc[tps[i + 1][0]] - log_prices.iloc[tp[0]])
                if phase_len < min_phase and move < np.log(1 + amplitude):
                    continue
            result.append(tp)
        return result

    turning_points = apply_censoring(turning_points)
    turning_points = enforce_alternation(turning_points)

    regimes = pd.Series(index=monthly_prices.index, dtype="object")
    regimes.iloc[: turning_points[0][0] + 1] = "bull" if turning_points[0][1] == "peak" else "bear"

    for j in range(len(turning_points) - 1):
        start_i = turning_points[j][0]
        end_i   = turning_points[j + 1][0]
        label   = "bear" if turning_points[j][1] == "peak" else "bull"
        regimes.iloc[start_i: end_i + 1] = label

    last = turning_points[-1]
    regimes.iloc[last[0]:] = "bear" if last[1] == "peak" else "bull"

    return regimes


def _extrair_periodo_de_ficheiro(nome_ficheiro: str):
    match = re.match(r"(\d{4}-\d{2}-\d{2})", nome_ficheiro)
    if match:
        return pd.to_datetime(match.group(1)).to_period("M")
    return None


# ── Split determination ────────────────────────────────────────────────────────

def _split_60_10_30(items: list, rng: random.Random = None) -> dict:
    if rng is not None:
        shuffled = items.copy()
        rng.shuffle(shuffled)
    else:
        shuffled = list(items)
    n = len(shuffled)
    n_train = int(n * 0.60)
    n_val   = int(n * 0.10)
    result = {}
    for p in shuffled[:n_train]:
        result[p] = "train"
    for p in shuffled[n_train:n_train + n_val]:
        result[p] = "val"
    for p in shuffled[n_train + n_val:]:
        result[p] = "test"
    return result


def _determinar_splits_teste1(parquets: list) -> dict:
    """Teste 1: global random 60/10/30 split across all parquets."""
    rng = random.Random(RANDOM_SEED)
    return _split_60_10_30(parquets, rng)


def _determinar_splits_teste2(parquets: list) -> dict:
    """Teste 2: 60/10/30 split within each calendar month (by filename date)."""
    rng = random.Random(RANDOM_SEED)
    by_month = defaultdict(list)
    result = {}
    for p in parquets:
        fname = os.path.basename(p)
        date_str, t1, t2 = _parse_parquet_name(fname)
        if t1 is None:
            result[p] = "train"
            continue
        try:
            month_key = pd.Timestamp(date_str).strftime("%Y-%m")
        except Exception:
            result[p] = "train"
            continue
        by_month[month_key].append(p)

    for paths in by_month.values():
        result.update(_split_60_10_30(paths, rng))
    return result


def _determinar_splits_teste3(parquets: list) -> dict:
    """Teste 3: chronological 60/10/30 split (temporal order preserved)."""
    valid, invalid = [], []
    for p in parquets:
        fname = os.path.basename(p)
        date_str, t1, t2 = _parse_parquet_name(fname)
        if t1 is None:
            invalid.append(p)
            continue
        try:
            valid.append((pd.Timestamp(date_str), p))
        except Exception:
            invalid.append(p)

    valid.sort(key=lambda x: x[0])
    result = _split_60_10_30([p for _, p in valid])  # sem shuffle — ordem cronológica
    for p in invalid:
        result[p] = "train"
    return result


def _determinar_splits_teste4(parquets: list) -> dict:
    """Teste 4: chronological 60/10/30 within Bull and Bear regimes (Pagan-Sossounov)."""
    sp500_monthly = _download_sp500_monthly()
    regimes = _detect_bull_bear_ps(sp500_monthly)

    meses_bull, meses_bear = [], []
    for p in parquets:
        periodo = _extrair_periodo_de_ficheiro(os.path.basename(p))
        if periodo is None or periodo not in regimes.index:
            continue
        if regimes[periodo] == "bull":
            meses_bull.append(periodo)
        else:
            meses_bear.append(periodo)

    def _split_meses(meses_unicos):
        n = len(meses_unicos)
        n_train = int(n * 0.60)
        n_val   = int(n * 0.10)
        return (
            set(meses_unicos[:n_train]),
            set(meses_unicos[n_train:n_train + n_val]),
            set(meses_unicos[n_train + n_val:]),
        )

    bull_train, bull_val, bull_test = _split_meses(sorted(set(meses_bull)))
    bear_train, bear_val, bear_test = _split_meses(sorted(set(meses_bear)))

    treino_meses = bull_train | bear_train
    val_meses    = bull_val   | bear_val
    teste_meses  = bull_test  | bear_test

    result = {}
    for p in parquets:
        periodo = _extrair_periodo_de_ficheiro(os.path.basename(p))
        if periodo in treino_meses:
            result[p] = "train"
        elif periodo in val_meses:
            result[p] = "val"
        elif periodo in teste_meses:
            result[p] = "test"
        else:
            result[p] = "train"

    return result


def _determinar_splits(parquets: list, teste_id: str) -> dict:
    dispatch = {
        "Teste1": _determinar_splits_teste1,
        "Teste2": _determinar_splits_teste2,
        "Teste3": _determinar_splits_teste3,
        "Teste4": _determinar_splits_teste4,
    }
    if teste_id not in dispatch:
        raise ValueError(f"Teste ID desconhecido: {teste_id}. Use Teste1/2/3/4.")
    return dispatch[teste_id](parquets)


# ── Feature computation ────────────────────────────────────────────────────────

def _processar_ficheiro(args: tuple) -> str:
    # hl_mult_out_pairs: tuple of (hl_mult, output_base_dir) — one entry per HL variant
    (parquet_path, spread_type, json_dir,
     unw_ckpt, w_ckpt, hl_mult_out_pairs, force, split) = args

    fname = os.path.basename(parquet_path)
    date_str, t1, t2 = _parse_parquet_name(fname)
    if t1 is None:
        return f"SKIP (nome inválido): {fname}"

    key = os.path.splitext(fname)[0]
    file_stem = f"{spread_type}__{key}"

    # Determine which HL variants still need to be computed
    pending = []
    for hl_mult, output_base_dir in hl_mult_out_pairs:
        out_path  = os.path.join(output_base_dir, split, f"{file_stem}.npy")
        meta_path = os.path.join(output_base_dir, split, f"{file_stem}.json")
        if force or not (os.path.exists(out_path) and os.path.exists(meta_path)):
            pending.append((hl_mult, output_base_dir))

    if not pending:
        return f"CACHE: {key}"

    try:
        df = pd.read_parquet(parquet_path)
    except Exception as e:
        return f"ERRO leitura {fname}: {e}"

    if "z_score" not in df.columns:
        return f"SKIP (sem z_score): {fname}"

    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index)
        except Exception:
            return f"SKIP (índice inválido): {fname}"

    df = df.sort_index()

    if len(df) < SEQ_LEN + 1:
        return f"SKIP (poucos dados): {fname}"

    device = torch.device("cpu")
    z = df["z_score"].values.astype(np.float32)
    atr = _calcular_atr(z)
    ma_mean, ma_std = _calcular_rolling(z)

    unw_probs = np.zeros((len(z), N_CLASSES_LSTM), dtype=np.float32)
    w_probs = np.zeros((len(z), N_CLASSES_LSTM), dtype=np.float32)

    if unw_ckpt and os.path.exists(unw_ckpt):
        unw_model = _carregar_modelo(unw_ckpt, device)
        unw_probs = _inferir_batch(unw_model, z, device)
        del unw_model

    if w_ckpt and os.path.exists(w_ckpt):
        w_model = _carregar_modelo(w_ckpt, device)
        w_probs = _inferir_batch(w_model, z, device)
        del w_model

    stats = _carregar_json(json_dir, date_str, t1, t2)
    pair_z_mean = float(stats.get("media", 0.0))
    pair_z_std = max(float(stats.get("std", 1.0)), 1e-8)
    half_life   = int(stats.get("half_life", 0))
    sector_name = stats.get("setor", "")
    sector_idx = _SECTOR_MAP.get(sector_name, 0) if isinstance(sector_name, str) else int(sector_name)
    sector_idx_norm = float(sector_idx) / (N_SECTORS - 1)

    prices1 = _carregar_preco_ticker(t1, df.index)
    prices2 = _carregar_preco_ticker(t2, df.index)
    # hedge_ratio = P1/P2 no 1.º dia do período de formação (12 meses antes do trading)
    trade_start = df.index[0]
    form_start  = trade_start - pd.DateOffset(months=12)
    form_idx    = pd.date_range(form_start, trade_start - pd.Timedelta(days=1), freq="B")
    p1_form = _carregar_preco_ticker(t1, form_idx).dropna()
    p2_form = _carregar_preco_ticker(t2, form_idx).dropna()
    if len(p1_form) > 0 and len(p2_form) > 0 and p2_form.iloc[0] > 0:
        hedge_ratio = float(p1_form.iloc[0] / p2_form.iloc[0])
    else:
        hedge_ratio = float(prices1.iloc[0] / prices2.iloc[0]) if len(prices2) > 0 and prices2.iloc[0] > 0 else 1.0

    use_log = spread_type in ("LogSpreadsTreinoUpdated", "LogSpreadsWithoutHurstTreinoUpdated")
    MAX_EXTENSIONS = 5
    base_dates    = df.index.strftime("%Y-%m-%d").tolist()
    base_prices1  = prices1.tolist()
    base_prices2  = prices2.tolist()

    # ── Loop de extensão independente por HL multiplier ───────────────────────
    # O bloco inicial (z, atr, LSTM) já foi calculado uma vez acima.
    # Para cada HL multiplier apenas o tamanho da janela de extensão difere.
    for hl_mult, output_base_dir in pending:
        out_path  = os.path.join(output_base_dir, split, f"{file_stem}.npy")
        meta_path = os.path.join(output_base_dir, split, f"{file_stem}.json")

        ext_z        = []
        ext_atr      = []
        ext_ma_mean  = []
        ext_ma_std   = []
        ext_unw      = []
        ext_w        = []
        ext_dates    = []
        ext_prices1  = []
        ext_prices2  = []
        n_extensions  = 0
        block_boundaries = []
        cumulative_len   = len(df)
        current_end      = df.index[-1]

        for _ in range(MAX_EXTENSIONS):
            cal_start = current_end - pd.DateOffset(months=12)
            cal_idx   = pd.date_range(cal_start, current_end, freq="B")
            p1_cal = _carregar_preco_ticker(t1, cal_idx).dropna()
            p2_cal = _carregar_preco_ticker(t2, cal_idx).dropna()

            if len(p1_cal) < 30 or len(p2_cal) < 30:
                break

            try:
                common_cal = p1_cal.index.intersection(p2_cal.index)
                s1_c = p1_cal.loc[common_cal].values.astype(np.float64)
                s2_c = p2_cal.loc[common_cal].values.astype(np.float64)
                if use_log:
                    s1_c = np.log(np.clip(s1_c, 1e-8, None))
                    s2_c = np.log(np.clip(s2_c, 1e-8, None))

                beta_c, intercept_c, _, _, _ = linregress(s2_c, s1_c)
                spread_cal = s1_c - beta_c * s2_c - intercept_c

                if len(spread_cal) < 20:
                    break
                pvalue = adfuller(spread_cal, maxlag=1, autolag=None)[1]
                if pvalue >= 0.05:
                    break

                needs_hurst = spread_type in ("SpreadsTreinoUpdated", "LogSpreadsTreinoUpdated")
                if needs_hurst:
                    log_p1_c = np.log(np.clip(p1_cal.loc[common_cal].values.astype(np.float64), 1e-8, None))
                    log_p2_c = np.log(np.clip(p2_cal.loc[common_cal].values.astype(np.float64), 1e-8, None))
                    h = _hurst_exponent(log_p1_c, log_p2_c)
                    if h >= 0.5:
                        break

                sd = np.diff(spread_cal)
                sl = spread_cal[:-1]
                hl_slope, _, _, _, _ = linregress(sl, sd)
                if hl_slope >= 0:
                    break
                new_hl = max(5, min(int(round(-np.log(2) / hl_slope * hl_mult)), 252))

                ext_start = current_end + pd.Timedelta(days=1)
                ext_bidx  = pd.date_range(ext_start, periods=new_hl * 2, freq="B")[:new_hl]
                p1_e = _carregar_preco_ticker(t1, ext_bidx)
                p2_e = _carregar_preco_ticker(t2, ext_bidx)
                common_e = p1_e.dropna().index.intersection(p2_e.dropna().index)
                if len(common_e) < 5:
                    break

                p1_ev = p1_e.loc[common_e].values.astype(np.float64)
                p2_ev = p2_e.loc[common_e].values.astype(np.float64)
                s1_e  = np.log(np.clip(p1_ev, 1e-8, None)) if use_log else p1_ev
                s2_e  = np.log(np.clip(p2_ev, 1e-8, None)) if use_log else p2_ev

                mu_c    = float(np.mean(spread_cal))
                sigma_c = max(float(np.std(spread_cal)), 1e-8)
                z_e     = ((s1_e - beta_c * s2_e - intercept_c - mu_c) / sigma_c).astype(np.float32)

                atr_e               = _calcular_atr(z_e)
                ma_mean_e, ma_std_e = _calcular_rolling(z_e)

                z_ctx = np.concatenate([
                    (np.array(ext_z) if ext_z else z)[-SEQ_LEN:],
                    z_e,
                ]).astype(np.float32)
                unw_e = np.zeros((len(z_e), N_CLASSES_LSTM), dtype=np.float32)
                w_e   = np.zeros((len(z_e), N_CLASSES_LSTM), dtype=np.float32)
                if unw_ckpt and os.path.exists(unw_ckpt):
                    m = _carregar_modelo(unw_ckpt, device)
                    unw_e = _inferir_batch(m, z_ctx, device)[SEQ_LEN:]
                    del m
                if w_ckpt and os.path.exists(w_ckpt):
                    m = _carregar_modelo(w_ckpt, device)
                    w_e = _inferir_batch(m, z_ctx, device)[SEQ_LEN:]
                    del m

                ext_z.extend(z_e.tolist())
                ext_atr.extend(atr_e.tolist())
                ext_ma_mean.extend(ma_mean_e.tolist())
                ext_ma_std.extend(ma_std_e.tolist())
                ext_unw.extend(unw_e.tolist())
                ext_w.extend(w_e.tolist())
                ext_dates.extend(common_e.strftime("%Y-%m-%d").tolist())
                ext_prices1.extend(p1_e.loc[common_e].astype(np.float32).tolist())
                ext_prices2.extend(p2_e.loc[common_e].astype(np.float32).tolist())
                current_end = common_e[-1]
                block_boundaries.append(cumulative_len)
                cumulative_len += len(common_e)
                n_extensions += 1

            except Exception:
                break

        # Concatena bloco inicial + extensões para este HL multiplier
        if ext_z:
            z_full       = np.concatenate([z,         np.array(ext_z,       dtype=np.float32)])
            atr_full     = np.concatenate([atr,       np.array(ext_atr,     dtype=np.float32)])
            mm_full      = np.concatenate([ma_mean,   np.array(ext_ma_mean, dtype=np.float32)])
            ms_full      = np.concatenate([ma_std,    np.array(ext_ma_std,  dtype=np.float32)])
            unw_full     = np.concatenate([unw_probs, np.array(ext_unw,     dtype=np.float32)])
            w_full       = np.concatenate([w_probs,   np.array(ext_w,       dtype=np.float32)])
            dates_full   = base_dates   + ext_dates
            prices1_full = base_prices1 + ext_prices1
            prices2_full = base_prices2 + ext_prices2
        else:
            z_full       = z
            atr_full     = atr
            mm_full      = ma_mean
            ms_full      = ma_std
            unw_full     = unw_probs
            w_full       = w_probs
            dates_full   = base_dates
            prices1_full = base_prices1
            prices2_full = base_prices2

        n_full = len(z_full)
        static_matrix = np.column_stack([
            z_full, atr_full, mm_full, ms_full,
            unw_full, w_full,
            np.full(n_full, pair_z_mean,     dtype=np.float32),
            np.full(n_full, pair_z_std,      dtype=np.float32),
            np.full(n_full, sector_idx_norm, dtype=np.float32),
        ]).astype(np.float32)

        np.save(out_path, static_matrix)

        meta = {
            "spread_type": spread_type,
            "ticker1": t1,
            "ticker2": t2,
            "pair_z_mean": pair_z_mean,
            "pair_z_std": pair_z_std,
            "half_life": half_life,
            "sector_idx_norm": sector_idx_norm,
            "hedge_ratio": hedge_ratio,
            "n_extensions": n_extensions,
            "block_boundaries": block_boundaries,
            "dates": dates_full,
            "prices": {
                f"Close_{t1}": prices1_full,
                f"Close_{t2}": prices2_full,
            },
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f)

    return f"OK (+{n_extensions} ext): {key}"


def precomputar_features(data_dir: str = DATA_DIR,
                         json_base_dir: str = JSON_BASE_DIR,
                         output_dir: str = None,
                         force: bool = False,
                         n_workers: int = N_WORKERS,
                         teste_id: str = "Teste3",
                         hl_mult: int = 4,
                         spread_filter: str = None,
                         split_only: str = None,
                         hl_mult_out_pairs: list = None):

    if output_dir is None:
        output_dir = os.path.join("TodosComputedFeatures", teste_id)

    # Resolve hl_mult_out_pairs: list of (hl_mult, output_base_dir)
    if hl_mult_out_pairs is None:
        if output_dir is None:
            output_dir = os.path.join("TodosComputedFeatures", teste_id)
        hl_mult_out_pairs = [(hl_mult, output_dir)]

    splits_to_create = [split_only] if split_only else ["train", "val", "test"]
    out_dirs = [d for _, d in hl_mult_out_pairs]
    print(f"\nWorkers: {n_workers} | Teste: {teste_id} | HL multipliers: {[k for k,_ in hl_mult_out_pairs]} | splits: {splits_to_create}")

    for out_d in out_dirs:
        for sp in splits_to_create:
            os.makedirs(os.path.join(out_d, sp), exist_ok=True)

    all_tasks = []

    for spread_type, pasta_relativa in PASTA_PARA_DADOS.items():
        if spread_filter and spread_type != spread_filter:
            continue
        pasta_path = os.path.join(data_dir, pasta_relativa)
        json_dir = os.path.join(json_base_dir, f"{spread_type}json")

        if not os.path.exists(pasta_path):
            print(f"Pasta não encontrada: {pasta_path}")
            continue

        parquets = sorted([
            os.path.join(pasta_path, f)
            for f in os.listdir(pasta_path)
            if f.endswith(".parquet")
        ])

        splits_map = _determinar_splits(parquets, teste_id)

        train_count = sum(1 for v in splits_map.values() if v == "train")
        val_count   = sum(1 for v in splits_map.values() if v == "val")
        test_count  = sum(1 for v in splits_map.values() if v == "test")
        print(f"  {spread_type}: {train_count} train / {val_count} val / {test_count} test")

        unw_ckpt = PASTA_PARA_MODELOS[spread_type]["unweighted"]
        w_ckpt = PASTA_PARA_MODELOS[spread_type]["weighted"]

        for p in parquets:
            split = splits_map.get(p, "train")
            if split_only and split != split_only:
                continue
            all_tasks.append((
                p, spread_type, json_dir,
                unw_ckpt, w_ckpt, tuple(hl_mult_out_pairs), force, split,
            ))

    print(f"\n{len(all_tasks)} ficheiros a processar com {n_workers} workers...")

    erros = []
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_processar_ficheiro, t): t for t in all_tasks}
        with tqdm(total=len(all_tasks)) as pbar:
            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result.startswith("ERRO"):
                        erros.append(result)
                except Exception as exc:
                    task = futures[future]
                    erros.append(f"ERRO (worker crash) {task[0]}: {exc}")
                pbar.update(1)

    if erros:
        print(f"\n{len(erros)} erros:")
        for e in erros[:20]:
            print(f"  {e}")

    print(f"\nPré-computação concluída. Features guardadas em: {out_dirs}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--teste-id",   default=None,
                        help="ID do teste (Teste1/2/3/4). Omitir = todos os 4.")
    parser.add_argument("--output-dir", default=None,
                        help="Directório de saída. Omitir = TodosComputedFeatures/{teste_id}")
    parser.add_argument("--hl-mult",      type=int, default=4,
                        help="Multiplicador único (default=4). Ignorado se --hl-mults for usado.")
    parser.add_argument("--hl-mults",     type=int, nargs="+", default=None,
                        help="Vários multiplicadores numa só passagem, ex: --hl-mults 1 2 4 8")
    parser.add_argument("--output-dir-pattern", default=None,
                        help="Padrão de directório com {k} para sweep, ex: TesteHL/HL{k}/Teste3")
    parser.add_argument("--spread-type",  default=None,
                        help="Processar só este spread type (omitir = todos os 4)")
    parser.add_argument("--split-only",   default=None,
                        help="Processar só este split: train, val ou test (omitir = todos)")
    parser.add_argument("--force",        action="store_true",
                        help="Reprocessar mesmo que o ficheiro já exista em cache")
    args = parser.parse_args()

    testes = [args.teste_id] if args.teste_id else ["Teste1", "Teste2", "Teste3", "Teste4"]
    for tid in testes:
        if args.hl_mults and args.output_dir_pattern:
            pairs = [(k, args.output_dir_pattern.replace("{k}", str(k)).replace("{teste_id}", tid))
                     for k in args.hl_mults]
        else:
            out = args.output_dir or os.path.join("TodosComputedFeatures", tid)
            pairs = [(args.hl_mult, out)]

        print(f"\n{'='*60}")
        print(f"  {tid}  |  HL pairs={[(k,d) for k,d in pairs]}  |  spread={args.spread_type or 'todos'}  |  split={args.split_only or 'todos'}")
        print(f"{'='*60}")
        precomputar_features(
            force=args.force,
            teste_id=tid,
            spread_filter=args.spread_type,
            split_only=args.split_only,
            hl_mult_out_pairs=pairs,
        )