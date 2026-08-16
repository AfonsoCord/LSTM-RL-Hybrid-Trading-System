"""
Recalcula hedge_ratio = P1_formacao[0] / P2_formacao[0]
onde o período de formação são os 12 meses antes da data de início do par.

Actualiza todos os JSONs em TodosComputedFeatures.
"""

import os
import json
import glob
import re
import pandas as pd

DATA_DIR          = "data"
FEATURES_DIR      = "TodosComputedFeatures"
FORMATION_MONTHS  = 12

# mesmo parsing que precompute_features.py
def _carregar_preco(ticker: str) -> pd.Series:
    path = os.path.join(DATA_DIR, f"{ticker}.csv")
    if not os.path.exists(path):
        return pd.Series(dtype=float)
    df = pd.read_csv(path, index_col=0, skiprows=[1, 2, 3])
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[df.index.notna()]
    df.index.name = "Date"
    return pd.to_numeric(df["Close"], errors="coerce").dropna().sort_index()


# pré-carrega todos os tickers necessários (cache)
_price_cache: dict[str, pd.Series] = {}

def _get_price(ticker: str) -> pd.Series:
    if ticker not in _price_cache:
        _price_cache[ticker] = _carregar_preco(ticker)
    return _price_cache[ticker]


_FNAME_RE = re.compile(r"(\d{4}-\d{2}-\d{2})_([A-Z0-9]+)_([A-Z0-9]+)\.json$")

def _parse_filename(path: str):
    m = _FNAME_RE.search(os.path.basename(path))
    if not m:
        return None, None, None
    return m.group(1), m.group(2), m.group(3)


def main():
    files = glob.glob(os.path.join(FEATURES_DIR, "**", "*.json"), recursive=True)
    print(f"Total JSONs: {len(files)}")

    updated = skipped = errors = 0

    total = len(files)
    REPORT_EVERY = 5_000

    for i, path in enumerate(files, 1):
        if i % REPORT_EVERY == 0 or i == total:
            print(f"  {i:>7d}/{total}  actualiz={updated}  skip={skipped}  erros={errors}", flush=True)

        date_str, t1, t2 = _parse_filename(path)
        if date_str is None:
            skipped += 1
            continue

        try:
            with open(path, encoding="utf-8") as f:
                content = f.read().strip()
            if not content:
                errors += 1
                continue
            meta = json.loads(content)
        except Exception:
            errors += 1
            continue

        # período de formação: 12 meses antes do início do trading
        trade_start = pd.Timestamp(date_str)
        form_start  = trade_start - pd.DateOffset(months=FORMATION_MONTHS)

        p1 = _get_price(t1)
        p2 = _get_price(t2)

        if p1.empty or p2.empty or not isinstance(p1.index, pd.DatetimeIndex):
            skipped += 1
            continue

        # primeiros preços no intervalo de formação
        p1_form = p1.loc[form_start:trade_start - pd.Timedelta(days=1)]
        p2_form = p2.loc[form_start:trade_start - pd.Timedelta(days=1)]

        if p1_form.empty or p2_form.empty or p2_form.iloc[0] == 0:
            skipped += 1
            continue

        meta["hedge_ratio"] = float(p1_form.iloc[0] / p2_form.iloc[0])

        with open(path, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        updated += 1

    print(f"\nConcluído: {updated} actualizados | {skipped} ignorados | {errors} erros")


if __name__ == "__main__":
    main()
