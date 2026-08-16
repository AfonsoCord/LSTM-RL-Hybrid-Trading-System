import os
import sys
import numpy as np
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
from pair_trading_env_teste3 import load_datasets_from_precomputed, SEQ_LEN

SPREAD_TYPE  = "LogSpreadsTreinoUpdated"
FEATURES_DIR = os.path.join("TodosComputedFeatures", "Teste3")


def _stats(values):
    a = np.array(values, dtype=float)
    return {
        "n":      len(a),
        "mean":   np.mean(a),
        "median": np.median(a),
        "min":    np.min(a),
        "max":    np.max(a),
        "std":    np.std(a),
    }


def _print_row(label, s, indent=0):
    pad = " " * indent
    print(
        f"{pad}{label:<18}  n={s['n']:>5}  "
        f"mean={s['mean']:>6.1f}  median={s['median']:>6.1f}  "
        f"min={s['min']:>4.0f}  max={s['max']:>5.0f}  std={s['std']:>5.1f}"
    )


if __name__ == "__main__":
    datasets_train = load_datasets_from_precomputed("train", FEATURES_DIR, SPREAD_TYPE)
    datasets_val   = load_datasets_from_precomputed("val",   FEATURES_DIR, SPREAD_TYPE)
    datasets_test  = load_datasets_from_precomputed("test",  FEATURES_DIR, SPREAD_TYPE)
    all_datasets   = {**datasets_train, **datasets_val, **datasets_test}

    por_mes = defaultdict(list)
    por_ano = defaultdict(list)
    todos   = []

    for key, v in all_datasets.items():
        dates = (v.get("meta") or {}).get("dates") or []
        if len(dates) <= SEQ_LEN:
            continue
        # tamanho = dias de trading reais (após warmup da LSTM)
        tamanho = len(dates) - SEQ_LEN
        mes = dates[SEQ_LEN][:7]   # YYYY-MM do primeiro dia tradeable
        ano = dates[SEQ_LEN][:4]   # YYYY

        por_mes[mes].append(tamanho)
        por_ano[ano].append(tamanho)
        todos.append(tamanho)

    # ── Total ──────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("TOTAL")
    print("=" * 70)
    _print_row("Todos os pares", _stats(todos))

    # ── Por ano ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("POR ANO  (agrupado pela primeira data de trading do par)")
    print("=" * 70)
    print(f"  {'Ano':<18}  {'n':>5}  {'mean':>6}  {'median':>6}  {'min':>4}  {'max':>5}  {'std':>5}")
    print("  " + "-" * 62)
    for ano in sorted(por_ano):
        _print_row(ano, _stats(por_ano[ano]), indent=2)

    # ── Por mês ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("POR MÊS  (agrupado pela primeira data de trading do par)")
    print("=" * 70)
    print(f"  {'Mês':<18}  {'n':>5}  {'mean':>6}  {'median':>6}  {'min':>4}  {'max':>5}  {'std':>5}")
    print("  " + "-" * 62)
    for mes in sorted(por_mes):
        _print_row(mes, _stats(por_mes[mes]), indent=2)
