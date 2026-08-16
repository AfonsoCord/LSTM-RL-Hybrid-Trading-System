"""
Compara os resultados do sweep de half-life multipliers para os dois benchmarks.

Lê os metrics.json de TesteHL/Benchmark{Classico|LSTMSizing}HL{k}/{teste_id}/
e imprime uma tabela comparativa, destacando o melhor k para cada métrica.

Uso:
  python compare_hl_results.py
  python compare_hl_results.py --spread-type SpreadsTreinoUpdated
  python compare_hl_results.py --mults 1 2 4 8 --split val
"""

import json
import os
import argparse

HL_MULTS_DEFAULT = [1, 2, 3, 4, 5, 6, 7, 8]

BENCHMARKS = {
    "Classico":    "BenchmarkClassicoHL",
    "LSTMSizing":  "BenchmarkLSTMSizingHL",
}

METRICS = ["sortino", "sharpe", "mdd", "wr", "cagr", "calmar", "total_trades", "avg_hold"]
HIGHER_IS_BETTER = {"sortino", "sharpe", "wr", "cagr", "calmar", "total_trades"}
LOWER_IS_BETTER  = {"mdd"}


def load_metrics(bench_key: str, k: int, teste_id: str, spread: str, split: str) -> dict | None:
    folder = f"TesteHL/{BENCHMARKS[bench_key]}{k}/{teste_id}"
    path   = os.path.join(folder, f"{spread}_{split}_metrics.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def fmt(key: str, val) -> str:
    if val is None:
        return "  N/A  "
    if key == "mdd":
        return f"{val:+.2%}"
    if key in ("wr",):
        return f"{val:.1%}"
    if key in ("sortino", "sharpe", "cagr", "calmar"):
        return f"{val:+.3f}"
    if key == "total_trades":
        return f"{int(val):>6}"
    if key == "avg_hold":
        return f"{val:.1f}d"
    return str(val)


def best_k(results: dict, metric: str) -> int | None:
    valid = {k: r[metric] for k, r in results.items() if r and metric in r and r[metric] is not None}
    if not valid:
        return None
    if metric in HIGHER_IS_BETTER:
        return max(valid, key=lambda k: valid[k])
    return min(valid, key=lambda k: valid[k])


def print_table(bench_key: str, results: dict, spread: str, split: str):
    mults = sorted(results.keys())
    col_w = 10

    print(f"\n{'='*70}")
    print(f"  Benchmark: {bench_key}  |  Spread: {spread}  |  Split: {split}")
    print(f"{'='*70}")

    header = f"{'Métrica':<14}" + "".join(f"  HL×{k:<{col_w-4}}" for k in mults)
    print(header)
    print("-" * len(header))

    for metric in METRICS:
        bk = best_k(results, metric)
        row = f"{metric:<14}"
        for k in mults:
            r = results.get(k)
            val = r.get(metric) if r else None
            cell = fmt(metric, val)
            marker = " ◄" if k == bk else "  "
            row += f"  {cell:<{col_w-2}}{marker}"
        print(row)

    print()
    print("  ◄ = melhor valor para aquela métrica")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teste-id",    default="Teste3")
    parser.add_argument("--spread-type", default="SpreadsTreinoUpdated")
    parser.add_argument("--split",       default="test")
    parser.add_argument("--mults",       type=int, nargs="+", default=HL_MULTS_DEFAULT)
    args = parser.parse_args()

    print(f"\nComparação HL Sweep")
    print(f"  Teste={args.teste_id}  |  Spread={args.spread_type}  |  Split={args.split}")
    print(f"  Multiplicadores testados: {args.mults}")

    for bench_key in BENCHMARKS:
        results = {}
        missing = []
        for k in args.mults:
            m = load_metrics(bench_key, k, args.teste_id, args.spread_type, args.split)
            results[k] = m
            if m is None:
                missing.append(k)

        if missing:
            print(f"\n  [AVISO] {bench_key}: sem resultados para HL×{missing} — ainda não correram?")

        if any(v is not None for v in results.values()):
            print_table(bench_key, results, args.spread_type, args.split)

    # Resumo: melhor HL por benchmark e métrica principal (Sortino)
    print(f"\n{'='*70}")
    print("  RESUMO — Melhor HL×k por Sortino")
    print(f"{'='*70}")
    for bench_key in BENCHMARKS:
        results = {
            k: load_metrics(bench_key, k, args.teste_id, args.spread_type, args.split)
            for k in args.mults
        }
        bk = best_k(results, "sortino")
        if bk is not None:
            bm = results[bk]
            print(f"  {bench_key:<14}  melhor HL×{bk}  "
                  f"Sortino={fmt('sortino', bm.get('sortino'))}  "
                  f"Sharpe={fmt('sharpe', bm.get('sharpe'))}  "
                  f"MDD={fmt('mdd', bm.get('mdd'))}")
        else:
            print(f"  {bench_key:<14}  sem dados")


if __name__ == "__main__":
    main()
