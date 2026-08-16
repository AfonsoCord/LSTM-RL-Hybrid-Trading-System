"""
Sweep de half-life multipliers para o benchmark clássico.

Para cada multiplicador k em HL_MULTS:
  1. Precomputa features em TesteHL/HL{k}/{teste_id}/
  2. Corre o benchmark clássico e guarda resultados em TesteHL/BenchmarkHL{k}/{teste_id}/

Uso:
  python run_hl_sweep.py                       # todos os mults, Teste3, split=test
  python run_hl_sweep.py --teste-id Teste1
  python run_hl_sweep.py --mults 1 2 4 8
  python run_hl_sweep.py --split val
  python run_hl_sweep.py --skip-precompute     # só benchmark (features já existem)
"""

import subprocess
import sys
import time
import argparse
import os

HL_MULTS_DEFAULT = [1, 2, 3, 4, 5, 6, 7, 8]

ALL_SPREAD_TYPES = [
    "LogSpreadsTreinoUpdated",
    "LogSpreadsWithoutHurstTreinoUpdated",
    "SpreadsTreinoUpdated",
    "SpreadsWithoutHurstUpdated",
]


def run(cmd: list, desc: str) -> bool:
    t0 = time.time()
    print(f"\n  >>> {desc}")
    result = subprocess.run(cmd, check=False)
    elapsed = (time.time() - t0) / 60
    ok = result.returncode == 0
    status = "OK" if ok else f"ERRO (código {result.returncode})"
    print(f"  [{status}] {desc} — {elapsed:.1f}min")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teste-id",      default="Teste3",
                        help="Teste ID: Teste1/2/3/4 (default=Teste3)")
    parser.add_argument("--mults",         type=int, nargs="+", default=HL_MULTS_DEFAULT,
                        help="Multiplicadores a testar (default=1..8)")
    parser.add_argument("--split",         default="test",
                        help="Split do benchmark: train, val ou test (default=test)")
    parser.add_argument("--spread-type",   default=None,
                        help="Correr só este spread type (omitir = todos os 4)")
    parser.add_argument("--features-dir",  default=None,
                        help="Directório de features (default=TodosComputedFeatures/{teste_id})")
    parser.add_argument("--skip-precompute", action="store_true",
                        help="Saltar o passo de precompute (features já existem)")
    parser.add_argument("--force",         action="store_true",
                        help="Passar --force ao precompute_features")
    args = parser.parse_args()

    spread_types = [args.spread_type] if args.spread_type else ALL_SPREAD_TYPES

    t_global = time.time()
    erros = []

    print(f"\n{'='*70}")
    print(f"  HL SWEEP  |  Teste={args.teste_id}  |  Split={args.split}")
    print(f"  Spread={args.spread_type or 'todos os 4'}")
    print(f"  Multiplicadores: {args.mults}")
    print(f"{'='*70}\n")

    # features base — os mesmos para todos os HL multipliers
    features_dir = args.features_dir or os.path.join("TodosComputedFeatures", args.teste_id)

    # ── 1. (Opcional) Patch rápido: adiciona half_life aos metadados existentes ─
    if not args.skip_precompute:
        cmd = [
            sys.executable, "patch_half_life_metadata.py",
            "--features-dir", features_dir,
            "--split",        args.split,
        ]
        ok = run(cmd, "patch half_life nos metadados")
        if not ok:
            erros.append("patch_half_life")
            print("Patch falhou — a saltar benchmarks.")

    # ── 2. Benchmarks: varia só o hl_mult, usa sempre as mesmas features ─────
    n_total = len(args.mults)
    for i, k in enumerate(args.mults, 1):
        elapsed_global = (time.time() - t_global) / 60
        eta = (elapsed_global / i * (n_total - i)) if i > 0 else 0
        print(f"\n{'#'*70}")
        print(f"# [{i}/{n_total}] HL×{k}  |  Teste={args.teste_id}  |  Split={args.split}")
        print(f"#   features   → {features_dir}")
        if i > 1:
            print(f"#   decorrido={elapsed_global:.0f}min  ETA≈{eta:.0f}min restantes")
        print(f"{'#'*70}")

        benchmarks = [
            ("benchmark_classico.py",    f"TesteHL/BenchmarkClassicoHL{k}/{args.teste_id}"),
            ("benchmark_lstm_sizing.py", f"TesteHL/BenchmarkLSTMSizingHL{k}/{args.teste_id}"),
        ]
        for bench_script, bench_results_dir in benchmarks:
            for spread in spread_types:
                cmd = [
                    sys.executable, bench_script,
                    "--teste-id",     args.teste_id,
                    "--split",        args.split,
                    "--spread-type",  spread,
                    "--features-dir", features_dir,
                    "--results-dir",  bench_results_dir,
                    "--hl-mult",      str(k),
                ]
                ok = run(cmd, f"{bench_script} HL×{k} | {spread}")
                if not ok:
                    erros.append(f"{bench_script} HL×{k} | {spread}")

    total_h = (time.time() - t_global) / 3600
    print(f"\n{'='*70}")
    print(f"Sweep concluído em {total_h:.2f}h")
    if erros:
        print(f"Erros ({len(erros)}):")
        for e in erros:
            print(f"  - {e}")
    else:
        print("Sem erros.")


if __name__ == "__main__":
    main()
