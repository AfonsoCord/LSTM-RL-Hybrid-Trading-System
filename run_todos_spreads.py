import subprocess
import sys
import time

RUNS = [
    # Teste1 — todos os 4
    #("Teste1", "LogSpreadsTreinoUpdated"),
    #("Teste1", "LogSpreadsWithoutHurstTreinoUpdated"),
    #("Teste1", "SpreadsTreinoUpdated"),
    #("Teste1", "SpreadsWithoutHurstUpdated"),
    # Teste2 — todos os 4
    #("Teste2", "LogSpreadsTreinoUpdated"),
    #("Teste2", "LogSpreadsWithoutHurstTreinoUpdated"),
    #("Teste2", "SpreadsTreinoUpdated"),
    #("Teste2", "SpreadsWithoutHurstUpdated"),
    # Teste3 — todos os 4
    ("Teste3", "LogSpreadsTreinoUpdated"),
    ("Teste3", "LogSpreadsWithoutHurstTreinoUpdated"),
    ("Teste3", "SpreadsTreinoUpdated"),
    ("Teste3", "SpreadsWithoutHurstUpdated"),
    # Teste4 — todos os 4
    #("Teste4", "LogSpreadsTreinoUpdated"),
    #("Teste4", "LogSpreadsWithoutHurstTreinoUpdated"),
    #("Teste4", "SpreadsTreinoUpdated"),
    #("Teste4", "SpreadsWithoutHurstUpdated"),
]

CONFIGS = [
    ("treinar_modelo_longo.py",       "ResultadosRLComDescale"),
    ("treinar_modelo_longo_fixed.py", "ResultadosRLFixedSizing"),
]

t_global = time.time()
n_total = len(CONFIGS) * len(RUNS)
n_atual = 0
erros = []

for script, results_base in CONFIGS:
    print(f"\n{'#'*70}")
    print(f"# SCRIPT: {script} | RESULTADOS: {results_base}")
    print(f"{'#'*70}")

    for teste, spread in RUNS:
        n_atual += 1
        print(f"\n{'='*70}")
        print(f"[{n_atual}/{n_total}] {script} | Teste: {teste} | Spread: {spread}")
        print(f"{'='*70}\n")

        t0 = time.time()
        result = subprocess.run(
            [sys.executable, script,
             "--spread-type", spread, "--teste-id", teste,
             "--results-base", results_base],
            check=False,
        )
        elapsed = (time.time() - t0) / 3600

        status = "OK" if result.returncode == 0 else f"ERRO (código {result.returncode})"
        print(f"\n[{status}] {script} | {teste} / {spread} — {elapsed:.2f}h")

        if result.returncode != 0:
            erros.append(f"{script} | {teste} / {spread}")

total_h = (time.time() - t_global) / 3600
print(f"\n{'='*70}")
print(f"Concluído: {n_total} runs em {total_h:.2f}h")
if erros:
    print(f"Erros ({len(erros)}):")
    for e in erros:
        print(f"  - {e}")
