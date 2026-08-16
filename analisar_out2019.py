import json

# Try the available result files
import os
files = {
    "LogSpread_withHurst (novo)": "BenchmarkResults/LogSpread_withHurst_trades.json",
    "LogSpread (antigo)": "resultados/resultsLogSpread.json",
    "withHurst (antigo)": "resultados/resultswithHurst.json",
    "withoutHurst (antigo)": "resultados/resultswithoutHurst.json",
}

TARGET_MONTH = "2019-10-01"

for nome, path in files.items():
    if not os.path.exists(path):
        continue
    with open(path) as f:
        data = json.load(f)

    if TARGET_MONTH not in data:
        print(f"{nome}: mês {TARGET_MONTH} não encontrado")
        continue

    trades = data[TARGET_MONTH]
    if not trades:
        print(f"{nome}: sem trades em {TARGET_MONTH}")
        continue

    # Aggregate by pair
    pares = {}
    for par, trade_dict in trades.items():
        total = sum(list(v.values())[0] for v in trade_dict.values())
        n = len(trade_dict)
        pares[par] = {"total": total, "n_trades": n}

    total_mes = sum(p["total"] for p in pares.values())
    print(f"\n{'='*60}")
    print(f"{nome} — {TARGET_MONTH}: {len(pares)} pares | Total: ${total_mes:,.2f}")
    print(f"{'='*60}")

    # Top contributors
    top = sorted(pares.items(), key=lambda x: abs(x[1]["total"]), reverse=True)[:15]
    for par, info in top:
        print(f"  {par:<20} ${info['total']:>10,.2f}   ({info['n_trades']} trades)")
