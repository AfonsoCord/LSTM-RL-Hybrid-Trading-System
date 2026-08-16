import json
import numpy as np
from collections import defaultdict
import os

def analisar_ficheiro(path, nome):
    if not os.path.exists(path):
        print(f"\n{nome}: ficheiro nao encontrado ({path})")
        return

    with open(path) as f:
        data = json.load(f)

    resumo_meses = {}
    for mes, trades_por_par in data.items():
        if not trades_por_par:
            continue

        lucro_mes = 0
        n_trades = 0
        lucro_por_par = {}
        tickers_count = defaultdict(float)

        for par, trade_dict in trades_por_par.items():
            lucro_par = sum(list(v.values())[0] for v in trade_dict.values())
            lucro_por_par[par] = lucro_par
            lucro_mes += lucro_par
            n_trades += len(trade_dict)
            tickers = par.split("_")
            if len(tickers) == 2:
                tickers_count[tickers[0]] += abs(lucro_par)
                tickers_count[tickers[1]] += abs(lucro_par)

        if n_trades == 0:
            continue

        top_ticker = max(tickers_count, key=tickers_count.get) if tickers_count else ""
        top_ticker_pct = tickers_count[top_ticker] / sum(tickers_count.values()) * 100 if tickers_count else 0
        top_par = max(lucro_por_par, key=lambda x: abs(lucro_por_par[x]))
        top_par_pct = abs(lucro_por_par[top_par]) / max(abs(lucro_mes), 1) * 100

        resumo_meses[mes] = {
            "lucro": lucro_mes,
            "n_trades": n_trades,
            "media": lucro_mes / n_trades,
            "top_ticker": top_ticker,
            "top_ticker_pct": top_ticker_pct,
            "top_par": top_par,
            "top_par_lucro": lucro_por_par[top_par],
            "top_par_pct": top_par_pct,
        }

    lucros = [v["lucro"] for v in resumo_meses.values()]
    media = np.mean(lucros)
    std = np.std(lucros)
    total = sum(lucros)
    positivos = sum(1 for l in lucros if l > 0)
    negativos = sum(1 for l in lucros if l < 0)

    print(f"\n{'='*70}")
    print(f"{nome}")
    print(f"  Total acumulado: ${total:,.0f}")
    print(f"  Media mensal: ${media:,.0f} | Std: ${std:,.0f}")
    print(f"  Meses positivos: {positivos} | Meses negativos: {negativos}")
    print(f"  Threshold anomalia (|Z|>2): ${abs(media + 2*std):,.0f}")
    print(f"{'='*70}")

    anomalos = []
    for mes, v in sorted(resumo_meses.items()):
        z = (v["lucro"] - media) / std if std > 0 else 0
        flags = []
        if abs(z) > 2:
            flags.append(f"Z={z:+.1f}")
        if v["top_ticker_pct"] > 35:
            flags.append(f"{v['top_ticker']} domina {v['top_ticker_pct']:.0f}%")
        if v["top_par_pct"] > 50 and abs(v["top_par_lucro"]) > 5000:
            flags.append(f"par {v['top_par']} = {v['top_par_pct']:.0f}% (${v['top_par_lucro']:,.0f})")

        if flags:
            anomalos.append((mes, v["lucro"], v["n_trades"], z, flags))

    print(f"  Meses anomalos ({len(anomalos)}):")
    for mes, lucro, n, z, flags in sorted(anomalos, key=lambda x: x[3]):
        sinal = "!!!" if abs(z) > 3 else "!!" if abs(z) > 2 else "  "
        print(f"  {sinal} {mes}  ${lucro:>10,.0f}  (Z={z:+.1f}, {n} trades)  |  {' | '.join(flags)}")

analisar_ficheiro("resultados/resultswithHurst.json",   "Spreads com Hurst (antigo)")
analisar_ficheiro("resultados/resultswithoutHurst.json", "Spreads sem Hurst (antigo)")
