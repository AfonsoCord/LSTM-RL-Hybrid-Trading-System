import json

trades = json.load(open("c:/Users/afons/PycharmProjects/pythonProject1/Tese/BenchmarkClassico/Teste3/LogSpreadsTreinoUpdated_test_trades.json"))
doubles = [t for t in trades if abs(t["posicao"]) == 2]
doubles.sort(key=lambda t: t["pnl"])
print(f"Total DOUBLE trades: {len(doubles)}")
print("\n--- TOP 5 PIORES (reforço mau) ---")
for t in doubles[:5]:
    print(f"  {t['par']:20s} pnl={t['pnl']:+10.2f}  entry={t['data_entrada']}  exit={t['data_saida']}  "
          f"hold={t['holding_steps']}d  z_in={t['z_entrada']:+.2f}  z_out={t['z_saida']:+.2f}  "
          f"forcado={t['forcado']}  tipo={t['tipo']}")
print("\n--- TOP 5 MELHORES (reforço bom) ---")
for t in doubles[-5:]:
    print(f"  {t['par']:20s} pnl={t['pnl']:+10.2f}  entry={t['data_entrada']}  exit={t['data_saida']}  "
          f"hold={t['holding_steps']}d  z_in={t['z_entrada']:+.2f}  z_out={t['z_saida']:+.2f}  "
          f"forcado={t['forcado']}  tipo={t['tipo']}")
