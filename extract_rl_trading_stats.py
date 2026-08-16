import json, os

base = r'c:\Users\afons\PycharmProjects\pythonProject1\Tese'
tests = ['Teste1', 'Teste2', 'Teste3', 'Teste4']
spreads = [
    'LogSpreadsTreinoUpdated',
    'LogSpreadsWithoutHurstTreinoUpdated',
    'SpreadsTreinoUpdated',
    'SpreadsWithoutHurstUpdated',
]
labels = ['LogSpread+Hurst', 'LogSpread-Hurst', 'Spread+Hurst', 'Spread-Hurst']

rl_dir = 'resultadosRLfinal2'

print("=== RL Agent (resultadosRLfinal2) ===")
print()

# Risk metrics averages
print("--- Risk/Return Averages ---")
metrics = ['sortino_test','sharpe_test','calmar_test','mdd_test','roi_test','cagr_test','var_95_test','cvar_95_test']
for si, sp in enumerate(spreads):
    vals = {k: [] for k in metrics}
    for t in tests:
        p = os.path.join(base, rl_dir, f'{t}_{sp}_wf', 'resultados.json')
        with open(p) as f:
            d = json.load(f)
        fm = d['final_model']
        for k in metrics:
            vals[k].append(fm[k])

    avgs = {k: sum(v)/4 for k, v in vals.items()}
    print(f"{labels[si]}:")
    print(f"  Sortino={avgs['sortino_test']:.3f}  Sharpe={avgs['sharpe_test']:.3f}  Calmar={avgs['calmar_test']:.3f}")
    print(f"  MDD={avgs['mdd_test']*100:.2f}%  ROI={avgs['roi_test']*100:.2f}%  CAGR={avgs['cagr_test']*100:.2f}%")
    print(f"  VaR95={avgs['var_95_test']*100:.2f}%  CVaR95={avgs['cvar_95_test']*100:.2f}%")

print()
print("--- Trading Stats Averages ---")
for si, sp in enumerate(spreads):
    wr_list = []
    tpp_list = []
    eop_list = []
    avg_win_list = []
    avg_loss_list = []

    for t in tests:
        p = os.path.join(base, rl_dir, f'{t}_{sp}_wf', 'resultados.json')
        with open(p) as f:
            d = json.load(f)
        fm = d['final_model']

        wr_list.append(fm['wr_test'])
        avg_win_list.append(fm['avg_win_test'])
        avg_loss_list.append(fm['avg_loss_test'])

        # Trades per pair
        feat_dir = os.path.join(base, 'TodosComputedFeatures', t, 'test')
        prefix = sp + '__'
        n_pairs = len([f for f in os.listdir(feat_dir) if f.endswith('.npy') and f.startswith(prefix)])
        tpp_list.append(fm['total_trades_test'] / n_pairs)

        # End of period
        trades_path = os.path.join(base, rl_dir, f'{t}_{sp}_wf', 'trades_test.json')
        with open(trades_path) as f:
            trades = json.load(f)
        total = len(trades)
        eop = sum(1 for tr in trades if tr.get('forcado', False) and abs(tr.get('z_saida', 0)) < 3.9)
        eop_list.append(eop / total * 100 if total > 0 else 0)

    print(f"{labels[si]}:")
    print(f"  T/P={sum(tpp_list)/4:.2f}  WR={sum(wr_list)/4*100:.1f}%  EoP={sum(eop_list)/4:.1f}%")
    print(f"  AvgWin={sum(avg_win_list)/4:.2f}  AvgLoss={sum(avg_loss_list)/4:.2f}")

print()
print("--- Per-Config Detail ---")
for si, sp in enumerate(spreads):
    for t in tests:
        p = os.path.join(base, rl_dir, f'{t}_{sp}_wf', 'resultados.json')
        with open(p) as f:
            d = json.load(f)
        fm = d['final_model']

        feat_dir = os.path.join(base, 'TodosComputedFeatures', t, 'test')
        prefix = sp + '__'
        n_pairs = len([f for f in os.listdir(feat_dir) if f.endswith('.npy') and f.startswith(prefix)])
        tpp = fm['total_trades_test'] / n_pairs

        trades_path = os.path.join(base, rl_dir, f'{t}_{sp}_wf', 'trades_test.json')
        with open(trades_path) as f:
            trades = json.load(f)
        total = len(trades)
        eop = sum(1 for tr in trades if tr.get('forcado', False) and abs(tr.get('z_saida', 0)) < 3.9)
        eop_pct = eop / total * 100 if total > 0 else 0

        print(f"  {t} {labels[si]}: Sort={fm['sortino_test']:.3f} Sh={fm['sharpe_test']:.3f} "
              f"Cal={fm['calmar_test']:.3f} MDD={fm['mdd_test']*100:.2f}% "
              f"WR={fm['wr_test']*100:.1f}% ROI={fm['roi_test']*100:.2f}% "
              f"CAGR={fm['cagr_test']*100:.2f}% VaR={fm['var_95_test']*100:.2f}% "
              f"CVaR={fm['cvar_95_test']*100:.2f}% T/P={tpp:.2f} EoP={eop_pct:.1f}% "
              f"AW={fm['avg_win_test']:.2f} AL={fm['avg_loss_test']:.2f}")
