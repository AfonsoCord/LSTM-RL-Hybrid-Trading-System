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

metrics = [
    'sortino_test', 'sharpe_test', 'calmar_test', 'mdd_test',
    'roi_test', 'cagr_test', 'var_95_test', 'cvar_95_test',
    'wr_test', 'total_trades_test', 'avg_hold_test',
    'pct_forced_test', 'avg_win_test', 'avg_loss_test',
]

for rl_name, rl_dir in [
    ('RL Fixed Sizing', 'ResultadosRLFixedSizing'),
    ('RL LSTM Sizing',  'ResultadosRLComDescale'),
]:
    print("=" * 90)
    print(f"  {rl_name}  ({rl_dir})")
    print("=" * 90)

    # Averages
    print("\n--- AVERAGES ---")
    for si, sp in enumerate(spreads):
        vals = {k: [] for k in metrics}
        tpp_list = []
        eop_list = []

        for t in tests:
            p = os.path.join(base, rl_dir, f'{t}_{sp}_wf', 'resultados.json')
            with open(p) as f:
                d = json.load(f)
            fm = d['final_model']
            for k in metrics:
                vals[k].append(fm[k])

            feat_dir = os.path.join(base, 'TodosComputedFeatures', t, 'test')
            prefix = sp + '__'
            n_pairs = len([f for f in os.listdir(feat_dir)
                           if f.endswith('.npy') and f.startswith(prefix)])
            tpp_list.append(fm['total_trades_test'] / n_pairs)

            tp = os.path.join(base, rl_dir, f'{t}_{sp}_wf', 'trades_test.json')
            if os.path.exists(tp):
                with open(tp) as f:
                    trades = json.load(f)
                total = len(trades)
                eop = sum(1 for tr in trades
                          if tr.get('forcado', False)
                          and abs(tr.get('z_saida', 0)) < 3.9)
                eop_list.append(eop / total * 100 if total > 0 else 0)

        a = lambda lst: sum(lst) / len(lst)
        print(f"\n{labels[si]}:")
        print(f"  Sortino={a(vals['sortino_test']):.3f}  Sharpe={a(vals['sharpe_test']):.3f}  Calmar={a(vals['calmar_test']):.3f}")
        print(f"  MDD={a(vals['mdd_test'])*100:.2f}%  ROI={a(vals['roi_test'])*100:.2f}%  CAGR={a(vals['cagr_test'])*100:.2f}%")
        print(f"  VaR95={a(vals['var_95_test'])*100:.2f}%  CVaR95={a(vals['cvar_95_test'])*100:.2f}%")
        print(f"  WR={a(vals['wr_test'])*100:.1f}%  T/P={a(tpp_list):.2f}  EoP={a(eop_list):.1f}%")
        print(f"  AvgWin={a(vals['avg_win_test']):.2f}  AvgLoss={a(vals['avg_loss_test']):.2f}")
        print(f"  AvgHold={a(vals['avg_hold_test']):.1f}  PctForced={a(vals['pct_forced_test'])*100:.1f}%")

    # Per config
    print("\n--- PER CONFIG ---")
    for si, sp in enumerate(spreads):
        for t in tests:
            p = os.path.join(base, rl_dir, f'{t}_{sp}_wf', 'resultados.json')
            with open(p) as f:
                d = json.load(f)
            fm = d['final_model']

            feat_dir = os.path.join(base, 'TodosComputedFeatures', t, 'test')
            prefix = sp + '__'
            n_pairs = len([f for f in os.listdir(feat_dir)
                           if f.endswith('.npy') and f.startswith(prefix)])
            tpp = fm['total_trades_test'] / n_pairs

            tp = os.path.join(base, rl_dir, f'{t}_{sp}_wf', 'trades_test.json')
            eop_pct = 0
            if os.path.exists(tp):
                with open(tp) as f:
                    trades = json.load(f)
                total = len(trades)
                eop = sum(1 for tr in trades
                          if tr.get('forcado', False)
                          and abs(tr.get('z_saida', 0)) < 3.9)
                eop_pct = eop / total * 100 if total > 0 else 0

            print(f"  {t} {labels[si]}: "
                  f"Sort={fm['sortino_test']:.3f} "
                  f"Sh={fm['sharpe_test']:.3f} "
                  f"Cal={fm['calmar_test']:.3f} "
                  f"MDD={fm['mdd_test']*100:.2f}% "
                  f"WR={fm['wr_test']*100:.1f}% "
                  f"ROI={fm['roi_test']*100:.2f}% "
                  f"CAGR={fm['cagr_test']*100:.2f}% "
                  f"VaR={fm['var_95_test']*100:.2f}% "
                  f"CVaR={fm['cvar_95_test']*100:.2f}% "
                  f"T/P={tpp:.2f} "
                  f"EoP={eop_pct:.1f}% "
                  f"AW={fm['avg_win_test']:.2f} "
                  f"AL={fm['avg_loss_test']:.2f} "
                  f"Hold={fm['avg_hold_test']:.1f} "
                  f"Forced={fm['pct_forced_test']*100:.1f}%")
    print()
