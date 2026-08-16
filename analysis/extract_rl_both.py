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
pct_keys = {'mdd_test', 'roi_test', 'cagr_test', 'var_95_test',
            'cvar_95_test', 'wr_test', 'pct_forced_test'}

for rl_name, rl_dir in [
    ('RL Fixed Sizing', 'ResultadosRLFixedSizing'),
    ('RL LSTM Sizing',  'ResultadosRLComDescale'),
]:
    print(f'{"="*80}')
    print(f'  {rl_name}  ({rl_dir})')
    print(f'{"="*80}')

    print("\n--- Averages ---")
    for si, sp in enumerate(spreads):
        vals = {k: [] for k in metrics}
        tpp_list = []
        eop_list = []

        for t in tests:
            p = os.path.join(base, rl_dir, f'{t}_{sp}_wf', 'resultados.json')
            if not os.path.exists(p):
                print(f"  MISSING: {p}")
                continue
            with open(p) as f:
                d = json.load(f)
            fm = d['final_model']
            for k in metrics:
                if k in fm:
                    vals[k].append(fm[k])

            # Trades per pair
            feat_dir = os.path.join(base, 'TodosComputedFeatures', t, 'test')
            prefix = sp + '__'
            n_pairs = len([f for f in os.listdir(feat_dir)
                           if f.endswith('.npy') and f.startswith(prefix)])
            tpp_list.append(fm['total_trades_test'] / n_pairs)

            # End of period
            trades_path = os.path.join(base, rl_dir, f'{t}_{sp}_wf', 'trades_test.json')
            if os.path.exists(trades_path):
                with open(trades_path) as f:
                    trades = json.load(f)
                total = len(trades)
                eop = sum(1 for tr in trades
                          if tr.get('forcado', False)
                          and abs(tr.get('z_saida', 0)) < 3.9)
                eop_list.append(eop / total * 100 if total > 0 else 0)

        if not vals['sortino_test']:
            continue

        n = len(vals['sortino_test'])
        avg = lambda lst: sum(lst) / len(lst) if lst else 0

        print(f"\n{labels[si]}:")
        print(f"  Sortino={avg(vals['sortino_test']):.3f}  "
              f"Sharpe={avg(vals['sharpe_test']):.3f}  "
              f"Calmar={avg(vals['calmar_test']):.3f}")
        print(f"  MDD={avg(vals['mdd_test'])*100:.2f}%  "
              f"ROI={avg(vals['roi_test'])*100:.2f}%  "
              f"CAGR={avg(vals['cagr_test'])*100:.2f}%")
        print(f"  VaR95={avg(vals['var_95_test'])*100:.2f}%  "
              f"CVaR95={avg(vals['cvar_95_test'])*100:.2f}%")
        print(f"  WR={avg(vals['wr_test'])*100:.1f}%  "
              f"T/P={avg(tpp_list):.2f}  "
              f"EoP={avg(eop_list):.1f}%")
        print(f"  AvgWin={avg(vals['avg_win_test']):.2f}  "
              f"AvgLoss={avg(vals['avg_loss_test']):.2f}")

    print("\n--- Per Config ---")
    for si, sp in enumerate(spreads):
        for t in tests:
            p = os.path.join(base, rl_dir, f'{t}_{sp}_wf', 'resultados.json')
            if not os.path.exists(p):
                continue
            with open(p) as f:
                d = json.load(f)
            fm = d['final_model']

            feat_dir = os.path.join(base, 'TodosComputedFeatures', t, 'test')
            prefix = sp + '__'
            n_pairs = len([f for f in os.listdir(feat_dir)
                           if f.endswith('.npy') and f.startswith(prefix)])
            tpp = fm['total_trades_test'] / n_pairs

            trades_path = os.path.join(base, rl_dir, f'{t}_{sp}_wf', 'trades_test.json')
            eop_pct = 0
            if os.path.exists(trades_path):
                with open(trades_path) as f:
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
                  f"AL={fm['avg_loss_test']:.2f}")
    print()
