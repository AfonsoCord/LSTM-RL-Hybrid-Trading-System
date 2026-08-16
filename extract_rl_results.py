import json, os

base = r'c:\Users\afons\PycharmProjects\pythonProject1\Tese'
tests = ['Teste1','Teste2','Teste3','Teste4']
spreads = ['LogSpreadsTreinoUpdated','LogSpreadsWithoutHurstTreinoUpdated','SpreadsTreinoUpdated','SpreadsWithoutHurstUpdated']
labels = ['LogSpread+Hurst','LogSpread-Hurst','Spread+Hurst','Spread-Hurst']

metrics_keys = [
    'sortino_test','sharpe_test','mdd_test','wr_test','roi_test',
    'cagr_test','calmar_test','var_95_test','cvar_95_test',
    'total_trades_test','avg_hold_test','pct_forced_test',
    'avg_win_test','avg_loss_test'
]

pct_keys = {'mdd_test','roi_test','cagr_test','var_95_test','cvar_95_test','wr_test','pct_forced_test'}

for rl_name, rl_dir in [('RL','resultadosRLfinal2'),('RL_Descend','resultadosRLfinalComDescend')]:
    print(f'=== {rl_name} ===')
    for si, sp in enumerate(spreads):
        vals = {k: [] for k in metrics_keys}
        for t in tests:
            p = os.path.join(base, rl_dir, f'{t}_{sp}_wf', 'resultados.json')
            if not os.path.exists(p):
                print(f'  MISSING: {t} {labels[si]}')
                continue
            with open(p) as f:
                d = json.load(f)
            fm = d['final_model']
            for k in metrics_keys:
                if k in fm:
                    vals[k].append(fm[k])

        if not vals['sortino_test']:
            continue
        print(f'{labels[si]}:')
        for k in metrics_keys:
            v = vals[k]
            if not v:
                continue
            avg = sum(v) / len(v)
            if k in pct_keys:
                detail = ", ".join(f"{x*100:.2f}%" for x in v)
                print(f'  {k}: avg={avg*100:.2f}%  [{detail}]')
            elif 'trades' in k:
                detail = ", ".join(f"{x:.0f}" for x in v)
                print(f'  {k}: avg={avg:.0f}  [{detail}]')
            elif 'hold' in k:
                detail = ", ".join(f"{x:.1f}" for x in v)
                print(f'  {k}: avg={avg:.1f}  [{detail}]')
            elif 'win' in k or 'loss' in k:
                detail = ", ".join(f"{x:.2f}" for x in v)
                print(f'  {k}: avg={avg:.2f}  [{detail}]')
            else:
                detail = ", ".join(f"{x:.3f}" for x in v)
                print(f'  {k}: avg={avg:.3f}  [{detail}]')
    print()

# Compute trades/pair for RL
print('=== RL Trades/Pair ===')
for rl_name, rl_dir in [('RL','resultadosRLfinal2'),('RL_Descend','resultadosRLfinalComDescend')]:
    for si, sp in enumerate(spreads):
        tpp_vals = []
        for t in tests:
            p = os.path.join(base, rl_dir, f'{t}_{sp}_wf', 'resultados.json')
            if not os.path.exists(p):
                continue
            with open(p) as f:
                d = json.load(f)
            total_trades = d['final_model']['total_trades_test']
            feat_dir = os.path.join(base, 'TodosComputedFeatures', t, 'test')
            prefix = sp + '__'
            n_pairs = len([f2 for f2 in os.listdir(feat_dir) if f2.endswith('.npy') and f2.startswith(prefix)])
            tpp_vals.append(total_trades / n_pairs)
        if tpp_vals:
            avg_tpp = sum(tpp_vals) / len(tpp_vals)
            print(f'{rl_name} {labels[si]}: avg T/P={avg_tpp:.2f}  [{", ".join(f"{x:.2f}" for x in tpp_vals)}]')

# End-of-period for RL
print()
print('=== RL End-of-Period % ===')
for rl_name, rl_dir in [('RL','resultadosRLfinal2'),('RL_Descend','resultadosRLfinalComDescend')]:
    for si, sp in enumerate(spreads):
        eod_pcts = []
        for t in tests:
            trades_path = os.path.join(base, rl_dir, f'{t}_{sp}_wf', 'trades_test.json')
            if not os.path.exists(trades_path):
                continue
            with open(trades_path) as f:
                trades = json.load(f)
            total = len(trades)
            if total == 0:
                continue
            eod = sum(1 for tr in trades if tr.get('forcado', False) and abs(tr.get('z_saida', 0)) < 3.9)
            eod_pcts.append(eod / total * 100)
        if eod_pcts:
            avg = sum(eod_pcts) / len(eod_pcts)
            print(f'{rl_name} {labels[si]}: avg EoP={avg:.1f}%  [{", ".join(f"{x:.1f}%" for x in eod_pcts)}]')
