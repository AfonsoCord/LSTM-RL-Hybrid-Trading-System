"""
Análise detalhada dos trades do benchmark:
  1. Quantas vezes reforçou (DOUBLE)
  2. Ganho médio e perda média em % de retorno
  3. Estatísticas de re-entrada por par
"""
import json, os
from collections import defaultdict

base = r'c:\Users\afons\PycharmProjects\pythonProject1\Tese'
tests = ['Teste1', 'Teste2', 'Teste3', 'Teste4']
spreads = [
    'LogSpreadsTreinoUpdated',
    'LogSpreadsWithoutHurstTreinoUpdated',
    'SpreadsTreinoUpdated',
    'SpreadsWithoutHurstUpdated',
]
labels = ['LogSpread+Hurst', 'LogSpread-Hurst', 'Spread+Hurst', 'Spread-Hurst']

for bm_name, bm_dir in [('FIXED', 'BenchmarkClassico'), ('LSTM', 'BenchmarkLSTMSizing')]:
    print(f'{"="*80}')
    print(f'  {bm_name}')
    print(f'{"="*80}')

    for si, sp in enumerate(spreads):
        total_trades = 0
        total_reinforced = 0
        total_normal = 0
        win_rets = []
        loss_rets = []
        all_rets = []

        # Re-entry: quantas vezes um par abre mais de 1 trade
        par_trade_counts = defaultdict(int)
        par_sequences = defaultdict(list)

        # Exit type breakdown
        exit_meanrev = 0
        exit_stoploss = 0
        exit_endofperiod = 0

        for t in tests:
            trades_path = os.path.join(base, bm_dir, t, f'{sp}_test_trades.json')
            with open(trades_path) as f:
                trades = json.load(f)

            for tr in trades:
                total_trades += 1
                ret = tr['ret_pct']
                par_key = f"{t}__{tr['par']}"
                par_trade_counts[par_key] += 1
                par_sequences[par_key].append(tr)

                if 'DOUBLE' in tr['tipo']:
                    total_reinforced += 1
                else:
                    total_normal += 1

                if ret is not None and ret == ret:  # skip NaN
                    all_rets.append(ret)
                    if ret > 0:
                        win_rets.append(ret)
                    elif ret < 0:
                        loss_rets.append(ret)

                if tr['forcado']:
                    if abs(tr['z_saida']) >= 3.9:
                        exit_stoploss += 1
                    else:
                        exit_endofperiod += 1
                else:
                    exit_meanrev += 1

        # Re-entry stats
        pars_with_trades = len(par_trade_counts)
        pars_1_trade = sum(1 for c in par_trade_counts.values() if c == 1)
        pars_2plus = sum(1 for c in par_trade_counts.values() if c >= 2)
        pars_5plus = sum(1 for c in par_trade_counts.values() if c >= 5)
        max_trades_par = max(par_trade_counts.values()) if par_trade_counts else 0
        avg_trades_active = total_trades / pars_with_trades if pars_with_trades > 0 else 0

        # Re-entry after stop-loss
        reentry_after_sl = 0
        reentry_after_meanrev = 0
        reentry_after_eop = 0
        for par_key, seq in par_sequences.items():
            sorted_seq = sorted(seq, key=lambda x: x['step_saida'])
            for i in range(1, len(sorted_seq)):
                prev = sorted_seq[i - 1]
                if prev['forcado']:
                    if abs(prev['z_saida']) >= 3.9:
                        reentry_after_sl += 1
                    else:
                        reentry_after_eop += 1
                else:
                    reentry_after_meanrev += 1

        avg_win_ret = sum(win_rets) / len(win_rets) * 100 if win_rets else 0
        avg_loss_ret = sum(loss_rets) / len(loss_rets) * 100 if loss_rets else 0
        median_ret = sorted(all_rets)[len(all_rets) // 2] * 100 if all_rets else 0

        print(f'\n--- {labels[si]} ---')
        print(f'  Total trades:        {total_trades:,}')
        print(f'  Normal entries:      {total_normal:,} ({total_normal/total_trades*100:.1f}%)')
        print(f'  Reinforced (DOUBLE): {total_reinforced:,} ({total_reinforced/total_trades*100:.1f}%)')
        print()
        print(f'  Avg win return:      +{avg_win_ret:.3f}%')
        print(f'  Avg loss return:     {avg_loss_ret:.3f}%')
        print(f'  Median return:       {median_ret:.3f}%')
        print()
        print(f'  Exit breakdown:')
        print(f'    Mean-reversion:    {exit_meanrev:,} ({exit_meanrev/total_trades*100:.1f}%)')
        print(f'    Stop-loss:         {exit_stoploss:,} ({exit_stoploss/total_trades*100:.1f}%)')
        print(f'    End-of-period:     {exit_endofperiod:,} ({exit_endofperiod/total_trades*100:.1f}%)')
        print()
        print(f'  Re-entry stats:')
        print(f'    Pairs with trades: {pars_with_trades:,}')
        print(f'    Pairs 1 trade:     {pars_1_trade:,} ({pars_1_trade/pars_with_trades*100:.1f}%)')
        print(f'    Pairs 2+ trades:   {pars_2plus:,} ({pars_2plus/pars_with_trades*100:.1f}%)')
        print(f'    Pairs 5+ trades:   {pars_5plus:,} ({pars_5plus/pars_with_trades*100:.1f}%)')
        print(f'    Max trades/par:    {max_trades_par}')
        print(f'    Avg trades/active: {avg_trades_active:.2f}')
        print()
        print(f'  Re-entry after:')
        print(f'    After mean-rev:    {reentry_after_meanrev:,}')
        print(f'    After stop-loss:   {reentry_after_sl:,}')
        print(f'    After end-of-per:  {reentry_after_eop:,}')
    print()
