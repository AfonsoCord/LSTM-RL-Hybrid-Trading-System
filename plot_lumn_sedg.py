import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from datetime import datetime

base = r'c:\Users\afons\PycharmProjects\pythonProject1\Tese'
feat_dir = os.path.join(base, 'TodosComputedFeatures', 'Teste3', 'test')

# Load data
jf = 'SpreadsWithoutHurstUpdated__2022-11-01_LUMN_SEDG.json'
with open(os.path.join(feat_dir, jf)) as f:
    meta = json.load(f)
npy_path = os.path.join(feat_dir, jf.replace('.json', '.npy'))
static = np.load(npy_path).astype(np.float32)
static = np.delete(static, [24, 25], axis=1)
z_scores = static[:, 0]
dates_str = meta['dates']
dates = [datetime.strptime(d, '%Y-%m-%d') for d in dates_str]
p1 = np.array(meta['prices']['Close_LUMN'])
p2 = np.array(meta['prices']['Close_SEDG'])

# Load trades
trades_path = os.path.join(base, 'BenchmarkClassico', 'Teste3',
                           'SpreadsWithoutHurstUpdated_test_trades.json')
with open(trades_path) as f:
    all_trades = json.load(f)
pair_trades = sorted(
    [t for t in all_trades if t['par'] == 'LUMN_SEDG'
     and dates_str[0] <= t['data_entrada'] <= dates_str[-1]],
    key=lambda x: (x['data_entrada'], x['data_saida'])
)

# Deduplicate overlapping blocks
seen = set()
unique_trades = []
for t in pair_trades:
    key = (t['data_entrada'], t['data_saida'], t['tipo'], round(t['pnl'], 2))
    if key not in seen:
        seen.add(key)
        unique_trades.append(t)
pair_trades = unique_trades

# Build equity curve
INITIAL = 10000.0
eq_x, eq_y = [], []
cumsum = INITIAL
for t in pair_trades:
    d_exit = datetime.strptime(t['data_saida'], '%Y-%m-%d')
    cumsum += t['pnl']
    eq_x.append(d_exit)
    eq_y.append(cumsum)
if pair_trades:
    first_entry = datetime.strptime(pair_trades[0]['data_entrada'], '%Y-%m-%d')
    eq_x.insert(0, first_entry)
    eq_y.insert(0, INITIAL)

# Zoom window
start = datetime(2024, 7, 14)
end = datetime(2024, 8, 14)

mask = [(start <= d <= end) for d in dates]
d_z = [d for d, m in zip(dates, mask) if m]
p1_z = [v for v, m in zip(p1, mask) if m]
p2_z = [v for v, m in zip(p2, mask) if m]
z_z = [v for v, m in zip(z_scores, mask) if m]

# ── Figure ──
fig, axes = plt.subplots(3, 1, figsize=(14, 13),
                         gridspec_kw={'height_ratios': [1, 1.2, 1]})

# ══ Panel 1: Stock Prices ══
ax1 = axes[0]
ax1t = ax1.twinx()
ln1 = ax1.plot(d_z, p1_z, 'r-o', lw=2, ms=5, label='LUMN')
ln2 = ax1t.plot(d_z, p2_z, 'b-s', lw=2, ms=5, label='SEDG')
ax1.set_ylabel('LUMN Price ($)', fontsize=12)
ax1t.set_ylabel('SEDG Price ($)', fontsize=12)
ax1.tick_params(axis='y', labelcolor='black')
ax1t.tick_params(axis='y', labelcolor='black')
lns = ln1 + ln2
ax1.legend(lns, [l.get_label() for l in lns], loc='upper left', fontsize=11)
ax1.set_title('(a) Stock Prices', fontweight='bold', fontsize=13)
ax1.grid(alpha=0.3)
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))

# ══ Panel 2: Z-Score ══
ax2 = axes[1]
ax2.plot(d_z, z_z, 'k-o', lw=1.8, ms=4, zorder=2)

# Thresholds
ax2.axhline(2.0, color='green', ls='--', alpha=0.8, lw=1.5)
ax2.axhline(3.0, color='orange', ls='--', alpha=0.8, lw=1.5)
ax2.axhline(4.0, color='red', ls='--', alpha=0.8, lw=1.5)
ax2.axhline(0.0, color='gray', ls='-', alpha=0.3, lw=1)

# Shade zones
ax2.axhspan(0, 2.0, alpha=0.04, color='green')
ax2.axhspan(2.0, 3.0, alpha=0.08, color='green')
ax2.axhspan(3.0, 4.0, alpha=0.08, color='orange')
zmax = max(z_z) * 1.08
ax2.axhspan(4.0, zmax, alpha=0.08, color='red')

# Trade markers
for t in pair_trades:
    d_entry = datetime.strptime(t['data_entrada'], '%Y-%m-%d')
    d_exit = datetime.strptime(t['data_saida'], '%Y-%m-%d')

    if start <= d_entry <= end:
        if 'DOUBLE' in t['tipo']:
            ax2.scatter(d_entry, t['z_entrada'], marker='^', color='orange',
                        s=150, zorder=5, edgecolors='black', linewidths=0.8)
        else:
            ax2.scatter(d_entry, t['z_entrada'], marker='o', color='limegreen',
                        s=100, zorder=5, edgecolors='black', linewidths=0.8)

    if start <= d_exit <= end and t['forcado']:
        ax2.scatter(d_exit, t['z_saida'], marker='X', color='red',
                    s=120, zorder=5, edgecolors='darkred', linewidths=0.8)

legend2 = [
    Line2D([0], [0], color='k', marker='o', lw=1.8, ms=4, label='Z-Score'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='limegreen',
           ms=10, markeredgecolor='black', label='Entry Signal'),
    Line2D([0], [0], marker='^', color='w', markerfacecolor='orange',
           ms=11, markeredgecolor='black', label='Reinforcement Signal'),
    Line2D([0], [0], marker='X', color='red', ms=10, markeredgecolor='darkred',
           linestyle='None', label='Forced Exit (Stop-Loss)'),
    mpatches.Patch(facecolor='green', alpha=0.15, label='Entry Zone (|z| >= 2)'),
    mpatches.Patch(facecolor='orange', alpha=0.15, label='Reinforce Zone (|z| >= 3)'),
    mpatches.Patch(facecolor='red', alpha=0.15, label='Stop-Loss Zone (|z| >= 4)'),
]
ax2.legend(handles=legend2, loc='upper left', fontsize=9, ncol=2)
ax2.set_ylabel('Z-Score', fontsize=12)
ax2.set_title('(b) Spread Z-Score with Trading Signals', fontweight='bold', fontsize=13)
ax2.grid(alpha=0.3)
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))

# ══ Panel 3: Equity Curve ══
ax3 = axes[2]
mask_eq = [(start <= d <= end) for d in eq_x]
eq_xz = [d for d, m in zip(eq_x, mask_eq) if m]
eq_yz = [v for v, m in zip(eq_y, mask_eq) if m]

ax3.plot(eq_xz, eq_yz, 'k-o', lw=2, ms=5)
ax3.axhline(0, color='red', ls='-', alpha=0.6, lw=1.5)
ax3.axhline(INITIAL, color='green', ls='--', alpha=0.6, lw=1.5)
ax3.fill_between(eq_xz, eq_yz, 0,
                 where=[v < 0 for v in eq_yz], alpha=0.15, color='red')


legend3 = [
    Line2D([0], [0], color='k', marker='o', lw=2, ms=5, label='Equity'),
    Line2D([0], [0], color='green', ls='--', lw=1.5, label='Initial Capital ($10,000)'),
    Line2D([0], [0], color='red', ls='-', lw=1.5, label='Balance = $0'),
    mpatches.Patch(facecolor='red', alpha=0.15, label='Negative Balance (MDD > 100%)'),
]
ax3.legend(handles=legend3, loc='upper right', fontsize=9)
ax3.set_ylabel('Equity ($)', fontsize=12)
ax3.set_title('(c) Pair Equity Curve', fontweight='bold', fontsize=13)
ax3.grid(alpha=0.3)
ax3.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))

plt.tight_layout()
out = os.path.join(base, 'LUMN_SEDG_benchmark_analysis.png')
plt.savefig(out, dpi=200, bbox_inches='tight')
print(f'Saved: {out}')
plt.close()
