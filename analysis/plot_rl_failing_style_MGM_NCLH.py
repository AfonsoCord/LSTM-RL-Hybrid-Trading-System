import numpy as np
import json
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

BASE = r"c:\Users\afons\PycharmProjects\pythonProject1\Tese\TodosComputedFeatures\Teste3\test"
OUT = r"c:\Users\afons\PycharmProjects\pythonProject1\Tese\imagens\rl_MGM_NCLH.png"

ENTRY_Z = 2.0
REINFORCE_Z = 3.0
STOPLOSS_Z = 4.0

PREFIX = "LogSpreadsTreinoUpdated__2023-09-01_MGM_NCLH"

# Trade do agente RL (ResultadosRLFixedSizing / Teste1_LogSpreadsTreinoUpdated_wf / fold_16)
ENTRY_STEP = 39   # 2024-09-16, z=-3.4064
EXIT_STEP = 54    # 2024-10-07, z=-1.4083
PNL = 812.3058
RET = 0.081231

with open(f"{BASE}/{PREFIX}.json") as f:
    meta = json.load(f)
dates = [datetime.strptime(d, "%Y-%m-%d") for d in meta["dates"]]
npy = np.load(f"{BASE}/{PREFIX}.npy").astype(np.float32)
z = npy[:, 0]

fig, ax = plt.subplots(figsize=(11, 6.5))

ax.axhline(STOPLOSS_Z, color="red", linestyle="--", linewidth=1.3, label="Stop-loss")
ax.axhline(-STOPLOSS_Z, color="red", linestyle="--", linewidth=1.3)
ax.axhline(REINFORCE_Z, color="orange", linestyle="--", linewidth=1.3, label="Reinforce threshold")
ax.axhline(-REINFORCE_Z, color="orange", linestyle="--", linewidth=1.3)
ax.axhline(ENTRY_Z, color="green", linestyle="--", linewidth=1.3, label="Entry threshold")
ax.axhline(-ENTRY_Z, color="green", linestyle="--", linewidth=1.3)
ax.axhline(0, color="lightgray", linestyle=":", linewidth=1.1, label="Mean")

ax.plot(dates, z, color="steelblue", linewidth=2.2, label="Spread", zorder=2)

ax.axvspan(dates[ENTRY_STEP], dates[EXIT_STEP], alpha=0.08, color="steelblue", zorder=1)

ax.scatter([dates[ENTRY_STEP]], [z[ENTRY_STEP]], color="black", s=140, marker="^",
           zorder=5, label="Entry")
ax.scatter([dates[EXIT_STEP]], [z[EXIT_STEP]], color="black", s=140, marker="X",
           zorder=5, label="Exit")

ax.set_ylabel("Spread", fontsize=12)
ax.set_ylim(-6.2, 6.2)
ax.legend(loc="upper left", fontsize=10, framealpha=0.9)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b '%y"))
fig.autofmt_xdate(rotation=30, ha="right")

plt.tight_layout()
plt.savefig(OUT, dpi=150, bbox_inches="tight")
plt.close()
print(f"Guardado em: {OUT}")
