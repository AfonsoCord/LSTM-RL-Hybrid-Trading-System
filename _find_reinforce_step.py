import json, numpy as np

BASE = "c:/Users/afons/PycharmProjects/pythonProject1/Tese/TodosComputedFeatures/Teste3/test"
SEQ_LEN = 30
ENTRY_Z = 2.0
REINFORCE_Z = 3.0

pairs = [
    ("LogSpreadsTreinoUpdated__2018-02-01_BIIB_IQV", 55, 62, "SHORT2_LONG1"),
    ("LogSpreadsTreinoUpdated__2021-12-01_EMR_GE", 39, 59, "SHORT1_LONG2"),
]

for prefix, entry_step, exit_step, direction in pairs:
    npy = np.load(f"{BASE}/{prefix}.npy").astype(np.float32)
    npy = np.delete(npy, [24, 25], axis=1)
    npy = np.nan_to_num(npy, nan=0.0, posinf=0.0, neginf=0.0)
    z = npy[:, 0]
    meta = json.load(open(f"{BASE}/{prefix}.json"))
    dates = meta["dates"]

    # Find the initial entry (when |z| crosses 2.0)
    # For SHORT2_LONG1 (BIIB_IQV): z < -2.0
    # For SHORT1_LONG2 (EMR_GE): z > 2.0
    print(f"\n{prefix}")
    print(f"  Trade entry step={entry_step} ({dates[entry_step]}), exit step={exit_step} ({dates[exit_step]})")
    print(f"  z at entry: {z[entry_step]:.4f}, z at exit: {z[exit_step]:.4f}")

    # Find original entry and reinforce step
    if direction == "SHORT2_LONG1":
        # Look backwards from entry_step for when z first crossed -2.0
        for s in range(SEQ_LEN, entry_step + 1):
            if z[s] <= -ENTRY_Z and z[s-1] > -ENTRY_Z:
                print(f"  Original ENTRY at step {s} ({dates[s]}), z={z[s]:.4f}")
        for s in range(SEQ_LEN, exit_step + 1):
            if z[s] <= -REINFORCE_Z and z[s-1] > -REINFORCE_Z:
                print(f"  REINFORCE at step {s} ({dates[s]}), z={z[s]:.4f}")
    else:
        for s in range(SEQ_LEN, entry_step + 1):
            if z[s] >= ENTRY_Z and z[s-1] < ENTRY_Z:
                print(f"  Original ENTRY at step {s} ({dates[s]}), z={z[s]:.4f}")
        for s in range(SEQ_LEN, exit_step + 1):
            if z[s] >= REINFORCE_Z and z[s-1] < REINFORCE_Z:
                print(f"  REINFORCE at step {s} ({dates[s]}), z={z[s]:.4f}")
