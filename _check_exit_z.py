import numpy as np, json

BASE = "c:/Users/afons/PycharmProjects/pythonProject1/Tese/TodosComputedFeatures/Teste3/test"
prefix = "LogSpreadsTreinoUpdated__2021-12-01_EMR_GE"

npy = np.load(f"{BASE}/{prefix}.npy").astype(np.float32)
npy = np.delete(npy, [24, 25], axis=1)
z = npy[:, 0]
meta = json.load(open(f"{BASE}/{prefix}.json"))
dates = meta["dates"]

print("Steps around exit (step 59):")
for s in range(54, min(66, len(z))):
    print(f"  step {s:3d}  {dates[s]}  z={z[s]:+.4f}")
