import os
import json
import glob

root = "TodosComputedFeatures"
files = glob.glob(os.path.join(root, "**", "*.json"), recursive=True)
updated = skipped = errors = 0

for path in files:
    try:
        with open(path, encoding="utf-8") as f:
            content = f.read().strip()
        if not content:
            errors += 1
            continue
        meta = json.loads(content)
    except Exception as e:
        errors += 1
        continue

    if "hedge_ratio" in meta:
        skipped += 1
        continue

    t1 = meta.get("ticker1")
    t2 = meta.get("ticker2")
    prices = meta.get("prices", {})
    p1 = prices.get(f"Close_{t1}", [])
    p2 = prices.get(f"Close_{t2}", [])

    if not p1 or not p2 or p2[0] == 0:
        skipped += 1
        continue

    meta["hedge_ratio"] = p1[0] / p2[0]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    updated += 1

print(f"Actualizados: {updated} | Ja tinham: {skipped} | Erros/vazios: {errors}")
