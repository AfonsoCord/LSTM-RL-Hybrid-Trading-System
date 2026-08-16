import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
from pair_trading_env_teste3 import load_datasets_from_precomputed

spread_types = [
    "SpreadsWithoutHurstUpdated",
    "SpreadsTreinoUpdated",
    "LogSpreadsTreinoUpdated",
    "LogSpreadsWithoutHurstTreinoUpdated",
]

for teste_id in ["Teste3"]:
    features_dir = os.path.join("TodosComputedFeatures", teste_id)
    print(f"=== {teste_id} ===")
    for st in spread_types:
        try:
            train = load_datasets_from_precomputed(split="train", spread_type=st, features_dir=features_dir)
            val   = load_datasets_from_precomputed(split="val",   spread_type=st, features_dir=features_dir)
            test  = load_datasets_from_precomputed(split="test",  spread_type=st, features_dir=features_dir)
            total = len(train) + len(val) + len(test)
            print(f"  {st}:")
            print(f"    train={len(train)} | val={len(val)} | test={len(test)} | total={total}")
            print(f"    val coverage com 50 ep: {50/len(val)*100:.1f}% | com 200 ep: {200/len(val)*100:.1f}%")
        except Exception as e:
            print(f"  {st}: ERRO - {e}")
    print()
