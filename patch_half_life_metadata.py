"""
Adiciona o campo half_life aos metadados já precomputados,
lendo-o dos JSONs de calibração originais.

Não reprocessa features — apenas actualiza os .json existentes.

Uso:
  python patch_half_life_metadata.py
  python patch_half_life_metadata.py --teste-id Teste3 --split test
  python patch_half_life_metadata.py --features-dir TodosComputedFeatures/Teste3
"""

import os
import json
import re
import argparse
from tqdm import tqdm

SPREADS_BASE  = "Spreads"
FEATURES_BASE = "TodosComputedFeatures"

SPREAD_TO_JSON_DIR = {
    "SpreadsTreinoUpdated":                "SpreadsTreinoUpdatedJson",
    "SpreadsWithoutHurstUpdated":          "SpreadsWithoutHurstUpdatedJson",
    "LogSpreadsTreinoUpdated":             "LogSpreadsTreinoUpdatedJson",
    "LogSpreadsWithoutHurstTreinoUpdated": "LogSpreadsWithoutHurstTreinoUpdatedJson",
}

_RE = re.compile(r"^(.+?)__(\d{4}-\d{2}-\d{2})_([^_]+)_(.+)$")


def _parse_stem(stem: str):
    m = _RE.match(stem)
    if not m:
        return None, None, None, None
    return m.group(1), m.group(2), m.group(3), m.group(4)


def patch_dir(split_dir: str):
    json_files = [f for f in os.listdir(split_dir) if f.endswith(".json")]
    updated = skipped = missing = 0

    for fname in tqdm(json_files, desc=split_dir, leave=False):
        stem = fname[:-5]
        spread_type, date_str, t1, t2 = _parse_stem(stem)
        if spread_type is None:
            skipped += 1
            continue

        meta_path = os.path.join(split_dir, fname)
        with open(meta_path) as f:
            meta = json.load(f)

        if "half_life" in meta:
            skipped += 1
            continue

        json_subdir = SPREAD_TO_JSON_DIR.get(spread_type)
        if json_subdir is None:
            skipped += 1
            continue

        cal_path = os.path.join(SPREADS_BASE, json_subdir, f"{date_str}_{t1}_{t2}.json")
        if not os.path.exists(cal_path):
            missing += 1
            continue

        with open(cal_path) as f:
            cal = json.load(f)

        hl = cal.get("half_life")
        if hl is None:
            missing += 1
            continue

        meta["half_life"] = int(hl)
        with open(meta_path, "w") as f:
            json.dump(meta, f)
        updated += 1

    return updated, skipped, missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teste-id",     default=None,
                        help="Teste ID (Teste1/2/3/4). Omitir = todos")
    parser.add_argument("--split",        default=None,
                        help="Split (train/val/test). Omitir = todos")
    parser.add_argument("--features-dir", default=None,
                        help="Directório de features. Substitui --teste-id")
    args = parser.parse_args()

    if args.features_dir:
        base_dirs = [args.features_dir]
    else:
        testes = [args.teste_id] if args.teste_id else ["Teste1", "Teste2", "Teste3", "Teste4"]
        base_dirs = [os.path.join(FEATURES_BASE, t) for t in testes]

    splits = [args.split] if args.split else ["train", "val", "test"]

    total_updated = total_skipped = total_missing = 0
    for base in base_dirs:
        for sp in splits:
            split_dir = os.path.join(base, sp)
            if not os.path.exists(split_dir):
                continue
            u, s, m = patch_dir(split_dir)
            print(f"  {split_dir}: {u} actualizados, {s} já tinham / sem match, {m} JSON cal. em falta")
            total_updated += u
            total_skipped += s
            total_missing += m

    print(f"\nTotal: {total_updated} actualizados | {total_skipped} ignorados | {total_missing} em falta")


if __name__ == "__main__":
    main()
