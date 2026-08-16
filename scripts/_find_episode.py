import json, os

BASE = "c:/Users/afons/PycharmProjects/pythonProject1/Tese/TodosComputedFeatures/Teste3/test"

targets = {
    "BIIB_IQV": {"entry_date": "2019-03-12", "exit_date": "2019-03-21", "entry_step": None, "exit_step": None},
    "EMR_GE":   {"entry_date": "2022-12-15", "exit_date": "2023-01-17", "entry_step": None, "exit_step": None},
}

for pair, info in targets.items():
    files = [f for f in os.listdir(BASE) if f.startswith("LogSpreadsTreinoUpdated__") and pair in f and f.endswith(".json")]
    for fname in sorted(files):
        meta = json.load(open(os.path.join(BASE, fname)))
        dates = meta["dates"]
        if info["entry_date"] in dates and info["exit_date"] in dates:
            entry_idx = dates.index(info["entry_date"])
            exit_idx = dates.index(info["exit_date"])
            print(f"{pair}: FILE={fname}  dates={len(dates)}  "
                  f"first={dates[0]}  last={dates[-1]}  "
                  f"entry_step={entry_idx}  exit_step={exit_idx}")
