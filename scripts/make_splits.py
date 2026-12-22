"""Découpage 70/15/15 par patient. Usage : python scripts/make_splits.py"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
RATIOS = (0.70, 0.15, 0.15)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "splits" / "splits.csv"

def main():
    racine = next(RAW.rglob("kaggle_3m"))
    patients = sorted(p.name for p in racine.iterdir() if p.is_dir())

    rng = np.random.default_rng(SEED)
    rng.shuffle(patients)

    n = len(patients)
    n_train = round(RATIOS[0] * n)
    n_val = round(RATIOS[1] * n)

    groupes = {
        "train": patients[:n_train],
        "val": patients[n_train:n_train + n_val],
        "test": patients[n_train + n_val:],
    }

    lignes = [{"patient": p, "split": s} for s, ps in groupes.items() for p in ps]
    OUT.parent.mkdir(exist_ok=True)
    pd.DataFrame(lignes).sort_values(["split", "patient"]).to_csv(OUT, index=False)
    print({s: len(ps) for s, ps in groupes.items()}, "->", OUT)

if __name__ == "__main__":
    main()