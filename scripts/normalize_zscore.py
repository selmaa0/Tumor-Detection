#!/usr/bin/env python3
"""Normalisation z-score par patient et par canal."""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

MARGE = 8          # marge au-dessus du fond : médiane des coins + MARGE x MAD (valeur validée sur la figure)
MIN_FRAC = 0.02    # composants connectés < 2 % de l'image = bruit
COIN = 20          # taille des coins (pixels) utilisés pour estimer le fond
DTYPE = np.float32

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT_IMG = ROOT / "data" / "processed" / "images"
OUT_MSK = ROOT / "data" / "processed" / "masks"
STATS = ROOT / "results" / "reports" / "normalisation_stats.csv"


def index_coupe(f):
    """Numéro de coupe lu dans le nom de fichier (ordre anatomique)."""
    return int(re.search(r"_(\d+)(?:_mask)?\.tif$", f.name).group(1))


def charger_patient(p):
    images = sorted((f for f in p.glob("*.tif") if "_mask" not in f.name), key=index_coupe)
    vol = np.stack([np.array(Image.open(f)) for f in images]).astype(DTYPE)
    msk = np.stack([np.array(Image.open(f.with_name(f.stem + "_mask.tif"))) for f in images])
    return vol, (msk > 0).astype(np.uint8), [f.name for f in images]


def seuils_fond(vol):
    """Seuil par canal = médiane des coins + MARGE x MAD."""
    seuils = []
    for c in range(3):
        x = vol[..., c]
        coins = np.concatenate([
            x[:, :COIN, :COIN].ravel(), x[:, :COIN, -COIN:].ravel(),
            x[:, -COIN:, :COIN].ravel(), x[:, -COIN:, -COIN:].ravel(),
        ])
        med = np.median(coins)
        mad = np.median(np.abs(coins - med))
        seuils.append(med + MARGE * max(mad, 1.0))
    return np.array(seuils)


def masque_premier_plan(coupe, seuils):
    m = (coupe > seuils).any(axis=-1)
    m = ndi.binary_opening(m, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    tailles = ndi.sum(m, lab, range(1, n + 1))
    garder = [i + 1 for i, t in enumerate(tailles) if t >= MIN_FRAC * m.size]
    return ndi.binary_fill_holes(np.isin(lab, garder))


def normaliser(vol):
    seuils = seuils_fond(vol)
    fg = np.stack([masque_premier_plan(c, seuils) for c in vol])
    z = np.empty_like(vol)
    stats = []
    for c in range(3):
        pix = vol[..., c][fg]
        moy, std = pix.mean(), pix.std()
        if std < 1e-6:
            raise ValueError(f"écart-type nul sur le canal {c}")
        z[..., c] = (vol[..., c] - moy) / std
        stats.append((c, seuils[c], moy, std))
    # vérification : sur le premier plan, moyenne ~ 0 et écart-type ~ 1
    for c in range(3):
        pix = z[..., c][fg]
        assert abs(pix.mean()) < 1e-3 and abs(pix.std() - 1) < 1e-3, f"z-score incorrect, canal {c}"
    return z, stats, fg.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="recalculer même si le fichier existe")
    args = ap.parse_args()

    OUT_IMG.mkdir(parents=True, exist_ok=True)
    OUT_MSK.mkdir(parents=True, exist_ok=True)
    STATS.parent.mkdir(exist_ok=True)

    racine = next(RAW.rglob("kaggle_3m"))
    patients = sorted(p for p in racine.iterdir() if p.is_dir())
    lignes = []

    for i, p in enumerate(patients, 1):
        vol, msk, noms = charger_patient(p)
        z, stats, pct_fg = normaliser(vol)
        if args.force or not (OUT_IMG / f"{p.name}.npy").exists():
            np.save(OUT_IMG / f"{p.name}.npy", z.astype(DTYPE))
            np.save(OUT_MSK / f"{p.name}.npy", msk)
        for c, seuil, moy, std in stats:
            lignes.append({"patient": p.name, "n_coupes": len(vol), "canal": c,
                           "seuil_fond": round(float(seuil), 2), "moyenne": round(float(moy), 2),
                           "ecart_type": round(float(std), 2),
                           "pct_premier_plan": round(100 * float(pct_fg), 1)})
        print(f"[{i}/{len(patients)}] {p.name} : {len(vol)} coupes OK")

    pd.DataFrame(lignes).to_csv(STATS, index=False)
    print("Statistiques :", STATS)


if __name__ == "__main__":
    main()