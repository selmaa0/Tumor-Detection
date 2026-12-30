import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IMGS = ROOT / "data" / "processed" / "images"
MSKS = ROOT / "data" / "processed" / "masks"
SPLITS = ROOT / "results" / "splits" / "splits.csv"
OUT = ROOT / "data" / "yolo"
REPORT = ROOT / "results" / "reports" / "export_yolo_coupes.csv"

Z_MIN, Z_MAX = -3.0, 5.0   # bornes du z-score avant conversion en 8 bits
MIN_AREA = 20              # aire minimale d'un polygone (pixels)
EPS = 0.5                  # tolérance de simplification du contour (pixels)


def vers_uint8(z):
    x = np.clip(z.astype(np.float32), Z_MIN, Z_MAX)
    return ((x - Z_MIN) / (Z_MAX - Z_MIN) * 255).round().astype(np.uint8)


def polygones(masque):
    contours, _ = cv2.findContours(masque.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < MIN_AREA:
            continue
        c = cv2.approxPolyDP(c, EPS, True)
        if len(c) >= 3:
            polys.append(c.reshape(-1, 2))
    return polys


def ligne_yolo(poly, w, h):
    pts = poly.astype(float) / [w, h]
    return "0 " + " ".join(f"{v:.6f}" for v in pts.ravel())


def masque_depuis_lignes(lignes, w, h):
    """Relit les lignes texte et redessine le masque (pour la vérification)."""
    m = np.zeros((h, w), np.uint8)
    for l in lignes:
        v = np.array(l.split()[1:], dtype=float).reshape(-1, 2) * [w, h]
        cv2.fillPoly(m, [v.round().astype(np.int32)], 1)
    return m


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2 * (a & b).sum() / s


def main():
    splits = pd.read_csv(SPLITS).set_index("patient")["split"].to_dict()
    if OUT.exists():
        shutil.rmtree(OUT)                       
    for s in ("train", "val", "test"):
        (OUT / "images" / s).mkdir(parents=True)
        (OUT / "labels" / s).mkdir(parents=True)

    lignes = []
    for f in sorted(IMGS.glob("*.npy")):
        patient = f.stem
        split = splits[patient]
        z = np.load(f)
        msk = np.load(MSKS / f.name)
        n, h, w = msk.shape[0], msk.shape[1], msk.shape[2]
        for i in range(n):
            nom = f"{patient}_{i:03d}"
            polys = polygones(msk[i])
            txt = [ligne_yolo(p, w, h) for p in polys]

            if polys:
                statut = "exporte"
                d = dice(masque_depuis_lignes(txt, w, h).astype(bool), msk[i] > 0)
            else:
                statut = "sans_tumeur" if msk[i].sum() == 0 else "masque_trop_petit"
                d = np.nan

            # val et test : toutes les coupes ; train : comme avant
            if split != "train" or polys:
                cv2.imwrite(str(OUT / "images" / split / f"{nom}.png"), vers_uint8(z[i]))
                (OUT / "labels" / split / f"{nom}.txt").write_text(
                    "".join(t + "\n" for t in txt))

            lignes.append({"patient": patient, "split": split, "coupe": i,
                           "statut": statut, "n_polygones": len(polys),
                           "dice_aller_retour": round(float(d), 4)})
        print(f"{patient} ({split}) : {n} coupes")

    df = pd.DataFrame(lignes)
    REPORT.parent.mkdir(exist_ok=True)
    df.to_csv(REPORT, index=False)

    (OUT / "dataset.yaml").write_text(
        f"path: {OUT.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        f"test: images/test\nnames:\n  0: tumeur\n")

    exp = df[df["statut"] == "exporte"]
    print("\nStatuts par groupe :")
    print(pd.crosstab(df["split"], df["statut"]))
    print(f"\nDice aller-retour : moyenne {exp['dice_aller_retour'].mean():.4f}, "
          f"minimum {exp['dice_aller_retour'].min():.4f}")
    print("Les 5 pires :\n", exp.nsmallest(5, "dice_aller_retour")[["patient", "coupe", "dice_aller_retour"]])
    assert exp["dice_aller_retour"].mean() > 0.95, "polygones trop éloignés des masques"


if __name__ == "__main__":
    main()