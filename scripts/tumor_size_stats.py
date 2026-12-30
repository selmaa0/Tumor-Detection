import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
MSKS = ROOT / "data" / "processed" / "masks"
SPLITS = ROOT / "results" / "splits" / "splits.csv"
REPORTS = ROOT / "results" / "reports"
FIGS = REPORTS / "figures"
STRUCT = np.ones((3, 3), dtype=int)     


def lesions_du_patient(patient, split):
    msk = np.load(MSKS / f"{patient}.npy")
    lignes = []
    for i in range(len(msk)):
        lab, n = ndi.label(msk[i], structure=STRUCT)
        if n == 0:
            continue
        aires = ndi.sum(msk[i], lab, range(1, n + 1))
        for k, a in enumerate(aires, 1):
            lignes.append({"patient": patient, "split": split, "coupe": i,
                           "lesion": k, "aire_px": int(a)})
    return lignes


def main():
    splits = pd.read_csv(SPLITS).set_index("patient")["split"].to_dict()
    lignes = []
    for f in sorted(MSKS.glob("*.npy")):
        lignes += lesions_du_patient(f.stem, splits[f.stem])
    df = pd.DataFrame(lignes)

    # Seuils : terciles calculés sur le TRAIN uniquement
    train = df.loc[df["split"] == "train", "aire_px"]
    s1, s2 = np.percentile(train, [100 / 3, 200 / 3])
    df["classe"] = np.where(df["aire_px"] <= s1, "petite",
                    np.where(df["aire_px"] <= s2, "moyenne", "grande"))

    REPORTS.mkdir(exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORTS / "tumeurs_lesions.csv", index=False)
    (REPORTS / "seuils_taille.json").write_text(json.dumps(
        {"seuil_petite_moyenne_px": float(s1), "seuil_moyenne_grande_px": float(s2),
         "calcule_sur": "train", "unite": "pixels (256x256)", "connectivite": 8}, indent=2))

    print("Seuils (pixels) :", round(s1, 1), "/", round(s2, 1))
    print("\nAire par lésion (pixels), par groupe :")
    print(df.groupby("split")["aire_px"].describe().round(1))
    print("\nNombre de lésions par groupe et par classe :")
    tab = pd.crosstab(df["split"], df["classe"])[["petite", "moyenne", "grande"]]
    print(tab)
    print("\nLésions par coupe avec tumeur (nombre de coupes) :")
    print(df.groupby(["split", "coupe", "patient"]).size().groupby("split")
          .value_counts().unstack(fill_value=0))
    print("\nLésions de moins de 20 px (exclues de l'export YOLO) :",
          int((df["aire_px"] < 20).sum()))

    # Figure 1 : distribution des aires (échelle logarithmique)
    plt.figure(figsize=(7, 4))
    bins = np.logspace(0, np.log10(df["aire_px"].max()), 40)
    plt.hist(df["aire_px"], bins=bins, color="steelblue")
    plt.xscale("log")
    for s in (s1, s2):
        plt.axvline(s, color="red", linestyle="--")
    plt.xlabel("aire de la lésion (pixels, échelle log)")
    plt.ylabel("nombre de lésions")
    plt.title("Distribution des tailles de tumeurs (seuils du train en rouge)")
    plt.tight_layout()
    plt.savefig(FIGS / "taille_tumeurs_hist.png", dpi=150)
    plt.close()

    # Figure 2 : part de chaque classe par groupe
    (tab.div(tab.sum(axis=1), axis=0) * 100).plot(kind="bar", stacked=True, figsize=(6, 4))
    plt.ylabel("% des lésions")
    plt.xticks(rotation=0)
    plt.title("Répartition des classes de taille par groupe")
    plt.tight_layout()
    plt.savefig(FIGS / "taille_classes_par_groupe.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()