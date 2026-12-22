from pathlib import Path
import pandas as pd

SPLITS = Path(__file__).resolve().parents[2] / "results" / "splits" / "splits.csv"

def charger():
    return pd.read_csv(SPLITS)

def test_aucun_patient_dans_deux_groupes():
    df = charger()
    nb_groupes = df.groupby("patient")["split"].nunique()
    assert (nb_groupes == 1).all(), f"Patients dans plusieurs groupes : {list(nb_groupes[nb_groupes > 1].index)}"

def test_pas_de_doublon():
    df = charger()
    assert not df["patient"].duplicated().any()

def test_trois_groupes_non_vides():
    df = charger()
    assert set(df["split"]) == {"train", "val", "test"}

def test_proportions_proches():
    df = charger()
    parts = df["split"].value_counts(normalize=True)
    assert abs(parts["train"] - 0.70) < 0.05
    assert abs(parts["val"] - 0.15) < 0.05
    assert abs(parts["test"] - 0.15) < 0.05