from pathlib import Path
import csv
import pytest

OUT = Path(__file__).resolve().parents[2] / "data" / "yolo"
pytestmark = pytest.mark.skipif(not OUT.exists(), reason="lance d'abord scripts/to_yolo.py")

def test_chaque_image_a_son_label():
    for img in (OUT / "images").rglob("*.png"):
        assert (OUT / "labels" / img.parent.name / f"{img.stem}.txt").exists(), img.name

def test_format_des_labels():
    rapport = Path(__file__).resolve().parents[2] / "results" / "reports" / "export_yolo_coupes.csv"
    with rapport.open(encoding="utf-8-sig", newline="") as fichier:
        statuts = {
            f"{ligne['patient']}_{int(ligne['coupe']):03d}": ligne["statut"]
            for ligne in csv.DictReader(fichier)
        }
    for lab in (OUT / "labels").rglob("*.txt"):
        lignes = lab.read_text().splitlines()
        if not lignes:
            assert statuts.get(lab.stem) in {"sans_tumeur", "masque_trop_petit"}, lab.name
            continue
        assert statuts.get(lab.stem) == "exporte", lab.name
        for l in lignes:
            v = l.split()
            assert v[0] == "0"
            coords = list(map(float, v[1:]))
            assert len(coords) >= 6 and len(coords) % 2 == 0
            assert all(0.0 <= c <= 1.0 for c in coords)

def test_aucun_patient_dans_deux_groupes():
    groupes = {}
    for img in (OUT / "images").rglob("*.png"):
        patient = img.stem.rsplit("_", 1)[0]
        groupes.setdefault(patient, set()).add(img.parent.name)
    assert all(len(g) == 1 for g in groupes.values())
