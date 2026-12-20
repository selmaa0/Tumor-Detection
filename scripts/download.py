#!/usr/bin/env python3
"""Télécharge le dataset LGG MRI Segmentation (Kaggle) dans data/raw.
Usage : python scripts/download.py
"""
from pathlib import Path
import kagglehub

HANDLE = "mateuszbuda/lgg-mri-segmentation"
#VERSION = 2          
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw"

def main():
    DEST.mkdir(parents=True, exist_ok=True)
    path = kagglehub.dataset_download(
        f"{HANDLE}",
        output_dir=str(DEST),
    )
    print("Données disponibles dans :", path)

if __name__ == "__main__":
    main()