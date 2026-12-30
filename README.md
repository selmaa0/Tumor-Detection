# Post-traitement de la segmentation de tumeurs cérébrales sur IRM

Projet « Analyse et restitution » (Sujet 1). Aide à la décision, non un outil de diagnostic.

## Problématique
Quel post-traitement améliore la segmentation des tumeurs sur IRM
(Dice, IoU, HD95) sans faire disparaître de petites tumeurs réelles ?

## Niveau choisi
Allégé : YOLO-seg. 

## Répartition des rôles
- Membre A (Modèles et données) : RAKOTOMANGA Antsa
- Membre B (Entrainement, post-traitement et évaluation) : MAHIDAT Salma

## Installation
### 1 - Clôner le projet 
```bash 
git clone https://github.com/selmaa0/Tumor-Detection.git
cd Tumor-Detection
```
Ou via SSH 
```bash
git clone git@github.com:selmaa0/Tumor-Detection.git
```

### 2 - Créer un environnement virtuel et installer les dépendances
- Sur macOS/Linux
```bash 
python -m venv .venv
source .venv/bin/activate
```
- Sur Windows 
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
```
Installer les bibliothèques nécessaires
```bash
pip install -r requirements.txt
```

### 3 - Installation des données du dataset : 
```bash
python scripts/download.py
```

## Données
Jeu de données : Brain MRI Segmentation (Kaggle, LGG). Non inclus dans le dépôt.
`Script de téléchargement à lancer :` 
```bash
python scripts/download.py 
```

## Reproduire les résultats
Exécutez les scripts dans l'ordre depuis la racine du projet : 

```bash
### 1. Découpage par patient (70/15/15, seed=42) et vérification anti-fuite
python scripts/make_splits.py
```
Exploration avant normalisation : 

* notebooks/01_controle_visuel.ipynb : contrôle visuel initial des coupes et des masques.

* notebooks/02_exploration_intensites.ipynb : vérification des intensités et du fond noir avant la normalisation z-score.

### 2. Normalisation z-score par volume (par patient et par canal)
```bash
python scripts/normalize_zscore.py
```

### 3. Conversion des masques au format polygones YOLO
```bash
python scripts/to_yolo.py
```

Contrôle après conversion :

* notebooks/03_verification_visuelle_yolo.ipynb : contrôle visuel des polygones YOLO superposés aux IRM.

### 4. Générer des rapports statistiques sur les tumeurs 
```bash
python scripts/tumor_size_stats.py
```
## Fichiers générés

| Étape / Script | Emplacement | Contenu |
| :--- | :--- | :--- |
| `scripts/download.py` | `data/raw/` *(non versionné)* | Images IRM et masques bruts Kaggle LGG |
| `scripts/make_splits.py` | `results/splits/splits.csv` | Répartition des patients (`train` / `val` / `test`) |
| `notebooks/01_controle_visuel.ipynb` | `results/reports/figures/controle_20_coupes.png` | Grille de contrôle visuel sur 20 coupes |
| `scripts/normalize_zscore.py` | `data/processed/` *(non versionné)* | Images normalisées (z-score par patient et par canal) |
| `scripts/normalize_zscore.py` | `results/reports/normalisation_stats.csv` | Statistiques de normalisation (moyenne, écart-type par patient/canal) |
| `scripts/to_yolo.py` | `data/yolo/` *(non versionné)* | Images PNG et labels polygones (`.txt`) au format YOLO |
| `scripts/to_yolo.py` | `results/reports/export_yolo_coupes.csv` | Bilan de l'export par groupe (`exporte`, `masque_trop_petit`, `sans_tumeur`) |
| `scripts/tumor_size_stats.py` | `results/reports/tumeurs_lesions.csv` | Liste et surface de chaque lésion |
| `scripts/tumor_size_stats.py` | `results/reports/seuils_taille.json` | Seuils de classification des tailles (petites, moyennes, grandes) |
| `scripts/tumor_size_stats.py` | `results/reports/figures/taille_tumeurs_hist.png` | Histogramme de la distribution des tailles de tumeurs |
| `scripts/tumor_size_stats.py` | `results/reports/figures/taille_classes_par_groupe.png` | Répartition des classes de taille par groupe (`train` / `val` / `test`) |
```[cite: 3, 4]