# Post-traitement de la segmentation de tumeurs cérébrales sur IRM

Projet « Analyse et restitution » (Sujet 1). Aide à la décision, jamais un outil de diagnostic.

## Problématique
Quel post-traitement améliore la segmentation des tumeurs sur IRM
(Dice, IoU, HD95) sans faire disparaître de petites tumeurs réelles ?

## Niveau choisi
Allégé : YOLO-seg. 

## Répartition des rôles
- Membre A (Modèles et données) : NOM
- Membre B (Post-traitement et évaluation) : NOM

## Installation
Installation des bibliothèques nécessaires : 
pip install -r requirements.txt

Installation des données du dataset : 
python scripts/download.py

Normalisation z-score ; 
python scripts/normalize_zscore.py

## Données
Jeu de données : Brain MRI Segmentation (Kaggle, LGG). Non inclus dans le dépôt.
Script de téléchargement : scripts/download.py 

## Reproduire les résultats
(à compléter)