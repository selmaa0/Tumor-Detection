
## Notes sur la conversion YOLO 
3929 coupes : 1368 exportées au format YOLO-seg (35 %), 2556 sans tumeur mises de côté (65 %), 5 écartées car trop petites. Conversion masque → polygone → masque vérifiée : Dice moyen de 0,996, minimum de 0,835.

Statuts par groupe :
| statut | exporte | masque_trop_petit | sans_tumeur |
| :--- | :---: | :---: | :---: |
| test | 215 | 0 | 385 |
| train | 918 | 4 | 1792 |
| val | 235 | 1 | 379 |

Dice aller-retour : moyenne 0.9958, minimum 0.8350
