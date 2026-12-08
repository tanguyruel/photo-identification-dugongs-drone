# Lancer une vidéo, commande par commande

À taper dans un terminal de JupyterLab sur Marbec-GPU, dans l'ordre. Aux étapes ✋, c'est vous qui décidez.

## Préparer

Se placer dans le dossier de travail :
```bash
cd /marbec-data/megafauna-deep/truel/indonesia
```
Prendre la dernière version du code sur GitHub :
```bash
git -C code pull --ff-only
```
Donner un nom à la vidéo (numéro et vol) et son chemin. Ces deux lignes sont à refaire dans chaque nouveau terminal :
```bash
NOM=DJI_0042_M171
VIDEO=/chemin/vers/DJI_0042.MP4
```
Ajouter la vidéo au tableau, une seule fois même si on relance la commande :
```bash
grep -q "^$NOM," photo_id/videos_a_traiter.csv || echo "$NOM,$VIDEO,," >> photo_id/videos_a_traiter.csv
```

## FLAIR : trouver et suivre les animaux

Demander la suite (rien n'est lancé) :
```bash
python3 code/main.py
```
Copier et lancer la ligne `sbatch` affichée sous votre vidéo : FLAIR cherche les animaux et écrit un PDF des pistes.

Suivre le calcul, jusqu'à `=== FIN NORMALE` (`Ctrl+C` pour sortir) :
```bash
tail -f photo_id/*/*/$NOM/1_flair_output/*etape1*.log
```
✋ **Choisir les pistes.** `python3 code/main.py` donne le chemin du PDF. Dans `photo_id/videos_a_traiter.csv` (clic droit, *Open With*, *Editor*), écrire dans la case `pistes` les numéros des bonnes pistes (`1 3`), ou `aucun`. Enregistrer.

`python3 code/main.py`, puis lancer le `sbatch` affiché : il fabrique la vidéo de tracking.
```bash
tail -f photo_id/*/*/$NOM/1_flair_output/*etape2*.log
```

## Vérifier le tracking

✋ **Regarder la vidéo**, dans un carnet *Python 3* ouvert dans `indonesia` (remplacer le nom) :
```python
import sys; sys.path.insert(0, "code/outils")
from visionner_videos import grille
grille(["DJI_0042_M171"])
```
✋ **Donner le verdict.** `python3 code/main.py` affiche la ligne à recopier dans la case `verdict` : `valide …` si le tracking est bon, `annoter …` avec les images à reprendre sinon.

`python3 code/main.py`, puis lancer la commande `bash` affichée.
- Après `valide` : la vidéo est validée et **les images extraites sont effacées**.
- Après `annoter` : un carnet est créé (voir ci-dessous).

### Si on doit cliquer l'animal (`aucun` ou `annoter`)

`main.py` donne le chemin du carnet. Exécuter la 1re cellule, cliquer chaque animal sur chaque image (le même `ind_` pour le même animal), puis exécuter la 2e cellule, qui enregistre. `python3 code/main.py` donne ensuite le `sbatch` qui refait le tracking.

## Choisir les images et comparer

`python3 code/main.py`, puis lancer la commande sous `SCORE :`. Elle garde les 10 % meilleures images de chaque piste.

`python3 code/main.py`, puis lancer la commande sous `SIFT :`. Elle compare les animaux **entre les vidéos du tableau** et écrit les meilleures paires.

Si `main.py` affiche `ATTENTE`, un calcul est en cours (`squeue -u $USER`). S'il affiche `PROBLÈME`, lire le journal qu'il indique.

Pour comprendre chaque étape : [le README](../README.md#utiliser).
