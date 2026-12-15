# Lancer une vidéo, pas à pas

Une commande revient tout le temps : `python3 code/main.py`. **Elle ne lance rien.** Elle regarde où en est chaque vidéo et affiche ce qu'il faut faire. On recommence donc toujours la même boucle :

> `python3 code/main.py` → lire la ligne sous sa vidéo → faire ce qu'elle dit → recommencer

| Étape | Qui travaille | Ce que ça produit |
|---|---|---|
| 1. Chercher les animaux | le GPU | un PDF des pistes |
| 2. Choisir les pistes | **vous** | une case remplie |
| 3. Suivre les animaux choisis | le GPU | une vidéo de tracking |
| 4. Vérifier le tracking | **vous** | une case remplie |
| 5. Valider | une commande | la vidéo validée |
| 6. Choisir les meilleures images | le serveur | le top 10 % de chaque piste |
| 7. Comparer | le serveur | les paires d'animaux qui se ressemblent |

Les exemples ci-dessous prennent la vidéo `DJI_0042`, filmée le 20260508, et les pistes 1 et 3. Dans les affichages, `…` remplace un texte trop long.

## Avant de commencer

Ouvrir un terminal dans JupyterLab : bouton **+**, puis **Terminal**. Taper les commandes une par une.

Choisir le site : UM ou Sangihe
Importer toutes les noms de vidéos dans DATA
```bash
find /marbec-data/megafauna-deep/indonesia/Data/MAN/Sangihe-island-monitoring/Scientific -type f -name "*.MP4" -exec basename {} \;
```
Définir VIDEO
Récupérer le chemin de la vidéo dans CHEMIN
```bash
find /marbec-data/megafauna-deep/indonesia/Data/MAN/Sangihe-island-monitoring/Scientific -type f -name "$NOM"
```


---

Aller dans le dossier de travail :
```bash
cd /marbec-data/megafauna-deep/truel/indonesia
```
Prendre la dernière version du code :
```bash
git -C code pull --ff-only
```
Donner le nom de la vidéo (celui du fichier, sans `.MP4`) et le chemin du fichier. **À retaper dans chaque nouveau terminal**, sinon les commandes `tail` plus bas ne trouvent rien :
```bash
NOM=DJI_0042
VIDEO=/chemin/complet/vers/DJI_0042.MP4
```
Les vidéos du projet sont dans `/marbec-data/megafauna-deep/indonesia/Data/MAN/` (on les lit, on n'y écrit rien). Le chemin doit contenir `Scientific/AAAAMMJJ` : cette date devient le début du nom du dossier de résultats (`photo_id/<site>/AAAAMMJJ_<vidéo>`).

Sur une installation neuve seulement, créer les deux tableaux (s'ils existent déjà, ces commandes ne changent rien) :
```bash
mkdir -p photo_id
[ -f photo_id/videos_a_traiter.csv ] || echo video,chemin,pistes,verdict > photo_id/videos_a_traiter.csv
[ -f photo_id/identites_pistes.csv ] || echo video,piste,animal,vol,source > photo_id/identites_pistes.csv
```

Inscrire la vidéo dans le tableau (relancer la commande ne crée pas de doublon) :
```bash
grep -qF "$NOM,$VIDEO," photo_id/videos_a_traiter.csv || echo "$NOM,$VIDEO,," >> photo_id/videos_a_traiter.csv
```

`main.py` affiche **toutes** les vidéos du tableau. Les autres, marquées `VALIDÉE`, sont déjà faites : il ne se passe rien pour elles.

## 1. Chercher les animaux

```bash
python3 code/main.py
```
On lit :
```
DJI_0042
  COMMANDE : sbatch --job-name=flair1_20260508_DJI_0042 --partition=gpu … 00:00:00 00:10:00 60 700'
```
**Copier toute la ligne, de `sbatch` jusqu'à la dernière apostrophe**, la coller dans le terminal, Entrée. Réponse attendue : `Submitted batch job 12345`.

Voir si le calcul a démarré (`PD` : il attend un GPU, `R` : il tourne) :
```bash
squeue -u $USER
```
Suivre son journal jusqu'à `=== FIN NORMALE`, puis `Ctrl+C` (cela arrête l'affichage, pas le calcul) :
```bash
tail -f photo_id/*/*_$NOM/*_1_flair_output/*_etape1_*.log
```
Si `tail` répond `No such file`, le calcul n'a pas encore démarré.

## 2. Choisir les pistes ✋

```bash
python3 code/main.py
```
On lit `OPÉRATEUR : 1. ouvrir le PDF des pistes : …/20260508_DJI_0042_1_flair_output/20260508_DJI_0042_all_masks.pdf`.

1. **Ouvrir le PDF** : dans l'explorateur de gauche, `indonesia` → `photo_id` → le site → `date_vidéo` → `…_1_flair_output`, puis double-clic.
2. **Noter les numéros** des pistes qui sont bien des dugongs.
3. **Ouvrir le tableau** : clic droit sur `photo_id/videos_a_traiter.csv` → *Open With* → *Editor*. Pas en affichage tableau : une colonne ajoutée par mégarde arrête `main.py`.
4. **Remplir la 3e case** de la ligne de la vidéo, puis `Cmd+S` (ou `Ctrl+S`).

```
avant   DJI_0042,/chemin/DJI_0042.MP4,,
après   DJI_0042,/chemin/DJI_0042.MP4,1 3,
```
Les numéros sont séparés par un **espace**, jamais par une virgule. Si aucune piste n'est bonne, écrire `aucun` et aller à [Cliquer l'animal](#cliquer-lanimal).

## 3. Suivre les animaux choisis

```bash
python3 code/main.py
```
On lit `COMMANDE : sbatch --job-name=flair2_20260508_DJI_0042 … garder 1,3'`. Copier la ligne depuis `sbatch`, coller, Entrée.

Suivre jusqu'à `=== FIN NORMALE`, puis `Ctrl+C` :
```bash
tail -f photo_id/*/*_$NOM/*_1_flair_output/*_etape2_*.log
```

## 4. Vérifier le tracking ✋

Dans l'explorateur de gauche, ouvrir le dossier `indonesia`, puis bouton **+** → *Notebook* → **Python 3 (ipykernel)**. Coller ceci dans la cellule (avec le nom de la vidéo), puis `Maj+Entrée` :
```python
import sys; sys.path.insert(0, "code/outils")
from visionner_videos import grille
grille(["DJI_0042"])
```
Regarder **toute** la vidéo : le masque coloré reste-t-il sur le bon animal ?

Attention, si le dossier de travail a été changé avec `PHOTOID_TRUEL` : le carnet ne reçoit pas cette variable et peut montrer une vidéo du dossier habituel. Regarder alors le fichier que `main.py` indique (clic droit → *Download*).

```bash
python3 code/main.py
```
On lit deux lignes proposées :
```
par, si le tracking est bon :
   DJI_0042,…,1 3,valide 20261208_110000
ou, sinon, avec les images où recliquer l'animal (numéros ou m:ss) :
   DJI_0042,…,1 3,annoter 990 1:39 20261208_110000
```
Recopier **une** des deux dans le tableau, puis enregistrer. Le dernier nombre est le repère de la vidéo regardée : le garder tel qu'affiché. Avec `annoter`, remplacer `990 1:39` par les moments où le tracking se trompe, par exemple `0:12 1:05`.

## 5. Valider

```bash
python3 code/main.py
```
On lit `COMMANDE : bash code/etapes/1_flair/lancer_segmentation_etape2.sh 20260508_DJI_0042 valider`.

Copier depuis `bash`, coller, Entrée. **Cette commande efface les images extraites de la vidéo** (la vidéo d'origine n'est pas touchée).

Après un `annoter`, la commande affichée finit par `annoter 0:12 1:05` : la lancer de la même façon, puis aller à [Cliquer l'animal](#cliquer-lanimal).

## 6. Choisir les meilleures images

```bash
python3 code/main.py
```
Tout en bas, on lit `SCORE :` puis une ligne `sbatch --job-name=chaine_score …`. Copier, coller, Entrée.
```bash
tail -f photo_id/*/*_$NOM/*_2_frame_selection/*_chaine.log
```
Attendre `=== FIN NORMALE`, puis `Ctrl+C`.

## 7. Comparer

```bash
python3 code/main.py
```
Tout en bas, on lit `SIFT :` puis une ligne qui contient `divers/sift_<date>_<heure>`. Copier, coller, Entrée. Elle compare **les vidéos du tableau**, et seulement elles.

Suivre, en remplaçant le nom du dossier par celui de la ligne copiée :
```bash
tail -f divers/sift_<date>_<heure>/sift.log
```
Les résultats sont dans ce même dossier : `planches_inter/` (les images des meilleures paires, avec leurs points communs) et `top5_interpistes/` (le tableau).

## Cliquer l'animal

Seulement après `aucun` (étape 2) ou `annoter` (étape 4).

1. **Après `aucun` seulement** : `python3 code/main.py` affiche un `sbatch` qui finit par `aucun`. Le lancer, puis attendre `=== FIN (carnet prêt)` (`Ctrl+C` ensuite) :
   ```bash
   tail -f photo_id/*/*_$NOM/*_1_flair_output/*_etape2_*.log
   ```
   Après `annoter`, le carnet est déjà préparé : passer au point 2.
2. `python3 code/main.py` donne le chemin du carnet `20260508_DJI_0042_annotation.ipynb`. L'ouvrir.
3. Exécuter la **1re cellule** (`Maj+Entrée`).
4. Choisir l'**image**, puis l'animal (**Je clique sur** : `ind_1`, `ind_2`…), et cliquer sur son corps. Le même `ind_` désigne le même animal sur toutes les images ; **+ individu** en ajoute un troisième. **annuler** retire le dernier point.
5. Exécuter la **2e cellule** : elle enregistre. Sans elle, rien n'est gardé.
6. `python3 code/main.py`, puis lancer le `sbatch` qui finit par `points …`. Ensuite, reprendre à l'étape 4.

## Ce que veut dire l'affichage

| Mot | Quoi faire |
|---|---|
| `COMMANDE` | copier la ligne et la lancer |
| `OPÉRATEUR` | c'est à vous : suivre les consignes numérotées |
| `ATTENTE` | un calcul tourne ; revenir plus tard (`squeue -u $USER`) |
| `PROBLÈME` | lire le journal indiqué |
| `VALIDÉE` | cette partie est faite |

Pour comprendre ce que fait chaque étape : [le README](../README.md#utiliser).
