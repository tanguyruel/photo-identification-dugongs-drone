<p align="center">
  <img src="docs/logos/ird.png" alt="IRD" height="80">&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/logos/universite_montpellier.png" alt="Université de Montpellier" height="80">&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/logos/selamat.jpg" alt="IJL SELAMAT" height="80">
</p>

# Photo-identification des dugongs par drone

[![tests](https://github.com/tanguyruel/photo-identification-dugongs-drone/actions/workflows/tests.yml/badge.svg)](https://github.com/tanguyruel/photo-identification-dugongs-drone/actions/workflows/tests.yml)

Ce dépôt aide à retrouver un même dugong d'une vidéo de drone à l'autre.

Un dugong se reconnaît aux cicatrices de son dos. Elles viennent surtout des [coups de défenses entre dugongs](https://doi.org/10.1111/mms.12788), parfois des bateaux, des engins de pêche ou des prédateurs. [Chaque animal a les siennes](https://doi.org/10.3389/fmars.2025.1721628).

Pour chaque dugong filmé, les programmes gardent les images où le dos se voit le mieux. Ils les comparent aux images des autres dugongs et classent les paires qui se ressemblent le plus. Ils ne nomment aucun dugong : une personne décide si deux pistes montrent le même animal.

<details>
<summary><b>Les mots utilisés</b></summary>

| Mot | Sens |
|---|---|
| FLAIR | la méthode de l'étape 1 : SAM 2 découpe et suit les animaux, CLIP reconnaît le dugong |
| piste | un animal suivi (tracking) dans une vidéo. Son numéro ne vaut que dans cette vidéo, et un même animal peut avoir plusieurs pistes |
| masque | la silhouette de l'animal sur une image |
| recadrage | l'image découpée autour de l'animal, à l'horizontale, tête à droite |
| point-clé | un petit détail contrasté de la peau, que SIFT sait retrouver |
| inlier | un point-clé retrouvé sur deux images, à une place cohérente avec les autres |
| paire candidate | deux images de deux pistes différentes, classées par leur nombre d'inliers |
| correspondance proposée | deux pistes reliées par une paire candidate : une suggestion à vérifier |
| identité confirmée | le nom d'animal qu'une personne écrit dans `identites_pistes.csv` quand elle est sûre |
| faux match, match manqué | deux animaux différents pris pour le même ; deux pistes du même animal non rapprochées |

</details>

## Les 4 étapes

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TD
  V(["🎥 Vidéo de drone"]) --> F["<b>1 · FLAIR</b> (GPU)<br>un masque par animal"]
  F --> O1{{"👤 Opérateur : pistes à garder<br>ou points à poser"}}
  O1 --> S["<b>2 · frame_selection</b> (CPU)<br>seuils, score, top 10 %"]
  S --> P["<b>3 · SIFT</b> (CPU)<br>points-clés dans chaque piste"]
  P --> M["<b>4 · matching</b> (CPU)<br>paires entre pistes, top 5"]
  M --> O2{{"👤 Opérateur : même animal ?"}}

  classDef entree fill:#e3f2fd,stroke:#1565c0,stroke-width:2px,color:#0d47a1
  classDef gpu fill:#fde8e8,stroke:#c62828,stroke-width:2px,color:#7f0000
  classDef cpu fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#1b5e20
  classDef operateur fill:#fff3e0,stroke:#ef6c00,stroke-width:2px,color:#e65100
  class V entree
  class F gpu
  class S,P,M cpu
  class O1,O2 operateur
```

Chaque étape a son dossier et son README : [1 · FLAIR](etapes/1_flair), [2 · frame_selection](etapes/2_frame_selection), [3 · SIFT](etapes/3_sift), [4 · matching](etapes/4_matching). Les figures qui contrôlent chaque étape sont dans [stat](stat).

### En images

Les deux premières étapes, sur une vraie piste.

![De l'image du drone au tri des reflets](docs/images/methode.jpg)

## Ce que fait une personne

| Geste | Quand | Où | À quoi il sert |
|---|---|---|---|
| choisir les pistes | après l'étape 1 de FLAIR, sur le PDF | colonne `pistes` | écarter les fausses détections |
| cliquer l'animal | si aucune piste n'est bonne, ou si le tracking est raté | carnet `<date>_<vidéo>_annotation.ipynb` | montrer à SAM 2 quoi découper et suivre ([détail](etapes/1_flair/README.md#cliquer-lanimal)) |
| valider le tracking | après avoir vu la vidéo de tracking | colonne `verdict` | autoriser la suite |
| noter les identités | avant SIFT et le matching | `identites_pistes.csv` | dire quels animaux on connaît déjà |
| regarder les paires proposées | après le matching | rien d'obligatoire | juger si c'est le même animal |

Les colonnes `pistes` et `verdict` sont dans `videos_a_traiter.csv` ([les deux fichiers](#les-deux-fichiers-à-remplir)). L'identité d'un animal s'écrit seulement dans `identites_pistes.csv`. Les clics n'en donnent pas : `ind_1` dans le carnet devient simplement la piste 1.

« Annotation » a donc deux sens : les clics (carnet `annotation_…`, verdict `annoter`) et l'« annotation manuelle » des identités, tenue dans le classeur des vols.

## Résultats

### La sélection d'images

Sur 39 vidéos, 85 142 images au départ : 49 193 passent les seuils absolus et 4 933 sont retenues (52 pistes). Le détail est dans l'[étape 2](etapes/2_frame_selection).

### La comparaison des pistes (évaluation préliminaire)

**Pour l'instant, on vérifie les propositions du programme avec l'annotation manuelle de Laura.** On ne peut donc juger que les animaux qu'elle identifie avec certitude et que l'on retrouve dans plusieurs pistes : il y en a deux, avec 7 pistes en tout.

L'essai porte sur 38 des 39 vidéos (la dernière n'a aucune image sous 8 % de reflets), soit 52 pistes, dont 51 comparées : une piste n'a pas deux images à 5 secondes d'écart.

| Sur ces 7 pistes | |
|---|---|
| la meilleure paire désigne le bon animal | 7 sur 7 |
| les 5 paires affichées désignent toutes le bon animal | 7 sur 7 |

Voici les points communs trouvés entre deux pistes d'un même animal. Les images sont telles que SIFT les analyse, en gris et avec l'éclairage aplati.

![Points communs entre deux pistes d'un même animal](docs/images/points_communs.jpg)

Ces résultats restent préliminaires :

- il n'y a que deux animaux. Les 7 pistes se regroupent autour d'eux : ce ne sont pas 7 essais indépendants ;
- ces animaux ont aussi servi à essayer les réglages : ce n'est pas un test sur des données mises de côté ;
- on ne peut juger que les animaux déjà connus. Pour les autres pistes, on ne sait pas si les paires proposées sont justes ;
- on ne sait pas encore ce que cela donnerait sur une population plus grande.

### Paires entre animaux non identifiés

Ces paires ne sont pas dans l'évaluation, car on ne connaît pas les animaux. Sur les 38 vidéos, ce sont pourtant elles qui ont le plus d'inliers :

| Pistes | Inliers | Ce que l'on sait |
|---|---|---|
| `DJI_0921` p2 et `DJI_0922` p2 | 38 | deux vidéos qui se suivent dans le même vol : la même scène continue |
| `DJI_0921` p3 et `DJI_0922` p3 | 28 | de même |
| `DJI_0356` p1 et `DJI_0921` p2 | 19 | deux vols différents, à six semaines d'écart : **possiblement le même individu** |

Pour comparer : la meilleure paire d'un animal connu a 19 inliers, et entre deux animaux connus et différents on ne dépasse pas 7.

![Paires les plus fortes entre des animaux non identifiés](docs/images/paires_candidates.jpg)

Personne n'a encore vérifié ces paires : ce ne sont **pas des identités**.

## État actuel du projet

« Testé » veut dire vérifié automatiquement sur de petites images dessinées. Cela montre que le code fait ce qu'on attend, pas que la méthode est juste.

| Partie | État |
|---|---|
| FLAIR : détection et tracking | utilisé sur les 38 vidéos ; pas de test automatique (il faut un GPU) |
| sélection d'images | utilisée sur les 38 vidéos ; testée ; seuils non calibrés |
| points-clés SIFT dans chaque piste | utilisés sur 37 vidéos ; testés |
| classement des paires entre pistes | testé, mais expérimental : jugé sur 7 pistes |
| décider que deux pistes montrent le même animal | à l'œil, par une personne |
| seuil « même animal » ; taux de faux matchs et de matchs manqués | pas développé, pas mesuré |
| catalogue des individus et histoires de capture | pas développé |

## Limites scientifiques

- La plupart des seuils ont été choisis à la main ([étape 2](etapes/2_frame_selection)).
- Le top 10 % est relatif à chaque piste : une image retenue n'est pas forcément bonne.
- SIFT retrouve des détails locaux, qui ne sont pas forcément propres à un animal ([étape 3](etapes/3_sift)).
- Le classeur des vols identifie les animaux par vol et sur certaines images, pas par piste. Rattacher un nom à une piste n'est sûr d'office que si la vidéo ne montre qu'un animal ; sinon il faut le vérifier.
- Pour mieux juger, il faudra plus d'animaux connus, vus sur plusieurs vols, et en garder qui ne servent pas aux réglages.

## Utiliser

On lance un seul programme, `main.py`. Pour chaque vidéo, il regarde ce qui est déjà fait et affiche la suite. Le guide [Lancer une vidéo, pas à pas](docs/lancer_une_video.md) donne chaque commande.

```
cd /marbec-data/megafauna-deep/indonesia/photoID
python3 main.py             # affiche la suite, ne lance rien
python3 main.py --executer  # lance aussi les calculs (commandes sbatch), un par un
```

`photoID` est le dossier de travail. On y copie le dépôt. Les programmes retrouvent seuls tous les autres dossiers, à partir de l'endroit où se trouve le dépôt : aucun chemin n'est écrit dans le code. Les résultats vont dans `photoID/resultats/`. Les vidéos de Laura sont lues dans `Data/MAN`, à côté de `photoID`.

On peut aussi cloner le dépôt dans `photoID` sous le nom `code`. On lance alors `python3 code/main.py`, et rien d'autre ne change. Pour mettre le dépôt à jour, on lance `git pull` dedans.

```
git clone https://github.com/tanguyruel/photo-identification-dugongs-drone.git code
```

Pour travailler ailleurs (ordinateur, essai), on donne le dossier de travail avec la variable `PHOTOID_RACINE`. Pour lire les vidéos ailleurs que dans `Data/MAN`, on donne leur dossier avec `PHOTOID_DONNEES`.

> [!IMPORTANT]
> **Première installation** (une seule fois, sur Marbec-GPU)
>
> Copier le dépôt ne crée aucun environnement Python. Il faut en créer deux dans `photoID` :
>
> ```
> cd /marbec-data/megafauna-deep/indonesia/photoID
> python3 -m venv venv_sift && venv_sift/bin/pip install -r <(grep -vE '^(ipykernel|jupyterlab)==' requirements.txt)
> python3 -m venv venv_flair && venv_flair/bin/pip install -r requirements-serveur-venv_flair.txt
> venv_flair/bin/python -m ipykernel install --user --name flair      # pour le carnet de clics
> ```
>
> - `venv_sift` sert aux étapes 2, 3 et 4. `venv_flair` sert à l'étape 1 et demande Python 3.12.
> - Si le dépôt est cloné sous `code/`, écrire `code/requirements.txt` et `code/requirements-serveur-venv_flair.txt`.
> - FLAIR télécharge seul les poids de SAM 2 (environ 900 Mo) dans `photoID/checkpoints/` au premier lancement.
> - Sans ces environnements, les scripts s'arrêtent avec « STOP : python … introuvable ».

### À savoir avant de lancer

- On lance tout depuis `indonesia/photoID`, sur Marbec-GPU.
- FLAIR utilise l'environnement Python `venv_flair`. Les autres étapes utilisent `venv_sift` (voir [Installer](#installer)).
- La sélection, SIFT et le matching n'écrasent rien. Si le dossier existe déjà, ils s'arrêtent ou mettent l'ancien de côté (`_ancien_<date>`).
- Relancer l'étape 2 de FLAIR remplace les masques gardés et la vidéo de tracking.
- Valider le tracking efface les images extraites de la vidéo et les masques proposés non gardés. On ne peut plus cliquer l'animal ni changer de pistes sans refaire l'étape 1 de FLAIR. Les masques gardés restent. La vidéo d'origine n'est jamais touchée. On tape cette commande à la main.

### Les deux fichiers à remplir

Ils sont dans `resultats/`, hors du dépôt. On les modifie sans toucher au code. Pour un nouveau projet, partir des exemples [videos_a_traiter.csv](docs/exemples/videos_a_traiter.csv) et [identites_pistes.csv](docs/exemples/identites_pistes.csv). Leurs noms sont inventés : les remplacer, et ne pas écraser un fichier déjà rempli.

`videos_a_traiter.csv` contient une ligne par vidéo :

```
video,chemin,pistes,verdict
DJI_0042,/marbec-data/megafauna-deep/indonesia/Data/MAN/Sangihe-island-monitoring/Scientific/20260508/Bukide/NOM_DU_VOL/DJI_0042.MP4,,
```

| Colonne | À écrire | Ce que `main.py` fait |
|---|---|---|
| `video` | le nom du fichier vidéo, ex. `DJI_0042` (lettres, chiffres, `_`, `-`) | il lui ajoute la date lue dans `chemin` pour nommer les dossiers |
| `chemin` | le chemin du fichier vidéo, complet ou depuis `photoID` | il lit la vidéo sur place |
| `pistes` | rien au départ | il propose l'étape 1 de FLAIR, puis demande le choix |
| | `2 5` | il propose l'étape 2 avec ces pistes |
| | `aucun` | il propose l'étape 2, qui prépare le carnet de clics |
| `verdict` | rien, tant que la vidéo de tracking n'est pas vue | il demande le verdict |
| | `valide REPÈRE` | il affiche la commande de validation, à taper à la main |
| | `annoter IMAGES REPÈRE` (images en numéros ou en `m:ss`) | il affiche la commande qui refait le carnet, à taper à la main |

`main.py` lit `pistes` avant le premier lancement de l'étape 2 seulement. Le changer ensuite ne fait rien. Un en-tête différent, une valeur non prévue ou deux fois la même vidéo (même nom, même date) arrêtent `main.py`.

`identites_pistes.csv` contient une ligne par piste dont on sait quelque chose. Il faut ce fichier avant l'étape 3. S'il n'y a aucun animal connu, la ligne d'en-tête suffit.

| Colonne | À écrire | Ce qu'elle change |
|---|---|---|
| `video` | `<date>_<vidéo>`, le nom du dossier de la vidéo sous `resultats/` | un nom sans la date, qui peut désigner une vidéo comparée, arrête le calcul |
| `piste` | le numéro de la piste dans cette vidéo | |
| `animal` | le nom de l'animal, ou `inconnu` | voir ci-dessous |
| `vol` | le numéro du vol (`M171`) | il distingue « même vol » et « autre vol » |
| `source` | d'où vient l'identité | texte libre, aucun programme ne le lit |

- On écrit un nom seulement si l'on est sûr de l'animal et de la piste.
- Si l'animal n'est pas identifié ou pas vérifié, on écrit `inconnu`. Le programme ne fait pas la différence. On peut la noter dans `source`.
- Une case vide ou `Inconnu` vaut `inconnu`. Tout autre texte est pris pour un nom.
- Une étiquette provisoire compte comme un nom. Face à un animal d'une autre vidéo, le tableau dira « autre animal » alors qu'on n'en sait rien. Chaque étiquette doit être unique dans le fichier.
- Une piste absente du fichier est comptée `inconnu`, sans modifier le fichier.

Ce fichier ne change pas le classement des paires. Il sert à les commenter ([matching](etapes/4_matching/README.md#lire-le-résultat)). Si l'on ajoute une identité trouvée grâce au matching, on le dit dans `source` : elle ne peut plus servir à juger le programme. Ajouter une identité ne met à jour aucun tableau. `main.py` ne relance le matching que pour une nouvelle vidéo. Sinon, on lance [lancer_appariement.sh](etapes/4_matching) à la main, vers un dossier neuf.

Quand `main.py` attend un choix, il affiche la ligne à changer et ce qu'il faut y écrire. Le REPÈRE date la vidéo de tracking regardée. Sans le bon repère, `main.py` ignore le verdict, car valider efface des images.

### Ce que `main.py` affiche

| Mot | Sens |
|---|---|
| `COMMANDE` | à copier dans un terminal |
| `OPÉRATEUR` | un choix ou une annotation vous attend |
| `ATTENTE` | calcul en cours, ou arrêté sans message (lire le journal indiqué) |
| `PROBLÈME` | échec ou état incohérent, à régler à la main |
| `VALIDÉE` | tracking validé ; la suite du message dit où en sont la sélection et SIFT |

Un calcul tué sans message reste en `ATTENTE`. Renommer alors son journal en `.log.echec`. `main.py` ne reconnaît que les calculs lancés sous les noms qu'il affiche.

## Ce que l'on obtient

| Étape | Fichier à regarder | Contenu |
|---|---|---|
| 1 | `resultats/recap_videos.csv` | une ligne par vidéo : qualité de la vidéo, temps de calcul, nombre de pistes |
| 2 | `…_2_frame_selection/…_score/…_top10_par_piste.csv` | les images retenues, avec leurs 4 notes, le score et le rang |
| 3 | `…_3_sift_output/…_points/…_planches/` | les meilleures paires de chaque piste, un trait par point commun |
| 4 | `…_4_matching_output/…_top5_<lancement>.csv` | pour chaque piste de la vidéo, ses 5 meilleures paires avec d'autres pistes |

Les chemins des étapes 2 à 4 partent du dossier de la vidéo. Dans ce dossier, chaque nom commence par `<date>_<vidéo>_` (noté `…_`), par exemple `20260508_DJI_0042_all_masks.pdf` : un fichier sorti de son dossier reste reconnaissable.

## Organisation du code et des données

<details>
<summary><b>Voir les dossiers</b></summary>

Le code suit les 4 étapes, avec un dossier et un README par étape. Le numéro est le même que celui du dossier de données où l'étape écrit.

```
photoID/                   le dossier de travail : le dépôt est copié dedans
├── main.py                  le programme à lancer : il parcourt les vidéos et appelle l'« avancement » de chaque étape
├── etapes/
│   ├── commun.py            outils communs à main.py et aux étapes (journaux, commandes sbatch, consignes)
│   ├── 1_flair/             détection et tracking des animaux (avancement_flair.py : où en est la vidéo)
│   │   └── stat/            les tableaux (recap_videos.py) et les graphiques (viz.py)
│   ├── 2_frame_selection/   seuils absolus, recadrage, score (avancement_selection.py)
│   ├── 3_sift/              points-clés dans une piste
│   └── 4_matching/          comparer les pistes (avancement_sift_et_matching.py : étapes 3 et 4)
├── config/chemins.py        l'emplacement des données, trouvé à partir de l'endroit où est le dépôt
├── config/fichiers_csv.py   la lecture des fichiers CSV, commune à tous les programmes
├── stat/                    les figures des tests de qualité, une par mesure (voir stat/README.md)
├── outils/                  deux programmes à part, à lancer à la main
└── tests/                   les vérifications du code
```

`outils/` contient ce qui n'appartient à aucune étape. On peut s'en passer pour traiter une vidéo.

| Programme | À quoi il sert |
|---|---|
| `visionner_videos.py` | regarder plusieurs vidéos de tracking côte à côte, dans une page web |
| `figure_methode.py` | fabriquer une planche d'images qui montre la méthode, pour la documentation |

Côté données, chaque vidéo a son dossier, avec un sous-dossier par étape.

```
indonesia/
├── Data/MAN/                      les vidéos et les classeurs de Laura, jamais touchés
└── photoID/                     le dossier de travail : on lance tout depuis lui
    ├── main.py, etapes/, config/…   ce dépôt (ou le dépôt entier sous code/)
    ├── resultats/
    │   ├── videos_a_traiter.csv
    │   ├── identites_pistes.csv
    │   ├── recap_videos.csv
    │   └── <site>/<date>_<vidéo>/     date du vol (AAAAMMJJ, lue dans Scientific/AAAAMMJJ chez Laura) + nom de la vidéo
    │       ├── …_1_flair_output/      masques, PDF, vidéo de tracking
    │       ├── …_2_frame_selection/   images retenues, recadrages
    │       ├── …_3_sift_output/       points communs dans chaque piste
    │       └── …_4_matching_output/   top 5 des pistes de la vidéo
    └── divers/                    matching complet, journaux
```

Seul le matching compare des vidéos entre elles. Le tableau de toutes les pistes et les fichiers de calcul sont dans `divers/sift_<date>/`.

</details>

## Les données

Pour traiter une vidéo, il faut son fichier MP4 (celles du projet sont en 4K) et les poids de SAM 2. Le classeur des vols, s'il est là, complète le récapitulatif.

Les vidéos, les masques et les résultats ne sont pas dans le dépôt : ils sont trop lourds pour Git et restent sur le serveur. Seules les images d'illustration de ce README viennent des vraies vidéos. Les tests fabriquent leurs propres petites images.

## Installer

<details>
<summary><b>Sur un ordinateur et sur Marbec-GPU</b></summary>

Les tests passent avec les versions de `requirements.txt` sur l'ordinateur, sur GitHub et dans `venv_sift` sur le serveur.

- Sur un ordinateur (étapes 2 à 4 et tests) : `pip install -r requirements.txt`, avec Python 3.14.
- Sur Marbec-GPU, deux environnements Python :
  - `photoID/venv_flair` pour FLAIR (versions dans `requirements-serveur-venv_flair.txt`). À défaut, les programmes prennent `~/venv_flair` ;
  - `photoID/venv_sift` pour tout le reste, mêmes versions que sur l'ordinateur. À créer une fois :
    `python3 -m venv /marbec-data/megafauna-deep/indonesia/photoID/venv_sift && /marbec-data/megafauna-deep/indonesia/photoID/venv_sift/bin/pip install -r <(grep -vE '^(ipykernel|jupyterlab)==' requirements.txt)`
- Pour FLAIR, il faut aussi les poids de SAM 2 (`photoID/checkpoints/sam2_hiera_large.pt`, environ 900 Mo, [lien officiel de Meta](https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt)) et, pour le carnet de clics, le noyau Jupyter `flair` :
  `photoID/venv_flair/bin/python -m ipykernel install --user --name flair`

</details>

## Vérifier que le code marche

Après une modification, on lance :

```
bash tests/tester_tout.sh
```

Sur Marbec-GPU, le Python du serveur n'a pas les bibliothèques et les tests échouent : il faut donner celui de `venv_sift`.

```
bash tests/tester_tout.sh /marbec-data/megafauna-deep/indonesia/photoID/venv_sift/bin/python
```

Les programmes sont rejoués sur de petites images dessinées exprès, dont on connaît la bonne réponse. Si tout affiche `OK`, ce que les tests couvrent marche encore (FLAIR, qui demande un GPU, n'est pas testé). Cela prend une minute et demie, ne touche pas aux vraies données, et GitHub le refait à chaque envoi.

## Remerciements

Encadrement : Laura Mannocci et Célian Monchy (MARBEC). Dans le code, « annotation manuelle » désigne le classeur des vols tenu par Laura Mannocci, et « notebook SIFT de référence » les notebooks SIFT de Célian Monchy.

## Licence et références

Licence MIT (`LICENSE`). Code repris : FLAIR et SAMannot (licences dans `etapes/1_flair/`).

| Source | Rôle ici |
|---|---|
| [FLAIR](https://github.com/conservation-technology-group/FLAIR), Lalgudi et al. 2025, MIT | étape 1 |
| [SAM 2](https://github.com/facebookresearch/sam2), Meta, Apache 2.0 | tracking des animaux |
| [CLIP](https://github.com/openai/CLIP), OpenAI, MIT | reconnaître le dugong |
| SIFT, D. G. Lowe (2004), *Int. J. Comput. Vision* 60 | étapes 3 et 4 |
| [RAPID](https://github.com/robot-perception-group/RAPID-animal-reidentification), GPL-3.0 | organisation du dépôt et idée du vote entre images, aucun code |
| [Cours FRB-CESAB](https://rdatatoolbox.github.io/chapters/course-compendium.html), CC BY 4.0 | organisation du dépôt |
