<p align="center">
  <img src="docs/logos/ird.png" alt="IRD" height="80">&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/logos/universite_montpellier.png" alt="Université de Montpellier" height="80">&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/logos/selamat.jpg" alt="IJL SELAMAT" height="80">
</p>

# Photo-identification des dugongs par drone

[![tests](https://github.com/tanguyruel/photo-identification-dugongs-drone/actions/workflows/tests.yml/badge.svg)](https://github.com/tanguyruel/photo-identification-dugongs-drone/actions/workflows/tests.yml)

Ce dépôt rassemble les programmes qui traitent les vidéos de drone, de la détection des dugongs jusqu'à la comparaison entre animaux.

Ce qui distingue un dugong d'un autre, ce sont ses cicatrices. Elles viennent surtout des [coups de défenses entre dugongs](https://doi.org/10.1111/mms.12788), parfois aussi des bateaux, des engins de pêche ou des prédateurs. Chaque animal porte les siennes, ce qui permet de [le reconnaître](https://doi.org/10.3389/fmars.2025.1721628), même si les plus fines s'estompent avec le temps.

C'est sur le dos qu'on les voit. Pour chaque dugong filmé, les programmes retiennent donc les images où le dos apparaît le mieux, puis les comparent à celles des autres pistes pour proposer celles qui pourraient montrer le même individu. La décision finale revient toujours à une personne.

## L'objectif

Retrouver un même dugong d'une vidéo à l'autre. À l'œil, sur des milliers d'images, ce serait très long : le code fait le tri et classe les images les plus ressemblantes. Il ne décide pas pour autant : aucun programme ne donne un nom à un dugong, ni ne conclut que deux pistes montrent le même animal.

<details>
<summary><b>Les mots utilisés (piste, masque, inlier, paire candidate…)</b></summary>

| Mot | Sens |
|---|---|
| tracking | retrouver le même animal d'une image à la suivante |
| piste | un animal suivi dans une vidéo. Son numéro ne vaut que dans cette vidéo, et un même animal peut avoir plusieurs pistes |
| masque | la silhouette de l'animal sur une image |
| recadrage | l'image découpée autour de l'animal, tournée à l'horizontale, tête à droite |
| seuil absolu | une limite fixe : l'image qui ne la respecte pas est écartée |
| point-clé | un petit détail contrasté de la peau, que SIFT sait retrouver |
| inlier | un point-clé retrouvé sur deux images, à une place cohérente avec les autres |
| paire candidate | deux images prises dans deux pistes différentes, classées par leur nombre d'inliers (une ligne du top 5) |
| correspondance proposée | deux pistes reliées par une paire candidate : une suggestion à vérifier |
| identité confirmée | le nom d'animal qu'une personne, sûre d'elle, écrit dans `identites_pistes.csv` |
| faux match | deux animaux différents pris pour le même |
| match manqué | deux pistes d'un même animal qu'on ne rapproche pas |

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

Chaque étape a son dossier et son README : [1 · FLAIR](etapes/1_flair), [2 · frame_selection](etapes/2_frame_selection), [3 · SIFT](etapes/3_sift), [4 · matching](etapes/4_matching).

### En images

Les deux premières étapes, sur une vraie piste.

![De l'image du drone au tri des reflets](docs/images/methode.jpg)

## Ce que fait une personne

| Geste | Quand | Où | À quoi il sert |
|---|---|---|---|
| choisir les pistes | après l'étape 1 de FLAIR, sur le PDF | colonne `pistes` | écarter les fausses détections |
| cliquer l'animal | si aucune piste n'est bonne, ou si le tracking est raté | carnet `annotation_<vidéo>.ipynb` | montrer à SAM 2 quoi découper et suivre ([détail](etapes/1_flair/README.md#cliquer-lanimal)) |
| valider le tracking | après avoir vu la vidéo de tracking | colonne `verdict` | autoriser la suite |
| noter les identités | avant SIFT et le matching | `identites_pistes.csv` | dire quels animaux on connaît déjà |
| regarder les paires proposées | après le matching | rien d'obligatoire | juger si c'est le même animal |

Les colonnes `pistes` et `verdict` sont dans `videos_a_traiter.csv` ([les deux fichiers](#les-deux-fichiers-à-remplir)). Seul `identites_pistes.csv` dit qui est un animal. Les clics ne l'identifient pas : `ind_1` dans le carnet devient simplement la piste 1.

Le mot « annotation » désigne donc deux choses : les clics (carnet `annotation_…`, verdict `annoter`) et l'« annotation manuelle » des identités, tenue dans le classeur des vols.

## Résultats

### La sélection d'images

Sur 38 vidéos, 80 758 images au départ : 47 828 passent les seuils absolus et 4 798 sont retenues (50 pistes). Le détail est dans l'[étape 2](etapes/2_frame_selection).

### La comparaison des pistes (évaluation préliminaire)

**Pour l'instant, c'est l'annotation manuelle de Laura qui permet de confirmer ou non les propositions du programme.** On ne peut donc juger que les animaux qu'elle identifie avec certitude et que l'on retrouve dans plusieurs pistes : il y en a deux, avec 7 pistes en tout.

L'essai porte sur 37 des 38 vidéos (la dernière n'a aucune image sous 8 % de reflets), soit 50 pistes, dont 49 comparées : une piste n'a pas deux images à 5 secondes d'écart.

| Sur ces 7 pistes | |
|---|---|
| la meilleure paire désigne le bon animal | 7 sur 7 |
| les 5 paires affichées désignent toutes le bon animal | 7 sur 7 |
| la meilleure paire relie deux vols différents | 5 sur 7 |

Voici les points communs trouvés entre deux pistes d'un même animal. Les images sont telles que SIFT les analyse, en gris et avec l'éclairage aplati.

![Points communs entre deux pistes d'un même animal](docs/images/points_communs.jpg)

Les images comparées ont été retenues avec une version un peu plus ancienne de la sélection : un nouveau passage complet peut donner des chiffres légèrement différents.

C'est encourageant, mais pas une preuve :

- il n'y a que deux animaux. Les 7 pistes se regroupent autour d'eux : ce ne sont pas 7 essais indépendants ;
- ces animaux ont aussi servi à essayer les réglages : ce n'est pas un test sur des données mises de côté ;
- on ne peut juger que les animaux déjà connus. Pour les autres pistes, on ne sait pas si les paires proposées sont justes ;
- on ne sait pas encore ce que cela donnerait sur une population plus grande.

### Des réidentifications possibles, que l'évaluation ne compte pas

Les chiffres ci-dessus ne reposent que sur l'annotation manuelle de Laura. Une paire entre deux pistes sans identité n'y est comptée ni juste ni fausse. Or, sur les 37 vidéos, c'est là que se trouvent les paires qui ont le plus d'inliers :

| Pistes | Inliers | Ce que l'on sait |
|---|---|---|
| `DJI_0921_M155` p2 et `DJI_0922_M155` p2 | 33 | deux vidéos qui se suivent dans le même vol : la même scène continue |
| `DJI_0921_M155` p3 et `DJI_0922_M155` p3 | 28 | de même |
| `DJI_0356_M111` p1 et `DJI_0921_M155` p2 | 21 | deux vols différents, à six semaines d'écart : **possiblement le même individu** |

Pour situer ces chiffres :

- la meilleure paire d'un animal connu a 19 inliers ;
- entre deux animaux connus et différents, on ne dépasse pas 7.

![Paires les plus fortes entre des animaux non identifiés](docs/images/paires_candidates.jpg)

Ce ne sont **pas des identités** : personne n'a encore confirmé ces paires. Le classeur des vols ne nomme aucun animal du vol M155 ; pour le vol M111, il en nomme un, dans une autre vidéo qui n'a pas été traitée. La suite est de montrer ces paires à une personne qui connaît les animaux. Une identité confirmée grâce au programme ne pourra plus servir à le juger.

## État actuel du projet

« Testé » veut dire vérifié automatiquement sur de petites images dessinées : le code fait ce qu'on attend, cela ne prouve pas que la méthode est juste.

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

Un seul programme à lancer, `main.py`. Pour chaque vidéo, il regarde ce qui est déjà fait et affiche la suite.

```
cd /marbec-data/megafauna-deep/truel/indonesia
python code/main.py              # affiche la suite, ne lance rien
python code/main.py --executer   # lance aussi les calculs (commandes sbatch), un par un
```

`code/` est ce dépôt, cloné sous ce nom dans `truel/indonesia`.

Pour suivre une vidéo du début à la fin : [les commandes, une par une](docs/lancer_une_video.md).

### À savoir avant de lancer

- Tout se lance depuis `truel/indonesia`, sur Marbec-GPU : les programmes y cherchent les vidéos et les résultats.
- FLAIR a son propre environnement Python (`venv_flair`), les autres étapes utilisent `venv_sift` (voir [Installer](#installer)).
- La sélection, SIFT et le matching n'écrasent aucun résultat : ils refusent un dossier qui existe déjà, ou mettent l'ancien de côté (`_ancien_<date>`). Relancer l'étape 2 de FLAIR et elle remplace ses masques gardés et sa vidéo de tracking.
- Valider le tracking efface les images extraites de la vidéo (la vidéo d'origine n'est jamais touchée). Cette commande se tape à la main.

### Les deux fichiers à remplir

Ils sont dans `photo_id/`, hors du dépôt : on les modifie sans toucher au code. Pour un nouveau projet, partir des exemples [videos_a_traiter.csv](docs/exemples/videos_a_traiter.csv) et [identites_pistes.csv](docs/exemples/identites_pistes.csv). Leurs noms sont inventés : les remplacer, et ne pas écraser un fichier déjà rempli.

`videos_a_traiter.csv`, une ligne par vidéo :

```
video,chemin,pistes,verdict
DJI_0042_M171,data/man/sangihe/NOM_DU_VOL/DJI_0042.MP4,,
```

| Colonne | À écrire | Ce que `main.py` en fait |
|---|---|---|
| `video` | un nom unique « numéro_vol » (lettres, chiffres, `_`, `-`) | il nomme les dossiers et les résultats |
| `chemin` | le fichier vidéo, depuis `truel/indonesia` ou en chemin complet | il le lit sur place |
| `pistes` | rien au départ | il propose l'étape 1 de FLAIR, puis demande le choix |
| | `2 5` (ou `2,5`) | il propose l'étape 2 avec ces pistes |
| | `aucun` | il propose l'étape 2, qui prépare le carnet de clics |
| `verdict` | rien, après la vidéo de tracking | il demande le verdict |
| | `valide REPÈRE` | il affiche la commande de validation, à taper à la main |
| | `annoter IMAGES REPÈRE` (images en numéros ou en `m:ss`) | il affiche la commande qui refait le carnet, à taper à la main |

`pistes` n'est lu qu'avant le premier lancement de l'étape 2 : le changer ensuite ne fait rien. Un en-tête différent, une valeur non prévue ou deux fois la même vidéo arrêtent `main.py`.

`identites_pistes.csv`, une ligne par piste dont on veut dire quelque chose. Il est nécessaire avant l'étape 3 ; s'il n'y a encore aucun animal connu, la ligne d'en-tête suffit :

| Colonne | À écrire | Ce qu'il change |
|---|---|---|
| `video` | le même nom que dans `videos_a_traiter.csv` | un ancien nom sans numéro de vol, qui peut désigner une vidéo comparée, arrête le calcul |
| `piste` | le numéro de la piste dans cette vidéo | |
| `animal` | le nom de l'animal, ou `inconnu` | voir ci-dessous |
| `vol` | le numéro du vol (`M171`) | il distingue « même vol » et « autre vol » |
| `source` | d'où vient l'identité | texte libre, qu'aucun programme ne lit |

- Un nom ne s'écrit que si l'on est sûr de l'animal **et** de la piste.
- Pas identifié ou pas vérifié : `inconnu`. Le programme ne fait pas la différence ; on peut la noter dans `source`.
- Une case vide ou `Inconnu` vaut `inconnu`. Tout autre texte est pris pour un nom.
- Une étiquette provisoire (pour distinguer deux animaux filmés ensemble, sans les nommer) compte comme un nom : face à un animal d'une autre vidéo, le tableau dira « autre animal » alors qu'on n'en sait rien. Elle doit être unique dans le fichier.
- Une piste absente du fichier est comptée `inconnu`, sans que le fichier soit modifié.

Ce fichier ne change pas le classement des paires, il sert seulement à les commenter ([matching](etapes/4_matching/README.md#lire-le-résultat)). Si l'on ajoute une identité trouvée grâce au matching, le dire dans `source` : elle ne peut plus servir à juger le programme. Ajouter une identité ne met à jour aucun tableau : `main.py` ne relance le matching que pour une nouvelle vidéo, sinon on lance [lancer_appariement.sh](etapes/4_matching) à la main, vers un dossier neuf.

Quand il attend un choix, `main.py` affiche la ligne à changer et ce qu'il faut y écrire. Le REPÈRE date la vidéo de tracking regardée : sans le bon, le verdict est ignoré, car valider efface des images.

### Le parcours d'une vidéo

1. FLAIR étape 1 produit un PDF des pistes.
2. **Vous** choisissez les pistes. Si aucune n'est bonne (`aucun`), vous cliquez l'animal dans le carnet indiqué.
3. FLAIR étape 2 produit la vidéo de tracking.
4. **Vous** la regardez et donnez le verdict. Pour en voir plusieurs côte à côte, voir [FLAIR](etapes/1_flair).
5. Vous validez (commande à taper à la main), puis viennent la sélection d'images, SIFT et la comparaison des pistes.

> Avant de valider : la commande efface les images extraites de la vidéo. On ne peut plus cliquer l'animal sans refaire l'étape 1 de FLAIR.

### Ce que `main.py` affiche

| Mot | Sens |
|---|---|
| `COMMANDE` | à copier dans un terminal |
| `OPÉRATEUR` | un choix ou une annotation vous attend |
| `ATTENTE` | calcul en cours (ou arrêté sans message : lire le journal indiqué) |
| `PROBLÈME` | échec ou état incohérent, à régler à la main |
| `VALIDÉE` | tracking validé ; la suite du message dit où en sont la sélection et SIFT |

Un calcul tué sans message reste en `ATTENTE` : renommer son journal en `.log.echec`. Seuls les calculs lancés sous les noms prévus par `main.py` sont reconnus.

## Ce que l'on obtient

| Étape | Fichier à regarder | Contenu |
|---|---|---|
| 1 | `photo_id/recap_videos.csv` | une ligne par vidéo : qualité de la vidéo, temps de calcul, nombre de pistes |
| 2 | `2_frame_selection/score/top10_par_piste.csv` | les images retenues, avec leurs 4 notes, le score et le rang |
| 3 | `3_sift_output/points/planches/` | les meilleures paires de chaque piste, un trait par point commun |
| 4 | `4_matching_output/top5_<lancement>.csv` | pour chaque piste de la vidéo, ses 5 meilleures paires avec d'autres pistes |

Les chemins des étapes 2 à 4 partent du dossier de la vidéo.

## Organisation du code et des données

<details>
<summary><b>Voir les dossiers</b></summary>

Le code suit les 4 étapes, avec un dossier et un README par étape. Le numéro est le même que celui du dossier de données où l'étape écrit.

```
code/
├── main.py                  le programme à lancer
├── etapes/
│   ├── 1_flair/             détection et tracking des animaux
│   │   └── stat/            les tableaux (recap_videos.py) et les graphiques (viz.py)
│   ├── 2_frame_selection/   seuils absolus, recadrage, score
│   ├── 3_sift/              points-clés dans une piste
│   └── 4_matching/          comparer les pistes
├── config/chemins.py        l'emplacement des données, écrit à un seul endroit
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
├── code/                          ce dépôt
├── data/man/<site>/<mission>/     les vidéos (MP4)
├── photo_id/
│   ├── videos_a_traiter.csv
│   ├── identites_pistes.csv
│   ├── recap_videos.csv
│   └── <site>/<mission>/<vidéo>/
│       ├── 1_flair_output/        masques, PDF, vidéo de tracking
│       ├── 2_frame_selection/     images retenues, recadrages
│       ├── 3_sift_output/         points communs dans chaque piste
│       └── 4_matching_output/     top 5 des pistes de la vidéo
└── divers/                        matching complet, journaux
```

Seul le matching compare des vidéos entre elles. Le tableau de toutes les pistes et les fichiers de calcul sont dans `divers/sift_<date>/`.

Sur le serveur, le dépôt est cloné comme `truel/indonesia/code` (`git clone https://github.com/tanguyruel/photo-identification-dugongs-drone.git code`) et mis à jour avec `git pull`. La racine des données se change avec la variable `PHOTOID_TRUEL`.

</details>

## Les données

Les vidéos, les masques et les résultats ne sont pas dans le dépôt : ils sont trop lourds pour Git et restent sur le serveur. Seules les images d'illustration de ce README viennent des vraies vidéos. Les tests fabriquent leurs propres petites images.

## Installer

<details>
<summary><b>Sur un ordinateur et sur Marbec-GPU</b></summary>

Les tests passent avec les versions de `requirements.txt` sur l'ordinateur, sur GitHub et dans `venv_sift` sur le serveur.

- Sur un ordinateur (étapes 2 à 4 et tests) : `pip install -r requirements.txt`, avec Python 3.14.
- Sur Marbec-GPU, deux environnements Python :
  - `~/venv_flair` pour FLAIR (versions dans `requirements-serveur-venv_flair.txt`) ;
  - `truel/venv_sift` pour tout le reste, mêmes versions que sur l'ordinateur. À créer une fois :
    `python3 -m venv /marbec-data/megafauna-deep/truel/venv_sift && /marbec-data/megafauna-deep/truel/venv_sift/bin/pip install -r <(grep -vE '^(ipykernel|jupyterlab)==' requirements.txt)`
- Pour FLAIR, il faut aussi les poids de SAM 2 (`truel/indonesia/checkpoints/sam2_hiera_large.pt`) et, pour le carnet de clics, le noyau Jupyter `flair` :
  `~/venv_flair/bin/python -m ipykernel install --user --name flair`

</details>

## Vérifier que le code marche

Après une modification, on lance :

```
bash tests/tester_tout.sh
```

Les programmes sont rejoués sur de petites images dessinées exprès, dont on connaît la bonne réponse. Si tout affiche `OK`, la modification n'a rien cassé. Cela prend une minute et demie, ne touche pas aux vraies données, et GitHub le refait à chaque envoi.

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
