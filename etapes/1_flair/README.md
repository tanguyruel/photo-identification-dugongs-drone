# Étape 1 : FLAIR, de la vidéo aux masques

FLAIR trouve les dugongs et les suit (tracking). On obtient un masque, la silhouette de chaque animal, sur chaque image. Vous choisissez les pistes à garder. Vous vérifiez la vidéo de tracking. Si besoin, vous cliquez l'animal.

| Entre | Sort |
|---|---|
| une vidéo de drone | un masque par animal et par image, une vidéo de tracking, un récapitulatif |

## Lancer

FLAIR se lance en deux fois. Dans cette page, « étape 1 » et « étape 2 » désignent ces deux lancements, pas les étapes du pipeline.

`main.py` affiche chaque commande au bon moment. Les commandes lancent `lancer_segmentation_etape1.sh`, puis `lancer_segmentation_etape2.sh`, sur GPU.

## Comment ça marche

Ce code vient du notebook de Lalgudi et al. (2025, MIT), transformé en script pour Marbec-GPU. La logique est la même. SAM 2 détecte les animaux sur une image par seconde. CLIP reconnaît le dugong. Puis SAM 2 fait le tracking.

1. `lancer_segmentation_etape1.sh` : extrait les images, détecte, suit, et produit un PDF des pistes.
2. Vous lisez le PDF et vous écrivez les pistes à garder dans `videos_a_traiter.csv`. Si aucune n'est bonne, vous cliquez l'animal sur 3 images dans un carnet.
3. `lancer_segmentation_etape2.sh` : produit la vidéo de tracking, mesure les masques et ajoute la vidéo au récapitulatif.

### Cliquer l'animal

On clique dans deux cas : `pistes` vaut `aucun`, ou le verdict est `annoter`. Le carnet propose 3 images : 10 s après le début de l'extrait, le milieu, et 10 s avant la fin. Avec `annoter`, le carnet propose les images que vous indiquez, plus celles déjà cliquées.

Chaque clic dit à SAM 2 « l'animal est ici ». Un clic posé sur un autre animal de la même image lui dit « pas ici ». On enregistre avec la 2e cellule. Ensuite, seuls les animaux cliqués deviennent des pistes, numérotées à partir de 1. Il faut donc cliquer tous les animaux que l'on veut garder. Les clics servent au masque et au tracking. Ils ne servent pas à reconnaître l'individu ([ce que fait une personne](../../README.md#ce-que-fait-une-personne)).

Pour regarder jusqu'à 8 vidéos de tracking côte à côte, ouvrir un carnet sous `photoID` et lancer :

```python
import sys; sys.path.insert(0, "outils")
from visionner_videos import grille
grille(["VIDEO_1", "VIDEO_2"])
```

## Les paramètres

Les trois premières lignes sont dans `main.py` (`REGLAGES_ETAPE1`), les autres en tête de `segmenter_la_video.py`.

| Nom dans le code | Valeur | Ce qu'il règle | Si on l'augmente |
|---|---|---|---|
| début, fin | 0 à 10 min | extrait de la vidéo analysé | plus long à calculer |
| `min_mask_length` | 60 px | taille minimale d'un animal : largeur et hauteur de sa boîte, sur 1 920 px | on rate les animaux lointains |
| `max_mask_length` | 700 px | taille maximale | on accepte des objets plus grands |
| `run_every_n_frames` | 10 | on détecte une fois par seconde ; ne pas changer | |
| `clip_confidence` | 0,95 | score CLIP minimal pour garder une boîte « dugong » | moins de fausses pistes, plus d'oublis |
| `bbox_buffer` | 25 px | marge autour de la boîte donnée au tracking | boîte plus large |
| `window_length` | 3 | longueur de chaque fenêtre de tracking, en secondes | plus de mémoire utilisée |
| `points_per_side` | 32 | finesse de la détection | plus de masques proposés, plus lent |
| `pred_iou_thresh`, `stability_score_thresh` | 0,7 et 0,92 | qualité minimale d'un masque proposé | moins de masques |
| `box_nms_thresh` | 0,3 | recouvrement au-delà duquel une des deux boîtes proposées est supprimée | on garde plus de doublons |

CLIP répartit son score entre les phrases qu'on lui donne. Un score de 0,95 ne veut pas dire 95 % de chances d'avoir un dugong.

### Les options à ajouter à la main

`main.py` lance FLAIR avec les réglages ci-dessus. Pour en changer un, on copie la ligne `sbatch` qu'il affiche. On ajoute l'option à la fin de la commande, avant la dernière apostrophe :

```
bash lancer_segmentation_etape1.sh <nom> <vidéo> 00:00:00 00:10:00 60 700 --garder_non_confirmees
```

Une piste est confirmée quand une deuxième détection la retrouve. FLAIR efface les autres. Si aucune piste n'est confirmée, il les garde toutes, pour que la planche existe.

| Option de l'étape 1 | Ce qu'elle fait |
|---|---|
| `--garder_non_confirmees` | garde aussi les pistes qu'aucune deuxième détection n'a confirmées |
| `--clip_confidence 0.6` | change le score CLIP minimal (0,95 sinon) |
| `--jeu_phrases fond_sombre` | donne à CLIP 9 phrases faites pour les récifs et les herbiers, au lieu de 6 |
| `--clip_correct 0,4` | compte aussi d'autres phrases comme cibles (ici la 4e piège, « autres animaux ») |
| `--somme_cibles` | additionne les scores des phrases cibles avant le seuil |
| `--pred_iou_thresh 0.5`, `--box_nms_thresh 0.7` | règlent les masques proposés par SAM 2 (tableau ci-dessus) |

L'étape 2 a trois options. `lancer_segmentation_etape2.sh` ne les transmet pas : il faut appeler `segmenter_la_video.py` directement. Pour choisir les images à cliquer, on n'en a pas besoin : `annoter <images>` dans `videos_a_traiter.csv` suffit.

| Option de l'étape 2 | Ce qu'elle fait |
|---|---|
| `--superposition 0.5` | quand deux masques se recouvrent sur plus de la moitié du plus petit, seule la piste au plus petit numéro est gardée (0,5 par défaut, toujours actif ; 1 = pas de filtre) |
| `--instants 0:05,0:12` | avec `--garder aucun`, choisit les images à cliquer |
| `--methode tous` | avec `--points`, donne tous les clics d'un coup (notre première méthode, `suivre_avec_points`) |

**Pour refaire les mêmes masques**, d'après la commande écrite dans le journal de chaque vidéo :

- `--garder_non_confirmees` : DJI_0042, DJI_0221, DJI_0293, DJI_0330, DJI_0356, DJI_0459, DJI_0489 et DJI_0972 (vol M164) ;
- autres tailles de masque : DJI_20251105123244_0001_V (25 à 1 100 px) et DJI_0507 (30 à 450 px) ;
- commande non notée, car traitées avant : DJI_0201, DJI_0495, DJI_0500, DJI_20251110154731_0003_V et DJI_20251110155142_0004_V.

Nous avons changé trois choses par rapport au notebook d'origine : la cadence (10 images par seconde, détection toutes les 10 images au lieu de 30), les tailles (60 à 700 px au lieu de 75 à 300) et les phrases données à CLIP. Un dugong mesure environ 400 px (estimé à l'œil).

## Détails

<details>
<summary><b>Les fonctions : ce qui entre, ce qui sort</b></summary>

| Fonction | Ce qui entre | Ce qui sort |
|---|---|---|
| `segmenter_la_video.keep_masks` | les masques de SAM 2 d'une image | ceux qui ont la taille d'un dugong |
| `segmenter_la_video.run_propagation` | les boîtes reconnues par CLIP | les masques suivis sur toute la vidéo |
| `segmenter_la_video.display_mask_grid` | ces masques | le PDF des pistes à relire |
| `segmenter_la_video.suivre_avec_samannot` | vos clics sur l'animal | les masques, suivis à partir de chaque image cliquée |

Les arguments de chaque fonction sont décrits dans le code.

</details>

<details>
<summary><b>Programmes et fichiers</b></summary>

| Programme | Rôle |
|---|---|
| `segmenter_la_video.py` | le notebook FLAIR, étapes 1 et 2 |
| `avancement_flair.py` | dit à `main.py` où en est la vidéo (étape 1 à lancer, choix des pistes, verdict) et la prochaine action |
| `lancer_segmentation_etape1.sh`, `lancer_segmentation_etape2.sh` | lancent les deux étapes, avec un journal |
| `creer_annotation.py` | fabrique le carnet où l'on clique l'animal |
| `sam_annotator.py`, `label.py` | suivent un animal à partir des clics (repris de [SAMannot](https://github.com/gergelydinya/SAMannot), MIT) |
| `stat/` | les mesures et les tableaux (ci-dessous) |

Tout va dans le dossier `1_flair_output/` de la vidéo : images extraites, carnets, masques, PDF, vidéo de tracking et journaux. FLAIR lit la vidéo d'origine sur place, sans la copier. Relancer l'étape 1 sur une vidéo déjà traitée est refusé : on renomme d'abord son dossier. Un calcul interrompu est mis de côté automatiquement. Relancer l'étape 2 remplace les masques gardés et la vidéo de tracking précédents.

</details>

<details>
<summary><b>Ce que nous avons changé dans FLAIR</b></summary>

519 des 581 lignes du notebook sont identiques. Le reste :

- le serveur n'a ni Colab ni écran : les affichages deviennent des fichiers ;
- 10 images par seconde en 1 920 px (`fps=10,scale=1920:-2`) ;
- un dossier par vidéo et des réglages en ligne de commande, avec les valeurs des auteurs par défaut ;
- des fichiers de diagnostic pour voir à quel moment un animal est perdu ;
- des ajouts : cliquer l'animal quand FLAIR échoue (il fusionnait une mère et son petit), et garder le temps de chaque image.

</details>

<details>
<summary><b>Les tableaux (stat/)</b></summary>

| Programme | Ce qu'il produit | Quand |
|---|---|---|
| `infos_masques.py` | `infos_masques.csv` : taille, morceaux, recouvrement, IoU de chaque masque (lu par la sélection d'images) | automatique |
| `recap_videos.py <vidéo>` | la ligne de la vidéo dans `resultats/recap_videos.csv` | automatique, à la fin de FLAIR |
| `viz.py` | une figure par piste : score dans le temps, meilleure image et dernière du top | à la main |

Le récapitulatif a une ligne par vidéo. Il donne la qualité de la vidéo, les temps de calcul, le nombre de pistes proposées et gardées, et les images où deux pistes se chevauchent (IoU > 0,5, seuil provisoire). Il note aussi la présence d'une mère avec son petit, le vol (zone, date, drone), l'annotation manuelle et la cohérence entre les deux. Trois colonnes se remplissent à la main : `laura_nb_individus_identifies`, `laura_id_dugong` et `remarque`. On les garde quand la ligne est refaite. Tous les tableaux sont en CSV. Seul le classeur des vols est lu en `.xlsx`.

```
cd /marbec-data/megafauna-deep/indonesia/photoID
ID=<date>_<vidéo>
S=resultats/<site>/$ID/${ID}_2_frame_selection
venv_sift/bin/python etapes/1_flair/stat/viz.py --score $S/${ID}_score/${ID}_scores_simples.csv \
       --recadrages $S/${ID}_recadrages/${ID}_recadrages_orientes.csv --masques $S/${ID}_seuils/${ID}_tous_les_masques_avec_raison.csv \
       --video $ID --sortie divers/figures_$ID
```

</details>

<details>
<summary><b>Limites et pistes d'amélioration</b></summary>

- Pas de test automatique pour FLAIR, qui demande un GPU : seul le récapitulatif est testé.
- Le PDF montre des boîtes, 9 images au hasard par piste : une piste plus courte n'y apparaît pas. Au-delà de 7 pistes gardées, les couleurs de la vidéo de tracking se répètent.
- Une vidéo annotée à la main compte comme « non trouvée par FLAIR », même si le masque est bon.
- Sources : [FLAIR](https://github.com/conservation-technology-group/FLAIR) (MIT), [SAM 2](https://github.com/facebookresearch/sam2) (Apache 2.0), CLIP `openai/clip-vit-base-patch32` (MIT, licence des poids non vérifiée), SAMannot (MIT).

**Pistes d'amélioration (non appliquées)**

- Donner à CLIP un carré complet : il ne regarde que le centre de la boîte, et un animal allongé y perd jusqu'aux deux tiers de sa longueur.
- Faire tourner CLIP sur le GPU.
- Additionner les phrases « dugong » pour une mère et son petit (option `--somme_cibles`, désactivée).
- Mesurer l'effet sur le tracking des 10 images par seconde et de la mémoire de SAM 2 vidée toutes les 3 s.
- Comparer le seuil de chevauchement à ce que l'on voit sur la vidéo.

</details>
