# Étape 3 : SIFT, les marques d'un animal d'une image à l'autre

On vérifie que les marques d'un animal se retrouvent d'une image à l'autre dans la même piste. Cela sert à choisir les images qui représentent la piste, quand on compare les pistes entre elles ([matching](../4_matching)).

| Entre | Sort |
|---|---|
| les images retenues par la sélection | le nombre de points communs de chaque paire d'images, des planches de contrôle |

## Lancer

Cette étape n'a pas de commande à elle. `../4_matching/lancer_appariement.sh` (étape 4) lance les deux étapes.

## Comment ça marche

SIFT repère des points-clés : de petits détails contrastés. Il cherche les mêmes détails sur une autre image. Un inlier est un point commun confirmé : les deux images le placent de façon cohérente.

En sortie, dans `<date>_<vidéo>_3_sift_output/<date>_<vidéo>_points/` (chaque nom ci-dessous est précédé de `<date>_<vidéo>_`) :

| Fichier | Contenu |
|---|---|
| `images.csv` | une ligne par image, avec son nombre de points |
| `paires.npz` | pour chaque paire : nombre d'inliers et d'appariements dans les deux sens, écart en secondes |
| `qualite_par_image.csv` | à quel point chaque image s'apparie aux autres |
| `planches/` | les 3 meilleures paires de chaque piste à 5 secondes d'écart ou plus, un trait par point commun |
| `resume.md`, `parametres.json` | résumé et réglages utilisés |

## Les paramètres

Ils sont tous dans `REGLAGES`, en tête de `fonctions_sift.py`, et l'étape 4 utilise les mêmes.

| Nom dans le code | Valeur | Ce qu'il règle | Si on l'augmente |
|---|---|---|---|
| `points` (`--points`) | 100 | nombre de points gardés par image, les plus contrastés | plus de points, calcul plus long |
| `taille_max_px` (`--taille-max`) | 7 px | taille maximale d'un point | plus de points sur les reflets |
| `contraste` | 0,02 | contraste minimal pour qu'un détail compte | moins de points |
| `arete` | 30 | tolérance aux points posés sur une ligne | plus de points de ce type |
| `max_cote_px` | 700 px | taille de l'image analysée (un petit recadrage est agrandi 2 fois au plus) | plus de détails, calcul plus long |
| `erosion_part` | 1 % | bord du masque retiré | on s'éloigne du contour |
| `flou_part` | 5 % | échelle de l'éclairage que l'on efface | on garde aussi des variations plus larges |
| `lowe` | 0,8 | à quel point un appariement doit se détacher des autres | plus d'appariements, dont plus de faux |
| `ransac_px` | 5 px | écart toléré entre deux points censés correspondre | plus tolérant |
| `echelle_facteur` | 2 | changement de taille accepté entre deux images | |
| `rotation_max_deg` | 30° | rotation acceptée entre deux images | |

On garde un point seulement s'il est plus loin du bord du masque que sa propre taille.

Nous avons retenu 100 points et la limite de 7 px : avec 10 px, il y avait plus de points sur les reflets. Les autres réglages viennent des notebooks SIFT de référence.

## Quand les points tombent à côté de la cicatrice

SIFT garde les 100 points les plus contrastés. Ils ne tombent pas toujours sur la cicatrice qui identifie l'animal. L'opérateur trace alors une boîte, et SIFT ne cherche plus ses points que dans cette zone, sur toutes les images de la piste.

1. Ouvrir `carnet_boite_cicatrice.ipynb` dans JupyterLab (noyau « Python (flair) »). Tracer la boîte sur 1 à 3 images de la piste, prises dans `…_top10_par_piste.csv` (les seules que l'étape 4 reçoit).
2. Écrire une ligne par boîte dans un CSV, par exemple `resultats/boites_sift.csv`. Les quatre nombres sont ceux qui suivent `--boite` dans la commande affichée par le carnet.

```
video,piste,image,x0,y0,x1,y1
```

`video` est le nom `<date>_<vidéo>`. Le fichier peut porter les boîtes de plusieurs vidéos : celles des autres vidéos sont laissées de côté et nommées à l'écran.

3. Relancer l'étape 3 avec les boîtes, depuis le dossier de travail. `SEL` est le dossier `…_2_frame_selection` de la vidéo, `ID` son nom `<date>_<vidéo>`. Si le dépôt est cloné sous `code/`, écrire `code/etapes/…`.

```
venv_sift/bin/python etapes/3_sift/sift_avec_boites.py --boites resultats/boites_sift.csv --etape 3 \
    --scores-csv $SEL/${ID}_score/${ID}_top10_par_piste.csv --recadrages-dossier $SEL/${ID}_recadrages \
    --sortie <dossier neuf>
```

Pour l'étape 4, on met `--etape 4` et les options de [`lancer_appariement.sh`](../4_matching/lancer_appariement.sh) (ligne « SIFT inter-pistes »).

La boîte est notée en fractions du masque, puis reportée sur chaque image, élargie de 30 px. Cela suppose des recadrages orientés (tête à droite) et à la même échelle. Les autres pistes ne changent pas.

**Essai sur une vidéo, une boîte, les 10 meilleures images d'une piste (45 paires) :**

| | 100 points de toute l'image | points de la zone |
|---|---|---|
| inliers par paire, médiane | 0 | 3 |
| inliers par paire, maximum | 7 | 34 |

Contre deux autres pistes de la même vidéo, aucune des 100 paires n'atteint 5 inliers avec la zone.

**Limites :**

- Une seule vidéo et une seule boîte. L'étape 4 avec boîtes n'est testée que sur des images inventées.
- Le contrôle contre les autres pistes est en partie mécanique : sur certaines de leurs images, la zone tombe sur une surface lisse, sans point.
- Les boîtes de plusieurs images sont réunies en un seul rectangle : deux cicatrices éloignées donnent toute la zone entre elles.
- Le report suppose que le masque montre la même partie du corps : un animal à moitié immergé décale la zone.
- Les planches ne tiennent pas compte de la boîte : à l'étape 3, les cercles orange sont les points sans boîte ; `planches_paires.py` s'arrête sur une étape 4 faite avec une boîte.
- Le carnet (noyau « flair ») et les étapes 3 et 4 (`venv_sift`) n'ont pas la même version d'OpenCV : les points affichés peuvent différer (non mesuré).
- Il faut regarder où tombent les inliers.

**Autotests** (`--autotest`, images inventées) : ils vérifient que les points restent dans la boîte, qu'une tache faible de la boîte reçoit un point, qu'avec une boîte égale à toute l'image on retrouve les points de la chaîne, et qu'une piste sans boîte ne change pas.

## Détails

<details>
<summary><b>Les fonctions : ce qui entre, ce qui sort</b></summary>

| Fonction | Ce qui entre | Ce qui sort |
|---|---|---|
| `fonctions_sift.pretraiter` | un recadrage et son masque | l'image en gris, à 700 px, éclairage aplati |
| `fonctions_sift.points_sift` | cette image et son masque | les points-clés et leur description |
| `fonctions_sift.sens_detail` | deux images | les inliers de la première vers la seconde |
| `fonctions_sift.lire_identites` | le fichier des identités | ses lignes, une case vide ou `Inconnu` écrite `inconnu` |
| `points_cles_dans_la_piste.rassembler_les_images` | la liste des images et leurs recadrages | les images rangées piste par piste |
| `points_cles_dans_la_piste.lister_les_paires` | ces images | toutes les paires d'une même piste |
| `points_cles_dans_la_piste.qualite_par_image_de_la_piste` | les résultats des paires | pour chaque image, avec combien d'autres elle s'apparie |
| `points_cles_dans_la_piste.planches` | les meilleures paires | les planches de contrôle |

Les arguments de chaque fonction sont décrits dans le code.

</details>

<details>
<summary><b>Programmes</b></summary>

| Programme | Rôle |
|---|---|
| `preparer_entrees_points_cles.py` | rassemble les images du top ; pour le matching, note aussi l'animal et le vol de chaque piste (« inconnu » si nouvelle) |
| `points_cles_dans_la_piste.py` | compare toutes les paires d'images d'une piste, dans les deux sens |
| `fonctions_sift.py` | les réglages et les fonctions SIFT, partagés avec l'étape 4 |
| `carnet_boite_cicatrice.ipynb` | tracer à la souris la boîte où SIFT doit chercher |
| `boite_cicatrice_sift.py` | les points d'une image dans la boîte ; utilisé par le carnet |
| `sift_avec_boites.py` | lance l'étape 3 ou 4 avec les boîtes |

</details>

<details>
<summary><b>Littérature (boîte tracée à la main)</b></summary>

« Citation vérifiée » : la référence existe. Sauf mention, le texte n'a pas été relu. La recherche a été faite avec un moteur web, pas avec Google Scholar.

| Référence | Lien avec la boîte | Statut |
|---|---|---|
| Cheema G. S., Anand S. *Automatic detection and recognition of individuals in patterned species.* [arXiv:2005.02905](https://arxiv.org/pdf/2005.02905) | HotSpotter et Wild-ID demandent une région d'intérêt tracée à la main, pour que SIFT ne soit pas gêné par le fond | lu (page 4) |
| Bolger D. T. et al. (2012). *A computer-assisted system for photographic mark–recapture analysis.* Methods in Ecology and Evolution 3(5) : 813–822. doi:10.1111/j.2041-210X.2012.00212.x | Wild-ID, photo-identification fondée sur SIFT | citation vérifiée |
| Crall J. P. et al. (2013). *HotSpotter, patterned species instance recognition.* WACV 2013 | appariement de points-clés contre une base ; code : [Erotemic/hotspotter](https://github.com/Erotemic/hotspotter) (licence non trouvée) | citation vérifiée |

Ces outils tracent une région pour enlever le fond. Notre boîte cible une cicatrice à l'intérieur de l'animal. Le tracé à la souris utilise [ipympl](https://github.com/matplotlib/ipympl) (BSD-3-Clause).

</details>

<details>
<summary><b>Limites et pistes d'amélioration</b></summary>

Limites :

- Les images d'une même piste se ressemblent beaucoup : ses paires ne comptent pas comme des preuves séparées, et ne montrent pas qu'on saura reconnaître l'animal sur une autre vidéo.
- SIFT retrouve des détails locaux, pas forcément des marques propres à un animal : un reflet ou une texture commune à deux dugongs peut aussi donner des points communs.
- Beaucoup de points communs ne suffisent pas à prouver que c'est le même animal. Il faut regarder les images.
- RANSAC tire au hasard, et on ne l'a lancé qu'avec une seule graine.

Idées pour la suite, pas encore dans le code :

- Ajuster le nombre de points-clés au nombre de cicatrices : moins de points pour un animal peu marqué.
- Placer les points sur un masque moyen de la piste, pour repérer les marques qui reviennent.

</details>
