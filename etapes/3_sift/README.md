# Étape 3 : SIFT, les marques d'un animal d'une image à l'autre

On vérifie que les marques d'un animal se retrouvent d'une image à l'autre **de la même piste**. Cela sert à choisir les images qui représenteront la piste quand on compare les pistes entre elles ([matching](../4_matching)).

| Entre | Sort |
|---|---|
| les images retenues par la sélection | le nombre de points communs de chaque paire d'images, des planches de contrôle |

## Lancer

Rien à lancer à part : le script de l'étape 4, `../4_matching/lancer_appariement.sh`, enchaîne les deux étapes.

## Comment ça marche

SIFT repère des **points-clés** (petits détails contrastés) et cherche les mêmes sur une autre image. Un **inlier** est un point commun confirmé : les deux images le placent de façon cohérente.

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

Un point n'est gardé que s'il est plus loin du bord du masque que sa propre taille.

Les 100 points et la limite de 7 px sont les réglages retenus : avec 10 px, il y avait plus de points sur les reflets. Les autres viennent des notebooks SIFT de référence.

## Détails

<details>
<summary><b>Les fonctions : ce qui entre, ce qui sort</b></summary>

| Fonction | Ce qui entre | Ce qui sort |
|---|---|---|
| `fonctions_sift.pretraiter` | un recadrage et son masque | l'image en gris, à 700 px, éclairage aplati |
| `fonctions_sift.points_sift` | cette image et son masque | les points-clés et leur description |
| `fonctions_sift.sens_detail` | deux images | les inliers de la première vers la seconde |
| `fonctions_sift.lire_identites` | le fichier des identités | ses lignes, une case vide ou `Inconnu` écrite `inconnu` |
| `points_cles_dans_la_piste.construire` | la liste des images et leurs recadrages | les images rangées piste par piste |
| `points_cles_dans_la_piste.paires` | ces images | toutes les paires d'une même piste |
| `points_cles_dans_la_piste.qualite` | les résultats des paires | pour chaque image, avec combien d'autres elle s'apparie |
| `points_cles_dans_la_piste.planches` | les meilleures paires | les planches de contrôle |

Chaque fonction a ses arguments détaillés dans le code, juste sous son nom.

</details>

<details>
<summary><b>Programmes</b></summary>

| Programme | Rôle |
|---|---|
| `preparer_entrees_points_cles.py` | rassemble les images du top ; pour le matching, note aussi l'animal et le vol de chaque piste (« inconnu » si nouvelle) |
| `points_cles_dans_la_piste.py` | compare toutes les paires d'images d'une piste, dans les deux sens |
| `fonctions_sift.py` | les réglages et les fonctions SIFT, partagés avec l'étape 4 |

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
