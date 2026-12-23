# Étape 2 : choisir les meilleures images

Une piste contient souvent plus de mille images. Beaucoup sont inutilisables : animal coupé, masque raté, reflets. Cette étape garde les 10 % d'images où l'on a le plus de chances de voir les marques de l'animal.

| Ce qui entre | Ce qui sort |
|---|---|
| les masques de FLAIR et la vidéo 4K | dans `<date>_<vidéo>_2_frame_selection/` : la liste des images retenues (`…_score/…_top10_par_piste.csv`, `…` = `<date>_<vidéo>`) et leurs recadrages |

## Lancer

```
cd /marbec-data/megafauna-deep/indonesia/photoID
bash etapes/2_frame_selection/lancer_selection.sh <vidéo> [<vidéo> ...]
```

En général, on ne tape pas cette commande : `main.py` la prépare. Le programme traite les vidéos l'une après l'autre. Chaque vidéo reçoit son dossier `…_2_frame_selection/`. Il contient `…_seuils/`, `…_recadrages/`, `…_mesures/`, `…_score/` et le journal `…_chaine.log`. Le programme n'écrase jamais une sélection finie : pour la refaire, on renomme son dossier. Il faut environ 1 h 40 pour 38 vidéos.

## Comment ça marche

Cette étape fait quatre opérations, chacune avec ses paramètres. On a choisi la plupart des valeurs à la main. Elles restent à calibrer.

### 1. On écarte les mauvais masques

On regarde seulement la silhouette trouvée par FLAIR, en 1 920 px. Une image qui échoue à plusieurs tests est comptée au premier seulement. Les nombres viennent de 39 vidéos, soit 85 142 images au départ.

| On écarte l'image si | Parce que | Écartées | Il en reste |
|---|---|---|---|
| le masque est en plusieurs morceaux | FLAIR s'est trompé | 3 912 | 81 230 |
| plus de 5 % du masque est sur un autre animal | on mesurerait le voisin | 5 320 | 75 910 |
| on ne sait pas de quel côté est la tête | on ne peut pas repérer le dos | 12 591 | 63 319 |
| l'animal touche le bord de l'image | il est coupé | 949 | 62 370 |
| le masque change beaucoup depuis l'image d'avant | le tracking a sauté | 3 834 | 58 536 |
| il n'y avait pas de masque à l'image d'avant | on ne peut pas vérifier | 59 | 58 477 |
| la piste est celle d'un petit | on n'identifie pas les jeunes | 9 284 | 49 193 |

On repère la tête avec deux indices : l'étranglement avant la queue, et la largeur des deux bouts. Si les deux indices ne désignent pas le même bout, on ne sait pas où est la tête. C'est le cas aussi si le premier indice est trop faible (`ECART_MIN`).

La raison de chaque image est notée dans `…_seuils/…_tous_les_masques_avec_raison.csv`.

On repère un petit à la taille de ses masques. Sa piste est nettement plus courte que la plus grande de la vidéo, en longueur médiane.

**Les paramètres**

| Nom dans le code | Valeur | Ce qu'il règle | Si on l'augmente | Fichier |
|---|---|---|---|---|
| `RECOUVREMENT_MAX` | 5 % | part du masque tolérée sur un autre animal | on garde plus d'animaux qui se chevauchent | `seuils_absolus_masques.py` |
| `ECART_MIN` | 0,25 | certitude demandée sur le côté de la tête | on écarte plus d'images | `orienter_masques.py` |
| `SURFACE_MIN` | 2 000 px en 4K (500 en 1 920) | taille minimale d'un masque | on écarte les animaux lointains | `orienter_masques.py` |
| `DISTANCE_BORD` | 3 px | à quelle distance on « touche » le bord | on écarte plus d'images | `forme_masques.py` |
| `CONTACT_BORD_MAX_PCT` | 2 % | part du contour tolérée au bord | on garde plus d'animaux coupés | `forme_masques.py` |
| `IOU_MIN` (`--iou-min`) | 0,7 | ressemblance demandée avec l'image d'avant (1 = identique) | on écarte plus d'images | `seuils_absolus_masques.py` |
| `SEUIL_PETIT` | 0,70 | un petit mesure moins que cette part du plus grand | plus de pistes comptées comme petits | `forme_masques.py` |

Le 2 % du bord a été fixé avant de voir les résultats. Pour les petits, 0,75 a été jugé trop haut.

### 2. On recadre l'animal

On découpe l'animal dans l'image 4K. On le tourne pour que la tête soit à droite, puis on coupe la queue. On relit l'image 4K avec la même commande ffmpeg que FLAIR : c'est bien l'image du masque. On n'écarte rien ici.

| Nom dans le code | Valeur | Ce qu'il règle | Si on l'augmente | Fichier |
|---|---|---|---|---|
| `MARGE_PX` | 12 px | bord du masque retiré avant de mesurer | on mesure plus loin du contour | `recadrages_orientes.py` |
| `RATIO_COU` | 0,50 | la queue est coupée là où le corps devient plus étroit que cette part de sa largeur maximale | on retire plus de queue | `orienter_masques.py` |
| `MARGE` | 10 px | bord gardé autour du corps dans le recadrage | recadrage plus large, animal plus petit pour SIFT | `orienter_masques.py` |

### 3. On écarte les reflets

On ramène d'abord le recadrage 4K à 400 px de long, pour comparer toutes les images à la même taille. On mesure sur cette version les reflets, la profondeur, la netteté et le contraste. Ces mesures portent sur la zone du dos : de 10 à 90 % de la longueur, sans les bords ni les nageoires. La solidité porte sur la silhouette entière du corps, nageoires retirées. On écarte l'image si 8 % ou plus de la zone du dos est blanche à cause du soleil.

Sur les 39 vidéos (49 193 images après les seuils), 3 669 images partent ainsi. 121 autres ne sont pas notées, car le recadrage ou une mesure est impossible. Il en reste 45 403.

| Nom dans le code | Valeur | Ce qu'il règle | Si on l'augmente | Fichier |
|---|---|---|---|---|
| `L_REF` | 400 px | longueur commune avant de mesurer | | `mesures_zone.py` |
| `PART_OUVERTURE` | 0,07 | taille des nageoires retirées, en part de la longueur | on retire des parties plus larges | `forme_masques.py` |
| `ZONES` | 10 à 90 %, marge de 10 % | la zone du dos | | `forme_masques.py` |
| `SEUIL_SATURE` | 240 sur 255 | à partir de quand un pixel est un reflet | on détecte moins de reflets | `mesures_zone.py` |
| `RAYON_HALO` | 2 px (à 400 px de long) | pixels voisins d'un reflet, laissés hors des 4 critères | on écarte plus de pixels | `mesures_zone.py` |
| `PART_FOND` | 5 % de la longueur | éclairage lent retiré avant de mesurer netteté et contraste | on garde aussi des variations plus larges | `mesures_zone.py` |
| `ZONE_MIN` | 500 px | surface minimale du dos pour pouvoir mesurer | plus d'images sans mesure | `mesures_zone.py` |
| `--reflets-max` | 8 % | part de reflets tolérée sur le dos | on garde plus d'images à reflets | `lancer_selection.sh` |

### 4. On note les images et on garde les meilleures

Chaque image reçoit quatre notes.

| Note | Ce qu'elle regarde | On préfère |
|---|---|---|
| profondeur | le rouge par rapport au vert, car le rouge disparaît dans l'eau (c'est une hypothèse) | une valeur haute |
| netteté | la finesse des détails | une valeur haute |
| solidité | les creux dans le masque | peu de creux |
| contraste | l'écart entre parties claires et sombres du dos | un écart faible |

On compare chaque note aux autres images de la même piste (même animal, même lumière). Le score est la somme des quatre notes, sans pondération. On garde les 10 % d'images les mieux notées de chaque piste, et au moins 40 images. Sur les 39 vidéos, on obtient 4 933 images, pour 52 pistes. Une vidéo n'en a aucune : toutes ses images ont trop de reflets.

| Nom dans le code | Valeur | Ce qu'il règle | Si on l'augmente | Fichier |
|---|---|---|---|---|
| `PART` (`--part`) | 10 % | taille du top | plus d'images retenues | `score_simple.py` |
| `MINIMUM` (`--minimum`) | 40 | nombre minimal d'images par piste | plus d'images sur les pistes courtes | `score_simple.py` |
| `PLAFOND_Z` | 3 | poids maximal d'une note très inhabituelle | une valeur aberrante pèse davantage | `score_simple.py` |

Sur un essai de 7 vidéos, retirer `PLAFOND_Z` ne change aucune image du top.

### Ce que veut dire « dans le top »

Le classement est propre à chaque piste. Une image retenue n'est pas forcément bonne : elle est seulement meilleure que les autres images de sa piste. On garde en entier une piste de 40 images notées ou moins.

Les quatre notes, leur poids égal et la part de 10 % sont des choix de travail. On n'a pas encore montré qu'une image mieux notée permet de mieux reconnaître l'animal.

## Détails

<details>
<summary><b>Les fonctions : ce qui entre, ce qui sort</b></summary>

| Fonction | Ce qui entre | Ce qui sort |
|---|---|---|
| `seuils_absolus_masques.mesurer_masque` | le contour d'un masque, la taille de l'image | tête repérée ou non, part du contour au bord |
| `seuils_absolus_masques.trier_les_masques` | les mesures des masques d'une vidéo, les pistes de petits | chaque masque avec « passe » ou sa raison d'écart |
| `seuils_absolus_masques.compter_par_groupe` | le résultat du tri | le bilan par vidéo ou par piste |
| `orienter_masques.analyser_forme` | un masque | où sont la tête, la queue, et si on peut s'y fier |
| `orienter_masques.orienter` | un masque | le corps tourné tête à droite, queue coupée |
| `recadrages_orientes.recadrer_une_video` | les masques gardés, la vidéo | une image et un masque par recadrage |
| `forme_masques.zone_de_mesure` | un masque tête à droite | la zone du dos |
| `forme_masques.forme_sans_nageoires` | un masque | la solidité, sans les nageoires |
| `forme_masques.pistes_petites` | les masques d'une vidéo | les pistes des petits |
| `forme_masques.contact_bord_pct` | un masque et sa place dans l'image | le pourcentage du contour au bord |
| `mesures_zone.mesurer_zone` | un recadrage et son masque | les quatre mesures et le pourcentage de reflets |
| `score_simple.garder_sous_reflets` | les images d'une piste, le seuil | les images sans trop de reflets |
| `score_simple.z_oriente` | les mesures d'une piste | les quatre notes comparées dans la piste |
| `score_simple.noter_les_images` | toutes les pistes | score, rang et « dans le top » pour chaque image |

Les arguments de chaque fonction sont décrits dans le code.

</details>

<details>
<summary><b>Pourquoi ces choix</b></summary>

- On trie les masques avant de recadrer, pour ne travailler que sur les images gardées.
- On les trie en 1 920 px, la taille à laquelle FLAIR les fait. Les agrandir n'apporte rien : sur 19 284 têtes repérées, aucune ne change de côté en 4K.
- On retire les nageoires pour la solidité, sinon l'eau entre une nageoire et le corps passerait pour un creux.
- On les retire aussi de la zone du dos, parce qu'une nageoire n'est pas le dos.
- On ne cherche plus les masques en deux parties reliées par un fil. Cela compliquait beaucoup pour écarter peu d'images (133 sur 13 348).

</details>

<details>
<summary><b>Les programmes</b></summary>

| Fichier | Rôle |
|---|---|
| `lancer_selection.sh` | enchaîne le tout |
| `avancement_selection.py` | dit à `main.py` si la sélection est à lancer, en cours ou faite |
| `seuils_absolus_masques.py` | écarter les mauvais masques |
| `recadrages_orientes.py` | recadrer l'animal |
| `mesures_zone.py` | les mesures |
| `score_simple.py` | reflets, score et top |
| `orienter_masques.py` | trouve la tête et coupe la queue |
| `forme_masques.py` | nageoires, zone du dos, bord de l'image, petits |

</details>

<details>
<summary><b>Limites et idées pour la suite</b></summary>

Limites :

- Un masque en deux parties reliées n'est mesuré que sur la plus grande.
- Les images retenues sont parfois presque identiques entre elles.

Idées pour la suite, pas encore dans le code :

- Ajuster le poids des notes avec un modèle mixte, `inliers ~ score + effet aléatoire par piste`.
- Pour cela, mesurer aussi des images mal notées, pas seulement le top.
- Essayer un seuil sur le score plutôt qu'un pourcentage par piste.

</details>

<details>
<summary><b>Références</b></summary>

| Source | Pour quoi |
|---|---|
| Bagchi et al. 2025, *Remote Sens. Ecol. Conserv.* 11(4) ([article](https://doi.org/10.1002/rse2.70001), [code](https://github.com/cvl-umass/save-the-whales), MIT) | mesures de baleines sur des masques de drone |
| Urian et al. 2015, *Mar. Mamm. Sci.* 31(1) ([lien](https://research-repository.st-andrews.ac.uk/handle/10023/6796)) | qualité des photos en photo-identification |
| Pech-Pacheco et al., ICPR 2000 ([explication](https://pyimagesearch.com/2015/09/07/blur-detection-with-opencv/)) | mesure de netteté |
| [OpenCV, contours](https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_imgproc/py_contours/py_contour_properties/py_contour_properties.markdown) | solidité |
| [pyaesthetics](https://prettywebsite.readthedocs.io/en/latest/_autosummary/pyaesthetics.contrast.contrast_rms.html), [aotools](https://aotools.readthedocs.io/en/latest/_modules/aotools/image_processing/contrast.html) | contraste |
| [Moskvyak](https://olgamoskvyak.github.io/portfolio/01-orientation) | orienter l'animal avant de comparer |

</details>
