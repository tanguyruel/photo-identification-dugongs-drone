# Étape 4 : comparer les pistes (matching)

Pour chaque piste, on cherche les images d'autres pistes qui lui ressemblent le plus. Le programme classe les paires. Vous jugez si c'est le même animal. Les mots « paire candidate », « correspondance proposée » et « identité confirmée » sont définis dans le [README principal](../../README.md).

| Entre | Sort |
|---|---|
| les images retenues par la sélection, les identités déjà connues | le top 5 de chaque piste, dans `<date>_<vidéo>_4_matching_output/` |

## Lancer

`main.py` affiche la commande quand les images sont prêtes et que `resultats/identites_pistes.csv` existe :

```
bash etapes/4_matching/lancer_appariement.sh <sortie> <identites.csv> <vidéo> [<vidéo> ...]
```

On donne toutes les vidéos à comparer entre elles. `main.py` y met celles de `videos_a_traiter.csv` qui ont des images retenues, et seulement elles. Le SIFT d'une vidéo déjà faite est réutilisé. Le matching s'arrête s'il avait été fait avec d'autres réglages. `<sortie>` est un dossier neuf (`divers/sift_<date>`), avec le journal `sift.log`.

## Comment ça marche

Si deux pistes montrent le même animal, certaines de leurs images partagent des points-clés. Comparer toutes les images entre elles prendrait trop de temps. On représente donc chaque piste par quelques images.

1. On part des images retenues par la sélection (le top 10 % de chaque piste).
2. Dans chaque piste, [SIFT](../3_sift) compare toutes ces images entre elles.
3. On garde les 20 paires qui ont le plus de points communs, parmi celles dont les deux images sont séparées d'au moins 5 secondes. Les images de ces 20 paires représentent la piste. Il y en a 40 au maximum, souvent moins, car une image revient dans plusieurs paires.
4. On compare ces images avec celles de toutes les autres pistes, sans condition de temps.
5. Pour chaque piste, on affiche les 5 meilleures paires, classées par nombre d'inliers (le meilleur des deux sens de comparaison). Les identités connues n'entrent pas dans ce classement.

Les 5 lignes d'une piste sont 5 paires d'images. Ce ne sont pas forcément 5 pistes différentes : une même piste peut revenir plusieurs fois.

Une piste qui n'a aucune paire à 5 secondes d'écart est sautée, avec un message dans le journal.

### Lire le résultat

Dans `<date>_<vidéo>_4_matching_output/`, on trouve un tableau par lancement, avec les pistes de la vidéo. Les anciens tableaux restent. Le tableau de toutes les pistes est dans `<sortie>/top5_interpistes/`. La colonne `categorie` dit ce que l'on sait déjà :

| Valeur | Sens |
|---|---|
| même animal, même vol ou autre vol | deux vidéos différentes, déjà identifiées comme un même animal |
| autre animal, même vidéo ou autre vidéo | elles sont identifiées comme deux animaux différents |
| animal non identifié | au moins une des deux est `inconnu`. S'affiche aussi pour deux pistes d'un même animal dans une même vidéo : regarder alors `animal_piste` et `animal_autre` |

Pour remplir le fichier des identités, voir [les deux fichiers à remplir](../../README.md#les-deux-fichiers-à-remplir).

Le dossier `<sortie>/apparier_entre_pistes/` contient aussi les totaux par couple de pistes. Ils dépendent du nombre d'images : regarder les moyennes avant de comparer.

### Chercher un animal revu : les tableaux piste contre piste

Ce programme écrit un classeur avec une ligne et une colonne par piste. La feuille `top` donne le plus grand nombre d'inliers d'une paire d'images entre deux pistes. La feuille `moyenne` donne la moyenne des paires d'images comparées. Plus une case est foncée, plus les deux pistes se ressemblent. La case grise compare la piste avec elle-même, sur les paires d'images séparées d'au moins 5 s : leur maximum dans `top`, leur moyenne dans `moyenne`. Il ne relance pas SIFT. Il faut un lancement fait avec `TOUTES_LES_IMAGES=1` ([toutes les images retenues](#comparer-toutes-les-images-retenues)) : il refuse les autres.

```
venv_sift/bin/python etapes/4_matching/tableau_pistes.py --matching <sortie>/apparier_entre_pistes --identites <identites.csv> --sortie <sortie>/tableau_pistes.xlsx
```

Une case est verte quand la valeur atteint le seuil du « oui » (meilleure paire : 10 inliers ; moyenne : 0,75). Elle est jaune quand la valeur dépasse le seuil du « non » (7 ; 0,34). La réponse est « oui » si les deux seuils du « oui » sont atteints, « non » si aucun seuil du « non » n'est dépassé, « doute » dans les autres cas. Une case colorée est une piste à regarder, pas une preuve que c'est le même animal. Les planches servent à vérifier.

Pour juger à l'œil les couples « oui » et « doute » de deux vidéos différentes dont une piste au moins n'est pas identifiée :

```
venv_sift/bin/python etapes/4_matching/planches_paires.py <sortie> --oui-doute <sortie>/planches_oui_doute.pdf
```

Le PDF montre, pour chaque couple, la paire d'images qui a le plus d'inliers, les « oui » en premier. `<sortie>` doit venir d'un lancement avec `TOUTES_LES_IMAGES=1`.

## Voir les paires

Le lanceur dessine aussi les paires, avec un trait vert par point commun. Elles sont dans `<sortie>/` :

| Dossier | Une image par piste, avec |
|---|---|
| `planches_intra/` | ses 20 meilleures paires à 5 secondes d'écart ou plus, celles qui choisissent ses images |
| `planches_inter/` | ses 5 meilleures paires avec d'autres pistes, avec l'animal connu de chaque côté |

Chaque paire a son nombre d'inliers écrit au début de son titre. Pour refaire les dessins d'un ancien lancement :

```
cd /marbec-data/megafauna-deep/indonesia/photoID
venv_sift/bin/python etapes/4_matching/planches_paires.py <sortie> [--echelle 1.0]
```

`<sortie>` est le dossier d'un lancement. Les images qu'il a comparées doivent être encore en place. Le programme refuse d'écraser des planches. Il s'arrête en erreur si une paire redessinée n'a plus les inliers du tableau. Avec `--exemple image.jpg`, il écrit seulement l'image des points communs du [README principal](../../README.md#résultats). Avec `--candidates image.jpg`, il écrit l'image des paires les plus fortes entre pistes sans identité, dans un même vol et entre deux vols.

## Comparer toutes les images retenues

Par défaut, les images de ses 20 meilleures paires représentent une piste. On peut comparer à la place toutes ses images retenues :

```
TOUTES_LES_IMAGES=1 bash etapes/4_matching/lancer_appariement.sh <sortie> <identites.csv> <vidéo> [<vidéo> ...]
```

Essai sur 37 vidéos (49 pistes comparées, 16 cœurs), jugé sur les 7 pistes d'animaux connus et revus :

| | Images des 20 meilleures paires | Toutes les images retenues |
|---|---|---|
| images comparées | 1 247 | 4 788 |
| paires | 0,76 million | 11,1 millions |
| durée de la comparaison | 1 minute | 14 minutes |
| meilleure paire du bon animal | 7 / 7 | 7 / 7 |
| bon animal dans le top 5 | 35 / 35 | 35 / 35 |
| écart médian entre le bon animal et le meilleur autre animal connu (inliers) | 9 | 8 |

Les meilleures paires du bon animal sont les mêmes dans les deux cas. Avec plus d'images, ce sont les paires d'autres animaux qui montent. On garde donc le réglage par défaut. L'essai ne porte que sur deux animaux.

## Les paramètres

| Nom dans le code | Valeur | Ce qu'il règle | Si on l'augmente |
|---|---|---|---|
| `--paires` | 20 | paires d'une même piste qui servent à choisir ses images | plus d'images comparées, calcul plus long |
| `--ecart` | 5 s | écart de temps minimal entre les deux images d'une paire | des images plus différentes |
| `--toutes-les-images` | désactivé | compare toutes les images retenues, et plus seulement celles des 20 paires | (voir plus haut) |
| `--k` | 5 | nombre de paires affichées par piste | liste plus longue à relire |
| `--processus` | 16 dans le lanceur | calculs en parallèle | plus rapide, si la machine suit |

Les réglages SIFT sont ceux de l'[étape 3](../3_sift) (100 points, 7 px). Il n'y a pas de seuil « même animal », car on n'en a validé aucun. On lit seulement le classement, qui peut se tromper ([résultats](../../README.md#résultats)).

## Détails

<details>
<summary><b>Les fonctions : ce qui entre, ce qui sort</b></summary>

| Fonction | Ce qui entre | Ce qui sort |
|---|---|---|
| `apparier_entre_pistes.choisir_les_images_de_chaque_piste` | les paires de chaque piste (étape 3) | les images qui représentent la piste |
| `tableau_candidates.animal_de_chaque_piste` | le fichier des identités | l'animal connu de chaque piste |
| `tableau_candidates.garder_meilleures` | le classement des paires | les 5 meilleures paires de chaque piste |
| `tableau_candidates.mettre_le_top_en_forme` | ces paires et les identités | le tableau à lire |
| `planches_paires.empiler_les_paires` | des paires d'images | les paires dessinées, les unes sous les autres |
| `planches_paires.dessiner_la_paire_la_plus_forte` | des groupes de paires du top 5 | une image avec la plus forte de chaque groupe, pour le README |
| `planches_paires.dessiner_les_couples_a_verifier` | les paires comparées et les identités | le PDF des couples « oui » ou « doute » |
| `regle_meme_individu.repondre` | la meilleure paire et la moyenne d'un couple | « oui », « non » ou « doute » |
| `avancement_sift_et_matching.avancement_sift_et_matching` | le score de la vidéo et les lancements déjà faits | où en sont SIFT et le matching (étapes 3 et 4), pour `main.py` |

Les arguments de chaque fonction sont décrits dans le code.

</details>

<details>
<summary><b>Limites et pistes d'amélioration</b></summary>

Limites :

- Les images qui représentent une piste peuvent se ressembler beaucoup.
- Le classeur des vols identifie les animaux par vol et sur certaines images, pas par piste : le fichier des identités n'est sûr que là où quelqu'un a pu rattacher le nom à la piste.
- Le classement a été jugé sur deux animaux seulement ([évaluation préliminaire](../../README.md#résultats)).

Idées pour la suite, pas encore dans le code :

- Comparer des groupes de pistes, et plus seulement deux pistes à la fois.
- Vérifier que les points communs sont au même endroit du dos.
- Prendre la moyenne des deux sens de comparaison, au lieu du meilleur.
- Tenir compte de la distance médiane des inliers et du niveau de marquage de l'animal.
- Utiliser un index ANNOY pour aller plus vite quand il y aura beaucoup d'images.
- Réunir plus d'animaux connus pour mieux juger le classement.

</details>

<details>
<summary><b>Littérature</b></summary>

- [HotSpotter](https://github.com/Erotemic/hotspotter) (licence Apache 2.0) : un dépôt voisin, qui n'est plus maintenu. Aucun code n'en est repris, et l'article qu'il joint n'a pas été vérifié ici.

</details>
