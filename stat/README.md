# stat : les figures des tests de qualité

Ces scripts refont les 48 figures qui contrôlent chaque étape de la chaîne (plan de test du stage). Un dossier par étape, puis un dossier par mesure. Chaque script dit en tête ce qu'il lit, ce qu'il écrit et comment le lancer.

## Lancer

Sur Marbec-GPU, depuis le dossier de travail (le dépôt y est cloné sous `code/`), avec le Python de `venv_flair` (numpy, matplotlib, OpenCV) :

```
P=venv_flair/bin/python
$P code/stat/8_matching_inter/criteres_de_decision/criteres_meme_individu.py
$P code/stat/8_matching_inter/criteres_de_decision/decision_pour_une_piste.py "20251110_DJI_0495 p1"
```

- **Ce qu'ils lisent** : les mesures déjà faites dans le dossier de travail (`RACINE` de `config/chemins.py`) : `resultats_tests/`, `photo_id/` et `divers/`. Rien n'y est modifié.
- **Où ils écrivent** : `RACINE/stat/<étape>/<mesure>/`, le même chemin que le script, mais hors du dépôt. Les figures ne sont donc jamais dans Git. Ce dossier est calculé par `dossiers.py`.
- **Autre dossier de travail** : variable d'environnement `PHOTOID_RACINE`.
- **Fiches de tout un matching** : `$P code/stat/8_matching_inter/criteres_de_decision/decision_pour_une_piste.py lancement divers/<lancement>` fait une fiche par piste « oui » ou « doute » à vérifier, contre les pistes des autres vidéos. `<lancement>` est le dossier donné à `lancer_appariement.sh`, avec `TOUTES_LES_IMAGES=1`. Exception à la règle ci-dessus : tout s'écrit dans `divers/<lancement>/fiches/` (les fiches, `fiches_oui_doute.pdf`, `decisions.txt`). Un dossier `fiches/` existant n'est jamais écrasé.

## Les scripts

| Étape | Mesure | Scripts |
|---|---|---|
| 1_collecte | `exploitables_selon_drone_et_reflets/` | `tableau_drone_reflets.py` |
| 2_flair1 | `confiance_classe_dugong/` | `confiance_clip_au_fil_de_la_video.py`, `confiance_clip_des_objets.py` |
| 2_flair1 | `objets_ecartes_par_la_taille/` | `objets_ecartes_par_la_taille.py` |
| 2_flair1 | `pistes_videos_non/` | `pistes_proposees_videos_non.py` |
| 2_flair1 | `pistes_videos_oui/` | `pistes_proposees_selon_animaux.py` |
| 2_flair1 | `temps_selon_duree_et_animaux/` | `temps_de_calcul_flair_selon_animaux.py` |
| 3_flair2 | `pistes_etape2_par_animal/` | `pistes_obtenues_par_animal.py` |
| 3_flair2 | `temps_selon_duree_et_pistes/` | `temps_etape2_selon_duree_et_pistes.py` |
| 3_flair2 | `videos_a_annoter/` | `videos_annotees_selon_animaux.py` |
| 4_filtrage | `masques_elimines_par_filtre/` | `cascade_des_filtres_masques.py` |
| 4_filtrage | `masques_selon_duree_video/` | `masques_par_piste_selon_duree.py` |
| 4_filtrage | `reflets_au_fil_de_la_video/` | `reflets_au_fil_de_la_video.py` |
| 5_tri | `criteres_au_fil_de_la_video/` | `nettete_au_fil_de_la_video.py`, `contraste_au_fil_de_la_video.py`, `profondeur_au_fil_de_la_video.py`, `solidite_au_fil_de_la_video.py` |
| 5_tri | `criteres_dans_le_top10/` | `criteres_du_top10_toutes_les_pistes.py` |
| 5_tri | `score_au_fil_de_la_video/` | `score_et_top10_au_fil_de_la_video.py` |
| 6_sift | `effet_edge_threshold/` | `edge_threshold_sift.py` |
| 6_sift | `points_pres_du_bord/` | `points_retires_pres_du_bord.py` |
| 6_sift | `reponse_bonnes_et_mauvaises_images/` | `contraste_des_points_sift.py`, `contraste_des_points_toutes_pistes.py` |
| 6_sift | `reponse_selon_le_score/` | `reponse_selon_le_score_sift.py` |
| 6_sift | `taille_des_points/` | `taille_des_points_sift.py` |
| 6_sift | `temps_de_calcul/` | `temps_de_calcul_sift.py` |
| 7_matching_intra | `marge_ransac/` | `marge_de_ransac_sift.py` |
| 7_matching_intra | `max_inliers_par_piste/` | `max_inliers_par_piste_classement.py`, `max_inliers_par_piste_histogramme.py` |
| 7_matching_intra | `pistes_reconnues/` | `pistes_reconnues_en_barres.py` |
| 7_matching_intra | `seuil_lowe/` | `seuil_de_lowe_sift.py` |
| 7_matching_intra | `seuil_reponse/` | `seuil_de_reponse_sift.py` |
| 7_matching_intra | `temps_de_calcul/` | `temps_de_comparaison_sift.py` |
| 8_matching_inter | `animaux_vus_une_fois/` | `animaux_vus_une_fois_en_barres.py` |
| 8_matching_inter | `criteres_de_decision/` | `criteres_meme_individu.py`, `decision_pour_une_piste.py` |
| 8_matching_inter | `distance_mediane/` | `distance_inliers_par_piste_exemple.py` |
| 8_matching_inter | `distance_top1_selon_verification/` | `distance_top1_selon_verification.py` |
| 8_matching_inter | `inliers_par_piste_de_reference/` | `inliers_par_piste_exemple.py` |
| 8_matching_inter | `seuil_reponse_top5/` | `seuil_de_reponse_entre_pistes.py` |
| 8_matching_inter | `tableau_pistes/` | `carte_des_pistes.py` (cartes piste contre piste, à partir de `tableau_pistes.xlsx`) |
| 8_matching_inter | `top1_et_top5/` | `bonnes_et_mauvaises_reponses.py`, `top1_top5_contre_hasard.py` |
| 9_hors_tableau | `seuil_d_inliers/` | `seuil_d_inliers_hasard.py` |

Fichiers communs : `article.py` (style article : Times, légende au-dessus du graphe, nombres à la française ; test : `python stat/article.py`), `style_article.py` (police et couleurs), `mesures_videos_masques.py` (mesures par vidéo, lues par les figures de FLAIR et du filtrage) et `dossiers.py` (où lire et où écrire).

## Vérifier

`python tests/test_stat.py` vérifie l'en-tête de chaque script, qu'il s'importe sans données, et qu'il écrit hors du dépôt. Les figures elles-mêmes ne sont pas testées : elles demandent les données du serveur.
