"""Rôle   : ligne 27 du plan de test : pour chaque couple de pistes, les 5 meilleures paires d'images (inliers) et la
         distance médiane des inliers de chacune.
Entrée : le dossier apparier_entre_pistes (inliers déjà calculés), score_par_piste_de_reference.csv, les images des pistes.
Sortie : une grille (.png, .pdf), distance_top5_par_piste.csv et README.md, à côté du programme.
Usage  : python distance_inliers_par_piste_exemple.py [--figure]   (--figure : redessine depuis le CSV, sans calcul)
"""
import csv
import json
import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle


ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
from article import article  # noqa: E402
BASE = RACINE
APPARIEMENT = os.path.join(BASE, "divers", "SIFT_entre_pistes", "apparier_entre_pistes")
SCORES = os.path.join(BASE, "resultats_tests", "5_matching", "inliers_par_piste_de_reference",
                      "score_par_piste_de_reference.csv")

# Réglages à modifier ici.
PISTES = ["20251105_DJI_20251105123244_0001_V p1",  # notre piste exemple (animal inconnu)
          "20251110_DJI_0495 p1"]                   # une piste d'un animal connu
AFFICHEES = 10
PAIRES = 5  # meilleures paires d'images par couple de pistes
CSV = os.path.join(FIGURES, "distance_top5_par_piste.csv")
COULEURS = {"oui": ("#0072B2", "même animal"), "non": ("#E69F00", "autre animal connu"), "inconnu": ("#BBBBBB", "animal inconnu")}
SORTIE = "20251105_DJI_20251105123244_0001_V_piste1_distance_par_piste.png"




def meilleures_paires(i, j, inliers, somme, lowe, n):
    """Range les paires d'images avec le même départage que la chaîne et rend les n premières.

    Args:
        i, j (np.ndarray): indices des deux images de chaque paire.
        inliers (np.ndarray): inliers du meilleur sens.
        somme (np.ndarray): somme des inliers des deux sens.
        lowe (np.ndarray): appariements de Lowe du meilleur sens.
        n (int): nombre de paires gardées.

    Returns:
        np.ndarray: positions des paires retenues, la meilleure en premier.
    """
    return np.lexsort((j, i, -lowe, -somme, -inliers))[:n]


assert meilleures_paires(np.array([1, 1, 1]), np.array([2, 3, 4]), np.array([2, 3, 3]), np.array([4, 4, 5]),
                         np.array([9, 9, 9]), 2).tolist() == [2, 1]


def distances_des_inliers(ST, i, j, apparieur):
    """Distances entre descripteurs des inliers de l'image i vers l'image j.

    Args:
        ST (module): fonctions_sift, points et descripteurs chargés.
        i, j (int): indices des deux images.
        apparieur (cv2.BFMatcher): comparaison L2.

    Returns:
        np.ndarray: une distance par inlier.
    """
    detail = ST.sens_detail(i, j, apparieur)
    # sens_detail ne rend pas les distances : on refait Lowe (un pour un) et on vérifie qu'on a les mêmes points
    gardes = {}
    for paire in apparieur.knnMatch(ST.DES[i], ST.DES[j], k=2):
        if len(paire) == 2 and paire[0].distance < ST.REGLAGES["lowe"] * paire[1].distance:
            m = paire[0]
            if m.trainIdx not in gardes or m.distance < gardes[m.trainIdx].distance:
                gardes[m.trainIdx] = m
    points = np.float32([ST.PTS[i][m.queryIdx] for m in gardes.values()]).reshape(-1, 2)
    assert np.array_equal(points, detail["src"]), "STOP : appariements différents de ceux de la chaîne"
    return np.array([m.distance for m in gardes.values()])[detail["ok"]]


def lire(chemin):
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def mesurer():
    """Calcule, pour l'exemple et les pistes vérifiables, les 5 meilleures paires avec chaque piste de référence.

    Returns:
        list[dict]: une ligne par paire d'images retenue (colonnes du CSV).
    """
    sys.path.insert(0, os.path.join(DEPOT, "etapes", "4_matching"))
    import cv2
    import apparier_entre_pistes as AP
    ST = AP.ST

    p = json.load(open(os.path.join(APPARIEMENT, "parametres.json"), encoding="utf-8"))
    ST.REGLAGES.update(p["reglages_sift"])
    images = AP.charger_videos(argparse.Namespace(
        dossiers_sift=p["dossiers_sift"], scores_csv=p["scores_csv"], recadrages_dossier=p["recadrages"],
        points=p["points"], paires=p["paires_intra"], ecart=p["ecart_s"], toutes_les_images=p["toutes_les_images"]))[0]

    pistes, piste_de = {}, {}
    for l in lire(os.path.join(APPARIEMENT, "frames_par_piste.csv")):
        g = int(l["indice_global"])
        assert AP.nom_piste(images[g]) == l["piste"], "STOP : images rechargées différentes de celles comparées"
        pistes.setdefault(l["piste"], []).append(g)
        piste_de[g] = l["piste"]

    scores = lire(SCORES)
    verifiables = {l["piste_query"] for l in scores if l["meme_animal"] == "oui"}
    fiche = {(l["piste_query"], l["piste_de_reference"]): l for l in scores}

    z = np.load(os.path.join(APPARIEMENT, "paires_interpistes.npz"))
    I, J = z["indice_i"].astype(int), z["indice_j"].astype(int)
    a, b = z["inliers_i_vers_j"].astype(int), z["inliers_j_vers_i"].astype(int)
    lowe = np.where(a >= b, z["lowe_i_vers_j"], z["lowe_j_vers_i"]).astype(int)

    # 1. les 5 meilleures paires d'images de chaque couple de pistes (inliers déjà enregistrés)
    choisies = []  # (piste query, piste de référence, rang, image query, image de référence, ligne du npz)
    for q in sorted(verifiables | set(PISTES)):
        dans_i = np.isin(I, pistes[q])
        lignes = np.nonzero(dans_i | np.isin(J, pistes[q]))[0]
        autre = np.where(dans_i[lignes], J[lignes], I[lignes])
        ref = np.array([piste_de[int(g)] for g in autre])
        for r in np.unique(ref):
            l = lignes[ref == r]
            garde = l[meilleures_paires(I[l], J[l], np.maximum(a[l], b[l]), a[l] + b[l], lowe[l], PAIRES)]
            for rang, n in enumerate(garde, 1):
                k, o = (I[n], J[n]) if dans_i[n] else (J[n], I[n])
                choisies.append((q, str(r), rang, int(k), int(o), int(n)))

    # 2. points SIFT des seules images utiles
    besoin = sorted({g for c in choisies if max(a[c[5]], b[c[5]]) > 0 for g in (c[3], c[4])})
    ST.PTS, ST.DES, ST.LONG = [None] * len(images), [None] * len(images), [None] * len(images)
    for n, g in enumerate(besoin, 1):
        ST.PTS[g], ST.DES[g], ST.LONG[g] = ST.extraire(images[g]["fichier"], images[g]["masque"])
        if n % 100 == 0 or n == len(besoin):
            print(f"points SIFT : {n}/{len(besoin)} images", flush=True)

    # 3. médiane des distances des inliers de chaque paire
    apparieur = cv2.BFMatcher(cv2.NORM_L2)
    sorties = []
    for q, r, rang, k, o, n in choisies:
        inliers = int(max(a[n], b[n]))
        mediane = ""
        if inliers:
            i, j = (int(I[n]), int(J[n])) if a[n] >= b[n] else (int(J[n]), int(I[n]))
            d = distances_des_inliers(ST, i, j, apparieur)
            assert len(d) == inliers, f"STOP : {len(d)} inliers au lieu de {inliers} ({i}, {j})"
            mediane = round(float(np.median(d)), 2)
        f = fiche[q, r]
        sorties.append(dict(piste_query=q, animal_query=f["animal_query"], piste_de_reference=r,
                            animal_de_reference=f["animal_de_reference"], meme_animal=f["meme_animal"], rang_paire=rang,
                            image_query=images[k]["image"], image_de_reference=images[o]["image"], inliers=inliers,
                            distance_mediane=mediane))
    print(f"vérifié : {len(sorties)} paires, inliers identiques à ceux enregistrés")
    return sorties


def resumer(lignes):
    """Regroupe les paires par piste query puis par piste de référence, la référence au plus d'inliers en premier.

    Args:
        lignes (list[dict]): lignes du CSV.

    Returns:
        dict: piste query -> liste de couples (total d'inliers, distance médiane des 5, lignes).
    """
    groupes = {}
    for l in lignes:
        groupes.setdefault(l["piste_query"], {}).setdefault(l["piste_de_reference"], []).append(l)
    resume = {}
    for q, refs in groupes.items():
        couples = []
        for paires in refs.values():
            paires.sort(key=lambda l: int(l["rang_paire"]))
            d = [float(l["distance_mediane"]) for l in paires if l["distance_mediane"] != ""]
            couples.append((sum(int(l["inliers"]) for l in paires), float(np.median(d)) if d else float("inf"), paires))
        resume[q] = sorted(couples, key=lambda c: -c[0])
    return resume


def main():
    if "--figure" in sys.argv:
        lignes = lire(CSV)
    else:
        lignes = mesurer()
        with open(CSV, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, list(lignes[0]))
            w.writeheader()
            w.writerows(lignes)
    resume = resumer(lignes)

    verifiables = [q for q, cs in resume.items() if any(c[2][0]["meme_animal"] == "oui" for c in cs)]
    par_inliers = sum(resume[q][0][2][0]["meme_animal"] == "oui" for q in verifiables)
    par_distance = sum(min(resume[q], key=lambda c: c[1])[2][0]["meme_animal"] == "oui" for q in verifiables)
    animaux = len({resume[q][0][2][0]["animal_query"] for q in verifiables})

    fig, axes = plt.subplots(len(PISTES), 1, figsize=(13, 7 * len(PISTES)), squeeze=False)
    for ax, q in zip(axes.flat, PISTES):
        couples = resume[q][:AFFICHEES]
        for y, (_, _, paires) in enumerate(couples):
            for l in paires:
                x = int(l["rang_paire"]) - 1
                ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=COULEURS[l["meme_animal"]][0], alpha=0.35,
                                       edgecolor="white", linewidth=2))
                texte = (f"{float(l['distance_mediane']):.0f} ({l['inliers']} inl.)" if l["distance_mediane"] != ""
                         else "0 inlier")
                ax.text(x, y, texte, ha="center", va="center")
        ax.set_xlim(-0.5, PAIRES - 0.5)
        ax.set_ylim(len(couples) - 0.5, -0.5)
        ax.set_xticks(range(PAIRES), [str(n) for n in range(1, PAIRES + 1)])
        ax.set_yticks(range(len(couples)), [c[2][0]["piste_de_reference"] for c in couples])
        animal = couples[0][2][0]["animal_query"]
        animal = "animal inconnu" if animal == "inconnu" else animal.replace("dugong", "dugong ")
        ax.set_title(f"Piste testée : {q} ({animal})", loc="right")
        ax.set_xlabel("paire d'images (1 = le plus d'inliers)")
        ax.set_ylabel("piste de référence")
    axes[0, 0].legend(handles=[Patch(facecolor=c, alpha=0.35, label=nom) for c, nom in COULEURS.values()],
                      loc="lower right", bbox_to_anchor=(1, 1.06), ncol=3, frameon=False)

    fig._legende = (
        f"Les {PAIRES} meilleures paires d'images entre la piste testée et chaque piste de référence",
        "Chaque case est une paire d'images : une de la piste testée, une de la piste de référence.\n"
        "Dans la case : la médiane des distances des inliers (plus petite = points plus ressemblants), puis, "
        "entre parenthèses, le nombre d'inliers de la paire.\n"
        f"Les {AFFICHEES} pistes montrées sont celles qui ont le plus d'inliers sur leurs {PAIRES} paires.\n"
        f"Résultat sur {len(verifiables)} pistes vérifiables : la première piste est le même animal dans "
        f"{par_inliers} cas avec le total d'inliers, et dans {par_distance} cas avec la plus petite distance "
        f"(médiane des {PAIRES} cases).\n"
        f"Limites : une même image peut revenir dans plusieurs paires. Ces {len(verifiables)} cas ne portent que sur "
        f"{animaux} animaux.")
    fig._legende_en_haut = True
    article(fig, os.path.join(FIGURES, SORTIE))

    with open(os.path.join(FIGURES, "README.md"), "w", encoding="utf-8") as f:
        f.write("# Distance des inliers des 5 meilleures paires (ligne 27 du plan de test)\n\n"
                "Programme : `distance_inliers_par_piste_exemple.py` (`--figure` redessine sans calcul).\n"
                "Entrées : `divers/SIFT_entre_pistes/apparier_entre_pistes`, "
                "`resultats_tests/5_matching/inliers_par_piste_de_reference/score_par_piste_de_reference.csv`.\n\n"
                "| Colonne du CSV | Sens |\n|---|---|\n"
                "| `rang_paire` | 1 = la paire d'images avec le plus d'inliers pour ce couple de pistes |\n"
                "| `image_query`, `image_de_reference` | numéros des deux images |\n"
                "| `inliers` | inliers du meilleur sens de la paire |\n"
                "| `distance_mediane` | médiane des distances L2 entre descripteurs des inliers ; vide si aucun inlier |\n")

    print(f"écrit : {SORTIE} ; même animal premier : {par_inliers}/{len(verifiables)} par inliers, "
          f"{par_distance}/{len(verifiables)} par distance")


if __name__ == "__main__":
    main()
