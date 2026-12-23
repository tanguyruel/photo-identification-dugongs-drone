"""Rôle   : dit si un seuil sur la réponse des points SIFT (kp.response) fait perdre des inliers entre dugongs différents,
         et combien il en fait perdre entre images du même dugong (top 5 de chaque piste jugée).
Entrée : les paires d'images déjà comparées entre pistes (apparier_entre_pistes), lues seulement ; images et masques.
Sortie : seuil_de_reponse_entre_pistes.png, .pdf et .csv, à côté du programme. Rien d'autre n'est écrit.
Usage  : python seuil_de_reponse_entre_pistes.py
"""
import argparse
import csv
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
sys.path.insert(0, ICI)
from article import article  # noqa: E402

BASE = RACINE
APPARIEMENT = os.path.join(BASE, "divers", "SIFT_entre_pistes", "apparier_entre_pistes")
SCORES = os.path.join(BASE, "resultats_tests", "5_matching", "inliers_par_piste_de_reference",
                      "score_par_piste_de_reference.csv")
SORTIE = os.path.join(FIGURES, "seuil_de_reponse_entre_pistes")
PAIRES = 5                              # meilleures paires d'images par piste jugée et par catégorie
SEUIL_INLIERS = 5                       # seuil d'inliers retenu (ligne 31)
PARTS_RETIREES = range(0, 100, 10)      # les seuils retirent 0, 10, ... 90 % des points de toutes les images
CATEGORIES = (("oui", "#0072B2", "même dugong"), ("non", "#D55E00", "dugong différent (connu)"))
LIEN = "https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_feature2d/py_sift_intro/py_sift_intro.markdown"


def lire(chemin):
    """Lit un CSV.

    Args:
        chemin (str): fichier CSV avec en-têtes.

    Returns:
        list: une ligne par dictionnaire.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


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


def choisir(pistes, piste_de, I, J, a, b, lowe):
    """Choisit, sans seuil, les meilleures paires de chaque piste jugée avec le même dugong et avec un autre.

    Args:
        pistes (dict): {piste: [indices des images]}.
        piste_de (dict): {indice d'image: piste}.
        I, J (np.ndarray): images de chaque paire comparée.
        a, b (np.ndarray): inliers dans un sens et dans l'autre.
        lowe (np.ndarray): appariements de Lowe du meilleur sens.

    Returns:
        tuple: (pistes jugées ; {"oui": paires distinctes, "non": paires distinctes}, numéros de lignes du npz).
    """
    fiche = {(l["piste_query"], l["piste_de_reference"]): l["meme_animal"] for l in lire(SCORES)}
    jugees = sorted({q for (q, _), meme in fiche.items() if meme == "oui"})
    paires = {c: set() for c, _, _ in CATEGORIES}
    for q in jugees:
        dans_i = np.isin(I, pistes[q])
        lignes = np.nonzero(dans_i | np.isin(J, pistes[q]))[0]
        autre = np.where(dans_i[lignes], J[lignes], I[lignes])
        meme = np.array([fiche.get((q, piste_de[int(g)]), "") for g in autre])
        for c in paires:
            l = lignes[meme == c]
            garde = l[meilleures_paires(I[l], J[l], np.maximum(a[l], b[l]), a[l] + b[l], lowe[l], PAIRES)]
            paires[c].update(int(n) for n in garde)
    assert all(paires.values()), "STOP : une catégorie n'a aucune paire"
    return jugees, {c: sorted(v) for c, v in paires.items()}


def dessiner(seuils, moyennes, parts, gardes):
    """Dessine les trois courbes en fonction du seuil.

    Args:
        seuils (list): valeurs de kp.response.
        moyennes (dict): {catégorie: inliers moyens par seuil}.
        parts (dict): {catégorie: % de paires avec au moins SEUIL_INLIERS inliers, par seuil}.
        gardes (list): points gardés par image, par seuil.

    Returns:
        Figure: la figure, prête pour article().
    """
    fig, axes = plt.subplots(3, 1, figsize=(13, 13), sharex=True)
    for c, couleur, nom in CATEGORIES:
        axes[0].plot(seuils, moyennes[c], "o-", color=couleur, label=nom)
        axes[1].plot(seuils, parts[c], "o-", color=couleur, label=nom)
    axes[2].plot(seuils, gardes, "o-", color="#999999")
    noms = ("inliers par paire\n(moyenne)", "paires avec au moins\n%d inliers (%%)" % SEUIL_INLIERS, "points gardés\npar image")
    hauts = (max(max(v) for v in moyennes.values()) * 1.15, 105, max(gardes) * 1.15)  # 105 : un % ne dépasse pas 100, la marge garde le point entier
    for ax, nom, haut in zip(axes, noms, hauts):
        ax.set_ylabel(nom)
        ax.set_ylim(0, haut)
        ax.xaxis.set_major_locator(MultipleLocator(0.005))
        ax.set_xlabel("seuil sur la réponse du point (kp.response) : les points en dessous sont retirés")
        ax.tick_params(labelbottom=True)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=3)
    return fig


def main():
    """Choisit les paires, les recompare à chaque seuil, contrôle le seuil nul et dessine.

    Returns:
        None.
    """
    sys.path.insert(0, os.path.join(DEPOT, "etapes", "4_matching"))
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
    z = np.load(os.path.join(APPARIEMENT, "paires_interpistes.npz"))
    I, J = z["indice_i"].astype(int), z["indice_j"].astype(int)
    a, b = z["inliers_i_vers_j"].astype(int), z["inliers_j_vers_i"].astype(int)
    lowe = np.where(a >= b, z["lowe_i_vers_j"], z["lowe_j_vers_i"]).astype(int)
    jugees, paires = choisir(pistes, piste_de, I, J, a, b, lowe)

    besoin = sorted({int(g) for v in paires.values() for n in v for g in (I[n], J[n])})
    points, descripteurs = {}, {}
    ST.PTS, ST.DES, ST.LONG = [None] * len(images), [None] * len(images), [None] * len(images)
    for g in besoin:
        im, m = ST.pretraiter(images[g]["fichier"], images[g]["masque"])
        points[g], descripteurs[g] = ST.points_sift(im, m)
        ST.LONG[g] = int(max(np.ptp(np.nonzero(m)[1]) + 1, np.ptp(np.nonzero(m)[0]) + 1))
    reponses = np.array([q.response for g in besoin for q in points[g]])
    print("%d pistes jugées ; paires : %d même dugong, %d différents ; %d images ; réponse de %.4f à %.4f" %
          (len(jugees), len(paires["oui"]), len(paires["non"]), len(besoin), reponses.min(), reponses.max()), flush=True)

    apparieur = cv2.BFMatcher(cv2.NORM_L2)
    seuils = [float(np.percentile(reponses, part)) for part in PARTS_RETIREES]   # 0 % = le minimum : rien n'est retiré
    moyennes, parts = ({c: [] for c in paires} for _ in range(2))
    gardes, detail = [], []
    for part, seuil in zip(PARTS_RETIREES, seuils):
        for g in besoin:
            ok = np.array([q.response >= seuil for q in points[g]], bool)
            ST.PTS[g] = np.float32([q.pt for q, k in zip(points[g], ok) if k]).reshape(-1, 2)
            ST.DES[g] = descripteurs[g][ok] if descripteurs[g] is not None else None
        gardes.append(float(np.mean([len(ST.PTS[g]) for g in besoin])))
        for c, v in paires.items():
            inliers = [max(ST.sens_detail(int(I[n]), int(J[n]), apparieur)["inliers"],
                           ST.sens_detail(int(J[n]), int(I[n]), apparieur)["inliers"]) for n in v]
            if part == 0:
                assert inliers == [int(max(a[n], b[n])) for n in v], "STOP : sans seuil, inliers différents de ceux enregistrés"
            moyennes[c].append(float(np.mean(inliers)))
            parts[c].append(100.0 * np.mean([x >= SEUIL_INLIERS for x in inliers]))
            detail += [(c, piste_de[int(I[n])], images[int(I[n])]["image"], piste_de[int(J[n])], images[int(J[n])]["image"],
                        part, round(seuil, 5), x) for n, x in zip(v, inliers)]
        print("%2d %% retirés, seuil %.4f : même %.1f inliers, différents %.1f ; >= %d : %.0f %% et %.0f %%" %
              (part, seuil, moyennes["oui"][-1], moyennes["non"][-1], SEUIL_INLIERS, parts["oui"][-1], parts["non"][-1]),
              flush=True)

    with open(SORTIE + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        ecrire = csv.writer(f)
        ecrire.writerow(["meme_animal", "piste_1", "image_1", "piste_2", "image_2", "part_retiree_pct", "seuil_kp_response",
                         "inliers"])
        ecrire.writerows(detail)

    def trois(serie):
        return "%.1f sans seuil, %.1f à 50 %% retirés, %.1f à 90 %%" % (serie[0], serie[5], serie[9])

    fig = dessiner(seuils, moyennes, parts, gardes)
    fig._legende = (
        "Inliers du top 5 selon le seuil sur la réponse des points SIFT",
        "Pour les %d pistes jugées, les %d meilleures paires d'images avec le même dugong (%d paires distinctes) et avec un "
        "dugong différent et connu (%d paires), choisies sans seuil puis recomparées à chaque seuil. Les dugongs non "
        "identifiés ne sont pas pris.\n"
        "kp.response mesure le contraste d'un point détecté par SIFT. Les seuils retirent 0, 10, ... 90 %% des points des %d "
        "images utilisées. Méthode : %s\n"
        "Inliers moyens, dugongs différents : %s. Même dugong : %s. Les paires étant fixées, on ne voit pas celles "
        "qu'un seuil ferait monter à leur place."
        % (len(jugees), PAIRES, len(paires["oui"]), len(paires["non"]), len(besoin), LIEN, trois(moyennes["non"]),
           trois(moyennes["oui"])))
    fig._legende_en_haut = True
    article(fig, SORTIE + ".png")
    print("écrit : %s.png" % SORTIE)


if __name__ == "__main__":
    main()
