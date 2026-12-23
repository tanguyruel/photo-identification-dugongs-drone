"""Rôle   : montre, pour chaque piste jugée, la distance entre inliers de la bonne réponse (top 1) et des meilleures mauvaises réponses.
Entrée : par_piste.csv (pistes jugées) et distance_top5_par_piste.csv (paires d'images), lus seulement.
Sortie : distance_top1_selon_verification.png, .pdf et .csv, à côté du programme.
Usage  : python distance_top1_selon_verification.py
"""
import csv
import os
import statistics
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
BASE = RACINE
sys.path.insert(0, ICI)
from article import article  # noqa: E402

PISTES = os.path.join(BASE, "resultats_tests", "5_matching", "top1_top5_contre_identifications", "par_piste.csv")
PAIRES = os.path.join(FIGURES, "..", "distance_mediane", "distance_top5_par_piste.csv")
SORTIE = os.path.join(FIGURES, "distance_top1_selon_verification")
# valeur de meme_animal, colonne de contrôle dans par_piste.csv, couleur, nom, décalage vertical
REPONSES = (("oui", "inliers_meme_animal", "#0072B2", "même dugong (top 1, bonne réponse)", -0.27),
            ("non", "inliers_autre_animal_connu", "#D55E00", "autre dugong connu", 0.0),
            ("inconnu", "inliers_animal_inconnu", "#999999", "dugong non identifié", 0.27))
LIEN = "https://github.com/opencv/opencv/blob/4.x/doc/py_tutorials/py_feature2d/py_matcher/py_matcher.markdown"


def lire(chemin):
    """Lit un CSV.

    Args:
        chemin (str): fichier CSV avec en-têtes.

    Returns:
        list: une ligne par dictionnaire.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def meilleure_distance(paires):
    """Garde les paires qui ont le plus d'inliers et résume leur distance.

    Args:
        paires (list): couples (inliers, distance médiane des inliers).

    Returns:
        tuple: (inliers maximum, médiane des distances à ce maximum, nombre de paires à ce maximum).
    """
    maximum = max(n for n, _ in paires)
    distances = [d for n, d in paires if n == maximum]
    return maximum, statistics.median(distances), len(distances)


assert meilleure_distance([(5, 200.0), (4, 100.0), (5, 100.0)]) == (5, 150.0, 2)


def mesurer():
    """Calcule la distance des trois réponses de chaque piste jugée et contrôle les inliers.

    Returns:
        list: {piste, animal, oui, non, inconnu}, chaque réponse = sortie de meilleure_distance.
    """
    jugees = [l for l in lire(PISTES) if l["condition"] == "toutes" and int(l["candidates_du_meme_animal"]) > 0]
    paires = lire(PAIRES)
    sortie = []
    for j in jugees:
        ligne = {"piste": j["piste"], "animal": j["animal"]}
        for reponse, colonne, _, _, _ in REPONSES:
            ligne[reponse] = meilleure_distance([
                (int(p["inliers"]), float(p["distance_mediane"])) for p in paires
                if p["piste_query"] == j["piste"] and p["meme_animal"] == reponse and p["distance_mediane"]])
            assert ligne[reponse][0] == int(j[colonne]), f"STOP : inliers différents de par_piste.csv pour {j['piste']} ({reponse})"
        assert ligne["oui"][0] > max(ligne["non"][0], ligne["inconnu"][0]), f"STOP : le top 1 n'est pas le bon dugong pour {j['piste']}"
        sortie.append(ligne)
    return sortie


def dessiner(pistes):
    """Dessine un point par piste et par réponse.

    Args:
        pistes (list): sortie de mesurer.

    Returns:
        Figure: la figure, prête pour article().
    """
    n = len(pistes)
    fig, ax = plt.subplots(figsize=(16 / 2.54, 5.6))
    fig.subplots_adjust(left=0.40, right=0.97, top=0.93, bottom=0.13)
    for reponse, _, couleur, nom, decalage in REPONSES:
        x = [l[reponse][1] for l in pistes]
        ax.plot(x, [i + decalage for i in range(n)], "o", color=couleur, markersize=5, label=nom)
        for i, l in enumerate(pistes):
            _, distance, paires = l[reponse]
            texte = f"{distance:.0f}" + (f" ({paires} paires)" if paires > 1 else "")
            ax.text(distance + 2, i + decalage, texte, va="center", ha="left")
    for i in range(n - 1):
        ax.axhline(i + 0.5, color="#DDDDDD", linewidth=0.6)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{l['piste']}\n{l['animal'].replace('dugong', 'dugong ')}" for l in pistes])
    ax.set_ylabel("piste jugée (vidéo, piste, dugong)")
    ax.set_ylim(n - 0.5, -0.5)  # première piste en haut
    ax.tick_params(axis="y", length=0)
    valeurs = [l[r[0]][1] for l in pistes for r in REPONSES]
    ax.set_xlim(10 * int(min(valeurs) // 10) - 10, 10 * int(max(valeurs) // 10) + 50)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.tick_params(axis="x", labelrotation=90)
    ax.set_xlabel("distance médiane des inliers (distance L2 entre descripteurs SIFT)\nplus petite = points plus ressemblants")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.2, 1.0), ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.0)
    return fig


def main():
    """Mesure, écrit le tableau, dessine et écrit la figure.

    Returns:
        None.
    """
    pistes = mesurer()
    n = len(pistes)
    with open(SORTIE + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        ecrire = csv.writer(f)
        ecrire.writerow(["piste", "animal", "reponse", "inliers_max", "distance_mediane", "paires_au_maximum"])
        for l in pistes:
            for r in REPONSES:
                ecrire.writerow([l["piste"], l["animal"], r[0], l[r[0]][0], round(l[r[0]][1], 2), l[r[0]][2]])
    bonnes = [l["oui"][1] for l in pistes]
    mauvaises = [l[r][1] for l in pistes for r in ("non", "inconnu")]
    plus_petites = sum(l["oui"][1] < min(l["non"][1], l["inconnu"][1]) for l in pistes)
    presque = sum(0 <= l["oui"][1] - min(l["non"][1], l["inconnu"][1]) < 1 for l in pistes)
    fig = dessiner(pistes)
    fig._legende = (
        "Bonnes et mauvaises réponses : à quelle distance sont les inliers ?",
        f"Chaque ligne est une piste dont le dugong est identifié à la main et a au moins une autre piste. Le top 1 est la paire "
        f"d'images avec le plus d'inliers : pour ces {n} pistes, c'est le bon dugong. On le compare à la meilleure paire avec un "
        "autre dugong connu et avec un dugong non identifié, qui peut être le même.\n"
        "Un point est la distance médiane des inliers d'une paire. La distance compare les descripteurs SIFT de deux points "
        "(sans unité) : plus elle est petite, plus les points se ressemblent. Si plusieurs paires ont le même maximum d'inliers "
        "(parmi les 5 meilleures de chaque piste comparée), on prend la médiane de leurs distances. "
        f"Méthode : {LIEN}\n"
        f"La bonne réponse a la distance la plus petite pour {plus_petites} pistes sur {n} (et à moins de 1 de la plus petite pour "
        f"{presque} autre). Les bonnes réponses vont de "
        f"{min(bonnes):.0f} à {max(bonnes):.0f}, les autres de {min(mauvaises):.0f} à {max(mauvaises):.0f} : les distances se "
        f"recouvrent, un seuil sur la distance seule ne les sépare pas. {n} pistes ne donnent pas un taux général.")
    fig._legende_en_haut = True
    article(fig, SORTIE + ".png")
    print(f"écrit : {SORTIE}.png ; {n} pistes ; bonne réponse la plus proche : {plus_petites}/{n} ; "
          f"bonnes {min(bonnes):.1f}-{max(bonnes):.1f} ; autres {min(mauvaises):.1f}-{max(mauvaises):.1f}")


if __name__ == "__main__":
    main()
