"""Rôle   : ligne 26 du plan de test : pour une piste query, les inliers par image de chaque piste de référence.
Entrée : score_par_piste_de_reference.csv (déjà calculé, aucun calcul SIFT).
Sortie : un graphe en barres par piste de PISTES, en .png et .pdf, à côté du programme.
Usage  : python inliers_par_piste_exemple.py [tableau.csv] [dossier_de_sortie]
"""
import csv
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
from article import article  # noqa: E402
TABLEAU = os.path.join(RACINE, "resultats_tests", "5_matching", "inliers_par_piste_de_reference",
                       "score_par_piste_de_reference.csv")

# Réglages à modifier ici.
PISTES = ["20251105_DJI_20251105123244_0001_V p1",  # notre piste exemple (animal inconnu)
          "20251110_DJI_0495 p1"]                   # une piste d'un animal connu
AFFICHEES = 10
COULEURS = {"oui": ("#0072B2", "même animal"), "non": ("#E69F00", "autre animal connu"), "inconnu": ("#BBBBBB", "animal inconnu")}
SORTIE = "20251105_DJI_20251105123244_0001_V_piste1_inliers_par_piste.png"


def lire_pistes(tableau):
    """Range les lignes du tableau par piste query, de la meilleure référence à la moins bonne.

    Args:
        tableau (str): score_par_piste_de_reference.csv.

    Returns:
        dict: piste query -> liste de lignes, rang 1 en premier.
    """
    pistes = {}
    with open(tableau, encoding="utf-8-sig", newline="") as f:
        for ligne in csv.DictReader(f):
            pistes.setdefault(ligne["piste_query"], []).append(ligne)
    for lignes in pistes.values():
        lignes.sort(key=lambda l: int(l["rang"]))
    return pistes


def ecarts_des_animaux_connus(pistes):
    """Pour chaque piste query qui a une autre piste du même animal : avance du même animal sur le meilleur des autres.

    Args:
        pistes (dict): sortie de lire_pistes.

    Returns:
        dict: piste query -> inliers par image d'avance (négatif si le même animal n'est pas devant).
    """
    ecarts = {}
    for q, lignes in pistes.items():
        meme = [float(l["inliers_par_image"]) for l in lignes if l["meme_animal"] == "oui"]
        autres = [float(l["inliers_par_image"]) for l in lignes if l["meme_animal"] != "oui"]
        if meme and autres:
            ecarts[q] = max(meme) - max(autres)
    return ecarts


def main(tableau=TABLEAU, dossier=FIGURES):
    pistes = lire_pistes(tableau)
    lots = [pistes[q][:AFFICHEES] for q in PISTES]
    maximum = max(float(l["inliers_par_image"]) for lot in lots for l in lot)

    fig, axes = plt.subplots(len(PISTES), 1, figsize=(13, 5.5 * len(PISTES)), squeeze=False)
    for ax, q, lot in zip(axes.flat, PISTES, lots):
        y = range(len(lot))
        valeurs = [float(l["inliers_par_image"]) for l in lot]
        barres = ax.barh(y, valeurs, 0.75, color=[COULEURS[l["meme_animal"]][0] for l in lot],
                         edgecolor="black", linewidth=0.5)
        ax.bar_label(barres, labels=[f"{v:.1f}".replace(".", ",") for v in valeurs], padding=2)
        ax.set_yticks(y, [l["piste_de_reference"] + (" (même vol)" if l["meme_vol"] == "1" else "") for l in lot])
        ax.invert_yaxis()
        ax.set_xlim(0, maximum * 1.12)
        animal = lot[0]["animal_query"]
        animal = "animal inconnu" if animal == "inconnu" else animal.replace("dugong", "dugong ")
        ax.set_title(f"Piste testée : {q} ({animal}, {lot[0]['images_query']} images)", loc="right")
        ax.set_xlabel("inliers par image (moyenne)")
        ax.set_ylabel("piste de référence")
    axes[0, 0].legend(handles=[Patch(facecolor=c, edgecolor="black", label=nom) for c, nom in COULEURS.values()],
                      loc="lower right", bbox_to_anchor=(1, 1.08), ncol=3, frameon=False)

    ecarts = ecarts_des_animaux_connus(pistes)
    devant = sum(e > 0 for e in ecarts.values())
    plus_serree = min(ecarts, key=ecarts.get)
    animaux = len({pistes[q][0]["animal_query"] for q in ecarts})
    fig._legende = (
        f"Quelles pistes de référence ressemblent le plus à la piste testée (les {AFFICHEES} premières sur {len(pistes[PISTES[0]])})",
        "Une piste = les images d'un même animal dans une vidéo. Un inlier = un point SIFT retrouvé sur deux images, "
        "à une place cohérente.\n"
        "Calcul : pour chaque image de la piste testée, on garde l'image de la piste de référence qui donne le plus "
        "d'inliers. La barre est la moyenne de ces maximums.\n"
        "Lecture : plus la barre est longue, plus les deux pistes se ressemblent. En haut, l'animal testé est inconnu : "
        "on ne peut pas dire si la réponse est juste. En bas, il est connu : on peut le vérifier.\n"
        f"Résultat : la vérification est possible pour {len(ecarts)} pistes testées. La première barre est le même animal "
        f"dans {devant} cas sur {len(ecarts)}. Cas le plus serré : {plus_serree}"
        f"({ecarts[plus_serree]:.1f} inlier d'avance).\n".replace(f"{ecarts[plus_serree]:.1f}", f"{ecarts[plus_serree]:.1f}".replace(".", ",")) +
        f"Limites : une piste de référence avec beaucoup d'images obtient plus facilement un grand score. "
        f"Ces {len(ecarts)} essais ne portent que sur {animaux} animaux.")
    fig._legende_en_haut = True

    sortie = os.path.join(dossier, SORTIE)
    article(fig, sortie)
    print(f"écrit : {sortie} ; {devant}/{len(ecarts)} en tête ; écart le plus petit : {plus_serree} ({ecarts[plus_serree]:.2f})")


if __name__ == "__main__":
    main(*sys.argv[1:])
