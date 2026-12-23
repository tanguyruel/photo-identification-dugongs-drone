"""Rôle   : montre à partir de combien d'inliers le hasard (deux dugongs différents) ne trompe presque plus, face au même dugong.
Entrée : resultats_tests/3_frame_selection/score_et_reconnaissance/hasard/inliers.csv (écrit par mesure_hasard.py : pour chaque seuil, les paires
         qui l'atteignent, entre dugongs différents puis entre pistes du même dugong).
Sortie : seuil_d_inliers_hasard.png et .pdf, à côté du programme.
Usage  : python seuil_d_inliers_hasard.py [inliers.csv]
"""
import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
BASE = RACINE
sys.path.insert(0, ICI)
from article import article  # noqa: E402

CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    BASE, "resultats_tests", "3_frame_selection", "score_et_reconnaissance", "hasard", "inliers.csv")
SORTIE = os.path.join(FIGURES, "seuil_d_inliers_hasard.png")
BLEU, ORANGE, GRIS = "#0072B2", "#D55E00", "#EEEEEE"
INLIERS = range(3, 9)  # seuils montrés : 3 inliers ou plus, ..., 8 ou plus
BAS = 1e-3             # bas de l'axe logarithmique (pour 1 000 paires)


def mille(v):
    """Écrit un entier avec une espace insécable entre les milliers.

    Args:
        v (int): le nombre.

    Returns:
        str: par exemple « 956 480 ».
    """
    return f"{int(v):,}".replace(",", "\u00a0")


def lire(chemin):
    """Lit inliers.csv : pour chaque seuil, le nombre de paires qui l'atteignent, entre dugongs différents et pour le même dugong.

    Args:
        chemin (str): inliers.csv.

    Returns:
        dict: {inliers au moins: (paires de dugongs différents, paires du même dugong)} ; le seuil 0 donne les totaux.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        lignes = list(csv.reader(f))[1:]
    table = {int(l[0]): (int(l[1]), int(l[3])) for l in lignes}
    assert 0 in table and all(n in table for n in INLIERS), "STOP : seuils manquants dans " + chemin
    return table


def seuil_retenu(table):
    """Donne le plus petit nombre d'inliers que moins d'une paire de dugongs différents sur 1 000 atteint.

    Args:
        table (dict): résultat de lire().

    Returns:
        int: le seuil.
    """
    return min(n for n in table if n > 0 and 1000 * table[n][0] / table[0][0] < 1)


def dessiner(table, seuil):
    """Dessine, pour chaque seuil d'inliers, la part des paires qui l'atteignent (échelle logarithmique).

    Args:
        table (dict): résultat de lire().
        seuil (int): seuil retenu.

    Returns:
        Figure: la figure, prête pour article().
    """
    fig, ax = plt.subplots(figsize=(16 / 2.54, 3.4))  # largeur d'article : pas de mise à l'échelle
    x = np.arange(len(INLIERS))
    ax.axvspan(list(INLIERS).index(seuil) - 0.5, list(INLIERS).index(seuil) + 0.5, color=GRIS, zorder=0)
    for rang, (couleur, decalage) in enumerate(((ORANGE, -0.2), (BLEU, 0.2))):
        pour_mille = np.array([1000 * table[n][rang] / table[0][rang] for n in INLIERS])
        for xi, v, n in zip(x, pour_mille, INLIERS):
            if v > 0:
                ax.bar(xi + decalage, v, 0.38, color=couleur, zorder=2)
                ax.text(xi + decalage, v * 1.15, (f"{v:.1f}" if v >= 1 else f"{v:.2g}").replace(".", ","), ha="center", va="bottom", fontsize=7)
            else:  # un zéro ne se dessine pas en échelle logarithmique : on l'écrit
                ax.text(xi + decalage, BAS * 1.3, "0", ha="center", va="bottom", fontsize=7, color=couleur)
    ax.set_yscale("log")
    ax.set_ylim(BAS, 1000)
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1, 10, 100, 1000])
    ax.set_yticklabels(["0,001", "0,01", "0,1", "1", "10", "100", "1\u00a0000"])
    ax.minorticks_off()
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n} ou plus" for n in INLIERS])
    ax.set_xlabel("inliers entre deux images")
    ax.set_ylabel("paires pour 1 000 (échelle log)")
    ax.text(list(INLIERS).index(seuil), 1000 * 0.8, "seuil retenu", ha="center", va="top", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Patch(color=ORANGE, label="deux dugongs différents (hasard)"),
                       Patch(color=BLEU, label="le même dugong, deux pistes")],
              loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)
    return fig


def main():
    """Lit inliers.csv, dessine la figure et l'écrit à côté du programme.

    Returns:
        None.
    """
    table = lire(CSV)
    seuil = seuil_retenu(table)
    assert seuil in INLIERS, f"STOP : le seuil {seuil} sort des seuils montrés"
    diff, meme = table[0]
    fig = dessiner(table, seuil)
    part = f"{1000 * table[seuil][0] / diff:.1f}".replace(".", ",")
    fig._legende = (
        "Seuil d'inliers",
        "On forme toutes les paires entre une image d'une piste et une image d'une autre piste, sans tirage au hasard, parmi "
        "les 10 % d'images les mieux notées des pistes dont le dugong est identifié à la main (4 788 images). Pour chaque "
        "paire, on garde le nombre d'inliers, le meilleur des deux sens. Un inlier est un même détail retrouvé sur deux "
        f"images, à une place cohérente.\nOrange : {mille(diff)} paires de deux dugongs différents. Bleu : {mille(meme)} paires "
        "du même dugong sur deux pistes. Chaque barre est la part des paires qui atteignent au moins ce nombre d'inliers, pour "
        f"1 000 paires : {part} veut dire {mille(table[seuil][0])} paires sur {mille(diff)}. Seuil retenu : {seuil} inliers, car moins d'une paire "
        "de dugongs différents sur 1 000 l'atteint.")
    fig._legende_en_haut = True
    article(fig, SORTIE)
    print(f"écrit : {SORTIE} ; paires de dugongs différents {diff}, du même dugong {meme} ; seuil retenu {seuil} ; "
          f"{table[seuil][0]} paires différentes et {table[seuil][1]} paires du même dugong l'atteignent")


if __name__ == "__main__":
    main()
