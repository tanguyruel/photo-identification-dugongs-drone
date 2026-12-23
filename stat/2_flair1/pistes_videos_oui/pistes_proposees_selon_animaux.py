"""Rôle   : montre, pour chaque vidéo « yes » (quality_check du classeur des vols), le nombre de pistes proposées par FLAIR selon le nombre d'animaux annotés.
Entrée : photo_id/recap_videos.csv (colonnes nom_traitement, laura_quality_check, laura_nb_individus, pistes_proposees ; lecture seule).
Sortie : pistes_proposees_selon_animaux.png et .pdf, à côté du programme.
Usage  : python pistes_proposees_selon_animaux.py [recap_videos.csv]
"""
import collections
import csv
import os
import re
import statistics
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
BASE = RACINE
sys.path.insert(0, ICI)
from article import article  # noqa: E402

CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "photo_id", "recap_videos.csv")
SORTIE = os.path.join(FIGURES, "pistes_proposees_selon_animaux.png")
BLEU, ORANGE = "#0072B2", "#D55E00"


def rangs(valeurs):
    """Donne le rang de chaque valeur ; les ex aequo reçoivent la moyenne de leurs rangs.

    Args:
        valeurs (list[float]): les valeurs.

    Returns:
        list[float]: les rangs, à partir de 1.
    """
    triees = sorted(valeurs)
    return [triees.index(v) + (triees.count(v) + 1) / 2 for v in valeurs]


def spearman(x, y):
    """Calcule la corrélation de rangs de Spearman.

    Args:
        x (list[float]): première série.
        y (list[float]): seconde série, de même longueur.

    Returns:
        float: rho, entre -1 et 1.
    """
    return float(np.corrcoef(rangs(x), rangs(y))[0, 1])


assert rangs([10, 20, 20, 30]) == [1, 2.5, 2.5, 4]
assert abs(spearman([1, 2, 3], [2, 4, 9]) - 1) < 1e-9 and abs(spearman([1, 2, 3], [9, 4, 2]) + 1) < 1e-9


def charger():
    """Lit le CSV et garde les vidéos « yes » dont les deux nombres sont connus.

    Returns:
        tuple: (liste de (nom, animaux, pistes), nombre de vidéos « yes » écartées faute d'un nombre).
    """
    with open(CSV, encoding="utf-8-sig", newline="") as f:
        lignes = [l for l in csv.DictReader(f) if re.fullmatch(r"yes(\s*\(.*\))?", l["laura_quality_check"].strip().lower())]
    videos = [(l["nom_traitement"], int(l["laura_nb_individus"]), int(l["pistes_proposees"]))
              for l in lignes if l["laura_nb_individus"].strip().isdigit() and l["pistes_proposees"].strip().isdigit()]
    assert videos, "aucune vidéo « yes » avec les deux nombres"
    return videos, len(lignes) - len(videos)


def dessiner(videos):
    """Dessine un point par vidéo, avec la médiane et le nombre d'animaux pour repère.

    Args:
        videos (list[tuple]): (nom, animaux, pistes).

    Returns:
        Figure: la figure, prête pour article().
    """
    groupes = collections.defaultdict(list)
    for _, animaux, pistes in videos:
        groupes[animaux].append(pistes)
    fig, ax = plt.subplots(figsize=(16 / 2.54, 4))
    for animaux, pistes in groupes.items():
        compte = collections.Counter(pistes)
        for valeur, nb in compte.items():  # les vidéos de même valeur sont posées côte à côte
            ax.plot([animaux + 0.045 * (i - (nb - 1) / 2) for i in range(nb)], [valeur] * nb, "o", color=BLEU, markersize=6)
        ax.hlines(statistics.median(pistes), animaux - 0.3, animaux + 0.3, color="black", linewidth=1.4, zorder=3)
        ax.hlines(animaux, animaux - 0.3, animaux + 0.3, color=ORANGE, linestyle="--", linewidth=1, zorder=3)
    xs = sorted(groupes)
    ax.set_xticks(xs, [f"{x} {'animal' if x == 1 else 'animaux'}\n({len(groupes[x])} vidéos)" for x in xs])
    ax.set_xlim(xs[0] - 0.5, xs[-1] + 0.5)
    haut = max(v[2] for v in videos) + 2
    ax.set_ylim(-0.8, haut)
    # positions et noms donnés : article() garde alors les nombres de 10 en 10
    ax.set_yticks(range(0, haut + 1, 10), [str(v) for v in range(0, haut + 1, 10)])
    ax.yaxis.set_minor_locator(MultipleLocator(1))
    ax.set_xlabel("nombre d'animaux annotés à la main dans la vidéo")
    ax.set_ylabel("nombre de pistes proposées par FLAIR")
    ax.legend(handles=[plt.Line2D([0], [0], marker="o", linestyle="", color=BLEU, label="une vidéo"),
                       plt.Line2D([0], [0], color="black", linewidth=1.4, label="médiane"),
                       plt.Line2D([0], [0], color=ORANGE, linestyle="--", label="une piste par animal")],
              loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def main():
    """Charge les données, dessine la figure et l'écrit à côté du programme.

    Returns:
        None.
    """
    videos, ecartees = charger()
    rho = spearman([v[1] for v in videos], [v[2] for v in videos])
    ecrit = f"{rho:.2f}".replace(".", ",")
    zero = sorted(nom for nom, _, pistes in videos if pistes == 0)
    beaucoup = ", ".join(f"{nom} ({pistes})" for nom, _, pistes in sorted(videos, key=lambda v: -v[2]) if pistes >= 10)
    fig = dessiner(videos)
    fig._legende = (
        "Pistes proposées par FLAIR selon le nombre d'animaux, sur les vidéos notées « yes »",
        "Une vidéo « yes » est une vidéo que l'annotation manuelle juge exploitable (quality_check). Une piste est un objet "
        "que FLAIR propose à l'étape 1 et suit d'une image à l'autre. Un point par vidéo ; les vidéos de même valeur sont "
        "posées côte à côte.\n"
        f"Résultat : {len(videos)} vidéos ; corrélation de rangs de Spearman {ecrit}. Sans aucune piste : {', '.join(zero)}. "
        f"10 pistes ou plus : {beaucoup}.\n"
        "La corrélation de Spearman va de -1 à 1 ; 0 veut dire aucun lien entre les deux classements. "
        "Explication : https://fr.wikipedia.org/wiki/Corrélation_de_Spearman")
    fig._legende_en_haut = True
    article(fig, SORTIE)
    print(f"écrit : {SORTIE} ; {len(videos)} vidéos « yes » ({ecartees} écartées) ; rho {ecrit} ; "
          f"à 0 piste : {zero} ; 10 ou plus : {beaucoup}")


if __name__ == "__main__":
    main()
