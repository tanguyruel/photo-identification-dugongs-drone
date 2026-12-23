"""Rôle   : classe les pistes selon leur plus grand nombre d'inliers : une ligne par piste (vidéo et numéro), une croix au nombre d'inliers
          de sa meilleure paire. C'est la figure qui suit l'histogramme de max_inliers_par_piste_histogramme.py (mêmes données).
Entrée : mêmes fichiers que max_inliers_par_piste_histogramme.py (max_inliers_par_piste.csv et par_piste.csv de l'étape 2). Lecture seule.
Sortie : max_inliers_par_piste_classement.png et .pdf, à côté du programme.
Usage  : python max_inliers_par_piste_classement.py [max_inliers_par_piste.csv] [par_piste.csv de l'étape 2]
"""
import os

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text

from max_inliers_par_piste_histogramme import BLEU, FIGURES, ICI, LARGEUR, MESURE, SEUIL, charger, nom_de_la_piste  # importe aussi article (même dossier)
from article import article  # noqa: E402

SORTIE = os.path.join(FIGURES, "max_inliers_par_piste_classement.png")
LIGNE = 0.155  # pouces : hauteur d'une ligne de texte de 9 pt
BAS = 0.8      # pouces sous les axes : graduations et titre de l'axe
GRIS = "0.75"


def classer(pistes, sans):
    """Range les pistes du plus grand nombre d'inliers au plus petit ; à égalité, par vidéo puis par numéro ; les pistes sans paire à la fin.

    Args:
        pistes (dict): {(video, piste): max d'inliers}.
        sans (list): [(video, piste)] des pistes sans paire à 5 s ou plus.

    Returns:
        list[tuple]: (nom de la piste, max d'inliers ou None s'il n'y a aucune paire), dans l'ordre des lignes, de haut en bas.
    """
    rangees = sorted(pistes.items(), key=lambda kv: (-kv[1], kv[0][0], int(kv[0][1])))
    return [(nom_de_la_piste(*k), v) for k, v in rangees] + [(nom_de_la_piste(*k), None) for k in sans]


assert classer({("v1", "2"): 4, ("v0", "1"): 4, ("v2", "1"): 9, ("v0", "10"): 4, ("v0", "2"): 4}, [("v3", "1")]) == [
    ("v2 p1", 9), ("v0 p1", 4), ("v0 p2", 4), ("v0 p10", 4), ("v1 p2", 4), ("v3 p1", None)]


class TextePetit(Text):
    """Texte dont la taille ne change pas : article() remet tout le texte à 9 pt, mais celui-ci ignore set_fontsize."""

    def set_fontsize(self, taille):
        pass


def dessiner(lignes):
    """Dessine une ligne par piste : son nom à gauche, une croix reliée à zéro par un trait gris au nombre d'inliers.

    Args:
        lignes (list[tuple]): lignes de classer().

    Returns:
        Figure: la figure, prête pour article().
    """
    n = len(lignes)
    maxi = max(v for _, v in lignes if v is not None)
    haut_axes = (n + 0.2) * LIGNE  # un pas d'une ligne de texte entre deux pistes
    haut = haut_axes + BAS
    fig = plt.figure(figsize=(LARGEUR, haut))
    ax = fig.add_axes([0.3, BAS / haut, 0.6, haut_axes / haut])  # position provisoire, le temps de mesurer les noms
    ax.set_yticks(range(n))
    ax.set_yticklabels([nom for nom, _ in lignes], fontsize=9, fontfamily="serif")
    fig.canvas.draw()
    gauche = max(t.get_window_extent().width for t in ax.get_yticklabels()) / fig.dpi + 0.45  # pouces : noms et titre de l'axe
    ax.set_position([gauche / LARGEUR, BAS / haut, (LARGEUR - gauche - 0.1) / LARGEUR, haut_axes / haut])
    avec = [(i, v) for i, (_, v) in enumerate(lignes) if v is not None]
    ax.hlines([i for i, _ in avec], 0, [v for _, v in avec], color=GRIS, linewidth=0.5, zorder=1)
    ax.scatter([v for _, v in avec], [i for i, _ in avec], marker="x", s=14, color=BLEU, linewidths=1.0, zorder=3)
    for i, v in avec:  # le nombre, en 7 pt, à droite de la croix ; un fond blanc le garde lisible sur la ligne pointillée
        ax.add_artist(TextePetit(v + 1.0, i, str(v), fontproperties=FontProperties(family="serif", size=7), ha="left", va="center",
                                 bbox=dict(facecolor="white", edgecolor="none", pad=0.4), zorder=4))
    for i, (_, v) in enumerate(lignes):
        if v is None:
            ax.text(SEUIL + 0.5, i, "aucune paire à 5 s ou plus", ha="left", va="center")  # à droite de la ligne pointillée
    ax.axvline(SEUIL - 0.5, color="black", linestyle="--", linewidth=0.8, zorder=2)  # même ligne que sur l'histogramme
    ax.set_ylim(n - 0.4, -0.6)  # le plus grand nombre d'inliers est en haut
    ax.set_xlim(-0.8, maxi + 4)  # de la place à droite pour le nombre de la plus grande croix
    ax.set_xticks(range(0, maxi + 1, 10))
    ax.set_xlabel("plus grand nombre d'inliers intrapiste\n(entre deux images d'une même piste)")
    ax.set_ylabel("piste (vidéo et numéro de piste)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[plt.Line2D([0], [0], color="black", linestyle="--", linewidth=0.8)], labels=[f"seuil du hasard : {SEUIL} inliers"],
              loc="lower left", bbox_to_anchor=(0, 1), frameon=False, handlelength=1.5)
    return fig


def main():
    """Charge les données, dessine le classement et l'écrit à côté du programme.

    Returns:
        None.
    """
    pistes, sans = charger()
    lignes = classer(pistes, sans)
    fig = dessiner(lignes)
    fig._legende = (
        "Pistes classées selon leur plus grand nombre d'inliers intrapiste (SIFT, paires d'images à 5 s ou plus)",
        f"Suite de l'histogramme précédent, même mesure. {MESURE} Chaque ligne est une piste, nommée par sa vidéo et son numéro de piste (p) ; "
        "sa croix est placée à son plus grand nombre d'inliers intrapiste, écrit en petit à droite de la croix. Les pistes sont classées "
        f"du plus grand nombre d'inliers au plus petit ; à nombre égal, par vidéo puis par numéro. La ligne pointillée marque le seuil "
        f"du hasard, {SEUIL} inliers (mesure_hasard.py). On compte {sum(v is not None for _, v in lignes)} pistes avec une croix, issues de "
        f"{len({nom.rsplit(' p', 1)[0] for nom, v in lignes if v is not None})} vidéos ; "
        f"{', '.join(nom for nom, v in lignes if v is None)} n'a aucune paire à 5 s ou plus : elle n'a pas de croix.")
    fig._legende_en_haut = True
    article(fig, SORTIE)
    print(f"écrit : {SORTIE} ; {len(lignes)} pistes ; {sum(v is not None for _, v in lignes)} avec une croix ; "
          f"première : {lignes[0][0]} ({lignes[0][1]})")


if __name__ == "__main__":
    main()
