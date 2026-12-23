"""Rôle   : compare le contraste des points SIFT des images bien notées et mal notées, une piste = une unité.
Entrée : resultats_tests/4_sift/reponse_par_piste.csv (réponse SIFT médiane des 10 % meilleures et des 10 % moins bonnes images de chaque piste).
Sortie : contraste_des_points_toutes_pistes.png et .pdf, à côté du programme.
Usage  : python contraste_des_points_toutes_pistes.py [reponse_par_piste.csv]
"""
import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
BASE = RACINE
sys.path.insert(0, ICI)
from article import article  # noqa: E402

CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "resultats_tests", "4_sift", "reponse_par_piste.csv")
SORTIE = os.path.join(FIGURES, "contraste_des_points_toutes_pistes.png")
BLEU, ORANGE = "#0072B2", "#D55E00"
LARGEUR = 10  # largeur d'une barre de l'histogramme, en points de pourcentage


def ecarts(chemin):
    """Calcule, pour chaque piste, l'écart de contraste entre ses images bien notées et mal notées.

    Args:
        chemin (str): reponse_par_piste.csv.

    Returns:
        numpy.ndarray: un écart par piste, en % ; écart = réponse médiane des bonnes images / réponse médiane des mauvaises - 1.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        lignes = list(csv.DictReader(f))
    return np.array([100 * (float(l["reponse_mediane_bonne"]) / float(l["reponse_mediane_mauvaise"]) - 1)
                     for l in lignes if l["reponse_mediane_bonne"] and float(l["reponse_mediane_mauvaise"] or 0) > 0])


def _essai():
    """Vérifie ecarts() sur un petit fichier : +50 % et -20 %, une ligne vide et une réponse nulle ignorées."""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as f:
        f.write("video,piste,reponse_mediane_bonne,reponse_mediane_mauvaise\nA,1,0.03,0.02\nA,2,0.04,0.05\nA,3,,\nA,4,0.1,0\n")
    resultat = ecarts(f.name)
    os.remove(f.name)
    assert np.allclose(resultat, [50, -20]), resultat


_essai()


def dessiner(e):
    """Histogramme vertical des écarts : une barre par intervalle de 10 points de pourcentage.

    Args:
        e (numpy.ndarray): un écart par piste, en %.

    Returns:
        Figure: la figure, prête pour article().
    """
    bas = int(np.floor(e.min() / LARGEUR) * LARGEUR)
    haut = int(np.ceil((e.max() + 1e-9) / LARGEUR) * LARGEUR)
    bords = np.arange(bas, haut + LARGEUR, LARGEUR)
    n, _ = np.histogram(e, bins=bords)
    assert n.sum() == len(e), "STOP : une piste est sortie de l'histogramme"
    fig, ax = plt.subplots(figsize=(16 / 2.54, 3.0))  # largeur d'article : pas de mise à l'échelle
    for gauche, k in zip(bords[:-1], n):
        ax.bar(gauche, k, width=LARGEUR, align="edge", color=ORANGE if gauche < 0 else BLEU, edgecolor="white", linewidth=0.5)
        if k:
            ax.text(gauche + LARGEUR / 2, k, str(k), ha="center", va="bottom", fontsize=7)
    ax.axvline(0, color="black", lw=1, ls="--")
    ax.set_xlim(bas, haut)
    ax.set_ylim(0, n.max() * 1.15)
    ax.set_xlabel("écart de contraste de la piste, images bien notées contre mal notées (%)")
    ax.set_ylabel("nombre de pistes")
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def main():
    """Lit les écarts, dessine l'histogramme et écrit la figure à côté du programme.

    Returns:
        None.
    """
    e = ecarts(CSV)
    assert len(e), "STOP : aucune piste dans " + CSV
    plus = int((e > 0).sum())
    mediane = float(np.median(e))
    fig = dessiner(e)
    fig._legende = (
        "Contraste des points SIFT : images bien notées et mal notées",
        "Pour chaque piste, on compare les points SIFT de ses 10 % d'images les mieux notées à ceux de ses 10 % d'images les "
        "moins bien notées (elles ont tout de même passé les filtres). Le contraste d'un point est sa « réponse » SIFT : "
        "à quel point le détail se détache de son entourage, sur l'image préparée par la chaîne. Écart d'une piste = "
        "médiane des bonnes images divisée par médiane des mauvaises, moins 1.\n"
        f"Écart médian : {mediane:+.0f} %. Les images bien notées ont des points plus contrastés dans {plus} pistes sur "
        f"{len(e)} (barres bleues).")
    fig._legende_en_haut = True
    article(fig, SORTIE)
    print(f"écrit : {SORTIE} ; {len(e)} pistes ; plus contrastées sur les bonnes images : {plus} ; écart médian {mediane:+.1f} %")


if __name__ == "__main__":
    main()
