"""Rôle   : temps de calcul de FLAIR à l'étape 2 selon la durée de l'extrait et le nombre de pistes obtenues (couleur).
Entrée : photo_id/recap_videos.csv (temps_etape2_min, pistes_gardees) et les journaux de l'étape 1 (durée de l'extrait).
Sortie : temps_etape2_selon_duree_et_pistes.png et .pdf, à côté du programme.
Usage  : python temps_etape2_selon_duree_et_pistes.py
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
BASE = RACINE
SORTIE = os.path.join(FIGURES, "temps_etape2_selon_duree_et_pistes.png")
for sous in ("config", os.path.join("etapes", "1_flair", "stat")):
    sys.path.insert(0, os.path.join(DEPOT, sous))
sys.path.insert(0, ICI)

from article import article  # noqa: E402

BLEU = "#0072B2"


def spearman(x, y):
    """Calcule la corrélation de rangs de Spearman (ex aequo : moyenne des rangs).

    Args:
        x (list[float]): première série.
        y (list[float]): seconde série, de même longueur.

    Returns:
        float: rho, entre -1 et 1.
    """
    def rangs(v):
        triees = sorted(v)
        return [triees.index(a) + (triees.count(a) + 1) / 2 for a in v]
    return float(np.corrcoef(rangs(x), rangs(y))[0, 1])


assert abs(spearman([1, 2, 3], [2, 4, 9]) - 1) < 1e-9 and abs(spearman([1, 2, 2], [9, 4, 4]) + 1) < 1e-9


def virgule(v):
    """Écrit un nombre avec deux décimales et une virgule.

    Args:
        v (float): le nombre.

    Returns:
        str: par exemple « 0,57 ».
    """
    return f"{v:.2f}".replace(".", ",")


def dessiner(points):
    """Dessine le temps selon la durée (couleur = pistes), puis le temps par minute de vidéo selon les pistes.

    Args:
        points (list[tuple]): (durée de l'extrait en min, temps de l'étape 2 en min, pistes obtenues), une par vidéo.

    Returns:
        Figure: la figure, prête pour article().
    """
    duree, temps, pistes = (np.array(v, dtype=float) for v in zip(*points))
    par_minute = temps / duree
    fig, (gauche, droite) = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.subplots_adjust(wspace=0.45)
    nuage = gauche.scatter(duree, temps, c=pistes, cmap="viridis", s=38, edgecolors="black", linewidths=0.4)
    pente, origine = np.polyfit(duree, temps, 1)
    xs = np.array([duree.min(), duree.max()])
    gauche.plot(xs, pente * xs + origine, color="black", lw=1, ls="--")
    gauche.set_xlabel("durée de l'extrait traité (min)")
    gauche.set_ylabel("temps de calcul de l'étape 2 (min)")
    # barre posée en encart : article() ne sait pas écarter une barre créée avec ax=
    barre = fig.colorbar(nuage, cax=gauche.inset_axes([1.03, 0, 0.04, 1]), ticks=range(int(pistes.min()), int(pistes.max()) + 1))
    barre.set_label("pistes obtenues")
    droite.scatter(pistes, par_minute, color=BLEU, s=38)
    valeurs = sorted(set(pistes))
    for v in valeurs:
        droite.hlines(np.median(par_minute[pistes == v]), v - 0.25, v + 0.25, color="black", linewidth=1.4, zorder=3)
    droite.set_xticks(valeurs, [f"{v:.0f}\n({int((pistes == v).sum())})" for v in valeurs])
    droite.set_ylim(0, par_minute.max() * 1.1)
    droite.set_xlabel("pistes obtenues (nombre de vidéos)")
    droite.set_ylabel("minutes de calcul par minute de vidéo")
    fig._legende = (
        "Temps de calcul de FLAIR à l'étape 2 selon la durée de l'extrait et le nombre de pistes obtenues",
        f"Chaque point est une vidéo ({len(points)} vidéos). Étape 2 : FLAIR suit les pistes gardées par l'opérateur. "
        "À gauche, la couleur donne le nombre de pistes obtenues ; la droite en pointillés est la tendance. À droite, "
        "le temps est divisé par la durée ; le trait noir est la médiane.\n"
        f"Résultat : environ {pente:.1f} min de calcul par minute de vidéo. Corrélation de Spearman : temps et durée "
        f"{virgule(spearman(duree, temps))} ; temps par minute de vidéo et nombre de pistes "
        f"{virgule(spearman(pistes, par_minute))}.\n"
        "La corrélation de Spearman va de -1 à 1 ; 0 veut dire aucun lien entre les deux classements. "
        "Explication : https://fr.wikipedia.org/wiki/Corrélation_de_Spearman")
    fig._legende_en_haut = True
    return fig


def charger():
    """Lit le récapitulatif et garde les vidéos dont la durée, le temps de l'étape 2 et les pistes sont connus.

    Returns:
        tuple: (liste de (durée en min, temps en min, pistes), nombre de vidéos avec un temps mais écartées).
    """
    os.chdir(BASE)
    import chemins
    import recap_videos
    import mesures_videos_masques as L1
    points, ecartees = [], 0
    for l in recap_videos.lire_csv(chemins.RECAP):
        temps = L1.nombre(l["temps_etape2_min"])
        if temps is None:
            continue
        duree, pistes = L1.duree_traitee(l, chemins.RESULTATS)[0], L1.nombre(l["pistes_gardees"])
        if duree and pistes is not None:
            points.append((duree / 60, temps, pistes))
        else:
            ecartees += 1
    return points, ecartees


def main():
    """Charge les données, dessine la figure et l'écrit à côté du programme.

    Returns:
        None.
    """
    points, ecartees = charger()
    article(dessiner(points), SORTIE)
    print(f"écrit : {SORTIE} ; {len(points)} vidéos ({ecartees} écartées)")


if __name__ == "__main__":
    main()
