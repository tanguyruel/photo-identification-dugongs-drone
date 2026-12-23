"""Rôle   : nombre de masques de chaque piste de FLAIR selon la durée de l'extrait traité.
Entrée : 7_filtres_par_piste.csv (video, piste, n_masques ; lecture seule), recap_videos.csv et journaux de l'étape 1 (durée).
Sortie : masques_par_piste_selon_duree.png et .pdf, à côté du programme.
Usage  : python masques_par_piste_selon_duree.py
"""
import collections
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
BASE = RACINE
SORTIE = os.path.join(FIGURES, "masques_par_piste_selon_duree.png")
FILTRES = os.path.join(BASE, "resultats_tests", "3_frame_selection", "masques_elimines_par_filtre", "7_filtres_par_piste.csv")
for sous in ("config", os.path.join("etapes", "1_flair", "stat")):
    sys.path.insert(0, os.path.join(DEPOT, sous))
sys.path.insert(0, ICI)

from article import article  # noqa: E402

IMAGES_PAR_SECONDE = 10  # cadence d'extraction de FLAIR : au plus 10 masques par piste et par seconde
BLEU, ORANGE = "#0072B2", "#D55E00"
PEU = 0.25  # part de l'extrait sous laquelle une piste est citée par son nom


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


def dessiner(pistes):
    """Dessine un point par piste et la droite d'une piste présente sur tout l'extrait.

    Args:
        pistes (list[tuple]): (vidéo, numéro de piste, nombre de masques, durée de l'extrait en secondes).

    Returns:
        Figure: la figure, prête pour article().
    """
    duree = np.array([p[3] for p in pistes]) / 60
    masques = np.array([p[2] for p in pistes], dtype=float)
    part = masques / (duree * 60 * IMAGES_PAR_SECONDE)
    assert part.max() < 1.01, "une piste dépasse 10 masques par seconde : cadence ou durée fausse"
    fig, ax = plt.subplots(figsize=(16 / 2.54, 4))
    xs = np.array([0, duree.max()])
    ax.plot(xs, xs * 60 * IMAGES_PAR_SECONDE, color=ORANGE, lw=1, ls="--", label="un masque sur chaque image (600 par minute)")
    ax.plot(duree, masques, "o", color=BLEU, markersize=5, alpha=0.8, label="une piste (un animal suivi)")
    ax.set_xlim(0, duree.max() * 1.03)
    ax.set_ylim(0, masques.max() * 1.08)
    ax.set_xlabel("durée de vidéo traitée par FLAIR (minutes)")
    ax.set_ylabel("nombre d'images de la piste avec un masque")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    peu = collections.defaultdict(list)
    for (video, numero, _, _), p in zip(pistes, part):
        if p < PEU:
            peu[video].append(numero)
    noms = " ; ".join(f"{v} ({'piste' if len(n) == 1 else 'pistes'} {', '.join(n)})" for v, n in peu.items())
    rho = f"{spearman(duree.tolist(), masques.tolist()):.2f}".replace(".", ",")
    fig._legende = (
        "Nombre d'images avec un masque dans chaque piste, selon la durée de vidéo traitée",
        "Ce qu'on mesure : pour chaque piste, le nombre d'images sur lesquelles FLAIR a dessiné un masque.\n"
        "Une piste est un animal que FLAIR suit d'une image à l'autre. Un masque est le contour de cet animal sur une image.\n"
        "FLAIR lit 10 images par seconde de vidéo, donc 600 images par minute.\n"
        "Comment lire : un point bleu est une piste. Sur la ligne orange, la piste a un masque sur toutes les images. "
        "Sous la ligne, certaines images n'ont pas de masque : l'animal est absent de l'image ou FLAIR l'a perdu "
        "(la figure ne sépare pas ces deux cas).\n"
        f"Données : {len(pistes)} pistes de {len({p[0] for p in pistes})} vidéos ; masques comptés avant les filtres de qualité.\n"
        f"Résultat : {int((part >= 0.9).sum())} pistes sur {len(pistes)} ont un masque sur au moins 90 % des images. "
        f"{sum(map(len, peu.values()))} pistes en ont sur moins de {PEU * 100:.0f} % : {noms or 'aucune'}.\n"
        f"Corrélation de Spearman entre la durée et le nombre de masques : {rho} (de -1 à 1 ; 0 veut dire aucun lien). "
        "Les pistes d'une même vidéo ne sont pas indépendantes. "
        "Explication : https://fr.wikipedia.org/wiki/Corrélation_de_Spearman")
    fig._legende_en_haut = True
    return fig


def charger():
    """Lit les masques de chaque piste et la durée de l'extrait de sa vidéo.

    Returns:
        list[tuple]: (vidéo, numéro de piste, nombre de masques, durée en secondes).
    """
    os.chdir(BASE)
    import chemins
    import recap_videos
    import mesures_videos_masques as L1
    durees = {l["nom_traitement"]: L1.duree_traitee(l, chemins.RESULTATS)[0] for l in recap_videos.lire_csv(chemins.RECAP)}
    pistes = recap_videos.lire_csv(FILTRES)
    sans = [p["video"] for p in pistes if not durees.get(p["video"])]
    assert not sans, f"durée inconnue : {sans}"
    return [(p["video"], p["piste"], int(p["n_masques"]), durees[p["video"]]) for p in pistes]


def main():
    """Charge les données, dessine la figure et l'écrit à côté du programme.

    Returns:
        None.
    """
    pistes = charger()
    article(dessiner(pistes), SORTIE)
    print(f"écrit : {SORTIE} ; {len(pistes)} pistes ; {sum(p[2] for p in pistes)} masques")


if __name__ == "__main__":
    main()
