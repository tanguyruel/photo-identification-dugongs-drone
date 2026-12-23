"""Rôle   : temps de calcul de FLAIR (étapes 1 et 2) selon la durée de l'extrait, couleur = animaux notés manuellement.
Entrée : photo_id/recap_videos.csv et les journaux de l'étape 1 (durée de l'extrait), comme temps_de_flair_selon_les_animaux.py.
Sortie : temps_de_calcul_flair_selon_animaux.png et .pdf, à côté du programme.
Usage  : python temps_de_calcul_flair_selon_animaux.py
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
SORTIE = os.path.join(FIGURES, "temps_de_calcul_flair_selon_animaux.png")
for sous in ("config", os.path.join("etapes", "1_flair", "stat")):
    sys.path.insert(0, os.path.join(DEPOT, sous))
sys.path.insert(0, ICI)

from article import article  # noqa: E402

# Réglages à modifier ici : (nombre d'animaux minimal, légende, couleur, marque). Couleurs bien séparées (Okabe-Ito).
CLASSES = ((1, "1 animal", "#0072B2", "o"), (2, "2 animaux", "#E69F00", "s"),
           (3, "3 animaux", "#009E73", "^"), (4, "4 animaux et plus", "#D55E00", "D"))
GRIS = "#999999"  # vidéo dont le nombre d'animaux n'est pas noté


def points(recap, resultats, etape, duree_traitee, nombre):
    """Une ligne par vidéo : durée de l'extrait, temps de calcul, classe d'animaux.

    Args:
        recap (list[dict]): lignes de recap_videos.csv.
        resultats (str): dossier photo_id (journaux de l'étape 1).
        etape (str): « 1 » ou « 2 ».
        duree_traitee (callable): durée de l'extrait en secondes, dans sa première valeur de retour.
        nombre (callable): convertit une case en nombre, None si ce n'en est pas un.

    Returns:
        list[tuple]: (durée en min, temps en min, classe) ; classe 0 = non noté, 1 à 4 = CLASSES.
    """
    pts = []
    for l in recap:
        d = duree_traitee(l, resultats)[0]
        t = nombre(l["temps_etape%s_min" % etape])
        n = nombre(l["laura_nb_individus"])
        if d != "" and t is not None:
            pts.append((d / 60, t, 0 if n is None else sum(n >= c[0] for c in CLASSES)))
    return pts


def dessiner(par_etape, total):
    """Dessine les deux étapes côte à côte, un point par vidéo, une couleur par nombre d'animaux.

    Args:
        par_etape (dict): « 1 » et « 2 » -> liste de (durée, temps, classe).
        total (int): nombre de vidéos du récapitulatif.

    Returns:
        Figure: la figure, prête pour article().
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, etape in zip(axes, ("1", "2")):
        pts = par_etape[etape]
        for k in (1, 2, 3, 4, 0):  # « non noté » en dernier dans la légende
            p = [(x, y) for x, y, g in pts if g == k]
            if p:
                c = CLASSES[k - 1] if k else None
                ax.scatter(*zip(*p), s=38, color=c[2] if c else GRIS, marker=c[3] if c else "x",
                           label=c[1] if c else "non noté")
        x = np.array([p[0] for p in pts])
        pente, origine = np.polyfit(x, [p[1] for p in pts], 1)
        xs = np.array([x.min(), x.max()])
        ax.plot(xs, pente * xs + origine, color="black", lw=1, ls="--")
        ax.set_title("Étape %s (%d vidéos) :\nenviron %.0f min de calcul par minute de vidéo" % (etape, len(pts), pente),
                     loc="left", fontsize=9)
        ax.set_xlabel("durée de l'extrait traité (min)")
        ax.set_ylabel("temps de calcul (min)")
    # au-dessus des deux titres : légende de la figure, alignée sur le bord gauche du premier graphe
    fig.legend(*axes[1].get_legend_handles_labels(), title="animaux notés manuellement", alignment="left", ncol=5,
               loc="lower left", bbox_to_anchor=(axes[0].get_position().x0, 1), frameon=False)
    fig._legende = (
        "Temps de calcul de FLAIR selon la durée de l'extrait et le nombre d'animaux notés manuellement",
        "Chaque point est une vidéo. Étape 1 : FLAIR cherche les pistes. Étape 2 : FLAIR suit les pistes choisies par "
        "l'opérateur.\nLa couleur donne le nombre d'animaux notés manuellement dans la vidéo. Les pointillés montrent la "
        "tendance : la droite est ajustée sur toutes les vidéos.\n"
        f"Données : les {total} vidéos traitées avec FLAIR ; temps lus dans les journaux de calcul de FLAIR ; "
        "nombre d'animaux lu dans les classeurs (colonne laura_nb_individus de photo_id/recap_videos.csv).")
    fig._legende_en_haut = True
    return fig


def main():
    os.chdir(BASE)
    import chemins
    import recap_videos
    import mesures_videos_masques as L1
    recap = recap_videos.lire_csv(chemins.RECAP)
    par_etape = {e: points(recap, chemins.RESULTATS, e, L1.duree_traitee, L1.nombre) for e in ("1", "2")}
    article(dessiner(par_etape, len(recap)), SORTIE)
    print("écrit :", SORTIE, "; vidéos étape 1 :", len(par_etape["1"]), "; étape 2 :", len(par_etape["2"]),
          "; non notées :", {e: sum(g == 0 for _, _, g in p) for e, p in par_etape.items()})


if __name__ == "__main__":
    main()
