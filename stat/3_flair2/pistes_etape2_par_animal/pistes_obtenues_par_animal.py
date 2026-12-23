"""Rôle   : pistes obtenues à la fin de FLAIR (étape 2) divisées par les animaux annotés, selon le nombre d'animaux.
Entrée : photo_id/recap_videos.csv (nom_traitement, laura_nb_individus, pistes_gardees, besoin_annoter ; lecture seule).
Sortie : pistes_obtenues_par_animal.png et .pdf, à côté du programme.
Usage  : python pistes_obtenues_par_animal.py [recap_videos.csv]
"""
import collections
import csv
import os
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

CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "photo_id", "recap_videos.csv")
SORTIE = os.path.join(FIGURES, "pistes_obtenues_par_animal.png")
# besoin_annoter -> (couleur, légende) ; mêmes couleurs que la figure des vidéos annotées (ligne 9)
ANNOTATION = {"oui": ("#D55E00", "vidéo avec au moins un point posé à la main"),
              "non": ("#0072B2", "vidéo sans aucun point posé à la main"),
              "": ("#999999", "vidéo sans aucune piste")}


def lire_video(ligne):
    """Lit une vidéo du récapitulatif ; une case pistes_gardees vide veut dire aucune piste.

    Args:
        ligne (dict): une ligne de recap_videos.csv.

    Returns:
        tuple: (nom, animaux annotés, pistes obtenues, besoin_annoter).
    """
    return (ligne["nom_traitement"], int(ligne["laura_nb_individus"]), int(ligne["pistes_gardees"].strip() or 0),
            ligne["besoin_annoter"].strip())


assert lire_video({"nom_traitement": "v", "laura_nb_individus": "2", "pistes_gardees": "", "besoin_annoter": ""}) == ("v", 2, 0, "")


def charger():
    """Lit le CSV.

    Returns:
        list[tuple]: une entrée de lire_video par vidéo.
    """
    with open(CSV, encoding="utf-8-sig", newline="") as f:
        return [lire_video(l) for l in csv.DictReader(f)]


def dessiner(videos):
    """Dessine un point par vidéo : pistes divisées par animaux, selon le nombre d'animaux.

    Args:
        videos (list[tuple]): (nom, animaux, pistes, besoin_annoter).

    Returns:
        Figure: la figure, prête pour article().
    """
    groupes = collections.defaultdict(list)
    for v in videos:
        groupes[v[1]].append(v)
    fig, ax = plt.subplots(figsize=(16 / 2.54, 4))
    ax.axhline(1, color="black", linestyle="--", linewidth=1, zorder=1)
    for animaux, groupe in groupes.items():
        hauteurs = collections.defaultdict(list)
        for _, n, pistes, annoter in groupe:
            hauteurs[pistes / n].append(annoter)
        for valeur, annotations in hauteurs.items():  # même valeur : points posés côte à côte
            pas = min(0.05, 0.8 / len(annotations))
            for i, annoter in enumerate(sorted(annotations)):
                ax.plot(animaux + pas * (i - (len(annotations) - 1) / 2), valeur, "o", markersize=5,
                        color=ANNOTATION[annoter][0], zorder=2)
            if valeur != 1:  # la valeur est écrite à côté des points qui ne sont pas à 1
                ax.text(animaux + pas * len(annotations) / 2 + 0.05, valeur, f"{valeur:.3g}".replace(".", ","),
                        va="center", ha="left")
    xs = sorted(groupes)
    ax.set_xticks(xs, [f"{x} {'animal' if x == 1 else 'animaux'}\n({len(groupes[x])} vidéos)" for x in xs])
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    ax.set_ylim(-0.1, max(v[2] / v[1] for v in videos) + 0.7)
    ax.set_yticks([0, 1], ["0", "1"])  # positions et noms donnés : article() garde ces deux nombres
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.set_xlabel("nombre d'animaux annotés à la main dans la vidéo")
    ax.set_ylabel("pistes obtenues ÷ animaux annotés")
    reperes = [plt.Line2D([0], [0], marker="o", linestyle="", color=c, label=t) for c, t in ANNOTATION.values()]
    reperes.append(plt.Line2D([0], [0], color="black", linestyle="--", label="1 = autant de pistes que d'animaux"))
    ax.legend(handles=reperes, loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)

    justes = sum(p == n for _, n, p, _ in videos)
    autres = " ; ".join(f"{nom} ({p} {'piste' if p < 2 else 'pistes'} pour {n} {'animal' if n == 1 else 'animaux'})"
                        for nom, n, p, _ in sorted(videos, key=lambda v: (v[2] / v[1], v[0])) if p != n)
    fig._legende = (
        "Pistes obtenues à la fin de FLAIR pour chaque animal annoté, selon le nombre d'animaux de la vidéo",
        "Ce qu'on mesure : pour chaque vidéo, le nombre de pistes obtenues à l'étape 2 divisé par le nombre d'animaux "
        "annotés à la main.\n"
        "Une piste est un animal que FLAIR suit d'une image à l'autre.\n"
        "À l'étape 2, l'opérateur choisit les pistes et peut ajouter des points : ce résultat n'est pas celui de FLAIR seul.\n"
        "Comment lire : un point est une vidéo. À 1, il y a autant de pistes que d'animaux. Sous 1, il manque des pistes. "
        "Au-dessus de 1, il y en a en trop.\n"
        f"Résultat : {justes} vidéos sur {len(videos)} sont à 1. Les autres : {autres or 'aucune'}. "
        f"L'opérateur a posé des points dans {sum(v[3] == 'oui' for v in videos)} vidéos.\n"
        "Limite : la figure compte les pistes. Elle ne vérifie ni quel animal porte chaque piste, ni si l'animal est suivi "
        "jusqu'au bout de la vidéo.")
    fig._legende_en_haut = True
    return fig


def main():
    """Charge les données, dessine la figure et l'écrit à côté du programme.

    Returns:
        None.
    """
    videos = charger()
    article(dessiner(videos), SORTIE)
    print(f"écrit : {SORTIE} ; {len(videos)} vidéos ; {sum(p == n for _, n, p, _ in videos)} à 1")


if __name__ == "__main__":
    main()
