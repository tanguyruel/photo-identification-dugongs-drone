"""Rôle   : nombre de vidéos annotées à la main et non annotées, selon le nombre d'animaux (histogramme vertical).
Entrée : photo_id/recap_videos.csv (colonnes laura_nb_individus et besoin_annoter, « oui » ou « non »).
Sortie : videos_annotees_selon_animaux.png et .pdf, à côté du programme.
Usage  : python videos_annotees_selon_animaux.py [recap_videos.csv]
"""
import collections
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
RECAP = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RACINE, "photo_id", "recap_videos.csv")
SORTIE = os.path.join(FIGURES, "videos_annotees_selon_animaux.png")
ORANGE, BLEU = "#D55E00", "#0072B2"  # mêmes couleurs que l'ancienne figure


def compter(chemin):
    """Compte les vidéos annotées (oui) et non annotées (non) pour chaque nombre d'animaux.

    Args:
        chemin (str): recap_videos.csv.

    Returns:
        tuple: (dict nombre d'animaux -> Counter oui/non, nombre de vidéos ignorées faute de nombre ou de oui/non).
    """
    par_nombre, ignorees = collections.defaultdict(collections.Counter), 0
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        for l in csv.DictReader(f):
            try:
                n = int(float(l["laura_nb_individus"]))
            except ValueError:
                ignorees += 1
                continue
            if l["besoin_annoter"] in ("oui", "non"):
                par_nombre[n][l["besoin_annoter"]] += 1
            else:
                ignorees += 1
    return par_nombre, ignorees


def main():
    par_nombre, ignorees = compter(RECAP)
    noms = sorted(par_nombre)
    oui = [par_nombre[n]["oui"] for n in noms]
    non = [par_nombre[n]["non"] for n in noms]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = range(len(noms))
    barres_oui = ax.bar([i - 0.2 for i in x], oui, 0.4, color=ORANGE)
    barres_non = ax.bar([i + 0.2 for i in x], non, 0.4, color=BLEU)
    totaux = [o + n for o, n in zip(oui, non)]  # % = part des vidéos qui ont ce nombre d'animaux
    ax.bar_label(barres_oui, labels=[f"{o} ({100 * o / t:.0f} %)" for o, t in zip(oui, totaux)])
    ax.bar_label(barres_non, labels=[f"{n} ({100 * n / t:.0f} %)" for n, t in zip(non, totaux)])
    ax.set_xticks(list(x), [f"{n} animal" if n == 1 else f"{n} animaux" for n in noms])
    ax.set_xlabel("nombre d'animaux notés dans la vidéo")
    ax.set_ylabel("nombre de vidéos")
    ax.set_ylim(0, max(oui + non) + 2)
    ax.legend(handles=[Patch(color=ORANGE, label="au moins un point posé à la main"),
                       Patch(color=BLEU, label="aucune annotation")], loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=2)

    resume = ", ".join(f"{n} : {par_nombre[n]['oui']} sur {sum(par_nombre[n].values())}" for n in noms)
    fig._legende = (
        "Vidéos annotées à la main, selon le nombre d'animaux",
        "Chaque vidéo compte une fois. Orange : au moins un point posé à la main dans FLAIR ; bleu : aucune annotation.\n"
        f"Vidéos annotées sur le total, par nombre d'animaux : {resume}.\n"
        f"Vidéos non comptées (nombre d'animaux ou besoin d'annotation inconnu) : {ignorees}.")
    fig._legende_en_haut = True
    article(fig, SORTIE)
    print("écrit :", SORTIE, "; annotées / total :", resume, "; ignorées :", ignorees)


if __name__ == "__main__":
    main()
