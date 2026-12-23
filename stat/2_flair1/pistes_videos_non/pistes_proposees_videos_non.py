"""Rôle   : montre, pour chaque vidéo « no » (quality_check du classeur des vols), le nombre de pistes proposées par FLAIR à l'étape 1.
Entrée : photo_id/recap_videos.csv (colonnes nom_traitement, laura_quality_check, pistes_proposees ; lecture seule).
Sortie : pistes_proposees_videos_non.png et .pdf, à côté du programme.
Usage  : python pistes_proposees_videos_non.py [recap_videos.csv]
"""
import collections
import csv
import os
import re
import statistics
import sys

import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
BASE = RACINE
sys.path.insert(0, ICI)
from article import article  # noqa: E402

CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "photo_id", "recap_videos.csv")
SORTIE = os.path.join(FIGURES, "pistes_proposees_videos_non.png")
BLEU = "#0072B2"


def est_non(texte):
    """Dit si une case quality_check vaut « no », avec ou sans remarque entre parenthèses.

    Args:
        texte (str): la case du classeur.

    Returns:
        bool: True pour « no » ou « no (…) ».
    """
    return re.fullmatch(r"no(\s*\(.*\))?", (texte or "").strip().lower()) is not None


assert est_non("No") and est_non("no (baby)") and not est_non("yes") and not est_non("not sure")


def charger():
    """Lit le CSV et garde les vidéos « no », de la plus chargée en pistes à la moins chargée.

    Returns:
        tuple: (liste de (nom, pistes proposées), nombre de vidéos « no » écartées faute de nombre).
    """
    with open(CSV, encoding="utf-8-sig", newline="") as f:
        lignes = [l for l in csv.DictReader(f) if est_non(l["laura_quality_check"])]
    videos = [(l["nom_traitement"], int(l["pistes_proposees"])) for l in lignes if l["pistes_proposees"].strip()]
    assert videos, "aucune vidéo « no » avec un nombre de pistes"
    return sorted(videos, key=lambda v: (-v[1], v[0])), len(lignes) - len(videos)


def dessiner(videos):
    """Dessine l'histogramme vertical : combien de vidéos ont chaque nombre de pistes proposées.

    Args:
        videos (list[tuple]): (nom, pistes proposées).

    Returns:
        Figure: la figure, prête pour article().
    """
    compte = collections.Counter(n for _, n in videos)
    fig, ax = plt.subplots(figsize=(16 / 2.54, 2.6))
    ax.bar(list(compte), list(compte.values()), 0.75, color=BLEU)
    for n, nb in compte.items():
        ax.text(n, nb + 0.05, str(nb), ha="center", va="bottom")
    ax.set_xlim(-1, max(compte) + 2)
    ax.set_ylim(0, max(compte.values()) + 0.4)
    ax.set_xlabel("nombre de pistes proposées par FLAIR à l'étape 1 dans la vidéo")
    ax.set_ylabel("nombre de vidéos « no »")
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def detail(videos):
    """Écrit les vidéos regroupées par nombre de pistes, du plus petit au plus grand.

    Args:
        videos (list[tuple]): (nom, pistes proposées).

    Returns:
        str: par exemple « 0 piste : A, B ; 2 pistes : C ».
    """
    groupes = collections.defaultdict(list)
    for nom, n in videos:
        groupes[n].append(nom)
    return " ; ".join(f"{n} {'piste' if n < 2 else 'pistes'} : {', '.join(sorted(noms))}" for n, noms in sorted(groupes.items()))


assert detail([("B", 0), ("C", 2), ("A", 0)]) == "0 piste : A, B ; 2 pistes : C"


def main():
    """Charge les données, dessine la figure et l'écrit à côté du programme.

    Returns:
        None.
    """
    videos, ecartees = charger()
    nombres = [n for _, n in videos]
    zero = nombres.count(0)
    mediane = f"{statistics.median(nombres):g}".replace(".", ",")
    fig = dessiner(videos)
    fig._legende = (
        "Pistes proposées par FLAIR sur les vidéos notées « no »",
        "Une vidéo « no » est une vidéo que l'annotation manuelle juge inexploitable (quality_check). Une piste est un objet "
        "que FLAIR propose à l'étape 1 et suit d'une image à l'autre. Chaque barre donne le nombre de vidéos "
        "qui ont ce nombre de pistes proposées.\n"
        f"Résultat : {len(videos)} vidéos « no » traitées ; {zero} sans aucune piste ; médiane {mediane} ; maximum {nombres[0]}. "
        f"Détail : {detail(videos)}.")
    fig._legende_en_haut = True
    article(fig, SORTIE)
    print(f"écrit : {SORTIE} ; {len(videos)} vidéos « no » ({ecartees} écartées sans nombre) ; {zero} à 0 piste ; "
          f"médiane {mediane} ; détail : {videos}")


if __name__ == "__main__":
    main()
