"""Rôle   : entonnoir vertical et tableau des filtres sur les masques de FLAIR : combien de masques chaque filtre écarte, avec son explication.
Entrée : resultats_tests/3_frame_selection/masques_elimines_par_filtre/7_filtres_par_piste.csv (une ligne par piste).
Sortie : cascade_des_filtres_masques.png et .pdf, à côté du programme.
Usage  : python cascade_des_filtres_masques.py [7_filtres_par_piste.csv]
"""
import csv
import os
import sys

import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
BASE = RACINE
sys.path.insert(0, ICI)
from article import article  # noqa: E402

CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    BASE, "resultats_tests", "3_frame_selection", "masques_elimines_par_filtre", "7_filtres_par_piste.csv")
INTERLIGNE = 10.5  # points entre deux lignes d'une cellule : fixé ici, sans dépendre de la police
SORTIE = os.path.join(FIGURES, "cascade_des_filtres_masques.png")
BLEU, ORANGE, GRIS = "#0072B2", "#D55E00", "#555555"

# Réglages à modifier ici : colonne du CSV -> (nom du filtre, explication). Les seuils viennent du code des filtres.
FILTRES = {
    "plusieurs morceaux": ("Masque en plusieurs morceaux", "Le masque est coupé en plusieurs parties séparées."),
    "recouvert": ("Masque recouvert", "Un autre animal recouvre plus de 5 % du masque."),
    "sens non fiable": ("Sens de la tête incertain",
                        "Le programme ne sait pas quel bout est la tête (écart sous 0,25)."),
    "coupé par le bord": ("Animal coupé par le bord de l'image",
                          "Plus de 2 % du contour touche le bord de l'image."),
    "IoU sous le seuil": ("Masque trop différent de l'image d'avant",
                          "Part commune (IoU) avec l'image d'avant sous 0,7."),
    "1re image de la piste": ("Première image de la piste", "Pas d'image précédente pour calculer l'IoU."),
    "petit avec sa mère": ("Animal petit (toute la piste)",
                           "Longueur médiane de la piste sous 70 % de la plus grande de la vidéo."),
    "non mesurable": ("Dos trop petit pour être mesuré",
                      "Dos de moins de 500 pixels : netteté, couleur et contraste non mesurables."),
    "reflets >= 8 %": ("Reflets sur le dos", "Au moins 8 % de la zone du dos est couvert de reflets."),
}


def mille(v):
    """Écrit un entier avec une espace insécable entre les milliers.

    Args:
        v (int): le nombre.

    Returns:
        str: par exemple « 85 142 ».
    """
    return f"{int(v):,}".replace(",", "\u00a0")


assert mille(85142) == "85\u00a0142" and mille(59) == "59"


def lire_filtres(chemin):
    """Somme, sur toutes les pistes, les masques de départ, écartés par chaque filtre et gardés.

    Args:
        chemin (str): 7_filtres_par_piste.csv.

    Returns:
        tuple: (total, liste (colonne, écartés) dans l'ordre de la chaîne, gardés, nombre de pistes, pistes sans masque gardé).
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        lignes = list(csv.DictReader(f))
    colonnes = [c for c in lignes[0] if c not in ("video", "piste", "n_masques", "restants")]
    cle = {c: c.replace("≥", ">=") for c in colonnes}
    inconnus = [c for c in colonnes if cle[c] not in FILTRES]
    assert not inconnus, f"STOP : filtre sans explication dans FILTRES : {inconnus}"
    total = sum(int(l["n_masques"]) for l in lignes)
    ecartes = [(cle[c], sum(int(l[c]) for l in lignes)) for c in colonnes]
    gardes = sum(int(l["restants"]) for l in lignes)
    assert total - sum(n for _, n in ecartes) == gardes, "STOP : les filtres ne retombent pas sur les masques gardés"
    return total, ecartes, gardes, len(lignes), sum(int(l["restants"]) == 0 for l in lignes)


def dessiner(total, ecartes, gardes):
    """Dessine en haut l'entonnoir vertical des masques et en bas le tableau des filtres.

    Args:
        total (int): masques de départ.
        ecartes (list[tuple]): (colonne, nombre de masques écartés), dans l'ordre de la chaîne.
        gardes (int): masques gardés.

    Returns:
        Figure: la figure, prête pour article().
    """
    n = len(ecartes)
    haut_graphe, ligne, entete = 2.9, 0.40, 0.28  # hauteurs en pouces ; le tableau est dessiné en pouces
    haut_tableau = entete + n * ligne + entete
    fig = plt.figure(figsize=(16 / 2.54, haut_graphe + haut_tableau + 0.9))  # largeur d'article : pas de mise à l'échelle
    grille = fig.add_gridspec(2, 1, height_ratios=[haut_graphe, haut_tableau], hspace=0.9 / (haut_graphe + haut_tableau) * 2.2)
    ax, tab = fig.add_subplot(grille[0]), fig.add_subplot(grille[1])

    k = 1000  # l'axe est en milliers de masques ; les nombres écrits au-dessus des barres restent complets
    reste = total
    ax.bar(0, total / k, color=BLEU, width=0.7)
    ax.text(0, total / k, mille(total), ha="center", va="bottom", fontsize=7)
    for i, (_, retires) in enumerate(ecartes, 1):
        reste -= retires  # barre bleue = masques restants après le filtre, barre orange = masques écartés par lui
        ax.bar(i, reste / k, color=BLEU, width=0.7)
        ax.bar(i, retires / k, bottom=reste / k, color=ORANGE, width=0.7)
        ax.text(i, (reste + retires) / k, f"\u2212{mille(retires)}", ha="center", va="bottom", fontsize=7)
    ax.bar(n + 1, gardes / k, color=BLEU, width=0.7)
    ax.text(n + 1, gardes / k, mille(gardes), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(n + 2))
    ax.set_xticklabels(["Départ"] + [str(i) for i in range(1, n + 1)] + ["Gardés"])
    ax.set_xlabel("filtre (numéro du tableau ci-dessous)")
    ax.set_ylabel("masques (en milliers)")
    ax.set_ylim(0, total / k * 1.25)
    ax.legend(handles=[Patch(color=BLEU, label="masques restants"), Patch(color=ORANGE, label="masques écartés par le filtre")],
              loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=2)
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)

    # Tableau : trois filets, une ligne de tableau = deux lignes de texte au plus (décalages fixes en points)
    tab.axis("off")
    p = tab.get_position()
    tab.set_position([0.03, p.y0, 0.94, p.height])  # tableau sur toute la largeur de la figure
    tab.set_xlim(0, 1)
    tab.set_ylim(haut_tableau, 0)
    colonnes = [(0.0, "left", "N°"), (0.04, "left", "Filtre"), (0.34, "left", "Explication"),
                (0.90, "right", "Écartés"), (1.0, "right", "Part")]
    bas = haut_tableau
    for y in (0, entete, bas):
        tab.plot([0, 1], [y, y], color="black", lw=0.8 if y != entete else 0.5, clip_on=False)
    for x, ha, titre in colonnes:
        tab.text(x, entete / 2, titre, ha=ha, va="center")

    def cellule(x, ha, y, texte, largeur):
        morceaux = textwrap.wrap(texte, largeur) or [""]
        for j, m in enumerate(morceaux):
            tab.annotate(m, (x, y), xytext=(0, ((len(morceaux) - 1) / 2 - j) * INTERLIGNE), textcoords="offset points",
                         ha=ha, va="center")

    for i, (c, retires) in enumerate(ecartes, 1):
        nom, explication = FILTRES[c]
        y = entete + (i - 0.5) * ligne
        valeurs = (str(i), nom, explication, mille(retires), f"{100 * retires / total:.1f} %".replace(".", ","))
        for (x, ha, _), texte, larg in zip(colonnes, valeurs, (3, 26, 38, 9, 9)):
            cellule(x, ha, y, texte, larg)
    perdus = total - gardes
    y = entete + n * ligne + entete / 2
    for (x, ha, _), texte in zip(colonnes, ("", "Total écarté", "", mille(perdus), f"{100 * perdus / total:.1f} %".replace(".", ","))):
        cellule(x, ha, y, texte, 30)
    return fig


def main():
    total, ecartes, gardes, pistes, vides = lire_filtres(CSV)
    fig = dessiner(total, ecartes, gardes)
    fig._legende = (
        "Masques écartés par chaque filtre",
        "Un masque est le contour d'un animal sur une image, produit par FLAIR. Les filtres s'appliquent dans l'ordre "
        "du tableau (numéros 1 à 9) : chaque masque est compté une seule fois, au premier filtre qu'il rate.\n"
        f"Les pourcentages sont des parts des {mille(total)} masques de départ ({pistes} pistes). "
        f"Pistes qui ne gardent aucun masque : {vides}.")
    fig._legende_en_haut = True
    article(fig, SORTIE)
    print("écrit :", SORTIE, "; départ", total, "; gardés", gardes, "; pistes", pistes, "; sans masque gardé", vides)


if __name__ == "__main__":
    main()
