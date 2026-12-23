"""Rôle   : compte les pistes selon leur plus grand nombre d'inliers entre deux de leurs images (histogramme).
Entrée : max_inliers_par_piste.csv (video, piste, paires_5s_ou_plus, max_inliers), écrit par max_inliers_intra_piste.py, et
         par_piste.csv de score_et_reconnaissance/etape2 (pour nommer les pistes sans paire à 5 s ou plus). Lecture seule.
Sortie : max_inliers_par_piste_histogramme_large.png et .pdf, à côté du programme (les anciennes figures restent).
         Le classement piste par piste est dans max_inliers_par_piste_classement.py (mêmes fichiers d'entrée) : la figure qui suit celle-ci.
Usage  : python max_inliers_par_piste_histogramme.py [max_inliers_par_piste.csv] [par_piste.csv de l'étape 2]
"""
import csv
import os
import sys

import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
BASE = RACINE
sys.path.insert(0, ICI)
from article import article  # noqa: E402

MAXIMA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    BASE, "divers", "tests_2026-12-15", "sorties", "max_inliers_v2", "max_inliers_par_piste.csv")
ETAPE2 = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
    BASE, "resultats_tests", "3_frame_selection", "score_et_reconnaissance", "etape2", "par_piste.csv")
SORTIE = os.path.join(FIGURES, "max_inliers_par_piste_histogramme_large.png")
BLEU = "#0072B2"
SEUIL = 5  # seuil du hasard (mesure_hasard.py)
LARGEUR = 16 / 2.54  # pouces : largeur d'une figure de style article
# Définition de la mesure, reprise par max_inliers_par_piste_classement.py. Sources : max_inliers_intra_piste.py (paires à 5 s ou plus,
# meilleur des deux sens, maximum par piste), test_appariement_score.py (toutes les images notées), parametres.json du test
# appariement_score (réglages SIFT : points, taille, Lowe, RANSAC, échelle, rotation) et fonctions_sift.py du serveur (rôle de chaque réglage).
MESURE = ("Intrapiste : les deux images d'une paire viennent de la même piste (un objet suivi par le tracking dans une vidéo). "
          "Pour chaque piste, on compare deux à deux toutes ses images notées ; seules comptent les paires séparées d'au moins 5 s. "
          "SIFT, condition A : 100 points par image (taille ≤ 7 px, distance au bord du masque ≥ taille) ; un appariement est gardé si "
          "sa distance est inférieure à 0,8 fois celle du deuxième choix (rapport de Lowe). RANSAC cherche la similitude (translation, "
          "rotation, échelle) qui met d'accord le plus d'appariements ; un inlier est un appariement à moins de 5 px de cette "
          "transformation. Une paire dont la rotation dépasse 30° ou dont le changement de taille dépasse un facteur 2 compte 0 inlier. "
          "Pour une paire, on garde le plus grand nombre d'inliers des deux sens ; pour une piste, sa meilleure paire.")


def lire(chemin):
    """Lit un fichier CSV.

    Args:
        chemin (str): fichier CSV.

    Returns:
        list[dict]: ses lignes.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def nom_de_la_piste(video, piste):
    """Écrit le nom complet d'une piste, avec le nom de la vidéo tel que sur Marbec Data.

    Args:
        video (str): nom de la vidéo, par exemple « 20260508_DJI_0922 ».
        piste (str): numéro de la piste.

    Returns:
        str: par exemple « 20260508_DJI_0922 p2 ».
    """
    return f"{video} p{piste}"


assert nom_de_la_piste("20251208_DJI_0173", "2") == "20251208_DJI_0173 p2" and nom_de_la_piste("20251105_DJI_20251105123244_0001_V", "1") == "20251105_DJI_20251105123244_0001_V p1"


def charger():
    """Lit les maxima par piste et trouve les pistes sans paire à 5 s ou plus.

    Returns:
        tuple: (pistes {(video, piste): max d'inliers}, pistes sans paire [(video, piste)], triées).
    """
    pistes = {(l["video"], str(int(float(l["piste"])))): int(l["max_inliers"]) for l in lire(MAXIMA)}
    sans = {(l["video"], str(int(float(l["piste"])))) for l in lire(ETAPE2) if int(l["partenaires"]) == 0}
    toutes = {(l["video"], str(int(float(l["piste"])))) for l in lire(ETAPE2)}
    assert not sans & set(pistes) and toutes == sans | set(pistes), "les deux fichiers ne décrivent pas les mêmes pistes"
    return pistes, sorted(sans)


def dessiner(pistes):
    """Dessine le nombre de pistes pour chaque maximum d'inliers.

    Args:
        pistes (dict): {(video, piste): max d'inliers}.

    Returns:
        Figure: la figure, prête pour article().
    """
    maxi = max(pistes.values())
    nombre = [sum(v == k for v in pistes.values()) for k in range(maxi + 1)]
    fig, ax = plt.subplots(figsize=(LARGEUR, 3.4))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.97, bottom=0.2)  # le texte de la légende se place au-dessus
    ax.bar(range(maxi + 1), nombre, width=0.85, color=BLEU, zorder=2)
    ax.axvline(SEUIL - 0.5, color="black", linestyle="--", linewidth=0.8, zorder=1)  # entre 4 et 5 : les barres à droite atteignent le seuil
    ax.set_xlim(-0.8, maxi + 1.8)
    ax.set_xticks(range(0, maxi + 1, 10))
    ax.set_yticks(range(0, max(nombre) + 1))
    ax.set_xlabel("plus grand nombre d'inliers intrapiste (entre deux images d'une même piste)")
    ax.set_ylabel("nombre de pistes")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[plt.Line2D([0], [0], color="black", linestyle="--", linewidth=0.8)], labels=[f"seuil du hasard : {SEUIL} inliers"],
              loc="lower left", bbox_to_anchor=(0, 1), frameon=False, handlelength=1.5)
    return fig


def main():
    """Charge les données, dessine la figure et l'écrit à côté du programme.

    Returns:
        None.
    """
    pistes, sans = charger()
    noms_sans = [nom_de_la_piste(*k) for k in sans]
    n = len(pistes)
    sous = [v for v in pistes.values() if v < SEUIL]
    fig = dessiner(pistes)
    fig._legende = (
        "Nombre de pistes selon leur plus grand nombre d'inliers intrapiste (SIFT, paires d'images à 5 s ou plus)",
        f"{MESURE} Chaque barre donne le nombre de pistes dont la meilleure paire a ce nombre d'inliers. "
        f"On compte {n} pistes, issues de {len({v for v, _ in pistes})} vidéos ; {len(sans)} piste de plus n'a aucune paire à 5 s ou plus "
        f"({', '.join(noms_sans)}).\n"
        f"Résultat : {n - len(sous)} pistes atteignent {SEUIL} inliers, le seuil du hasard (ligne pointillée, mesure_hasard.py), "
        f"jusqu'à {max(pistes.values())} ; "
        f"{len(sous)} restent en dessous, aucune de leurs paires n'atteint ce seuil. La figure qui suit classe les pistes une à une selon ce maximum.")
    fig._legende_en_haut = True
    article(fig, SORTIE)
    print(f"écrit : {SORTIE} ; {n} pistes ; {n - len(sous)} à {SEUIL} inliers ou plus ; {len(sous)} sous le seuil ; "
          f"maximum {max(pistes.values())} ; sans paire : {', '.join(noms_sans)}")


if __name__ == "__main__":
    main()
