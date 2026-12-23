"""Rôle   : montre, pour les animaux vus sur UNE seule piste, les inliers de leurs 5 meilleures paires d'images.
          Aucune bonne réponse n'existe pour eux : ces barres montrent jusqu'où montent les mauvaises réponses.
Entrée : par_piste.csv de animaux_vus_une_fois.py (--vus une fois) et par_piste.csv de top1_top5_contre_identifications.py
         (bonne réponse des animaux vus sur 2 pistes ou plus, pour comparer). Lecture seule.
Sortie : animaux_vus_une_fois_en_barres.png et .pdf, à côté du programme.
Usage  : python animaux_vus_une_fois_en_barres.py [animaux_vus_une_fois/par_piste.csv [top1_top5/par_piste.csv]]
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

SORTIES = os.path.join(BASE, "divers", "tests_2026-12-15", "sorties")
VUS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(SORTIES, "animaux_v4", "par_piste.csv")  # v4 = dernière version, colonnes détaillées ; animaux_vus_une_fois = ancienne, sans détail des paires 2 à 5
TOP1 = sys.argv[2] if len(sys.argv) > 2 else os.path.join(SORTIES, "top1_top5", "par_piste.csv")
SORTIE = os.path.join(FIGURES, "animaux_vus_une_fois_en_barres.png")
ORANGE, GRIS, BLEU_CLAIR = "#D55E00", "#BBBBBB", "#CFE2F3"
SEUIL = 5  # seuil d'inliers retenu (figure « le seuil d'inliers »)
PAIRES = range(1, 6)


def lire(chemin):
    """Lit un fichier CSV.

    Args:
        chemin (str): fichier CSV.

    Returns:
        list[dict]: ses lignes.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def nom_court(piste, animal):
    """Écrit le nom d'une piste sur deux lignes : vidéo (nom exact des données) et piste, puis dugong.

    Args:
        piste (str): par exemple « 20251110_DJI_0495 p1 ».
        animal (str): par exemple « dugong9 ».

    Returns:
        str: par exemple « 20251110_DJI_0495 p1\\ndugong 9 ».
    """
    return f"{piste}\n{animal.replace('dugong', 'dugong ')}"


assert nom_court("20251110_DJI_0495 p1", "dugong9") == "20251110_DJI_0495 p1\ndugong 9"
assert nom_court("20251110_DJI_20251110110301_0007_V p2", "dugong6") == "20251110_DJI_20251110110301_0007_V p2\ndugong 6"


def charger():
    """Lit les pistes d'animaux vus une fois et la bonne réponse des animaux vus sur 2 pistes ou plus.

    Returns:
        tuple: (pistes triées par inliers de la paire 1 décroissant, liste des bonnes réponses en inliers).
    """
    pistes = sorted(lire(VUS), key=lambda l: -int(l["inliers_paire_1"]))
    assert pistes, "STOP : aucune piste dans " + VUS
    for l in pistes:
        for k in PAIRES:
            if l[f"animal_en_face_{k}"] not in ("", "inconnu"):
                assert l[f"animal_en_face_{k}"] != l["animal"], f"STOP : {l['piste']} paire {k} : même animal connu, donc une bonne réponse existe"
    bonnes = [int(l["inliers_meme_animal"]) for l in lire(TOP1) if l["condition"] == "toutes" and l["inliers_meme_animal"] != ""]
    assert bonnes, "STOP : aucune bonne réponse dans " + TOP1
    return pistes, bonnes


def dessiner(pistes, bonnes):
    """Dessine un groupe de 5 barres horizontales par piste, de la paire 1 (en haut) à la paire 5.

    Args:
        pistes (list[dict]): pistes d'animaux vus une fois.
        bonnes (list[int]): inliers de la bonne réponse des animaux vus sur 2 pistes ou plus.

    Returns:
        Figure: la figure, prête pour article().
    """
    fig, ax = plt.subplots(figsize=(16 / 2.54, 9.5))
    fig.subplots_adjust(left=0.27, right=0.985, top=0.84, bottom=0.08)
    ax.axvspan(min(bonnes), max(bonnes), color=BLEU_CLAIR, zorder=0)
    ax.axvline(SEUIL, color="black", linestyle="--", linewidth=0.8, zorder=1)
    for r, l in enumerate(pistes):
        for k in PAIRES:
            v = l[f"inliers_paire_{k}"]
            if v == "":
                continue
            v, y = int(v), r + (k - 3) * 0.15
            connu = l[f"animal_en_face_{k}"] != "inconnu"
            ax.barh(y, v, 0.14, color=ORANGE if connu else GRIS, zorder=2)
            ax.text(v + 0.2, y, str(v), va="center", ha="left", fontsize=7)
    ax.set_yticks(range(len(pistes)))
    ax.set_yticklabels([nom_court(l["piste"], l["animal"]) for l in pistes])
    ax.set_ylim(len(pistes) - 0.5, -0.5)  # première piste en haut
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(max(bonnes), SEUIL) + 1)
    ax.set_xlabel("inliers de la paire d'images")
    ax.set_ylabel("piste jugée (vidéo, piste, dugong)")
    ax.spines[["top", "right"]].set_visible(False)
    poignees = [plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=GRIS),
                plt.Line2D([0], [0], color="black", linestyle="--", linewidth=0.8), plt.Rectangle((0, 0), 1, 1, color=BLEU_CLAIR)]
    ax.legend(handles=poignees, loc="lower left", bbox_to_anchor=(-0.55, 1.01), ncol=2, frameon=False, columnspacing=1.2, handlelength=1.2,
              labels=["paire avec un autre dugong connu", "paire avec un dugong non identifié",
                      f"seuil retenu : {SEUIL} inliers", f"bonne réponse des animaux vus sur 2 pistes ou plus : {min(bonnes)} à {max(bonnes)}"])
    return fig


def main():
    """Charge les données, dessine la figure et écrit-la à côté du programme.

    Returns:
        None.
    """
    pistes, bonnes = charger()
    n = len(pistes)
    paire1 = [int(l["inliers_paire_1"]) for l in pistes]
    toutes = [int(l[f"inliers_paire_{k}"]) for l in pistes for k in PAIRES if l[f"inliers_paire_{k}"] != ""]
    au_seuil = sum(v >= SEUIL for v in toutes)
    fig = dessiner(pistes, bonnes)
    fig._legende = (
        "Animaux vus une seule fois : leurs 5 meilleures paires d'images",
        f"On prend les {n} pistes dont le dugong est identifié à la main et n'a aucune autre piste : il n'existe donc pas de bonne "
        "réponse. Pour chaque piste (un groupe de barres), on classe ses paires d'images avec les images des autres pistes et on "
        "garde les 5 meilleures, de la paire 1 (Top 1) en haut à la paire 5 en bas. La longueur d'une barre est son nombre "
        "d'inliers, c'est-à-dire de détails retrouvés sur les deux images à une place cohérente.\n"
        "Orange : la paire est avec un autre dugong connu, donc fausse. Gris : la paire est avec un dugong non identifié, qui peut "
        f"être le même animal. Résultat : la paire 1 a de {min(paire1)} à {max(paire1)} inliers ; {au_seuil} des {len(toutes)} paires "
        f"atteignent le seuil de {SEUIL}. La bande bleue rappelle la bonne réponse des {len(bonnes)} pistes dont l'animal a une autre "
        f"piste : {min(bonnes)} à {max(bonnes)} inliers.")
    fig._legende_en_haut = True
    article(fig, SORTIE)
    print(f"écrit : {SORTIE} ; {n} pistes ; paire 1 : {min(paire1)}-{max(paire1)} inliers ; {au_seuil}/{len(toutes)} paires >= {SEUIL} ; "
          f"bonne réponse : {min(bonnes)}-{max(bonnes)} ({len(bonnes)} pistes)")


if __name__ == "__main__":
    main()
