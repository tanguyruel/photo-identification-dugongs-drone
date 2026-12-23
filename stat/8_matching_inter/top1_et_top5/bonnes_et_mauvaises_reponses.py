"""Rôle   : montre, pour chaque piste jugée, les inliers de la meilleure paire avec le même dugong, un autre dugong connu et un dugong non identifié.
Entrée : par_piste.csv, écrit par top1_top5_contre_identifications.py (dossier du test, lecture seule).
Sortie : bonnes_et_mauvaises_reponses.png et .pdf, à côté du programme.
Usage  : python bonnes_et_mauvaises_reponses.py [dossier du test]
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

TEST = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    BASE, "resultats_tests", "5_matching", "top1_top5_contre_identifications")
SORTIE = os.path.join(FIGURES, "bonnes_et_mauvaises_reponses.png")
BLEU, ORANGE, GRIS = "#0072B2", "#D55E00", "#BBBBBB"
SEUIL = 5  # seuil d'inliers retenu (figure « le seuil d'inliers »)
CONDITIONS = (("toutes", "toutes les vidéos"), ("autre_vol", "sans les vidéos du même vol"))
BARRES = (("inliers_meme_animal", BLEU, "même dugong"),
          ("inliers_autre_animal_connu", ORANGE, "autre dugong connu"),
          ("inliers_animal_inconnu", GRIS, "dugong non identifié"))


def lire_pistes(chemin):
    """Lit les pistes jugées (celles dont le dugong a au moins une autre piste), par condition.

    Args:
        chemin (str): par_piste.csv.

    Returns:
        dict: {condition: [ligne, ...]}, lignes dans l'ordre du fichier.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        lignes = [l for l in csv.DictReader(f) if int(l["candidates_du_meme_animal"]) > 0]
    return {c: [l for l in lignes if l["condition"] == c] for c, _ in CONDITIONS}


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


def dessiner(pistes):
    """Dessine les deux panneaux (toutes les vidéos, sans le même vol).

    Args:
        pistes (dict): sortie de lire_pistes.

    Returns:
        Figure: la figure, prête pour article().
    """
    n = len(pistes["toutes"])
    assert n == len(pistes["autre_vol"]), "STOP : pas les mêmes pistes jugées dans les deux conditions"
    assert [l["piste"] for l in pistes["toutes"]] == [l["piste"] for l in pistes["autre_vol"]]
    fig, axes = plt.subplots(1, 2, figsize=(16 / 2.54, 5.2), sharex=True, sharey=True, gridspec_kw={"wspace": 0.06})
    fig.subplots_adjust(left=0.43, right=0.985, top=0.80, bottom=0.14)
    y = list(range(n))
    for ax, (cle, titre) in zip(axes, CONDITIONS):
        lot = pistes[cle]
        for decalage, (champ, couleur, _) in zip((-0.27, 0.0, 0.27), BARRES):
            valeurs = [int(l[champ]) for l in lot]
            ax.barh([i + decalage for i in y], valeurs, 0.26, color=couleur)
            for i, v in zip(y, valeurs):
                ax.text(v + 0.3, i + decalage, str(v), va="center", ha="left", bbox={"fc": "white", "ec": "none", "pad": 0.4})
        ax.axvline(SEUIL, color="black", linestyle="--", linewidth=0.8)
        ax.set_title(titre)
        ax.set_xlabel("inliers de la meilleure\npaire d'images")
        ax.set_xlim(0, 22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([nom_court(l["piste"], l["animal"]) for l in pistes["toutes"]])
    axes[0].set_ylabel("piste jugée (vidéo, piste, dugong)")
    axes[0].set_ylim(n - 0.5, -0.6)  # première piste en haut
    axes[0].tick_params(axis="y", length=0)
    axes[1].tick_params(axis="y", length=0, labelleft=False)
    poignees = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in BARRES] + [plt.Line2D([0], [0], color="black", linestyle="--", linewidth=0.8)]
    axes[0].legend(handles=poignees, labels=[nom for _, _, nom in BARRES] + [f"seuil retenu : {SEUIL} inliers"],
                   loc="lower left", bbox_to_anchor=(-1.15, 1.12), ncol=4, frameon=False, columnspacing=1.2, handlelength=1.2)
    return fig


def main():
    """Lit les pistes, contrôle que la bonne réponse domine, dessine et écrit la figure.

    Returns:
        None.
    """
    pistes = lire_pistes(os.path.join(TEST, "par_piste.csv"))
    n = len(pistes["toutes"])
    # contrôle : dans chaque piste et chaque condition, la bonne réponse a plus d'inliers que les deux autres
    for cle, _ in CONDITIONS:
        for l in pistes[cle]:
            assert int(l["inliers_meme_animal"]) > max(int(l["inliers_autre_animal_connu"]), int(l["inliers_animal_inconnu"])), \
                f"STOP : la bonne réponse ne domine pas pour {l['piste']} ({cle})"
    bleus = [int(l["inliers_meme_animal"]) for l in pistes["toutes"]]
    autres = [int(l[c]) for l in pistes["toutes"] for c in ("inliers_autre_animal_connu", "inliers_animal_inconnu")]
    au_seuil = sum(v >= SEUIL for v in autres)
    baisse = sum(int(a["inliers_meme_animal"]) < int(t["inliers_meme_animal"]) for t, a in zip(pistes["toutes"], pistes["autre_vol"]))
    fig = dessiner(pistes)
    fig._legende = (
        "Bonnes et mauvaises réponses : combien d'inliers ?",
        f"Chaque groupe est une piste dont le dugong est identifié à la main et a au moins une autre piste. On garde les inliers de "
        "la meilleure paire d'images avec le même dugong (bleu), avec un autre dugong connu (orange) et avec un dugong non "
        "identifié (gris), qui peut être le même. Un inlier est un même détail retrouvé sur deux images, à une place cohérente.\n"
        f"Sur les {n} pistes, la bonne réponse a de {min(bleus)} à {max(bleus)} inliers ; les autres réponses en ont de "
        f"{min(autres)} à {max(autres)}. {au_seuil} des {len(autres)} barres orange ou grises atteignent pourtant le seuil de "
        f"{SEUIL} inliers : ce seuil seul ne sépare pas la bonne réponse des mauvaises.\n"
        f"À droite, on retire d'abord les vidéos du même vol : la bonne réponse perd des inliers pour {baisse} pistes. "
        f"{n} pistes ne donnent pas un taux général.")
    fig._legende_en_haut = True
    article(fig, SORTIE)
    print(f"écrit : {SORTIE} ; {n} pistes ; bleu {min(bleus)}-{max(bleus)} ; autres {min(autres)}-{max(autres)} ; "
          f"{au_seuil}/{len(autres)} autres >= {SEUIL} ; bonne réponse en baisse sans le même vol : {baisse}")


if __name__ == "__main__":
    main()
