"""Rôle   : montre, piste par piste, la part des paires d'images d'une même piste qui atteignent 5 inliers (barres horizontales).
Entrée : par_piste.csv de score_et_reconnaissance/etape2 (colonnes video, piste, partenaires, reconnues, part_reconnue_pct ; lecture seule).
         Ces comptes valent le double du nombre de paires (chaque paire est comptée pour ses deux images) : le programme les divise par 2.
Sortie : pistes_reconnues_en_barres_noms_complets.png et .pdf, à côté du programme (l'ancienne figure reste).
Usage  : python pistes_reconnues_en_barres.py [par_piste.csv]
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

CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    BASE, "resultats_tests", "3_frame_selection", "score_et_reconnaissance", "etape2", "par_piste.csv")
SORTIE = os.path.join(FIGURES, "pistes_reconnues_en_barres_noms_complets.png")
BLEU = "#0072B2"
SEUIL_PART = 1  # % de paires réussies à partir duquel une piste compte comme reconnue (fixé avant la mesure, README du test)
SEUIL_INLIERS = 5


def nom_de_la_piste(video, piste):
    """Écrit le nom complet d'une piste, avec le nom de la vidéo tel que sur Marbec Data.

    Args:
        video (str): nom de la vidéo, par exemple « 20260508_DJI_0922 ».
        piste (str): numéro de la piste.

    Returns:
        str: par exemple « 20260508_DJI_0922 p2 ».
    """
    return f"{video} p{piste}"


def virgule(v):
    """Écrit un pourcentage avec une virgule : une décimale à partir de 1 %, deux chiffres significatifs en dessous.

    Args:
        v (float): le pourcentage.

    Returns:
        str: par exemple « 99,8 », « 0,68 » ou « 0 ».
    """
    return (f"{v:.1f}" if v >= 1 else f"{v:.2g}").replace(".", ",")


def espaces(n):
    """Sépare les milliers par une espace insécable.

    Args:
        n (int): le nombre.

    Returns:
        str: par exemple « 537 502 ».
    """
    return f"{n:,}".replace(",", "\u00a0")


assert virgule(99.774) == "99,8" and virgule(0.68) == "0,68" and virgule(0) == "0" and espaces(537502) == "537\u00a0502"
assert nom_de_la_piste("20260508_DJI_0922", "2") == "20260508_DJI_0922 p2" and nom_de_la_piste("20251110_DJI_20251110110301_0007_V", "2") == "20251110_DJI_20251110110301_0007_V p2"


def charger():
    """Lit le CSV, vérifie les pourcentages et trie les pistes du plus haut au plus bas.

    Returns:
        tuple: (pistes triées, nombre de pistes écartées faute de paires). Chaque piste est (nom, réussies, total, %).
    """
    with open(CSV, encoding="utf-8-sig", newline="") as f:
        lignes = list(csv.DictReader(f))
    pistes, ecartees = [], 0
    for l in lignes:
        total, ok = int(l["partenaires"]), int(l["reconnues"])
        assert total % 2 == 0 and ok % 2 == 0, f"comptes impairs : {l}"  # part_reconnue.py compte chaque paire pour ses deux images
        if total == 0:
            ecartees += 1
            continue
        part = 100 * ok / total
        total, ok = total // 2, ok // 2
        assert abs(part - float(l["part_reconnue_pct"])) < 0.001, f"pourcentage différent du CSV : {l}"
        pistes.append((nom_de_la_piste(l["video"], l["piste"]), ok, total, part))
    return sorted(pistes, key=lambda p: -p[3]), ecartees


def dessiner(pistes):
    """Dessine une barre par piste : part des paires d'images à 5 inliers ou plus.

    Args:
        pistes (list[tuple]): (nom, paires réussies, paires totales, %), triées.

    Returns:
        Figure: la figure, prête pour article().
    """
    fig, ax = plt.subplots(figsize=(16 / 2.54, 10))
    ax.axvline(SEUIL_PART, color="black", linestyle="--", linewidth=0.8, zorder=1)
    for r, (nom, ok, total, part) in enumerate(pistes):
        ax.barh(r, part, 0.8, color=BLEU, zorder=2)
        texte = f"{virgule(part)} % ({espaces(ok)} sur {espaces(total)})"
        if part >= 50:  # barre longue : le texte tient dedans
            ax.text(part - 0.8, r, texte, va="center", ha="right", color="white", fontsize=7)
        else:
            ax.text(part + 0.8, r, texte, va="center", ha="left", fontsize=7)
    ax.set_yticks(range(len(pistes)))
    ax.set_yticklabels([p[0] for p in pistes], fontsize=9, fontfamily="serif")  # la taille et la police que article() donnera
    # marge gauche : la place du plus long nom de piste, plus celle du titre de l'axe
    fig.canvas.draw()
    gauche = max(t.get_window_extent().width for t in ax.get_yticklabels()) / fig.bbox.width + 0.07
    fig.subplots_adjust(left=gauche, right=0.985, top=0.835, bottom=0.06)
    ax.set_ylim(len(pistes) - 0.5, -0.5)  # la plus reconnue en haut
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 10))
    ax.set_xlabel(f"paires d'images avec au moins {SEUIL_INLIERS} inliers (%)")
    ax.set_ylabel("piste (vidéo, numéro de piste)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[plt.Line2D([0], [0], color="black", linestyle="--", linewidth=0.8)], labels=[f"{SEUIL_PART} % des paires"],
              loc="lower left", bbox_to_anchor=((0.01 - gauche) / (0.985 - gauche), 1.005), frameon=False, handlelength=1.5)
    return fig


def main():
    """Charge les données, dessine la figure et l'écrit à côté du programme.

    Returns:
        None.
    """
    pistes, ecartees = charger()
    n = len(pistes)
    reconnues = sum(p[3] >= SEUIL_PART for p in pistes)
    fig = dessiner(pistes)
    fig._legende = (
        "Reconnaissance d'une image à l'autre, piste par piste",
        f"On teste {n} pistes, une barre par piste. Dans une piste, on forme toutes les paires de deux images séparées d'au moins 5 s. "
        f"Une paire réussit si elle compte au moins {SEUIL_INLIERS} inliers, c'est-à-dire {SEUIL_INLIERS} détails retrouvés sur les "
        "deux images à une place cohérente. La barre donne le pourcentage de paires réussies. À droite de la barre (ou dedans si elle "
        "est longue) : ce pourcentage, puis le nombre de paires réussies sur le nombre de paires de la piste.\n"
        f"Résultat : {reconnues} pistes sur {n} atteignent {SEUIL_PART} % de paires réussies ; les {n - reconnues} autres restent non reconnues. "
        f"La ligne pointillée marque {SEUIL_PART} %.")
    fig._legende_en_haut = True
    article(fig, SORTIE)
    print(f"écrit : {SORTIE} ; {n} pistes ({ecartees} écartées sans paire) ; {reconnues} à {SEUIL_PART} % ou plus ; "
          f"maximum {pistes[0][3]:.1f} % ; minimum {pistes[-1][3]:.4f} %")


if __name__ == "__main__":
    main()
