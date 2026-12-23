"""Rôle   : compare le Top 1 et le Top 5 de la chaîne à ce que donnerait un tirage au sort, en nombre de pistes justes.
Entrée : resultat.csv et par_piste.csv, écrits par top1_top5_contre_identifications.py (dossier du test, lecture seule).
Sortie : top1_top5_contre_hasard.png et .pdf, à côté du programme.
Usage  : python top1_top5_contre_hasard.py [dossier du test]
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
SORTIE = os.path.join(FIGURES, "top1_top5_contre_hasard.png")
BLEU, GRIS = "#0072B2", "#999999"
CONDITIONS = (("toutes", "toutes les vidéos"), ("autre_vol", "sans les vidéos du même vol"))
MESURES = (("top1", "Top 1"), ("top5_paires", "Top 5"))  # Top 5 = l'une des 5 meilleures paires d'images, comme l'affichage de la chaîne


def lire(chemin):
    """Lit un fichier CSV.

    Args:
        chemin (str): fichier CSV.

    Returns:
        list[dict]: ses lignes.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def virgule(v):
    """Écrit un nombre avec une virgule décimale, une décimale si besoin.

    Args:
        v (float): le nombre.

    Returns:
        str: par exemple « 7 » ou « 0,4 ».
    """
    return (f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.1f}").replace(".", ",")


assert virgule(7.0) == "7" and virgule(0.44) == "0,4" and virgule(1.69) == "1,7"


def dessiner(resultats):
    """Dessine, pour chaque condition, les pistes justes de la chaîne et celles attendues au hasard.

    Args:
        resultats (dict): {(condition, mesure): (pistes justes, pistes jugées, pistes justes attendues au hasard)}.

    Returns:
        Figure: la figure, prête pour article().
    """
    fig, axes = plt.subplots(1, 2, figsize=(16 / 2.54, 3.3), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    jugees = {resultats[(c, m)][1] for c, _ in CONDITIONS for m, _ in MESURES}
    assert len(jugees) == 1, "STOP : le nombre de pistes jugées change d'une mesure à l'autre"
    n = jugees.pop()
    for ax, (cle, titre) in zip(axes, CONDITIONS):
        for i, (mesure, _) in enumerate(MESURES):
            justes, _, hasard = resultats[(cle, mesure)]
            for decalage, v, couleur in ((-0.2, justes, BLEU), (0.2, hasard, GRIS)):
                ax.bar(i + decalage, v, 0.38, color=couleur)
                ax.text(i + decalage, v + 0.1, virgule(v), ha="center", va="bottom")
        ax.set_title(titre)
        ax.set_xticks(range(len(MESURES)))
        ax.set_xticklabels([nom for _, nom in MESURES])
        ax.set_ylim(0, n + 1)
        ax.set_yticks(range(n + 1))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"pistes justes (sur {n})")
    axes[1].tick_params(labelleft=False)
    for ax in axes:  # article() lit fig.texts comme notes : le nom d'axe va sur chaque axe
        ax.set_xlabel("proposition retenue")
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLEU), plt.Rectangle((0, 0), 1, 1, color=GRIS)],
                   labels=["notre méthode", "attendu au hasard"], loc="lower left", bbox_to_anchor=(0, 1.12), ncol=2,
                   frameon=False)
    return fig, n


def main():
    """Lit les résultats, explique le calcul du hasard avec un exemple réel, dessine et écrit la figure.

    Returns:
        None.
    """
    resultats = {(l["condition"], l["mesure"]): (int(l["justes"]), int(l["pistes"]), float(l["justes_au_hasard"]))
                 for l in lire(os.path.join(TEST, "resultat.csv"))}
    pistes = [l for l in lire(os.path.join(TEST, "par_piste.csv")) if l["condition"] == "toutes"]
    exemple = pistes[0]
    # contrôle : le hasard du résultat est bien la somme du hasard de chaque piste
    for cle, _ in CONDITIONS:
        for mesure, _ in MESURES:
            somme = sum(float(l["hasard_" + mesure]) for l in lire(os.path.join(TEST, "par_piste.csv")) if l["condition"] == cle)
            assert abs(somme - resultats[(cle, mesure)][2]) < 0.02, f"STOP : hasard {cle} {mesure} : {somme}"
    fig, n = dessiner(resultats)
    cand, bonnes = int(exemple["candidates"]), int(exemple["candidates_du_meme_animal"])
    fig._legende = (
        "Top 1 et Top 5 face au hasard",
        f"On teste les {n} pistes dont le dugong est identifié à la main et a au moins une autre piste. Le Top 1 réussit quand la "
        "meilleure paire d'images montre ce dugong ; le Top 5, quand l'une des 5 meilleures paires le montre.\n"
        "Le hasard se calcule piste par piste : parmi toutes les autres pistes candidates, quelle chance a un tirage au sort de "
        f"tomber sur le bon dugong ? Exemple : la piste {exemple['piste']} a {cand} candidates, dont {bonnes} du même dugong ; "
        f"un tirage au sort réussit le Top 1 avec la probabilité {bonnes}/{cand} = {str(exemple['hasard_top1']).replace('.', ',')}. "
        "Pour le Top 5, on tire 5 paires d'images au hasard et on regarde si l'une d'elles montre le bon dugong. On additionne "
        f"ces probabilités sur les {n} pistes : c'est le nombre de pistes justes attendu au hasard (barres grises).\n"
        f"À droite, on retire d'abord les vidéos du même vol que la piste jugée. {n} pistes ne donnent pas un taux général.")
    fig._legende_en_haut = True
    article(fig, SORTIE)
    print(f"écrit : {SORTIE} ; " + " ; ".join(
        f"{c} {m} : {resultats[(c, m)][0]} sur {resultats[(c, m)][1]}, hasard {resultats[(c, m)][2]}"
        for c, _ in CONDITIONS for m, _ in MESURES))


if __name__ == "__main__":
    main()
