"""Rôle   : mesure le temps de calcul des points SIFT d'une piste, une image à la fois, et le montre selon le nombre
         d'images calculées (les mieux notées d'abord, comme le top de la chaîne).
         Mesure : temps écoulé par image (lecture du recadrage et du masque, préparation, points SIFT). Descriptif, sans
         seuil. La comparaison entre images n'est pas comptée.
Entrée : resultats_tests/4_sift/points_par_image.csv (images et nombre de points), les recadrages orientés et
         code/etapes/3_sift/fonctions_sift.py (la chaîne).
Sortie : une image PNG dans stat/<étape>/<mesure>/ du dossier de travail (rangé dans stat/<étape>/<mesure>/).
Usage  : python temps_de_calcul_sift.py [--video NOM --piste N]
"""
import argparse, csv, os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import offset_copy

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
from article import article  # noqa: E402
INDONESIA = RACINE
VIDEO, PISTE = "20251105_DJI_20251105123244_0001_V", "1"      # piste d'exemple de toutes les figures
BLEU = "#0072B2"


def lire_csv(chemin):
    """Lit un CSV séparé par des virgules.

    Args:
        chemin (str): le CSV.

    Returns:
        list[dict]: les lignes.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def entete(fig, ax, titre, texte, poignees=(), depart=30):
    """Place la légende au-dessus du premier graphe et garde titre et explication pour le bas.

    Args:
        fig (matplotlib.figure.Figure): la figure.
        ax (matplotlib.axes.Axes): le premier graphe.
        titre (str): la question posée.
        texte (str): les phrases d'explication, une par ligne.
        poignees (list): les éléments de la légende.
        depart (float): la hauteur de départ au-dessus du graphe, en points.

    Returns:
        None.
    """
    def haut(points):
        return offset_copy(ax.transAxes, fig=fig, y=points, units="points")

    if poignees:
        ax.legend(handles=list(poignees), frameon=False, fontsize=12, loc="lower left", bbox_to_anchor=(0, 1),
                  bbox_transform=haut(depart))
        depart += 19 * len(poignees) + 16
    fig._legende = (titre, texte)  # article() les écrit sous le graphe


def main():
    """Chronomètre les points SIFT de chaque image de la piste et trace le temps cumulé.

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", default=VIDEO)
    ap.add_argument("--piste", default=PISTE)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(DEPOT, "etapes", "3_sift"))
    import fonctions_sift as ST                                # met OpenCV sur un seul fil de calcul

    assert len(os.sched_getaffinity(0)) == 1, "le texte dit un seul cœur : le serveur en a plusieurs"

    ident = a.video
    resultats = os.path.join(INDONESIA, "resultats_tests", "4_sift")
    recadrages = os.path.join(INDONESIA, "photo_id", "sangihe", ident, ident + "_2_frame_selection",
                              ident + "_recadrages")
    table = [l for l in lire_csv(os.path.join(resultats, "points_par_image.csv"))
             if l["video"] == ident and l["piste"] == a.piste]
    table.sort(key=lambda l: int(l["rang"]))                   # de la mieux notée à la moins notée
    top = sum(l["top"] == "True" for l in table)
    assert top and all((l["top"] == "True") == (k < top) for k, l in enumerate(table)), "le top n'est pas en tête"
    crops = {l["image"]: l for l in lire_csv(os.path.join(recadrages, ident + "_recadrages_orientes.csv"))
             if l["piste"] == a.piste}
    temps = []
    for k, l in enumerate(table, 1):
        fichiers = [os.path.join(recadrages, crops[l["image"]][c]) for c in ("fichier_recadrage", "fichier_masque")]
        t0 = time.perf_counter()
        points = ST.points_sift(*ST.pretraiter(*fichiers))[0]
        temps.append(time.perf_counter() - t0)
        assert len(points) == int(l["n_points"]), "points différents du calcul complet : image %s" % l["image"]
        if k % 100 == 0:
            print("%d images sur %d, %.0f s" % (k, len(table), sum(temps)), flush=True)

    cumul = np.r_[0, np.cumsum(temps)]
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.plot(np.arange(len(cumul)), cumul, color=BLEU, linewidth=2.5)
    ax.axvline(top, color="#777777", linewidth=1, linestyle=(0, (4, 3)))
    for n in (top, len(table)):
        ax.plot(n, cumul[n], "o", color=BLEU, markersize=8)
        ax.annotate("%d images : %.0f secondes" % (n, cumul[n]), (n, cumul[n]), textcoords="offset points",
                    xytext=(10, -4) if n == top else (-8, 10), ha="left" if n == top else "right", fontsize=13,
                    fontweight="bold")
    ax.set_xlim(0, len(table) * 1.02)
    ax.set_ylim(0, cumul[-1] * 1.12)
    ax.set_xlabel("nombre d'images traitées", fontsize=12)
    ax.set_ylabel("temps de calcul total (en secondes)", fontsize=12)
    entete(fig, ax, "Temps de calcul des points SIFT selon le nombre d'images",
           "Un point SIFT est un petit détail repéré sur la peau du dugong.\n"
           "Le programme cherche ces points image par image, en commençant par les mieux notées.\n"
           "Le temps de calcul d'une image est d'environ %.1f seconde, lecture du fichier comprise.\n"
           "Les %d meilleures images, les seules que nous utilisons : %.0f secondes de calcul.\n"
           "Les %d images notées de ce dugong : %.0f secondes de calcul, soit environ %.0f minutes.\n"
           "La comparaison des images entre elles n'est pas comptée. Mesure faite sur un seul cœur de processeur.\n"
           "Exemple : vidéo %s, dugong n° %s (piste %s)."
           % (np.median(temps), top, cumul[top], len(table), cumul[-1], cumul[-1] / 60, ident, a.piste, a.piste),
           [Line2D([], [], color=BLEU, linewidth=2.5, label="temps de calcul total depuis la première image"),
            Line2D([], [], color="#777777", linestyle=(0, (4, 3)),
                   label="limite des %d images que nous utilisons (les 10 %% les mieux notées)" % top)], depart=12)
    sortie = os.path.join(FIGURES, "%s_piste%s_temps_de_calcul.png" % (ident, a.piste))
    article(fig, sortie)
    print("écrit : %s ; %d images ; top %.1f s, toutes %.1f s ; médiane %.0f ms par image"
          % (sortie, len(table), cumul[top], cumul[-1], 1000 * np.median(temps)))


if __name__ == "__main__":
    main()
