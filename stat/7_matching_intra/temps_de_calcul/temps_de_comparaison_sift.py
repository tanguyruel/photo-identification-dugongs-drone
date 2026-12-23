"""Rôle   : mesure le temps de comparaison des images d'une piste entre elles (brute force), selon le nombre d'images.
         Mesure : pour n images (les mieux notées d'abord), temps pour comparer toutes les paires dans les deux sens,
         avec knnMatch seul (la courbe) puis avec Lowe et RANSAC (chiffre du texte). Descriptif, sans seuil.
         La recherche des points n'est pas comptée.
Entrée : <vidéo>_scores_simples.csv, les recadrages orientés et code/etapes/3_sift/fonctions_sift.py (la chaîne).
Sortie : une image PNG dans stat/<étape>/<mesure>/ du dossier de travail (rangé dans stat/<étape>/<mesure>/).
Usage  : python temps_de_comparaison_sift.py [--video NOM --piste N]
"""
import argparse, csv, os, sys, time
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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
    """Écrit au-dessus du graphe la légende, puis l'explication, puis le titre.

    Args:
        fig (matplotlib.figure.Figure): la figure.
        ax (matplotlib.axes.Axes): le graphe.
        titre (str): le titre.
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


def virgule(x):
    """Écrit un nombre à la française, avec une virgule et une décimale.

    Args:
        x (float): le nombre.

    Returns:
        str: le nombre écrit.
    """
    return ("%.1f" % x).replace(".", ",")


def main():
    """Cherche les points des images utilisées, chronomètre toutes leurs comparaisons et trace le temps total.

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
    selection = os.path.join(INDONESIA, "photo_id", "sangihe", ident, ident + "_2_frame_selection")
    recadrages = os.path.join(selection, ident + "_recadrages")
    utilisees = sorted((l for l in lire_csv(os.path.join(selection, ident + "_score", ident + "_scores_simples.csv"))
                        if l["piste"] == a.piste and l["dans_le_top"] == "oui"), key=lambda l: int(l["rang"]))
    crops = {l["image"]: l for l in lire_csv(os.path.join(recadrages, ident + "_recadrages_orientes.csv"))
             if l["piste"] == a.piste}
    ext = [ST.extraire(*(os.path.join(recadrages, crops[l["image"]][c])
                                         for c in ("fichier_recadrage", "fichier_masque"))) for l in utilisees]
    ST.PTS, ST.DES, ST.LONG = ([e[k] for e in ext] for k in range(3))
    assert all(len(d) == ST.REGLAGES["points"] for d in ST.DES), "une image a moins de points que prévu"
    print("points trouvés pour %d images" % len(ext), flush=True)

    bf, complet = [], []                                       # temps ajouté par chaque nouvelle image
    apparieur = cv2.BFMatcher(cv2.NORM_L2)
    for j in range(len(ext)):
        seul = tout = 0.0
        for i in range(j):
            t0 = time.perf_counter()
            apparieur.knnMatch(ST.DES[i], ST.DES[j], k=2)
            apparieur.knnMatch(ST.DES[j], ST.DES[i], k=2)
            t1 = time.perf_counter()
            ST.sens_detail(i, j, apparieur)
            ST.sens_detail(j, i, apparieur)
            seul, tout = seul + t1 - t0, tout + time.perf_counter() - t1
        bf.append(seul)
        complet.append(tout)
        if (j + 1) % 20 == 0:
            print("%d images sur %d, %.1f s" % (j + 1, len(ext), sum(bf)), flush=True)

    bf, complet = np.r_[0, np.cumsum(bf)], np.r_[0, np.cumsum(complet)]  # indice = nombre d'images
    n, paires = len(ext), len(ext) * (len(ext) - 1) // 2
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.plot(np.arange(1, n + 1), bf[1:], color=BLEU, linewidth=2.5)
    for k in [k for k in (40, n) if k <= n]:
        ax.plot(k, bf[k], "o", color=BLEU, markersize=8)
        ax.annotate("%d images : %s secondes" % (k, virgule(bf[k])), (k, bf[k]), textcoords="offset points",
                    xytext=(-8, 10) if k == n else (0, 18), ha="right" if k == n else "center", fontsize=13, fontweight="bold")
    ax.set_xlim(0, n * 1.02)
    ax.set_ylim(0, bf[n] * 1.12)
    ax.yaxis.set_major_formatter(lambda v, _: ("%g" % v).replace(".", ","))
    ax.set_xlabel("nombre d'images comparées entre elles", fontsize=12)
    ax.set_ylabel("temps de calcul total (en secondes)", fontsize=12)
    entete(fig, ax, "Temps de calcul de la comparaison des images selon le nombre d'images",
           "Chaque image est décrite par %d points SIFT : de petits détails repérés sur la peau du dugong.\n"
           "Comparer deux images : pour chaque point de l'une, chercher le point le plus ressemblant de l'autre.\n"
           "La méthode « brute force » (BF) essaie toutes les possibilités. La comparaison est faite dans les deux sens.\n"
           "Ici, les images d'un même dugong sont toutes comparées entre elles. %d images font %d paires.\n"
           "Quand le nombre d'images double, le temps est multiplié par 4 environ.\n"
           "%d images : %s secondes, et %s secondes avec les vérifications (filtre de Lowe puis RANSAC).\n"
           "Notre méthode compare des dugongs différents : ce test sert à connaître le coût selon le nombre d'images.\n"
           "Exemple : vidéo %s, dugong n° %s (piste %s). Mesure faite sur un seul cœur de processeur."
           % (ST.REGLAGES["points"], n, paires, n, virgule(bf[n]), virgule(complet[n]), ident, a.piste, a.piste),
           [Line2D([], [], color=BLEU, linewidth=2.5, label="temps de comparaison (brute force) de toutes les paires")],
           depart=12)
    sortie = os.path.join(FIGURES, "%s_piste%s_temps_de_comparaison.png" % (ident, a.piste))
    article(fig, sortie)
    print("écrit : %s ; %d images, %d paires ; 40 images %.2f s, %d images %.2f s ; avec Lowe et RANSAC %.2f s"
          % (sortie, n, paires, bf[min(40, n)], n, bf[n], complet[n]))


if __name__ == "__main__":
    main()
