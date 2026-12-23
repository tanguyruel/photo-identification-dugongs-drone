"""Rôle   : sur les images la mieux et la moins bien notées d'une piste, montre le contraste des points SIFT (« réponse ») ;
         le texte du haut compare les 10 % d'images les mieux notées aux 10 % les moins bien notées de la piste.
Entrée : <vidéo>_scores_simples.csv, les recadrages orientés, et code/etapes/3_sift/fonctions_sift.py (la chaîne).
Sortie : une image PNG dans stat/<étape>/<mesure>/ du dossier de travail (rangé dans stat/<étape>/<mesure>/).
Usage  : python contraste_des_points_sift.py [--video NOM --piste N]
"""
import argparse, csv, math, os, sys
import numpy as np
import cv2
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
BLEU, ORANGE = "#0072B2", "#E69F00"
PART = 0.10                                                    # part des bonnes et des mauvaises images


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
    """Cherche les points des bonnes et des mauvaises images et trace le contraste de deux exemples.

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", default=VIDEO)
    ap.add_argument("--piste", default=PISTE)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(DEPOT, "etapes", "3_sift"))
    import fonctions_sift as ST

    ident = a.video
    selection = os.path.join(INDONESIA, "photo_id", "sangihe", ident, ident + "_2_frame_selection")
    recadrages = os.path.join(selection, ident + "_recadrages")
    rangs = {l["image"]: int(l["rang"]) for l in lire_csv(os.path.join(selection, ident + "_score", ident +
             "_scores_simples.csv")) if l["piste"] == a.piste}
    crops = {l["image"]: l for l in lire_csv(os.path.join(recadrages, ident + "_recadrages_orientes.csv"))
             if l["piste"] == a.piste}
    classees = sorted(rangs, key=rangs.get)
    k = math.ceil(PART * len(classees))
    assert 2 * k <= len(classees), "piste trop courte pour comparer"

    def chercher(numero):
        image = os.path.join(recadrages, crops[numero]["fichier_recadrage"])
        im, m = ST.pretraiter(image, os.path.join(recadrages, crops[numero]["fichier_masque"]))
        return image, im, ST.points_sift(im, m)[0]

    medianes = [float(np.median(np.float32([q.response for n in numeros for q in chercher(n)[2]])))
                for numeros in (classees[:k], classees[-k:])]
    montres = [(nom, numero, couleur) + chercher(numero) for nom, numero, couleur in
               (("La mieux notée", classees[0], BLEU), ("La moins bien notée", classees[-1], ORANGE))]
    cases = np.linspace(0, max(q.response for e in montres for q in e[5]), 40)

    fig = plt.figure(figsize=(13, 16))
    grille = fig.add_gridspec(4, 1, height_ratios=[0.7, 1.2] * 2, hspace=0.35)
    for i, (nom, numero, couleur, image, im, points) in enumerate(montres):
        r = np.float32([q.response for q in points])
        graphe = fig.add_subplot(grille[2 * i])
        graphe.hist(r, bins=cases, color=couleur)
        graphe.axvline(np.median(r), color="#191919", linewidth=1, linestyle=(0, (4, 3)))
        graphe.text(np.median(r), graphe.get_ylim()[1] * 0.92, "  médiane : %.3f" % np.median(r))
        graphe.set_xlim(0, cases[-1])
        graphe.set_xlabel("contraste du point (plus grand = détail plus marqué)")
        graphe.set_ylabel("nombre de points")
        graphe.set_title("Image %s (rang %d sur %d) : %d points" % (nom.lower(),
                                                             rangs[numero], len(rangs), len(points)),
                         loc="left", fontsize=12)
        if i == 0:
            premier = graphe
        photo = cv2.imread(image, cv2.IMREAD_UNCHANGED)[:, :, :3]
        photo = cv2.resize(photo, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_CUBIC)
        vue = fig.add_subplot(grille[2 * i + 1])
        vue.imshow(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB))
        vue.axis("off")
        for q in points:
            vue.add_patch(plt.Circle(q.pt, q.size / 2, fill=False, linewidth=1.2, color=couleur))
        print("%s : image %s, rang %d, %d points, contraste médian %.5f"
              % (nom, numero, rangs[numero], len(points), np.median(r)))
    ecart = 100 * (medianes[0] / medianes[1] - 1)
    entete(fig, premier, "Contraste des points SIFT : image la mieux notée et image la moins bien notée",
           "Un point SIFT est un petit détail repéré sur la peau du dugong. Son contraste dit à quel point il ressort.\n"
           "Chaque image reçoit une note de qualité. La figure compare la mieux notée et la moins bien notée d'un dugong.\n"
           "Graphe : les 100 points de l'image, comptés selon leur contraste. Photo : leur place.\n"
           "Sur toute la piste, le contraste médian vaut %.3f sur les %d meilleures images et %.3f sur les %d moins "
           "bonnes (%+.0f %%).\n"
           "La note tient déjà compte du contraste de l'image : une partie de cet écart est donc normale.\n"
           "Exemple : vidéo %s, dugong n° %s (piste %s)."
           % (medianes[0], k, medianes[1], k, ecart, ident, a.piste, a.piste),
           [Patch(color=BLEU, label="image la mieux notée"), Patch(color=ORANGE, label="image la moins bien notée"),
            Line2D([], [], color="#191919", linestyle=(0, (4, 3)),
                   label="médiane : la moitié des points a un contraste plus faible")])
    sortie = os.path.join(FIGURES, "%s_piste%s_contraste_des_points.png" % (ident, a.piste))
    article(fig, sortie)
    print("écrit : %s ; %d images par groupe, médiane bonnes %.5f, mauvaises %.5f, écart %+.1f %%"
          % (sortie, k, medianes[0], medianes[1], ecart))


if __name__ == "__main__":
    main()
