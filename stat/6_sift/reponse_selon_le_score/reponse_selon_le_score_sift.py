"""Rôle   : pour chaque image d'une piste, montre le contraste des points SIFT (« réponse » : médiane et maximum) selon le
         score de l'image, et redessine quatre images prises à intervalles réguliers du classement.
         Mesure : corrélation de rang (Spearman) entre le score et chacune des deux valeurs. Descriptif, sans seuil.
Entrée : resultats_tests/4_sift/points_par_image.csv (images déjà mesurées), <vidéo>_scores_simples.csv, les recadrages
         orientés et code/etapes/3_sift/fonctions_sift.py (la chaîne, pour redessiner les quatre images).
Sortie : une image PNG dans stat/<étape>/<mesure>/ du dossier de travail (rangé dans stat/<étape>/<mesure>/).
Usage  : python reponse_selon_le_score_sift.py [--video NOM --piste N]
"""
import argparse, csv, os, sys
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


def lire_csv(chemin):
    """Lit un CSV séparé par des virgules.

    Args:
        chemin (str): le CSV.

    Returns:
        list[dict]: les lignes.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rangs_moyens(v):
    """Donne le rang de chaque valeur ; les ex æquo reçoivent leur rang moyen.

    Args:
        v (np.ndarray): les valeurs.

    Returns:
        np.ndarray: les rangs, à partir de 1.
    """
    _, inverse, n = np.unique(v, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) / 2)[inverse]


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
    """Trace le contraste des points selon le score et redessine quatre images.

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
    table = [l for l in lire_csv(os.path.join(INDONESIA, "resultats_tests", "4_sift", "points_par_image.csv"))
             if l["video"] == ident and l["piste"] == a.piste]
    actuels = {l["image"]: int(l["rang"]) for l in lire_csv(os.path.join(selection, ident + "_score", ident +
               "_scores_simples.csv")) if l["piste"] == a.piste}
    assert {l["image"]: int(l["rang"]) for l in table} == actuels, "le tableau des points ne suit plus les scores"
    crops = {l["image"]: l for l in lire_csv(os.path.join(recadrages, ident + "_recadrages_orientes.csv"))
             if l["piste"] == a.piste}
    table.sort(key=lambda l: -int(l["rang"]))                  # du score le plus bas au plus haut
    score, mediane, maximum = (np.array([float(l[c]) for l in table])
                               for c in ("score", "reponse_mediane", "reponse_max"))
    liens = [float(np.corrcoef(rangs_moyens(score), rangs_moyens(y))[0, 1]) for y in (mediane, maximum)]
    exemples = [int(round(i)) for i in np.linspace(0, len(table) - 1, 4)]

    montres = []
    for i in exemples:
        ligne = table[i]
        image = os.path.join(recadrages, crops[ligne["image"]]["fichier_recadrage"])
        im, m = ST.pretraiter(image, os.path.join(recadrages, crops[ligne["image"]]["fichier_masque"]))
        points = ST.points_sift(im, m)[0]
        r = np.float32([q.response for q in points])
        assert abs(np.median(r) - mediane[i]) < 1e-4 and abs(r.max() - maximum[i]) < 1e-4, "image recalculée différente"
        montres.append((ligne, image, im, points))
    couleurs = matplotlib.cm.ScalarMappable(
        norm=matplotlib.colors.Normalize(min(q.response for e in montres for q in e[3]),
                                         max(q.response for e in montres for q in e[3])), cmap="viridis")

    fig = plt.figure(figsize=(13, 22))
    grille = fig.add_gridspec(6, 1, height_ratios=[1.4, 0.05, 1.2, 1.2, 1.2, 1.2], hspace=0.34)
    ax = fig.add_subplot(grille[0])
    ax.scatter(score, maximum, s=8, color=ORANGE, alpha=0.5, label="_")
    ax.scatter(score, mediane, s=8, color=BLEU, alpha=0.5, label="_")
    ax.set_ylim(0, maximum.max() * 1.2)
    for numero, i in enumerate(exemples, 1):
        ax.axvline(score[i], color="#777777", linewidth=0.8, linestyle=(0, (4, 3)))
        ax.text(score[i], ax.get_ylim()[1] * 0.96, " %d" % numero, fontweight="bold", fontsize=12, va="top")
    ax.set_xlabel("note de l'image (score) : plus à droite = meilleure image")
    ax.set_ylabel("contraste du point")
    oui = "Le contraste des points monte avec la note" if min(liens) > 0.5 else "Le lien n'est pas net"
    entete(fig, ax, "Contraste des points SIFT selon la note de l'image",
           "Un point SIFT est un petit détail repéré sur la peau du dugong. Son contraste dit à quel point il ressort.\n"
           "Chaque image reçoit une note de qualité : le score. Le graphe montre les %d images notées d'un dugong.\n"
           "Chaque image donne deux points, l'un au-dessus de l'autre : un bleu et un orange.\n"
           "%s. Force du lien (0 = aucun, 1 = parfait) : %.2f en bleu, %.2f en orange (corrélation de Spearman).\n"
           "La note tient déjà compte du contraste de l'image : une partie de ce lien est donc normale.\n"
           "Sous le graphe : les 4 images repérées par les traits 1 à 4, avec leurs 100 points.\n"
           "Exemple : vidéo %s, dugong n° %s (piste %s)."
           % (len(table), oui, liens[0], liens[1], ident, a.piste, a.piste),
           [Line2D([], [], marker="o", linestyle="", color=BLEU,
                   label="contraste médian de l'image (la moitié de ses 100 points est en dessous)"),
            Line2D([], [], marker="o", linestyle="", color=ORANGE, label="contraste du meilleur point de l'image"),
            Line2D([], [], color="#777777", linestyle=(0, (4, 3)), label="les 4 images montrées sous le graphe")],
           depart=12)
    for numero, (ligne, image, im, points) in enumerate(montres, 1):
        photo = cv2.imread(image, cv2.IMREAD_UNCHANGED)[:, :, :3]
        photo = cv2.resize(photo, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_CUBIC)
        vue = fig.add_subplot(grille[numero + 1])
        vue.imshow(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB))
        vue.axis("off")
        for q in points:
            vue.add_patch(plt.Circle(q.pt, max(q.size / 2, 4), fill=False, linewidth=1.8,
                                     color=couleurs.to_rgba(q.response)))
        i = exemples[numero - 1]
        rang = int(ligne["rang"])
        quoi = ", la moins bien notée" if rang == len(table) else ", la mieux notée" if rang == 1 else ""
        vue.set_title("Image %d%s (rang %d sur %d, score %.2f) : contraste médian %.3f, meilleur point %.3f"
                      % (numero, quoi, rang, len(table), score[i], mediane[i], maximum[i]), loc="left", fontsize=12)
        print("image %d : %s, rang %s, score %.2f, médiane %.5f, maximum %.5f"
              % (numero, ligne["image"], ligne["rang"], score[i], mediane[i], maximum[i]))
    barre = fig.add_subplot(grille[1])
    fig.colorbar(couleurs, cax=barre, orientation="horizontal")
    barre.set_xlabel("contraste du point")
    barre.set_title("Couleur des cercles sur les photos = contraste du point (violet : faible ; jaune : fort). "
                    "Petits cercles agrandis.", loc="left", fontsize=11)
    sortie = os.path.join(FIGURES, "%s_piste%s_reponse_selon_le_score.png" % (ident, a.piste))
    article(fig, sortie)
    print("écrit : %s ; %d images, Spearman médiane %.3f, maximum %.3f" % (sortie, len(table), liens[0], liens[1]))


if __name__ == "__main__":
    main()
