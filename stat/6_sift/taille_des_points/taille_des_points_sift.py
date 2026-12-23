"""Rôle   : sur trois images d'une piste (la mieux notée, la plus floue, la plus chargée en reflets), montre la taille
         des points SIFT et ce que le plafond de 7 px retire ; le texte du haut compte ces points sur les images retenues.
Entrée : <vidéo>_scores_simples.csv, <vidéo>_mesures_zone.csv, les recadrages orientés, et code/etapes/3_sift/fonctions_sift.py (la chaîne).
Sortie : une image PNG dans stat/<étape>/<mesure>/ du dossier de travail (rangé dans stat/<étape>/<mesure>/).
Usage  : python taille_des_points_sift.py [--video NOM --piste N]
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


def points_sans_plafond(ST, im, m):
    """Cherche les 100 points les plus contrastés sans le plafond de taille.

    Args:
        ST (module): fonctions_sift de la chaîne.
        im (np.ndarray): l'image prétraitée.
        m (np.ndarray): le masque prétraité.

    Returns:
        list: les points-clés OpenCV.
    """
    plafond = ST.REGLAGES["taille_max_px"]
    ST.REGLAGES["taille_max_px"] = float("inf")
    try:
        return ST.points_sift(im, m)[0]
    finally:
        ST.REGLAGES["taille_max_px"] = plafond


def histogramme(ax, tailles, cases, plafond):
    """Trace les tailles de points : gardés en bleu, retirés par le plafond en orange.

    Args:
        ax (matplotlib.axes.Axes): le cadre à remplir.
        tailles (np.ndarray): les tailles des points en px.
        cases (np.ndarray): les bornes des barres, communes à tous les graphes.
        plafond (float): la taille maximale gardée par la chaîne.

    Returns:
        None.
    """
    for choix, couleur, nom in ((tailles <= plafond, BLEU, "point gardé"),
                                (tailles > plafond, ORANGE, "point jeté")):
        if choix.any():
            ax.hist(tailles[choix], bins=cases, color=couleur, label=nom)
    ax.axvline(plafond, color="#191919", linewidth=1, linestyle=(0, (4, 3)))
    ax.set_xlim(0, cases[-1])
    ax.set_xlabel("taille du point (en pixels)")
    ax.set_ylabel("nombre de points")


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
    """Cherche les points des images retenues et de trois exemples, et trace leurs tailles.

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
    top = [l for l in lire_csv(os.path.join(selection, ident + "_score", ident + "_scores_simples.csv"))
           if l["piste"] == a.piste and l["dans_le_top"] == "oui"]
    crops = {l["image"]: l for l in lire_csv(os.path.join(recadrages, ident + "_recadrages_orientes.csv"))
             if l["piste"] == a.piste}
    plafond = ST.REGLAGES["taille_max_px"]
    tailles = []
    for l in top:
        image = os.path.join(recadrages, crops[l["image"]]["fichier_recadrage"])
        masque = os.path.join(recadrages, crops[l["image"]]["fichier_masque"])
        im, m = ST.pretraiter(image, masque)
        kp = points_sans_plafond(ST, im, m)
        assert all(q.size <= plafond for q in ST.points_sift(im, m)[0]), "la chaîne garde un point trop gros"
        tailles += [q.size for q in kp]
    tailles = np.array(tailles)

    # trois images à montrer, choisies par les mesures de la chaîne
    rangs = {l["image"]: int(l["rang"]) for l in lire_csv(os.path.join(selection, ident + "_score", ident +
             "_scores_simples.csv")) if l["piste"] == a.piste}
    mesures = [l for l in lire_csv(os.path.join(selection, ident + "_mesures", ident + "_mesures_zone.csv"))
               if l["piste"] == a.piste and np.isfinite(float(l["ln_v_laplacien"] or "nan"))]
    exemples = [("La mieux notée", min(rangs, key=rangs.get)),
                ("La plus floue", min(mesures, key=lambda l: float(l["ln_v_laplacien"]))["image"]),
                ("La plus chargée en reflets", max(mesures, key=lambda l: float(l["reflets_zone_pct"]))["image"])]
    reflets = {l["image"]: float(l["reflets_zone_pct"]) for l in mesures}

    montres = []
    for nom, numero in exemples:
        image = os.path.join(recadrages, crops[numero]["fichier_recadrage"])
        im, m = ST.pretraiter(image, os.path.join(recadrages, crops[numero]["fichier_masque"]))
        montres.append((nom, numero, image, im, points_sans_plafond(ST, im, m)))
    # même axe pour les trois graphes, assez long pour le plus gros point montré
    plus_gros = max([10.0] + [q.size for e in montres for q in e[4]])
    cases = np.arange(0, np.ceil(plus_gros) + 0.25, 0.25)

    fig = plt.figure(figsize=(13, 24))
    grille = fig.add_gridspec(6, 1, height_ratios=[0.7, 1.2] * 3, hspace=0.35)
    for k, (nom, numero, image, im, points) in enumerate(montres):
        graphe = fig.add_subplot(grille[2 * k])
        histogramme(graphe, np.array([q.size for q in points]), cases, plafond)
        couleur = cv2.imread(image, cv2.IMREAD_UNCHANGED)[:, :, :3]
        couleur = cv2.resize(couleur, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_CUBIC)
        vue = fig.add_subplot(grille[2 * k + 1])
        vue.imshow(cv2.cvtColor(couleur, cv2.COLOR_BGR2RGB))
        vue.axis("off")
        for q in points:
            vue.add_patch(plt.Circle(q.pt, q.size / 2, fill=False, linewidth=1.2,
                                     color=ORANGE if q.size > plafond else BLEU))
        place = ("rang %d sur %d" % (rangs[numero], len(rangs)) if numero in rangs
                 else "non notée, car trop de reflets")
        jetes = sum(q.size > plafond for q in points)
        graphe.set_title("Image %d, %s (%s ; reflets sur %.0f %% du dos) : %d points sur %d jetés"
                         % (k + 1, nom.lower(), place, reflets.get(numero, float("nan")), jetes, len(points)),
                         loc="left", fontsize=12)
        if k == 0:
            premier = graphe
        print("%s : image %s, %s, reflets %.1f %%, %d points, médiane %.2f px, %d au-dessus de %.0f px"
              % (nom, numero, place, reflets.get(numero, float("nan")), len(points),
                 np.median([q.size for q in points]), sum(q.size > plafond for q in points), plafond))
    gros = int((tailles > plafond).sum())
    entete(fig, premier, "Taille des points SIFT sur le dugong",
           "Un point SIFT est un petit détail repéré sur la peau du dugong. Ces points servent à reconnaître l'animal.\n"
           "Chaque point a une taille. Nos programmes jettent les points de plus de %.0f pixels, puis gardent les 100 plus "
           "contrastés.\n"
           "La figure montre 3 images : la mieux notée, la plus floue, la plus couverte de reflets.\n"
           "Graphe : les 100 points les plus contrastés de l'image, comptés par taille. Photo : leur place (cercle = taille "
           "du point).\n"
           "Sur les %d images que nous utilisons (les mieux notées), %d points sur %d dépassent %.0f pixels.\n"
           "Exemple : vidéo %s, dugong n° %s (piste %s)."
           % (plafond, len(top), gros, len(tailles), plafond, ident, a.piste, a.piste),
           [Patch(color=BLEU, label="point gardé (%.0f pixels ou moins)" % plafond),
            Patch(color=ORANGE, label="point jeté (plus de %.0f pixels)" % plafond),
            Line2D([], [], color="#191919", linestyle=(0, (4, 3)), label="limite de %.0f pixels" % plafond)])
    sortie = os.path.join(FIGURES, "%s_piste%s_taille_des_points.png" % (ident, a.piste))
    article(fig, sortie)
    print("écrit : %s ; %d images, %d points, %d au-dessus de %.0f px ; taille médiane %.2f px"
          % (sortie, len(top), len(tailles), gros, plafond, np.median(tailles)))


if __name__ == "__main__":
    main()
