"""Rôle   : compte les points SIFT que la chaîne retire parce qu'ils sont près du bord, et montre où ils sont.
Entrée : les images retenues d'une piste (<vidéo>_scores_simples.csv, recadrages orientés et masques).
Sortie : points_retires_pres_du_bord.png et .pdf, dans stat/<étape>/<mesure>/ du dossier de travail. Rien d'autre n'est écrit.
Usage  : python points_retires_pres_du_bord.py                (la piste d'exemple)
         python points_retires_pres_du_bord.py --video NOM --piste N
         Le script est rangé dans stat/<étape>/<mesure>/.
"""
import argparse, csv, os, sys
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
from article import article  # noqa: E402
INDONESIA = RACINE
VIDEO, PISTE = "20251105_DJI_20251105123244_0001_V", "1"               # piste d'exemple de toutes les figures
# les trois sorts d'un point : (nom, couleur)
SORTS = [("retiré par l'érosion du masque", "#D55E00"),
         ("retiré : plus près du bord que sa taille", "#F0E442"),
         ("gardé", "#000000")]


def lire_csv(chemin):
    """Lit un CSV séparé par des virgules.

    Args:
        chemin (str): le CSV.

    Returns:
        list[dict]: les lignes.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def classer_les_points(ST, fichier_image, fichier_masque):
    """Cherche les points sur le masque entier, puis dit quelle règle de la chaîne retirerait chacun.

    Args:
        ST (module): fonctions_sift de la chaîne.
        fichier_image (str): le recadrage PNG.
        fichier_masque (str): le masque .npy.

    Returns:
        tuple: (les points ; le sort de chacun (0, 1 ou 2, voir SORTS) ; le masque entier ; le masque réduit ; la marge
        d'érosion en px de l'image analysée).
    """
    # la préparation de la chaîne, sans son érosion : cv2.erode est neutralisé le temps de cet appel
    eroder = cv2.erode
    cv2.erode = lambda masque, noyau: masque
    try:
        im, entier = ST.pretraiter(fichier_image, fichier_masque)
    finally:
        cv2.erode = eroder
    k = max(3, int(ST.REGLAGES["erosion_part"] * max(im.shape)))
    reduit = cv2.erode(entier, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=ST.REGLAGES["contraste"],
                           edgeThreshold=ST.REGLAGES["arete"])
    points = [q for q in sift.detect(im, entier) if q.size <= ST.REGLAGES["taille_max_px"]]
    bord = cv2.distanceTransform((reduit > 0).astype(np.uint8), cv2.DIST_L2, 3)
    sorts = []
    for q in points:
        x, y = int(q.pt[0]), int(q.pt[1])
        sorts.append(0 if reduit[y, x] == 0 else 1 if bord[y, x] < q.size else 2)
    return points, np.array(sorts, int), entier, reduit, k


def montrer(ax, fichier_image, points, sorts, entier, reduit):
    """Dessine un recadrage avec ses deux contours et ses points colorés selon leur sort.

    Args:
        ax (matplotlib.axes.Axes): le cadre à remplir.
        fichier_image (str): le recadrage PNG.
        points (list): les points-clés OpenCV.
        sorts (np.ndarray): le sort de chaque point.
        entier (np.ndarray): le masque entier.
        reduit (np.ndarray): le masque après érosion.

    Returns:
        None.
    """
    bgr = cv2.imread(fichier_image, cv2.IMREAD_COLOR)
    bgr = cv2.resize(bgr, (entier.shape[1], entier.shape[0]), interpolation=cv2.INTER_CUBIC)
    for masque, trait in ((entier, 2), (reduit, 1)):
        contours = cv2.findContours((masque > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        cv2.drawContours(bgr, contours, -1, (255, 255, 255), trait)
    ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    for sort, (_, couleur) in enumerate(SORTS):
        xy = np.array([q.pt for q, s in zip(points, sorts) if s == sort]).reshape(-1, 2)
        ax.plot(xy[:, 0], xy[:, 1], "o", markersize=4.5, color=couleur, markeredgecolor="#FFFFFF", markeredgewidth=0.4)
    ax.axis("off")


def main():
    """Compte les points retirés sur les images retenues et montre quatre images.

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
    top = sorted((l for l in lire_csv(os.path.join(selection, ident + "_score", ident + "_scores_simples.csv"))
                  if l["piste"] == a.piste and l["dans_le_top"] == "oui"), key=lambda l: int(l["rang"]))
    crops = {l["image"]: l for l in lire_csv(os.path.join(recadrages, ident + "_recadrages_orientes.csv"))
             if l["piste"] == a.piste}
    montrees = [int(i) for i in np.linspace(0, len(top) - 1, 4).round()]     # quatre rangs régulièrement espacés
    tous, forts, marges, exemples = np.zeros(3, int), np.zeros(3, int), [], []
    for i, l in enumerate(top):
        image = os.path.join(recadrages, crops[l["image"]]["fichier_recadrage"])
        masque = os.path.join(recadrages, crops[l["image"]]["fichier_masque"])
        points, sorts, entier, reduit, k = classer_les_points(ST, image, masque)
        tous += np.bincount(sorts, minlength=3)
        # les plus contrastés sans aucune règle de bord : ceux qui prendraient les places de la chaîne
        premiers = sorted(range(len(points)), key=lambda j: -points[j].response)[:ST.REGLAGES["points"]]
        forts += np.bincount(sorts[premiers], minlength=3)
        marges.append(k)
        if i in montrees:
            exemples.append((int(l["rang"]), image, [points[j] for j in premiers], sorts[premiers], entier, reduit))
    part_tous, part_forts = 100 * tous / tous.sum(), 100 * forts / forts.sum()

    fig = plt.figure(figsize=(13, 9.8))
    # la 2e ligne, vide, garde la place du nom de l'axe : les lignes d'images restent serrées
    grille = fig.add_gridspec(4, 2, height_ratios=[3.6, 0.55, 1, 1], hspace=0.12, wspace=0.03)
    ax = fig.add_subplot(grille[0, :])
    x = np.arange(3)
    for decalage, parts, total, nom, gris in ((-0.2, part_tous, tous.sum(), "tous les points", "#999999"),
                                              (0.2, part_forts, forts.sum(), "les %d plus contrastés de chaque image"
                                               % ST.REGLAGES["points"], "#0072B2")):
        barres = ax.bar(x + decalage, parts, 0.38, color=gris, label="%s (%s)" % (nom, f"{int(total):,}".replace(",", "\u202f")))  # espace fine entre les milliers, comme les axes
        ax.bar_label(barres, labels=[(("%.1f %%" if v < 10 else "%.0f %%") % v).replace(".", ",") for v in parts], padding=2)
    ax.set_xticks(x, ["retirés par l'érosion\ndu masque", "retirés : plus près du bord\nque leur taille", "gardés"])
    ax.set_xlabel("sort du point")
    ax.set_ylabel("part des points (%)")
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 10), [str(v) for v in range(0, 101, 10)])
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=2)
    for n, (rang, image, points, sorts, entier, reduit) in enumerate(exemples):
        case = fig.add_subplot(grille[2 + n // 2, n % 2])
        montrer(case, image, points, sorts, entier, reduit)
        case.set_title("image classée %d sur %d" % (rang, len(top)))
    fig._legende = ("Points SIFT retirés près du bord du masque",
                    "%s p%s, les %d images retenues. Points de %d px au plus, cherchés sur le masque entier, "
                    "puis classés par la règle qui les retire.\nÉrosion : le bord du masque est rogné de %s px (1 %% du "
                    "grand côté, 3 px au moins). Distance : un point est aussi retiré s'il est plus près du bord rogné que "
                    "sa taille.\nImages : les %d points les plus contrastés ; contours blancs = masque entier et masque rogné ; "
                    "points orange = retirés par l'érosion, jaunes = retirés par la distance, noirs = gardés."
                    % (ident, a.piste, len(top), ST.REGLAGES["taille_max_px"],
                       "%d à %d" % (min(marges), max(marges)) if min(marges) != max(marges) else "%d" % marges[0],
                       ST.REGLAGES["points"]))
    fig._legende_en_haut = True
    sortie = os.path.join(FIGURES, "points_retires_pres_du_bord.png")
    article(fig, sortie)
    print("écrit : %s ; %d images ; tous les points %d (érosion, distance, gardés = %s) ; plus contrastés %d (%s)"
          % (sortie, len(top), tous.sum(), " ".join(map(str, tous)), forts.sum(), " ".join(map(str, forts))))


if __name__ == "__main__":
    main()
