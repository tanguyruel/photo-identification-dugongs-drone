"""Rôle   : pour une piste, trace la netteté du dos au fil de la vidéo, avec quatre images de la moins nette à la plus nette.
Entrée : <vidéo>_mesures_zone.csv et les recadrages orientés de la vidéo (étape 2 de la chaîne).
Sortie : une image PNG. Rien d'autre n'est écrit.
Usage  : python nettete_au_fil_de_la_video.py                (la piste d'exemple)
         python nettete_au_fil_de_la_video.py --video NOM --piste N
         Le script est rangé dans stat/<étape>/<mesure>/ et écrit son image à côté de lui.
"""
import argparse, csv, os, sys
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
from article import article  # noqa: E402
INDONESIA = RACINE
VIDEOS = os.path.join(INDONESIA, "photo_id", "sangihe")
CODE = os.path.join(DEPOT, "etapes", "2_frame_selection")
# piste d'exemple : choisie à l'œil (images nettes)
VIDEO, PISTE = "20251105_DJI_20251105123244_0001_V", "1"
BLEU, ENCRE = "#0072B2", "#191919"

# ce qui change d'un critère à l'autre : contraste_au_fil_de_la_video.py remplace ces valeurs
MESURE, NOM = "ln_v_laplacien", "nettete"
TITRE, AXE = "Netteté du dos au fil de la vidéo", "netteté"
ORDRE = "De 1 (la moins nette) à 4 (la plus nette)"
# nom exact de la mesure, écrit en petit sous le nom de l'axe
PRECIS = "(ln de la variance du laplacien, zone du dos)"
NOTE = "\nZone du dos : mesurée sans les pixels ≥ 240 (niveau de gris) ni leur halo."


def lire_csv(chemin):
    """Lit un CSV séparé par des virgules.

    Args:
        chemin (str): le CSV.

    Returns:
        list[dict]: les lignes.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def quatre_images(v):
    """Choisit quatre images, de la moins nette à la plus nette, régulièrement espacées dans le classement.

    Args:
        v (np.ndarray): la netteté de chaque image.

    Returns:
        list[int]: leurs rangs dans v.
    """
    ordre = np.argsort(v)
    return [int(ordre[k]) for k in np.linspace(0, len(v) - 1, 4).round().astype(int)]


def vignette(M, dossier, ligne):
    """Charge un recadrage à la taille où la chaîne le mesure, et recalcule sa netteté.

    Args:
        M (module): mesures_zone, le programme de la chaîne qui fait la mesure.
        dossier (str): dossier des recadrages de la vidéo.
        ligne (dict): la ligne de l'image dans recadrages_orientes.csv.

    Returns:
        tuple: (l'image RVB, la netteté recalculée).
    """
    bgr = cv2.imread(os.path.join(dossier, ligne["fichier_recadrage"]), cv2.IMREAD_UNCHANGED)[:, :, :3]
    masque = np.load(os.path.join(dossier, ligne["fichier_masque"])) > 0
    # la même fonction s'appelle « normaliser » dans la copie plus ancienne du code, sur le serveur
    a_400_px = getattr(M, "ramener_a_longueur_commune", None) or M.normaliser
    return cv2.cvtColor(a_400_px(bgr, masque)[0], cv2.COLOR_BGR2RGB), M.mesurer_zone(bgr, masque)[MESURE]


def main():
    """Lit la piste, dessine la courbe et les vignettes, vérifie que les vignettes redonnent les valeurs du CSV.

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", default=VIDEO)
    ap.add_argument("--piste", default=PISTE)
    a = ap.parse_args()
    sys.path.insert(0, CODE)
    import mesures_zone as M

    ident = a.video
    sortie = os.path.join(FIGURES, "%s_piste%s_%s.png" % (ident, a.piste, NOM))
    selection = os.path.join(VIDEOS, ident, ident + "_2_frame_selection")
    recadrages = os.path.join(selection, ident + "_recadrages")
    mesures = [l for l in lire_csv(os.path.join(selection, ident + "_mesures", ident + "_mesures_zone.csv"))
               if l["piste"] == a.piste and l[MESURE] != ""]
    crops = {l["image"]: l for l in lire_csv(os.path.join(recadrages, ident + "_recadrages_orientes.csv"))
             if l["piste"] == a.piste}
    t = np.array([float(l["temps_s"]) for l in mesures])
    v = np.array([float(l[MESURE]) for l in mesures])
    choix = quatre_images(v)
    images = []
    for i in choix:
        image, recalcul = vignette(M, recadrages, crops[mesures[i]["image"]])
        assert abs(recalcul - v[i]) < 0.001, "%.5f recalculé, %.5f dans le CSV" % (recalcul, v[i])
        images.append(image)
    haut, large = max(x.shape[0] for x in images), max(x.shape[1] for x in images)

    fig = plt.figure(figsize=(13, 6.8))
    grille = fig.add_gridspec(2, len(choix), height_ratios=[2.6, 1], hspace=0.3, wspace=0.04)
    ax = fig.add_subplot(grille[0, :])
    ax.plot(t, v, ".", markersize=6, color=BLEU)
    ax.set_xlabel("temps dans la vidéo (s)")
    ax.set_ylabel(AXE + "\n " * len(PRECIS.split("\n")))   # les lignes vides gardent la place de PRECIS
    courbe = ax
    ax.margins(y=0.1)
    for k, (i, image) in enumerate(zip(choix, images), 1):
        ax.plot(t[i], v[i], "o", markersize=13, markerfacecolor="none", markeredgecolor=ENCRE, markeredgewidth=1.5)
        ax.annotate(str(k), (t[i], v[i]), textcoords="offset points", xytext=(0, 10), ha="center", fontweight="bold",
                    fontsize=12)
        # même cadre pour toutes : on complète en blanc autour
        h, l = (haut - image.shape[0]) // 2, (large - image.shape[1]) // 2
        cadre = np.full((haut, large, 3), 255, np.uint8)
        cadre[h:h + image.shape[0], l:l + image.shape[1]] = image
        case = fig.add_subplot(grille[1, k - 1])
        case.imshow(cadre)
        case.axis("off")
        case.set_title(("%d · %.2f" % (k, v[i])).replace(".", ","), fontsize=12)
    fig._legende = (TITRE, "%s p%s, %d images.%s, selon la mesure de la chaîne.%s"
                    % (ident, a.piste, len(v), ORDRE, NOTE))
    fig._legende_en_haut = True
    article(fig, sortie)
    # article() met tout le texte en 9 pt : le nom précis, plus petit, s'ajoute après, puis on réenregistre
    toile = FigureCanvasAgg(fig)          # article() a fermé la figure : il lui faut une nouvelle toile
    toile.draw()
    place = courbe.yaxis.label.get_window_extent(toile.get_renderer())
    fig.text(place.x1 / fig.bbox.width, (place.y0 + place.y1) / 2 / fig.bbox.height, PRECIS, fontsize=7,
             family="serif", rotation=90, ha="right", va="center")
    for extension in (".png", ".pdf"):
        fig.savefig(sortie[:-4] + extension)
    print("écrit : %s ; %d images, %s de %.2f à %.2f, %d vignettes vérifiées"
          % (sortie, len(v), NOM, v.min(), v.max(), len(choix)))


if __name__ == "__main__":
    main()
