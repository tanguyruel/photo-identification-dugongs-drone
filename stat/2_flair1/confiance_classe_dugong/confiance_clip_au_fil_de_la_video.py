"""Rôle   : pour une vidéo, trace la confiance CLIP « dugong » au fil du temps (la meilleure boîte de chaque seconde), avec quatre boîtes.
Entrée : <vidéo>_1_flair_output (diagnostic_clip.csv, temps.json, box/) et la vidéo d'origine (chemin de temps.json,
         sinon sa copie dans indonesia/data), en lecture seule.
Sortie : une image PNG dans stat/<étape>/<mesure>/ du dossier de travail (rangé dans stat/<étape>/<mesure>/).
Usage  : python confiance_clip_au_fil_de_la_video.py [--video NOM]
"""
import argparse, csv, glob, json, os
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
from article import article  # noqa: E402
INDONESIA = RACINE
VIDEO = "20251105_DJI_20251105123244_0001_V"      # vidéo d'exemple de toutes les figures
SEUIL = 0.95                                      # seuil de CLIP de la chaîne (segmenter_la_video.py)

LARGEUR = 1920                                    # largeur des images données à SAM 2 et CLIP


def recadrer(lecteur, boite):
    """Relit dans la vidéo d'origine le recadrage d'une boîte, tel que CLIP l'a vu.

    Args:
        lecteur (cv2.VideoCapture): la vidéo d'origine.
        boite (dict): une ligne de diagnostic_clip.csv (seconde, x1, y1, x2, y2).

    Returns:
        np.ndarray: le recadrage RVB.
    """
    lecteur.set(cv2.CAP_PROP_POS_MSEC, 1000 * int(boite["seconde"]))
    ok, image = lecteur.read()
    assert ok, "image illisible à %s s" % boite["seconde"]
    hauteur = int(round(image.shape[0] * LARGEUR / image.shape[1] / 2)) * 2
    image = cv2.resize(image, (LARGEUR, hauteur), interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = (int(boite[c]) for c in ("x1", "y1", "x2", "y2"))
    return cv2.cvtColor(image[y1:y2 + 1, x1:x2 + 1], cv2.COLOR_BGR2RGB)


def main():
    """Lit les confiances de la vidéo et trace la courbe.

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", default=VIDEO)
    ident = ap.parse_args().video
    base = os.path.join(INDONESIA, "photo_id", "sangihe", ident, ident + "_1_flair_output", ident + "_")
    meilleure = {}
    with open(base + "diagnostic_clip.csv", encoding="utf-8-sig", newline="") as f:
        for l in csv.DictReader(f):
            s = int(l["seconde"])
            if s not in meilleure or float(l["p0"]) > float(meilleure[s]["p0"]):
                meilleure[s] = l
    t = sorted(meilleure)
    p = [float(meilleure[s]["p0"]) for s in t]
    au_dessus = [s for s in t if float(meilleure[s]["p0"]) > SEUIL]

    # la vidéo a pu être déplacée depuis FLAIR : sinon, la copie de indonesia/data
    with open(base + "temps.json", encoding="utf-8") as f:
        video = json.load(f)["video"]
    copies = glob.glob(os.path.join(INDONESIA, "data", "**", os.path.basename(video)), recursive=True)
    chemin = video if os.path.isfile(video) else (copies[0] if copies else "")
    lecteur = cv2.VideoCapture(chemin)
    assert chemin and lecteur.isOpened(), "vidéo introuvable : " + video
    # quatre secondes régulièrement espacées dans le classement, de la confiance la plus basse à la plus haute
    ordre = np.argsort(p)
    choix = [int(ordre[k]) for k in np.linspace(0, len(p) - 1, 4).round().astype(int)]

    fig = plt.figure(figsize=(13, 7.4))
    grille = fig.add_gridspec(2, 4, height_ratios=[2.6, 1], hspace=0.3, wspace=0.05)
    ax = fig.add_subplot(grille[0, :])
    ax.plot(t, p, "-", linewidth=1, color="#0072B2")
    ax.plot(au_dessus, [float(meilleure[s]["p0"]) for s in au_dessus], "o", markersize=5, color="#E69F00")
    for k, i in enumerate(choix, 1):
        boite = meilleure[t[i]]
        ax.plot(t[i], p[i], "o", markersize=13, markerfacecolor="none", markeredgecolor="#191919", markeredgewidth=1.5)
        ax.annotate(str(k), (t[i], p[i]), textcoords="offset points", xytext=(9, -4), fontweight="bold", fontsize=12)
        image = recadrer(lecteur, boite)
        if p[i] > SEUIL:      # le recadrage relu doit être celui que FLAIR avait enregistré
            ref = cv2.imread(base + "box%s%s_%03d_%d.png" % (os.sep, ident, t[i], int(boite["boite"])))
            assert np.abs(cv2.cvtColor(ref, cv2.COLOR_BGR2RGB).astype(float) - image).mean() < 12, "autre image"
        case = fig.add_subplot(grille[1, k - 1])
        case.imshow(image)
        case.axis("off")
        case.set_title(("%d · %.2f" % (k, p[i])).replace(".", ",") + " à %d s" % t[i], fontsize=11)
    ax.axhline(SEUIL, color="#191919", linewidth=1, linestyle=(0, (4, 3)))
    ax.text(t[-1] + 3, SEUIL, "0,95", va="bottom")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("temps (s)")
    ax.set_ylabel("confiance CLIP « dugong »")
    ax.spines[["top", "right"]].set_visible(False)
    fig._legende = ("Confiance CLIP au fil de la vidéo (meilleure boîte de chaque seconde)",
                    "Le trait bleu donne la confiance de chaque seconde. Un point orange est au-dessus du seuil "
                    "de la chaîne (0,95). Les cercles 1 à 4 renvoient aux quatre images.")
    sortie = os.path.join(FIGURES, "%s_confiance_clip.png" % ident)
    article(fig, sortie)
    print("écrit : %s ; %d secondes, %d au-dessus de %.2f" % (sortie, len(t), len(au_dessus), SEUIL))


if __name__ == "__main__":
    main()
