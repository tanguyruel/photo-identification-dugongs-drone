"""Rôle   : pour une piste, trace le % de pixels de gris ≥ 240 dans la zone du dos, au fil de la vidéo, avec des vignettes témoins.
Entrée : <vidéo>_mesures_zone.csv et les recadrages orientés de la vidéo (étape 2 de la chaîne).
Sortie : une image PNG. Rien d'autre n'est écrit.
Usage  : python reflets_au_fil_de_la_video.py                (toutes les pistes ayant une image à 8 % ou plus)
         python reflets_au_fil_de_la_video.py --video NOM --piste N   (une seule piste)
         Le script est rangé dans stat/<étape>/<mesure>/ et écrit ses images à côté de lui.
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
VIDEOS = os.path.join(INDONESIA, "photo_id", "sangihe")
CODE = os.path.join(DEPOT, "etapes", "2_frame_selection")
SEUIL_FILTRE = 8.0      # score_simple.py --reflets-max 8 : à partir de là, l'image est écartée du score
BLEU, ORANGE, ENCRE = "#0072B2", "#D55E00", "#191919"


def lire_csv(chemin):
    """Lit un CSV séparé par des virgules.

    Args:
        chemin (str): le CSV.

    Returns:
        list[dict]: les lignes.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def images_temoins(t, r):
    """Choisit les vignettes : la plus éblouie de chaque quart de la piste, et la moins éblouie de toutes.

    Args:
        t (np.ndarray): le temps de chaque image, en s.
        r (np.ndarray): son % de px ≥ 240 dans la zone du dos.

    Returns:
        list[int]: les rangs des images choisies, dans l'ordre du temps.
    """
    bornes = np.linspace(t.min(), t.max(), 5)
    choix = {int(np.argmin(r))}
    for debut, fin in zip(bornes[:-1], bornes[1:]):
        dans = np.flatnonzero((t >= debut) & (t <= fin))
        if dans.size:
            choix.add(int(dans[np.argmax(r[dans])]))
    return sorted(choix, key=lambda i: t[i])


def vignette(M, dossier, ligne):
    """Dessine sur un recadrage ce que la chaîne compte : zone du dos en jaune, pixels ≥ 240 en magenta.

    Args:
        M (module): mesures_zone, le programme de la chaîne qui fait la mesure.
        dossier (str): dossier des recadrages de la vidéo.
        ligne (dict): la ligne de l'image dans recadrages_orientes.csv.

    Returns:
        tuple: (l'image RVB, la même surlignée, la part recalculée en %).
    """
    bgr = cv2.imread(os.path.join(dossier, ligne["fichier_recadrage"]), cv2.IMREAD_UNCHANGED)[:, :, :3]
    masque = np.load(os.path.join(dossier, ligne["fichier_masque"])) > 0
    # la même fonction s'appelle « normaliser » dans la copie plus ancienne du code, sur le serveur
    a_400_px = getattr(M, "ramener_a_longueur_commune", None) or M.normaliser
    b, m = a_400_px(bgr, masque)
    zone = M.S.zone_de_mesure(m, **M.ZONE)
    comptes = zone & (cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) >= M.SEUIL_SATURE)
    image = cv2.cvtColor(b, cv2.COLOR_BGR2RGB)
    marquee = image.copy()
    marquee[comptes] = (255, 0, 255)
    contours = cv2.findContours(zone.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    cv2.drawContours(marquee, contours, -1, (255, 230, 0), 1)
    return image, marquee, 100.0 * comptes.sum() / zone.sum()


def mesures_de(video):
    """Lit les mesures d'une vidéo.

    Args:
        video (str): nom du dossier de la vidéo.

    Returns:
        list[dict]: une ligne par image mesurée, vide si la vidéo n'a pas de mesures.
    """
    chemin = os.path.join(VIDEOS, video, video + "_2_frame_selection", video + "_mesures", video + "_mesures_zone.csv")
    return [l for l in lire_csv(chemin) if l["reflets_zone_pct"] != ""] if os.path.exists(chemin) else []


def tracer(M, video, piste):
    """Dessine la figure d'une piste et vérifie que les vignettes redonnent les valeurs du CSV.

    Args:
        M (module): mesures_zone, le programme de la chaîne.
        video (str): nom du dossier de la vidéo.
        piste (str): numéro de la piste.

    Returns:
        None.
    """
    recadrages = os.path.join(VIDEOS, video, video + "_2_frame_selection", video + "_recadrages")
    mesures = [l for l in mesures_de(video) if l["piste"] == piste]
    crops = {l["image"]: l for l in lire_csv(os.path.join(recadrages, video + "_recadrages_orientes.csv"))
             if l["piste"] == piste}
    sortie = os.path.join(FIGURES, "%s_piste%s.png" % (video, piste))
    t = np.array([float(l["temps_s"]) for l in mesures])
    r = np.array([float(l["reflets_zone_pct"]) for l in mesures])
    choix = images_temoins(t, r)

    fig = plt.figure(figsize=(13, 8.5))
    grille = fig.add_gridspec(3, len(choix), height_ratios=[2.6, 0.7, 0.7], hspace=0.28, wspace=0.05)
    ax = fig.add_subplot(grille[0, :])
    ax.plot(t, r, ".", markersize=3, color=BLEU)
    ax.axhline(SEUIL_FILTRE, color=ORANGE, linewidth=1.5, linestyle="--")
    ax.text(1.005, SEUIL_FILTRE, "seuil du\nfiltre : 8 %", transform=ax.get_yaxis_transform(), color=ORANGE,
            ha="left", va="center", fontweight="bold")
    ax.set_xlabel("temps dans la vidéo (s)")
    ax.set_ylabel("% de px ≥ 240 (zone du dos)")
    ax.set_ylim(bottom=0, top=r.max() * 1.12)
    for k, i in enumerate(choix, 1):
        ax.plot(t[i], r[i], "o", markersize=9, markerfacecolor="none", markeredgecolor=ENCRE)
        ax.annotate(str(k), (t[i], r[i]), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold")
        image, marquee, recalcul = vignette(M, recadrages, crops[mesures[i]["image"]])
        assert abs(recalcul - r[i]) < 0.01, "vignette %d : %.3f %% recalculés, %.3f %% dans le CSV" % (k, recalcul, r[i])
        for rang, vue in ((1, image), (2, marquee)):
            case = fig.add_subplot(grille[rang, k - 1])
            case.imshow(vue)
            case.axis("off")
            if rang == 1:
                case.set_title("%d · %.0f s · %.1f %%" % (k, t[i], r[i]), fontsize=10)
    fig._legende = (
        "Pourcentage de px ≥ 240 dans la zone du dos, au fil de la vidéo",
        "%s p%s : %d images mesurées, %d avec 8 %% de px ≥ 240 ou plus (écartées du score).\n"
        "Chaque point est une image. Ce qu'on mesure : les pixels de niveau de gris ≥ %d (échelle de 0 à 255), en %% des pixels "
        "de la zone du dos, sur le recadrage ramené à 400 px de longueur de corps. Seules les images gardées par les filtres "
        "précédents sont mesurées.\n"
        "Vignettes : l'image au %% le plus haut de chaque quart de la piste, et celle au %% le plus bas. En haut l'image ; en bas "
        "la même, zone du dos en jaune et pixels ≥ %d en magenta."
        % (video, piste, len(r), int((r >= SEUIL_FILTRE).sum()), M.SEUIL_SATURE, M.SEUIL_SATURE))
    fig._legende_en_haut = True
    article(fig, sortie)
    print("écrit : %s ; %d images, %d à 8 %% ou plus, maximum %.1f %%, %d vignettes vérifiées"
          % (sortie, len(r), int((r >= SEUIL_FILTRE).sum()), r.max(), len(choix)))


def main():
    """Dessine la piste demandée, ou toutes les pistes qui ont au moins une image à 8 % ou plus.

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video")
    ap.add_argument("--piste")
    a = ap.parse_args()
    sys.path.insert(0, CODE)
    import mesures_zone as M
    for video in [a.video] if a.video else sorted(os.listdir(VIDEOS)):
        pistes = [a.piste] if a.piste else sorted({l["piste"] for l in mesures_de(video)
                                                   if float(l["reflets_zone_pct"]) >= SEUIL_FILTRE}, key=int)
        for piste in pistes:
            tracer(M, video, piste)


if __name__ == "__main__":
    main()
