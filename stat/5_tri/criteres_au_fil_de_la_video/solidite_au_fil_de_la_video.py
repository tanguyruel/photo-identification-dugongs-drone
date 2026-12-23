"""Rôle   : pour une piste, trace la solidité de la silhouette au fil de la vidéo, avec quatre images.
Entrée : comme nettete_au_fil_de_la_video.py, qui doit être dans le même dossier.
Sortie : une image PNG dans stat/<étape>/<mesure>/ du dossier de travail.
Usage  : python solidite_au_fil_de_la_video.py                (la piste d'exemple)
         python solidite_au_fil_de_la_video.py --video NOM --piste N
"""
import os
import cv2
import numpy as np
import nettete_au_fil_de_la_video as figure

BLEU, ORANGE, GRIS = (178, 114, 0), (0, 159, 230), (200, 200, 200)      # en BGR


def vignette(M, dossier, ligne):
    """Met l'une sous l'autre la photo et le masque en trois couleurs : mesuré, creux, non mesuré.

    Args:
        M (module): mesures_zone, le programme de la chaîne qui fait la mesure.
        dossier (str): dossier des recadrages de la vidéo.
        ligne (dict): la ligne de l'image dans recadrages_orientes.csv.

    Returns:
        tuple: (l'image RVB double, la solidité recalculée).
    """
    bgr = cv2.imread(os.path.join(dossier, ligne["fichier_recadrage"]), cv2.IMREAD_UNCHANGED)[:, :, :3]
    masque = np.load(os.path.join(dossier, ligne["fichier_masque"])) > 0
    solidite = M.mesurer_zone(bgr, masque)["solidite"]
    # la silhouette sans nageoires, telle que la chaîne la mesure, remise à la taille du recadrage
    corps = M.S.corps_sans_nageoires(M.S.masque_commun(masque)).astype(np.uint8)
    corps = cv2.resize(corps, (masque.shape[1], masque.shape[0]), interpolation=cv2.INTER_NEAREST)
    contour = max(cv2.findContours(corps, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    enveloppe = np.zeros_like(corps)
    cv2.fillPoly(enveloppe, [cv2.convexHull(contour)], 1)
    dessin = np.full_like(bgr, 255)
    dessin[masque] = GRIS
    dessin[enveloppe > 0] = ORANGE
    dessin[corps > 0] = BLEU
    a_400_px = getattr(M, "ramener_a_longueur_commune", None) or M.normaliser
    photo, plat = a_400_px(bgr, masque)[0], a_400_px(dessin, masque)[0]
    double = np.vstack([photo, np.full((12, photo.shape[1], 3), 255, np.uint8), plat])
    return cv2.cvtColor(double, cv2.COLOR_BGR2RGB), solidite


figure.vignette = vignette
figure.MESURE, figure.NOM = "solidite", "solidite"
figure.TITRE, figure.AXE = "Solidité de la silhouette du corps au fil de la vidéo", "solidité (plus haut = plus pleine)"
figure.ORDRE = ("\nBleu : la partie mesurée. Orange : ses creux. Gris : le reste du masque, non mesuré.\n"
                "Solidité = bleu / (bleu + orange). De 1 (la plus creusée) à 4 (la plus pleine)")
figure.PRECIS = "(aire du corps ÷ aire de son enveloppe\nconvexe, sans nageoires)"
figure.NOTE = ""
figure.main()
