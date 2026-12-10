"""Rôle   : travaille sur la forme d'un masque : nageoires, zone du dos, solidité, bord.
Entrée : un masque.
Sortie : le corps sans nageoires, la zone du dos, la part du contour au bord, les pistes de petits.
Usage  : importé par les programmes de l'étape 2.
"""
import glob, os, re

import numpy as np
import cv2

# animal coupé par le bord : un point du contour (masque entier, en 1920) touche le bord à 3 px près
DISTANCE_BORD = 3
# écarté si plus de 2 % du contour touche le bord ; seuil fixé avant de voir les chiffres
CONTACT_BORD_MAX_PCT = 2.0
# petit = longueur médiane de sa piste < cette part de celle de la plus grande piste de la vidéo
SEUIL_PETIT = 0.70
PART_OUVERTURE = 0.07      # rayon de l'ouverture qui retire les nageoires, en part de la longueur du corps
# zone du dos : de 10 à 90 % de la longueur depuis la tête, à 10 % de la largeur locale de chaque bord
ZONES = {"mesure": dict(fenetre=(0.10, 0.90), largeur=0.10)}
# la solidité est mesurée sur le masque ramené à cette longueur de corps (l'animal est à
# l'horizontale : c'est la largeur du masque), pour ne pas dépendre de la taille du recadrage
FORME_LARGEUR_PX = 400
NAN = float("nan")


def masque_commun(masque, largeur=FORME_LARGEUR_PX):
    """Ramène un masque à une longueur de corps commune, pour mesurer la forme de la même façon quelle que soit sa taille.

    Args:
        masque (np.ndarray): masque du corps (booléen ou 0/1), tête à droite.
        largeur (int): longueur voulue du corps en pixels, mesurée à l'horizontale (défaut FORME_LARGEUR_PX = 400).

    Returns:
        np.ndarray: masque redimensionné (uint8, 0/1), au contour lisse ; une image 1 x 1 vide si le masque est vide.
    """
    colonnes = np.nonzero(masque.any(axis=0))[0]
    if not len(colonnes):
        return np.zeros((1, 1), np.uint8)
    f = largeur / float(colonnes.max() - colonnes.min() + 1)
    m = cv2.resize(masque.astype(np.float32), None, fx=f, fy=f,
                   interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    return (m > 0.5).astype(np.uint8)


def corps_sans_nageoires(masque, part=PART_OUVERTURE):
    """Retire les nageoires du masque.

    Args:
        masque (np.ndarray): masque du corps (booléen ou 0/1), tête à droite.
        part (float): rayon de l'ouverture, en part de la longueur du corps (défaut PART_OUVERTURE = 0,07).

    Returns:
        np.ndarray | None: plus grande partie du masque après l'ouverture (booléen) ; None si le masque est vide.
    """
    m = (masque > 0).astype(np.uint8)
    colonnes = np.nonzero(m.any(axis=0))[0]
    if not len(colonnes):
        return None
    r = int(round(part * (colonnes.max() - colonnes.min() + 1)))
    if r >= 2:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    n, etiquettes, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    return etiquettes == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def forme_sans_nageoires(masque, part=PART_OUVERTURE):
    """Mesure la forme du corps sans les nageoires, pour que des nageoires visibles ne passent pas pour un défaut.

    Args:
        masque (np.ndarray): masque du corps (booléen ou 0/1).
        part (float): rayon de l'ouverture, en part de la longueur du corps (défaut PART_OUVERTURE = 0,07 ; 0 = sans
        ouverture).

    Returns:
        float: solidité = surface / surface de l'enveloppe convexe ; nan si le masque est vide.
    """
    corps = corps_sans_nageoires(masque, part)
    if corps is None:
        return NAN
    corps = corps.astype(np.uint8)
    contours = cv2.findContours(corps, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    aire_env = cv2.contourArea(cv2.convexHull(max(contours, key=len)))
    return float(corps.sum()) / aire_env if aire_env > 0 else NAN


def contact_bord_pct(masque, origine, taille_image):
    """Repère un animal coupé par le bord de l'image.

    Args:
        masque (np.ndarray): masque de l'animal, dans une fenêtre de l'image (booléen ou 0/1).
        origine (sequence): position (x, y) du coin haut-gauche de la fenêtre dans l'image.
        taille_image (tuple): (largeur, hauteur) de l'image.

    Returns:
        float: % du contour à DISTANCE_BORD (3 px) ou moins d'un pixel hors image ; nan si le masque est vide.
    """
    m = (masque > 0).astype(np.uint8)
    ys, xs = np.nonzero(m - cv2.erode(m, np.ones((3, 3), np.uint8)))
    if not len(xs):
        return NAN
    x, y = xs + origine[0], ys + origine[1]
    distance = np.minimum.reduce([x + 1, y + 1, taille_image[0] - x, taille_image[1] - y])
    return 100.0 * float((distance <= DISTANCE_BORD).mean())


def zone_de_mesure(masque, fenetre, largeur):
    """Délimite la zone du dos où sont mesurés les critères.

    Args:
        masque (np.ndarray): masque du corps, tête à droite.
        fenetre (tuple): (a, b) : de a à b de la longueur du corps, depuis la tête (ex. (0.10, 0.90)).
        largeur (float): distance minimale au bord, en part de la largeur locale du corps (ex. 0.10).

    Returns:
        np.ndarray: zone booléenne (vide si le masque est vide).
    """
    zone = np.zeros(masque.shape, bool)
    corps = corps_sans_nageoires(masque)
    if corps is None:
        return zone
    colonnes = np.nonzero(corps.any(axis=0))[0]
    x1 = colonnes.max() + 1
    longueur = x1 - colonnes.min()
    d = cv2.distanceTransform(corps.astype(np.uint8), cv2.DIST_L2, 3)
    demi = d.max(axis=0)                                                 # demi-largeur locale du corps, par colonne
    x = np.arange(masque.shape[1])
    # fractions de L depuis la tête (à droite)
    dans = (x >= x1 - fenetre[1] * longueur) & (x < x1 - fenetre[0] * longueur)
    return corps & dans[None, :] & (d >= largeur * 2 * demi[None, :])


def lire_pistes(dossier):
    """Lit les masques de FLAIR d'un dossier.

    Args:
        dossier (str): dossier des fichiers <date>_<nom>_frame_<n>.npy ({piste: polygones} par image).

    Returns:
        dict: {piste: {numéro d'image: polygones}}.
    """
    pistes = {}
    for f in glob.glob(os.path.join(dossier, "*frame_*.npy")):             # <date>_<nom>_frame_<n>.npy
        image = int(re.search(r"frame_(\d+)\.npy$", os.path.basename(f)).group(1))
        for piste, polys in np.load(f, allow_pickle=True).item().items():
            if polys:
                pistes.setdefault(int(piste), {})[image] = polys
    return pistes


def longueur(polys):
    """Mesure la longueur d'un animal sur une image.

    Args:
        polys (list): polygones de l'animal (pixels des images 1920).

    Returns:
        float: grand côté du plus petit rectangle tourné qui contient tous les points (px).
    """
    points = np.concatenate([np.asarray(p, dtype=np.float32).reshape(-1, 2) for p in polys if len(p) >= 3])
    return max(cv2.minAreaRect(points)[1])


def pistes_petites(pistes, seuil=SEUIL_PETIT):
    """Repère les pistes d'un petit (jeune à côté de sa mère).

    Args:
        pistes (dict): sortie de lire_pistes.
        seuil (float): part de la plus grande longueur médiane sous laquelle une piste est « petit ».

    Returns:
        list[int]: pistes « petit » triées ; vide s'il n'y a qu'une piste.
    """
    if len(pistes) < 2:
        return []
    mediane = {p: float(np.median([longueur(polys) for polys in images.values()])) for p, images in pistes.items()}
    grande = max(mediane.values())
    return sorted(p for p, m in mediane.items() if m / grande < seuil)
