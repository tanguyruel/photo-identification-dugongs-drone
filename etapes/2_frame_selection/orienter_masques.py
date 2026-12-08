"""Rôle   : trouve la tête et la queue d'un masque et donne le recadrage tête à droite.
Entrée : un masque.
Sortie : où sont la tête et la queue, si on peut s'y fier, et le corps tourné tête à droite.
Usage  : importé par les programmes de l'étape 2.
"""
import os

import numpy as np
import cv2

# ----------------------------------------------------------------------------------------------------------------------
# RÉGLAGES (provisoires : à ajuster après avoir regardé des planches de contrôle)
# ----------------------------------------------------------------------------------------------------------------------
NB_TRANCHES = 40            # nombre de tranches du profil de largeur
ZONE_BOUT = 0.20            # un « bout » = les 20 % de longueur à chaque extrémité
ZONE_PEDONCULE = (0.10, 0.40)   # où chercher le pédoncule, en fraction de la longueur depuis la queue
ZONE_AVIS_LARGEUR = (0.05, 0.20)  # zone où l'on compare la largeur des deux bouts (deuxième avis)
ECART_MIN = 0.25            # écart minimal entre les deux contrastes pour dire « sens fiable »
# coupe « cou » (elle retire la queue) : on coupe là où la largeur du corps tombe sous cette part de sa largeur maximale
RATIO_COU = 0.50
SURFACE_MIN = 2000          # nombre minimal de pixels du masque (en dessous : trop petit pour un profil de largeur)
MARGE = 10                  # pixels de fond gardés autour du recadrage
MARGE_DESSIN = 5            # pixels (échelle 1920) de marge quand on redessine un masque seul


# ----------------------------------------------------------------------------------------------------------------------
# 1. LIRE UN MASQUE : tous les types de masques deviennent un tableau booléen (hauteur, largeur)
# ----------------------------------------------------------------------------------------------------------------------
def charger_masque(source, forme=None, echelle=1.0):
    """Lit un masque, quel que soit son type, en tableau booléen.

    Args:
        source (str | np.ndarray | list): chemin d'une image, tableau, ou polygones de FLAIR.
        forme (tuple | None): (hauteur, largeur), obligatoire pour des polygones.
        echelle (float): agrandissement appliqué (défaut 1).

    Returns:
        np.ndarray: masque booléen (hauteur, largeur) ; erreur si l'image est illisible ou si forme manque pour des
            polygones.
    """
    if isinstance(source, (str, os.PathLike)):
        source = cv2.imread(os.fspath(source), cv2.IMREAD_GRAYSCALE)
        if source is None:
            raise FileNotFoundError("masque illisible : %s" % source)
    if isinstance(source, np.ndarray):
        m = source > (0 if source.dtype == bool or source.max() <= 1 else 127)
        if echelle != 1.0:       # un tableau est agrandi au plus proche voisin (pas de valeurs intermédiaires)
            m = cv2.resize(m.astype(np.uint8), None, fx=echelle, fy=echelle, interpolation=cv2.INTER_NEAREST) > 0
        return m
    if forme is None:
        raise ValueError("forme (hauteur, largeur) obligatoire pour des polygones")
    m = np.zeros(forme, np.uint8)
    # les polygones sont agrandis AVANT dessin : bord exact
    cv2.fillPoly(m, [np.round(np.asarray(p, np.float64) * echelle).astype(np.int32) for p in source], 1)
    return m > 0


def dessiner_seul(polygones, echelle=1.0):
    """Dessine un masque de FLAIR dans une image juste assez grande (l'orientation ne dépend pas de la position).

    Args:
        polygones (list): polygones de FLAIR, en pixels des images 1920.
        echelle (float): agrandissement (défaut 1 = taille des images de FLAIR).

    Returns:
        np.ndarray: masque booléen.
    """
    polys = [np.asarray(p, np.float64) for p in polygones]
    sommets = np.vstack(polys)
    origine = sommets.min(axis=0) - MARGE_DESSIN
    forme = (int(np.ceil((sommets[:, 1].max() - origine[1] + MARGE_DESSIN) * echelle)) + 1,
             int(np.ceil((sommets[:, 0].max() - origine[0] + MARGE_DESSIN) * echelle)) + 1)
    return charger_masque([p - origine for p in polys], forme, echelle)


# ----------------------------------------------------------------------------------------------------------------------
# 2. FORME : axe, profil de largeur, tête/queue, pédoncule
# ----------------------------------------------------------------------------------------------------------------------
def contraste_pedoncule(profil):
    """Mesure le creux du pédoncule vu depuis un bout du corps.

    Args:
        profil (np.ndarray): largeur du corps par tranche, depuis ce bout.

    Returns:
        float: creux (minimum entre 10 et 40 % de la longueur) / largeur maximale près du bout (20 %) ; petit = queue,
            proche de 1 = tête.
    """
    n = len(profil)
    bout = profil[:int(ZONE_BOUT * n)].max()
    creux = profil[int(ZONE_PEDONCULE[0] * n):int(ZONE_PEDONCULE[1] * n)].min()
    return float(creux / bout) if bout > 0 else 1.0


def analyser_forme(masque, surface_min=SURFACE_MIN):
    """Analyse la forme d'un masque pour savoir où sont la tête et la queue.

    Args:
        masque (np.ndarray): masque booléen.
        surface_min (int): nombre minimal de pixels (défaut SURFACE_MIN, pour un masque agrandi en 4K).

    Returns:
        dict | None: xs, ys, t (position le long de l'axe), axe, centre, longueur, queue_en_bas_de_t, fiable (sens
        tête-queue fiable), coupe_cou (fraction de la longueur) ; None si le masque a moins de surface_min pixels.
    """
    ys, xs = np.nonzero(masque)
    if len(xs) < surface_min:
        return None
    cx, cy = xs.mean(), ys.mean()
    # vecteur propre de la plus grande valeur propre
    axe = np.linalg.eigh(np.cov(np.vstack([xs - cx, ys - cy])))[1][:, 1]
    t = (xs - cx) * axe[0] + (ys - cy) * axe[1]                              # position le long de l'axe
    longueur = float(np.ptp(t))
    tranche = np.minimum(((t - t.min()) / longueur * NB_TRANCHES).astype(int), NB_TRANCHES - 1)
    # largeur moyenne = pixels de la tranche / longueur de la tranche
    profil = np.bincount(tranche, minlength=NB_TRANCHES) / (longueur / NB_TRANCHES)
    c_bas, c_haut = contraste_pedoncule(profil), contraste_pedoncule(profil[::-1])    # contraste vu depuis chaque bout
    queue_en_bas = c_bas < c_haut
    a, b = (int(ZONE_AVIS_LARGEUR[0] * NB_TRANCHES), int(ZONE_AVIS_LARGEUR[1] * NB_TRANCHES))
    large_en_bas = profil[a:b].mean() > profil[::-1][a:b].mean()               # deuxième avis : le bout le plus large
    d_accord = bool(queue_en_bas == large_en_bas)
    depuis_queue = profil if queue_en_bas else profil[::-1]
    lisse = np.convolve(depuis_queue, np.ones(3) / 3, mode="same")
    i0, i1 = int(ZONE_PEDONCULE[0] * NB_TRANCHES), int(ZONE_PEDONCULE[1] * NB_TRANCHES)
    pedoncule_depuis_queue = (i0 + int(np.argmin(lisse[i0:i1])) + 0.5) / NB_TRANCHES
    coupe_pedoncule = 1.0 - pedoncule_depuis_queue
    # coupe nommée « cou » dans le code : c'est elle qui retire la queue. En partant de la tête, on cherche l'endroit le
    # plus large, puis le premier endroit où la largeur tombe sous la moitié (RATIO_COU). On coupe là : cela enlève tout
    # le corps qui s'affine vers la queue, plus que la coupe au pédoncule (l'étranglement avant la nageoire).
    depuis_tete = np.convolve(profil[::-1] if queue_en_bas else profil, np.ones(3) / 3, mode="same")
    i_ped = max(2, int(coupe_pedoncule * NB_TRANCHES))
    i_max = int(np.argmax(depuis_tete[:i_ped]))
    sous = np.nonzero(depuis_tete[i_max:i_ped + 1] < RATIO_COU * depuis_tete[i_max])[0]
    coupe_cou = (i_max + int(sous[0]) + 0.5) / NB_TRANCHES if len(sous) else coupe_pedoncule
    return dict(xs=xs, ys=ys, t=t, axe=axe, centre=(cx, cy), longueur=longueur, queue_en_bas_de_t=bool(queue_en_bas),
                fiable=bool(d_accord and abs(c_bas - c_haut) >= ECART_MIN), coupe_cou=min(coupe_cou, coupe_pedoncule))


def fraction_depuis_tete(f):
    """Place chaque pixel de la forme le long du corps.

    Args:
        f (dict): sortie de analyser_forme.

    Returns:
        np.ndarray: position de chaque pixel, de 0 (tête) à 1 (bout de la queue).
    """
    t = f["t"]
    return (t - t.min()) / f["longueur"] if not f["queue_en_bas_de_t"] else (t.max() - t) / f["longueur"]


# ----------------------------------------------------------------------------------------------------------------------
# 3. ORIENTER : on garde le corps, on le tourne tête à droite
# ----------------------------------------------------------------------------------------------------------------------
def orienter(masque, erosion=0, analyse=None):
    """Tourne le corps d'un animal tête à droite, queue coupée.

    Args:
        masque (np.ndarray): masque booléen.
        erosion (int): pixels retirés au bord du corps (défaut 0).
        analyse (dict | None): sortie de analyser_forme déjà calculée, ou None.

    Returns:
        dict | None: infos (rotation, matrice 2 x 3, taille du recadrage) et masque_orienté (0 ou 255) ; None si le
        masque est trop petit.
    """
    f = analyse or analyser_forme(masque)
    if f is None:
        return None
    # le corps : de la tête jusqu'à la coupe, puis on retire le bord
    corps = fraction_depuis_tete(f) <= f["coupe_cou"]
    masque_garde = np.zeros(masque.shape, bool)
    masque_garde[f["ys"][corps], f["xs"][corps]] = True
    if erosion > 0:
        masque_garde = cv2.erode(masque_garde.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erosion + 1,) * 2)) > 0
    gy, gx = np.nonzero(masque_garde)
    contours = cv2.findContours(masque_garde.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    # l'érosion ne laisse presque rien (ou une simple ligne, d'aire nulle) : on abandonne ce masque
    if len(gx) < SURFACE_MIN // 4 or cv2.contourArea(cv2.convexHull(np.vstack(contours))) == 0:
        return None

    # l'axe est mesuré une deuxième fois, sur le corps sans la queue, en gardant le sens du premier
    tete = f["axe"] if f["queue_en_bas_de_t"] else -f["axe"]
    cxs, cys = f["xs"][corps].astype(float), f["ys"][corps].astype(float)
    axe2 = np.linalg.eigh(np.cov(np.vstack([cxs - cxs.mean(), cys - cys.mean()])))[1][:, 1]
    axe2 = axe2 if axe2 @ tete > 0 else -axe2
    # rotation qui amène la tête vers la droite (y vers le bas)
    theta = 0.0 - np.arctan2(axe2[1], axe2[0])
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    c = np.array(f["centre"])
    # pixels gardés, tournés autour du centre
    points = (R @ np.vstack([gx - c[0], gy - c[1]])).T
    # translation : le coin du recadrage tombe sur (MARGE, MARGE)
    M = np.hstack([R, (-R @ c - points.min(axis=0) + MARGE)[:, None]])
    largeur, hauteur = [int(np.ceil(v)) + 2 * MARGE + 1 for v in np.ptp(points, axis=0)]
    masque_or = cv2.warpAffine(masque_garde.astype(np.uint8) * 255, M, (largeur, hauteur), flags=cv2.INTER_NEAREST)
    infos = {"rotation_degres": round(float(np.degrees(theta)), 2),
             "matrice_a": round(M[0, 0], 6), "matrice_b": round(M[0, 1], 6), "matrice_tx": round(M[0, 2], 3),
             "matrice_c": round(M[1, 0], 6), "matrice_d": round(M[1, 1], 6), "matrice_ty": round(M[1, 2], 3),
             "recadrage_largeur_px": largeur, "recadrage_hauteur_px": hauteur}
    return {"infos": infos, "masque_orienté": masque_or}
