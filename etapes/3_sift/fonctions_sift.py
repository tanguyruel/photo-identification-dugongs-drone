"""Rôle   : les réglages et les fonctions SIFT communs aux étapes 3 et 4.
Entrée : des recadrages et leurs masques.
Sortie : les points-clés d'une image et le nombre d'inliers entre deux images.
Usage  : importé par les programmes des étapes 3 et 4.
"""
import csv, sys
import numpy as np
import cv2

cv2.setNumThreads(0)      # un seul fil par processus : OpenCV multi-fil + fork peut bloquer les processus enfants
# points-clés : 7 px au plus, puis les 100 les plus contrastés (réponse SIFT)
POINTS, TAILLE_MAX_PX = 100, 7.0
REGLAGES = dict(
    max_cote_px=700,              # plus grand côté de l'image analysée
    agrandissement_max=2.0,       # un petit recadrage est agrandi 2 fois au plus
    erosion_part=0.01,            # bord du masque retiré, en part du grand côté (3 px au moins)
    flou_part=0.05,               # échelle de l'éclairage que l'on efface, en part du grand côté
    contraste=0.02,               # contraste minimal pour qu'un détail devienne un point-clé
    arete=30,                     # tolérance aux points posés sur une ligne (plus grand = plus tolérant)
    taille_min_px=0.0,            # taille minimale d'un point (0 = pas de minimum)
    taille_max_px=TAILLE_MAX_PX,  # taille maximale d'un point
    points=POINTS,                # nombre de points gardés par image
    lowe=0.8,                     # un appariement est gardé s'il est nettement meilleur que le deuxième choix
    ransac_px=5.0,                # écart toléré, en px, pour qu'un appariement soit un inlier
    graine_ransac=0,              # RANSAC tire au hasard : la graine rend le résultat répétable
    echelle_facteur=2.0,          # changement de taille accepté entre deux images
    rotation_max_deg=30.0)        # rotation acceptée entre deux images
# repère de lecture des résumés (part des paires à plus de 3 inliers). Il ne décide rien : il vient d'essais à 150 et
# 50 points et n'a pas été recalibré à 100.
SEUIL = 3


def echelle_rotation(M):
    """Lit le changement de taille et l'angle entre deux images appariées.

    Args:
        M (np.ndarray): transformation 2 x 3 (déplacement, rotation, taille).

    Returns:
        tuple[float, float]: (échelle, rotation en degrés).
    """
    return float(np.hypot(M[0, 0], M[1, 0])), float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))


# points, descripteurs et longueur du masque de chaque image (remplis avant de créer les processus)
PTS, DES, LONG = [], [], []


# ------------------------------------------------ SIFT : même chaîne que le notebook SIFT de référence (version 2)
def pretraiter(fichier_image, fichier_masque):
    """Prépare un recadrage comme le notebook SIFT de référence (version 2).

    Args:
        fichier_image (str): recadrage PNG.
        fichier_masque (str): masque .npy du recadrage.

    Returns:
        tuple: (image en niveaux de gris uint8 : 700 px, éclairage aplati ; masque uint8 réduit de 1 %).
    """
    R = REGLAGES
    gris = cv2.imread(fichier_image, cv2.IMREAD_GRAYSCALE)
    masque = np.load(fichier_masque).astype(bool)
    if gris is None or masque.shape != gris.shape:
        sys.exit("STOP : image illisible ou masque de forme différente : " + fichier_image)
    s = min(R["max_cote_px"] / max(gris.shape), R["agrandissement_max"])
    im = cv2.resize(gris, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    m = cv2.resize((masque * 255).astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    k = max(3, int(R["erosion_part"] * max(im.shape)))
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    f, mm = im.astype(np.float32), (m > 0).astype(np.float32)
    sig = R["flou_part"] * max(f.shape)
    fond = cv2.GaussianBlur(f * mm, (0, 0), sig) / (cv2.GaussianBlur(mm, (0, 0), sig) + 1e-6)
    plat = (f - fond) * mm
    lo, hi = np.percentile(plat[mm > 0], [1, 99.8])
    return (np.clip((plat - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8), m


def points_sift(im, m):
    """Cherche les points-clés SIFT dans le masque, selon REGLAGES (taille maximale, distance au bord, nombre).

    Args:
        im (np.ndarray): image prétraitée.
        m (np.ndarray): masque prétraité.

    Returns:
        tuple: (points-clés OpenCV gardés, les plus contrastés ; descripteurs, ou None s'il n'y en a pas).
    """
    R = REGLAGES
    sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=R["contraste"], edgeThreshold=R["arete"])
    kp = list(sift.detect(im, m))
    bord = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 3)
    kp = [q for q in kp if R["taille_min_px"] <= q.size <= R["taille_max_px"] and bord[int(q.pt[1]), int(q.pt[0])] >= q.size]
    kp = sorted(kp, key=lambda q: -q.response)[:R["points"]]
    kp, des = sift.compute(im, kp) if kp else ([], None)
    return list(kp), des


def extraire(fichier_image, fichier_masque):
    """Prépare une image et cherche ses points-clés.

    Args:
        fichier_image (str): recadrage PNG.
        fichier_masque (str): masque .npy.

    Returns:
        tuple: (coordonnées des points N x 2, descripteurs ou None, plus grand côté du masque en px).
    """
    im, m = pretraiter(fichier_image, fichier_masque)
    kp, des = points_sift(im, m)
    longueur = int(max(np.ptp(np.nonzero(m)[1]) + 1, np.ptp(np.nonzero(m)[0]) + 1))
    return np.float32([q.pt for q in kp]).reshape(-1, 2), des, longueur


def _extraire_tuple(t):
    """Appelle extraire avec un seul argument, comme l'exige pool.map.

    Args:
        t (tuple): (fichier_image, fichier_masque).

    Returns:
        tuple: le résultat d'extraire.
    """
    return extraire(*t)


def sens_detail(i, j, apparieur):
    """Cherche les points de l'image i dans l'image j et compte ceux qui sont cohérents entre eux (inliers).

    Args:
        i, j (int): indices des images dans PTS et DES.
        apparieur: cv2.BFMatcher.

    Returns:
        dict: inliers, rejet (motif, "" si accepté), src et dst (points appariés), ok (masque des inliers), ech, rot.
    """
    R = REGLAGES
    vide = dict(inliers=0, rejet="", src=np.zeros((0, 2), np.float32), dst=np.zeros((0, 2), np.float32),
                ok=np.zeros(0, bool), ech=float("nan"), rot=float("nan"))
    di, dj = DES[i], DES[j]
    if di is None or dj is None or len(di) < 2 or len(dj) < 2:
        return {**vide, "rejet": "sans_points"}
    # 1. pour chaque point de i, ses deux plus proches voisins dans j : gardé si le premier est nettement meilleur
    lowe = [(m, n.distance) for m,
            n in (x for x in apparieur.knnMatch(di, dj, k=2) if len(x) == 2) if m.distance < R["lowe"] * n.distance]
    # 2. un point de j ne sert qu'une fois : on garde son meilleur appariement
    meilleur = {}
    for m, d2 in lowe:
        if m.trainIdx not in meilleur or m.distance < meilleur[m.trainIdx][0].distance:
            meilleur[m.trainIdx] = (m, d2)
    lowe = list(meilleur.values())
    src = np.float32([PTS[i][m.queryIdx] for m, _ in lowe]).reshape(-1, 2)
    dst = np.float32([PTS[j][m.trainIdx] for m, _ in lowe]).reshape(-1, 2)
    vide.update(src=src, dst=dst, ok=np.zeros(len(lowe), bool))
    # 3. il faut au moins 4 appariements pour chercher une transformation
    if len(lowe) < 4:
        return {**vide, "rejet": "moins_de_4_appariements"}
    # 4. RANSAC cherche la transformation qui met d'accord le plus d'appariements : ce sont les inliers
    cv2.setRNGSeed(R["graine_ransac"])
    M, ok = cv2.estimateAffinePartial2D(src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2), method=cv2.RANSAC,
                                        ransacReprojThreshold=R["ransac_px"])
    if M is None or ok is None:
        return {**vide, "rejet": "ransac_sans_solution"}
    ech, rot = echelle_rotation(M)
    res = {**vide, "ech": ech, "rot": rot}
    # 5. garde-fous : un changement de taille ou une rotation invraisemblable entre deux recadrages = aucun inlier
    attendue = LONG[j] / LONG[i]
    if not (attendue / R["echelle_facteur"] <= ech <= attendue * R["echelle_facteur"]):
        return {**res, "rejet": "echelle_implausible"}
    if abs(rot) > R["rotation_max_deg"]:
        return {**res, "rejet": "rotation_trop_grande"}
    ok = ok.ravel().astype(bool)
    return {**res, "inliers": int(ok.sum()), "ok": ok}


# ----------------------------------------------------------------------------- catégories et lecture des fichiers
def categorie(a, b):
    """Classe une paire d'images selon ce qu'on sait des deux animaux.

    Args:
        a, b (dict): video, piste, animal, vol, temps_s de chaque image.

    Returns:
        str | None: A_moins_1s / A_1s_et_plus (même piste, à moins ou plus d'1 s), B1 / B2 (même animal, autre vidéo,
        même vol ou non),
        C (animaux différents, même vidéo), D (animaux différents, autres vidéos) ; None si un animal est inconnu,
        ou pour le même animal dans deux pistes d'une même vidéo.
    """
    if a["video"] == b["video"] and a["piste"] == b["piste"]:
        return "A_moins_1s" if abs(a["temps_s"] - b["temps_s"]) < 1.0 else "A_1s_et_plus"
    if a["animal"] == "inconnu" or b["animal"] == "inconnu":
        return None
    if a["video"] == b["video"]:
        return "C" if a["animal"] != b["animal"] else None
    if a["animal"] == b["animal"]:
        return "B1" if a["vol"] == b["vol"] else "B2"
    return "D"


def lire_csv(chemin):
    """Lit un fichier CSV.

    Args:
        chemin (str): fichier CSV.

    Returns:
        list[dict]: ses lignes.
    """
    with open(chemin, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def lire_identites(chemin):
    """Lit le fichier des identités, pour que « pas de nom » s'écrive d'une seule façon.

    Args:
        chemin (str): CSV des identités (video, piste, animal, vol, source).

    Returns:
        list[dict]: ses lignes ; animal sans espaces autour, et « inconnu » si la case est vide ou écrite « Inconnu » ;
        arrêt si la colonne animal manque.
    """
    lignes = lire_csv(chemin)
    if lignes and "animal" not in lignes[0]:
        sys.exit("STOP : %s : colonne animal absente (en-tête attendu : video,piste,animal,vol,source)" % chemin)
    for l in lignes:
        nom = (l.get("animal") or "").strip()
        l["animal"] = "inconnu" if nom.lower() in ("", "inconnu") else nom
    return lignes


def cle(video, piste):
    """Fabrique la clé qui désigne une piste.

    Args:
        video (str): nom de la vidéo.
        piste (str | int | float): numéro de la piste.

    Returns:
        tuple[str, str]: (video, numéro en texte), ex. ("DJI_0042_M171", "2").
    """
    return (video, str(int(float(piste))))
