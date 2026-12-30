"""Rôle   : mesure le masque et la boîte de chaque animal, image par image.
Entrée : les masques de FLAIR et les images 1920 de la vidéo.
Sortie : <date>_<nom>_infos_masques/<date>_<nom>_infos_masques.csv, lu par l'étape 2.
Usage  : python infos_masques.py <nom> (lancé à la fin de FLAIR)
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import numpy as np
import cv2
import sys
from pathlib import Path
#sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "config"))
#import chemins  # arborescence par date : config/chemins.py


# Chemins
ROOT = "/marbec-data/megafauna-deep/indonesia"
DATA = os.path.join(ROOT, "Data/MAN") # A renommer en DATA un de ces jours
OUTPUT = os.path.join(ROOT, "photoID")

# ------------------------------------------------------------------------------------------------------------
# RÉGLAGES : le nom de la vidéo (donné en ligne de commande) fixe tous les chemins, comme dans segmenter_la_video.py
# ------------------------------------------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Mesure le masque et la boîte de chaque individu, image par image.")
parser.add_argument("nom", help="nom de la vidéo, ou son identifiant <date>_<nom> (dossier photo_id/<site>/<date>_<nom>/<date>_<nom>_1_flair_output)")
parser.add_argument("--masques",
                    help="dossier des masques, dans le dossier de la vidéo (défaut : <date>_<nom>_masques_gardes)")
args = parser.parse_args()

NOM_VIDEO = args.nom
# rerouve le chemin du dossier à partir du nom de la vidéo
OUTPUT_VIDEO = next((str(p.resolve()) for p in Path(OUTPUT).rglob(NOM_VIDEO) if p.is_dir()), None)
OUTPUT_IMAGES = os.path.join(OUTPUT_VIDEO, f"{NOM_VIDEO}_1_flair_output",f"{NOM_VIDEO}_images_1920") 
MASKS_PATH = os.path.join(OUTPUT_VIDEO, f"{NOM_VIDEO}_1_flair_output", f"{NOM_VIDEO}_masques_gardes")
OUTPUT_PATH = os.path.join(OUTPUT_VIDEO,"infos_masques")
OUTPUT_FILE = os.path.join(OUTPUT_PATH, "infos_masques.csv")
OUTPUT_JSON = os.path.join(OUTPUT_PATH, "provenance.json")
# TIME_FILE = os.path.join(OUTPUT_VIDEO, "temps.json")
TIME_FILE = os.path.join(OUTPUT_VIDEO, f"{NOM_VIDEO}_1_flair_output", f"{NOM_VIDEO}_temps.json")

'''NOM_VIDEO = chemins.identifiant(args.nom)      # <date>_<nom> : la clé de la vidéo, écrite dans la colonne video
DOSSIER_RACINE = chemins.flair(NOM_VIDEO)
DOSSIER_IMAGES = chemins.images_1920(NOM_VIDEO)
DOSSIER_MASQUES = DOSSIER_RACINE + "/" + (args.masques or NOM_VIDEO + "_masques_gardes")
DOSSIER_SORTIE = chemins.fichier(DOSSIER_RACINE, "infos_masques")
FICHIER_SORTIE = chemins.fichier(DOSSIER_SORTIE, "infos_masques.csv")
FICHIER_PROVENANCE = chemins.fichier(DOSSIER_SORTIE, "provenance.json")
FICHIER_TEMPS = chemins.fichier(DOSSIER_RACINE, "temps.json")'''

# Mesures de qualité d'image. Choix de départ, pas des valeurs validées : à confirmer sur des exemples.
# Elles sont données pour information : aucune n'écarte d'image. La sélection recalcule reflets et netteté sur les
# recadrages (2_frame_selection/mesures_zone.py).
# le recadrage de l'animal est réduit (jamais agrandi) à 512 pixels au plus avant le Laplacien
TAILLE_MAX_NETTETE = 512
# pixels retirés au bord du masque (contre l'eau et contre les autres
# individus) : le contour, très marqué, fausserait la netteté
EROSION_BORD = 3
# PROVISOIRE : un pixel est un « blanc écrasé » si son rouge, son vert ET son bleu sont tous >= ce niveau (sur 255)
SEUIL_BLANC_ECRASE = 240
# PROVISOIRE : pixels exclus autour d'un blanc écrasé (le bord d'un reflet est adouci sur plusieurs pixels)
RAYON_HALO = 5
# PROVISOIRE : sous ce nombre de pixels mesurés, la netteté est une case
# vide (une variance sur trop peu de pixels bouge trop)
NB_PIXELS_MIN = 2000

# Les colonnes, dans l'ordre. Pour en retirer une : la supprimer ici, dans DEFINITIONS plus bas
# ET dans le dictionnaire « ligne » du programme. Le début du nom dit la zone mesurée : « boite
# », « masque », « bord », « masque-bord » (masque moins bord).
COLONNES = [
    # repères
    "video", "numero_image", "temps_dans_la_video_s", "numero_animal_suivi",
    # boîte : coins, taille, centre, distance au bord de l'image
    "boite_coin_haut_gauche_x_px", "boite_coin_haut_gauche_y_px", "boite_coin_bas_droit_x_px", "boite_coin_bas_droit_y_px",
    "boite_largeur_px", "boite_hauteur_px", "boite_centre_x_px", "boite_centre_y_px",
    "boite_distance_bord_image_px",
    # masque : taille et position
    "masque_aire_px", "masque_centre_de_gravite_x_px", "masque_centre_de_gravite_y_px",
    # masque : forme (plus petit rectangle, même tourné, qui contient le masque)
    "masque_longueur_px", "masque_largeur_px", "masque_angle_degres",
    # masque : continuité
    "masque_nombre_de_morceaux", "masque_iou_avec_image_precedente",
    # masque : séparation d'avec les autres animaux
    "masque_dans_autres_masques_%", "masque_distance_autre_masque_px",
    # le bord retiré, la zone gardée, les reflets et la netteté
    "masque_bord_aire_px", "masque-bord_aire_px",
    "masque-bord_blancs_ecrases_%", "masque-bord_reflets_%",
    "masque-bord_nettete_laplacien",
]

REPERE = ("Repère : pixels de l'image de 1920 px de large "
          "(la vidéo d'origine est 2 fois plus grande, en 3840 x 2160), origine en haut à gauche, x vers la droite, y vers le bas.")
BOITE = ("La boîte est le plus petit rectangle, aux côtés parallèles aux bords de l'image, "
         "qui entoure tout le masque ; elle est calculée à partir du masque (ce n'est pas une boîte détectée). ")
# Pour chaque colonne : (ce que la colonne mesure, unité, comment c'est calculé). Écrit dans
# dictionnaire_des_colonnes.csv.
DEFINITIONS = {
    "video": ("Nom de la vidéo.", "texte", "Nom du dossier de la vidéo traitée par FLAIR."),
    "numero_image": ("Numéro de l'image extraite de la vidéo par FLAIR.", "entier (0 = première image extraite)",
                     "FLAIR extrait 10 images par seconde ; le numéro est l'ordre d'extraction."),
    "temps_dans_la_video_s": ("Moment de l'image dans la vidéo d'origine.", "secondes",
                              "Début de l'extrait + numero_image / 10, arrondi au dixième."),
    "numero_animal_suivi": ("Numéro donné par SAM 2 à l'animal suivi. Ce n'est PAS l'identité de l'animal.", "entier",
                            "Un animal garde le même numéro tout au long d'une vidéo ; ce numéro n'a pas de sens d'une "
                            "vidéo à l'autre."),
    "boite_coin_haut_gauche_x_px": ("Position horizontale du coin haut-gauche de la boîte.", "pixels", BOITE + REPERE),
    "boite_coin_haut_gauche_y_px": ("Position verticale du coin haut-gauche de la boîte.", "pixels", BOITE + REPERE),
    "boite_coin_bas_droit_x_px": ("Position horizontale du coin bas-droit de la boîte (juste après le dernier pixel de "
                                  "la boîte).", "pixels", BOITE + REPERE),
    "boite_coin_bas_droit_y_px": ("Position verticale du coin bas-droit de la boîte (juste après le dernier pixel de "
                                  "la boîte).", "pixels", BOITE + REPERE),
    "boite_largeur_px": ("Largeur de la boîte.", "pixels", "boite_coin_bas_droit_x_px - boite_coin_haut_gauche_x_px."),
    "boite_hauteur_px": ("Hauteur de la boîte.", "pixels", "boite_coin_bas_droit_y_px - boite_coin_haut_gauche_y_px."),
    "boite_centre_x_px": ("Position horizontale du centre de la boîte.", "pixels",
                          "Milieu des deux coins en x. " + REPERE),
    "boite_centre_y_px": ("Position verticale du centre de la boîte.", "pixels",
                          "Milieu des deux coins en y. " + REPERE),
    "boite_distance_bord_image_px": ("Distance entre la boîte et le bord de l'image le plus proche. 0 = l'animal "
                                     "touche le bord de l'image (il est peut-être coupé).", "pixels",
                                     "Plus petite des quatre distances : x gauche, y haut, 1920 - x droit, 1080 - y "
                                     "bas."),
    "masque_aire_px": ("Taille du masque : nombre de pixels que SAM 2 attribue à l'animal. Dépend aussi du zoom et de "
                       "l'altitude du drone.", "pixels",
                       "Nombre de pixels du masque redessiné à partir des polygones de FLAIR."),
    "masque_centre_de_gravite_x_px": ("Position horizontale du centre de gravité du masque (moyenne des positions de "
                                      "ses pixels).", "pixels",
                                      "Moments d'ordre 1 du masque (OpenCV moments). " + REPERE),
    "masque_centre_de_gravite_y_px": ("Position verticale du centre de gravité du masque.", "pixels",
                                      "Moments d'ordre 1 du masque (OpenCV moments). " + REPERE),
    "masque_longueur_px": ("Longueur de l'animal sur l'image : grand côté du plus petit rectangle, même incliné, qui "
                           "contient tout le masque.", "pixels",
                           "OpenCV minAreaRect sur tous les pixels du masque. Un animal courbé paraît plus court."),
    "masque_largeur_px": ("Largeur de l'animal sur l'image : petit côté du même rectangle incliné.", "pixels",
                          "OpenCV minAreaRect sur tous les pixels du masque."),
    "masque_angle_degres": ("Direction de l'animal : angle entre le grand côté du rectangle incliné et l'horizontale. "
                            "0 = animal horizontal, 90 = vertical. C'est un AXE : il ne dit pas où est la tête.",
                            "degrés entre 0 et 180",
                            "Angle du grand côté (y vers le bas, donc sens des aiguilles d'une montre à l'écran), "
                            "modulo 180."),
    "masque_nombre_de_morceaux": ("Nombre de morceaux séparés dont est fait le masque. 1 = d'un seul tenant (cas "
                                  "normal).", "entier", "Composantes connexes (voisinage à 8 pixels)."),
    "masque_iou_avec_image_precedente": ("Ressemblance entre le masque et celui du même animal à l'image d'avant : 1 = "
                                         "identiques, 0 = rien en commun. Vide pour la première image d'un animal.",
                                         "nombre entre 0 et 1",
                                         "IoU : pixels communs aux deux masques divisés par pixels de l'un ou de "
                                         "l'autre."),
    "masque_dans_autres_masques_%": ("Part du masque qui est aussi dans le masque d'un autre animal. 0 = séparés. Vide "
                                     "de sens s'il n'y a qu'un animal (valeur 0).", "pourcentage",
                                     "100 x pixels communs avec l'union des autres masques / pixels du masque."),
    "masque_distance_autre_masque_px": ("Distance entre ce masque et le masque le plus proche d'un autre animal. 0 = "
                                        "ils se touchent. Vide s'il n'y a qu'un animal.", "pixels",
                                        "OpenCV distanceTransform."),
    "masque_bord_aire_px": ("Taille du bord retiré au pourtour du masque (3 pixels), contre l'eau et contre un autre "
                            "animal.", "pixels", "masque_aire_px - masque-bord_aire_px."),
    "masque-bord_aire_px": ("Taille de la zone où l'on mesure les reflets et la netteté : le masque sans son bord et "
                            "sans les pixels d'un autre animal.", "pixels",
                            "Masque sans les pixels des autres animaux, rétréci de 3 pixels (érosion)."),
    "masque-bord_blancs_ecrases_%": ("Part de la zone de mesure faite de pixels blancs écrasés (rouge, vert ET bleu "
                                     "tous au-dessus de 240 sur 255) : lumière du soleil réfléchie par l'eau.",
                                     "pourcentage",
                                     "100 x pixels blancs écrasés de la zone / aire de la zone. Seuil 240 provisoire."),
    "masque-bord_reflets_%": ("Part de la zone de mesure touchée par un reflet : pixels blancs écrasés et leur halo de "
                              "5 pixels (le bord d'un reflet est adouci).", "pourcentage",
                              "100 x pixels de la zone à moins de 5 pixels d'un blanc écrasé / aire de la zone. "
                              "Réglages provisoires (240 et 5 px)."),
    "masque-bord_nettete_laplacien": ("Indicateur de détail fin dans la zone de mesure : variance du Laplacien (de "
                                      "combien un pixel diffère de la moyenne de ses 4 voisins). Plus il est grand, "
                                      "plus il y a de contrastes fins. Les reflets ne sont PAS retirés. Attention : il "
                                      "suit surtout le contraste (vagues, lignes de lumière) ; ce n'est pas une mesure "
                                      "fiable de la mise au point.", "sans unité (niveaux de gris au carré)",
                                      "Variance du Laplacien OpenCV sur le recadrage de l'animal réduit à 512 px au "
                                      "plus, seulement sur la zone de mesure ; case vide si la zone a moins de 2000 "
                                      "pixels."),
}

noyau_bord = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EROSION_BORD + 1,) * 2)
noyau_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RAYON_HALO + 1,) * 2)


# ------------------------------------------------------------------------------------------------------------
# LECTURE : numéros d'image, masques, temps
# ------------------------------------------------------------------------------------------------------------
def numero(nom_fichier):
    """Lit le numéro d'image dans un nom de fichier.

    Args:
        nom_fichier (str): ex. 20260327_DJI_0356_frame_478.npy.

    Returns:
        int: ex. 478.
    """
    return int(re.search(r"frame_(\d+)\.npy$", nom_fichier).group(1))


def fabriquer_masque(polygones, forme):
    """Redessine les polygones d'un individu en image 0/1.

    Args:
        polygones (list): polygones de FLAIR (listes de [x, y]).
        forme (tuple): (hauteur, largeur) de l'image.

    Returns:
        np.ndarray: masque uint8 (0/1).
    """
    masque = np.zeros(forme, np.uint8)
    cv2.fillPoly(masque, [np.array(p, np.int32) for p in polygones], 1)
    return masque


if os.path.exists(TIME_FILE): #FICHIER_TEMPS
    reglages_temps = json.load(open(TIME_FILE)) #FICHIER_TEMPS
else:
    reglages_temps = None
    print("ATTENTION :", TIME_FILE, "introuvable : la colonne temps_dans_la_video_s restera vide") #FICHIER_TEMPS


def temps_de(image):
    """Donne le moment d'une image dans la vidéo d'origine.

    Args:
        image (int): numéro d'image de l'extrait.

    Returns:
        float | str: temps en secondes, arrondi au dixième ; "" sans <date>_<nom>_temps.json.
    """
    if reglages_temps is None:
        return ""
    return round((reglages_temps["debut_s"] + image / reglages_temps["images_par_seconde"]) * 10) / 10


# ------------------------------------------------------------------------------------------------------------
# MESURES : une fonction par groupe de colonnes
# ------------------------------------------------------------------------------------------------------------
def forme_du_masque(masque):
    """Mesure le plus petit rectangle tourné qui contient le masque.

    Args:
        masque (np.ndarray): masque 0/1.

    Returns:
        tuple[float, float, float]: (longueur, largeur en px, angle du grand côté en degrés, 0 à 180).
    """
    # Un (x, y) par pixel du masque. Le reshape donne la même forme de tableau avec toutes les versions d'OpenCV.
    points = cv2.findNonZero(masque).reshape(-1, 2)
    coins = cv2.boxPoints(cv2.minAreaRect(points))
    cote1, cote2 = coins[1] - coins[0], coins[2] - coins[1]
    long, court = (cote1, cote2) if np.hypot(*cote1) >= np.hypot(*cote2) else (cote2, cote1)
    return float(np.hypot(*long)), float(np.hypot(*court)), float(np.degrees(np.arctan2(long[1], long[0])) % 180)


def continuite(masque, masque_avant):
    """Vérifie que le masque d'un animal reste cohérent d'une image à l'autre.

    Args:
        masque (np.ndarray): masque 0/1 de l'image.
        masque_avant (np.ndarray | None): masque du même individu à l'image précédente, ou None.

    Returns:
        tuple: (nombre de morceaux, IoU avec masque_avant arrondi à 3 décimales, ou "" sans image précédente).
    """
    nb_morceaux = int(cv2.connectedComponents(masque, connectivity=8)[1].max())
    if masque_avant is None:
        return nb_morceaux, ""
    iou = int((masque & masque_avant).sum()) / int((masque | masque_avant).sum())
    return nb_morceaux, round(iou, 3)


def distance_au_bord(boite, forme):
    """Mesure la distance d'une boîte au bord de l'image.

    Args:
        boite (tuple): (x, y, largeur, hauteur).
        forme (tuple): (hauteur, largeur) de l'image.

    Returns:
        int: distance en px au bord le plus proche (0 = la boîte touche le bord).
    """
    x, y, largeur, hauteur = boite
    hauteur_image, largeur_image = forme
    return min(x, y, largeur_image - (x + largeur), hauteur_image - (y + hauteur))


def separation(masque, autres, union_autres):
    """Compare le masque aux masques des autres individus de la même image.

    Args:
        masque (np.ndarray): masque 0/1 de l'individu.
        autres (list): masques des autres individus (peut être vide).
        union_autres (np.ndarray): réunion de ces masques.

    Returns:
        tuple: (% du masque recouvert par un autre masque, distance en px au masque le plus proche, ou "" s'il n'y en a
            pas).
    """
    nb_pixels = int(masque.sum())
    # Même définition que skimage.measure.intersection_coeff : part de MON masque qui est dans l'autre.
    recouvrement = int((masque & union_autres).sum())
    # Distance au masque le plus proche d'un autre individu. cv2.distanceTransform donne, pour chaque pixel, la distance
    # au pixel nul le plus proche : on lui passe le complément des autres masques (idée de scipy
    # distance_transform_edt).
    distance = ""
    if autres:
        vers_autres = cv2.distanceTransform((union_autres == 0).astype(np.uint8), cv2.DIST_L2, 5)
        distance = round(float(vers_autres[masque > 0].min()), 1)
    return round(100 * recouvrement / nb_pixels, 1), distance


def qualite_du_masque(gris, sombre, masque, union_autres, boite):
    """Mesure la qualité de l'image sous le masque, sans ses bords ni les autres animaux.

    Args:
        gris (np.ndarray): image en niveaux de gris (float32).
        sombre (np.ndarray): canal le plus sombre min(R, V, B), pour repérer les blancs écrasés.
        masque (np.ndarray): masque 0/1 de l'individu.
        union_autres (np.ndarray): réunion des masques des autres individus.
        boite (tuple): (x, y, largeur, hauteur) du masque.

    Returns:
        dict: aire_zone (px), blancs_pct, reflets_pct (blancs écrasés avec leur halo), nettete (variance du Laplacien) ;
            "" si la zone est trop petite.
    """
    x, y, largeur, hauteur = boite
    fenetre = (slice(y, y + hauteur), slice(x, x + largeur))
    masque_c = masque[fenetre]
    utile = masque_c & (union_autres[fenetre] == 0)
    # Hors du recadrage = vide : sans cela, OpenCV n'érode pas aux limites du recadrage (qui est la boîte du masque).
    zone = cv2.erode(utile, noyau_bord, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    blancs = ((sombre[fenetre] >= SEUIL_BLANC_ECRASE) & (masque_c > 0)).astype(np.uint8)
    reflets = cv2.dilate(blancs, noyau_halo) if RAYON_HALO > 0 else blancs

    gris_c = gris[fenetre]
    echelle = min(1.0, TAILLE_MAX_NETTETE / max(largeur, hauteur))      # on réduit, on n'agrandit jamais
    zone_mesuree = zone
    if echelle < 1.0:
        taille = (max(1, round(largeur * echelle)), max(1, round(hauteur * echelle)))
        gris_c = cv2.resize(gris_c, taille, interpolation=cv2.INTER_AREA)
        zone_mesuree = cv2.resize(zone, taille, interpolation=cv2.INTER_NEAREST)
    laplacien = cv2.Laplacian(gris_c, cv2.CV_32F)

    aire_zone = int(zone.sum())
    return {
        "aire_zone": aire_zone,
        "blancs_pct": round(100 * int((blancs & zone).sum()) / aire_zone, 2) if aire_zone else "",
        "reflets_pct": round(100 * int(((reflets > 0) & (zone > 0)).sum()) / aire_zone, 2) if aire_zone else "",
        "nettete": float(laplacien[zone_mesuree > 0].var()) if int(zone_mesuree.sum()) >= NB_PIXELS_MIN else "",
    }


def arrondi(valeur, decimales):
    """Arrondit une valeur qui peut être vide.

    Args:
        valeur (float | str): nombre, ou "".
        decimales (int): nombre de décimales.

    Returns:
        float | str: la valeur arrondie, ou "".
    """
    return round(valeur, decimales) if valeur != "" else ""


# ------------------------------------------------------------------------------------------------------------
# PROGRAMME : une image après l'autre, un individu après l'autre
# ------------------------------------------------------------------------------------------------------------
fichiers = sorted((f for f in os.listdir(MASKS_PATH) if re.search(r"frame_\d+\.npy$", f)), key=numero) # DOSSIER_MASQUES
lignes = []
# {piste: (numéro d'image, masque)} : la dernière image où cet individu avait un masque.
precedent = {}

for fichier in fichiers:
    image = numero(fichier)

    # L'image : en niveaux de gris (0 à 255, nombres décimaux sur 32 bits) et son canal le plus sombre min(R, V, B).
    photo = cv2.imread(os.path.join(OUTPUT_IMAGES, "%05d.jpg" % image)) # DOSSIER_IMAGES
    gris = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sombre = photo.min(axis=2).astype(np.float32)

    # Les masques de cette image : {piste: masque}, sans les masques vides, et la boîte de chacun.
    polygones = np.load(os.path.join(MASKS_PATH, fichier), allow_pickle=True).item() # DOSSIER_MASQUES
    masques = {int(piste): fabriquer_masque(p, gris.shape) for piste, p in polygones.items()}
    masques = {piste: m for piste, m in masques.items() if m.any()}
    boites = {piste: cv2.boundingRect(m) for piste, m in masques.items()}    # (x, y, largeur, hauteur)

    for piste, masque in masques.items():
        boite = boites[piste]
        x, y, largeur_boite, hauteur_boite = boite
        aire = int(masque.sum())

        # L'image d'avant, seulement si cet individu y avait un masque.
        avant = precedent[piste][1] if piste in precedent and precedent[piste][0] == image - 1 else None
        nb_morceaux, iou_precedente = continuite(masque, avant)

        autres = {p: m for p, m in masques.items() if p != piste}
        union_autres = np.maximum.reduce(list(autres.values())) if autres else np.zeros_like(masque)
        recouvrement, distance_autre = separation(masque, autres, union_autres)

        q = qualite_du_masque(gris, sombre, masque, union_autres, boite)

        moments = cv2.moments(masque, binaryImage=True)
        longueur, largeur_masque, angle = forme_du_masque(masque)
        lignes.append({
            # repères
            "video": NOM_VIDEO, "numero_image": image, "temps_dans_la_video_s": temps_de(image), "numero_animal_suivi": piste,
            # boîte
            "boite_coin_haut_gauche_x_px": x, "boite_coin_haut_gauche_y_px": y,
            "boite_coin_bas_droit_x_px": x + largeur_boite, "boite_coin_bas_droit_y_px": y + hauteur_boite,
            "boite_largeur_px": largeur_boite, "boite_hauteur_px": hauteur_boite,
            "boite_centre_x_px": x + largeur_boite / 2, "boite_centre_y_px": y + hauteur_boite / 2,
            "boite_distance_bord_image_px": distance_au_bord(boite, gris.shape),
            # masque : taille et position
            "masque_aire_px": aire,
            "masque_centre_de_gravite_x_px": round(moments["m10"] / moments["m00"], 1),
                "masque_centre_de_gravite_y_px": round(moments["m01"] / moments["m00"], 1),
            # masque : forme
            "masque_longueur_px": round(longueur, 1), "masque_largeur_px": round(largeur_masque, 1), "masque_angle_degres": round(angle, 1),
            # masque : continuité
            "masque_nombre_de_morceaux": nb_morceaux, "masque_iou_avec_image_precedente": iou_precedente,
            # masque : séparation d'avec les autres animaux
            "masque_dans_autres_masques_%": recouvrement, "masque_distance_autre_masque_px": distance_autre,
            # le bord retiré, la zone gardée, les reflets et la netteté
            "masque_bord_aire_px": aire - q["aire_zone"], "masque-bord_aire_px": q["aire_zone"],
            "masque-bord_blancs_ecrases_%": q["blancs_pct"], "masque-bord_reflets_%": q["reflets_pct"],
            "masque-bord_nettete_laplacien": arrondi(q["nettete"], 1),
        })

    # Pour comparer avec l'image suivante.
    precedent.update({piste: (image, m) for piste, m in masques.items()})

os.makedirs(OUTPUT_PATH, exist_ok=True) # DOSSIER_SORTIE
with open(OUTPUT_FILE, "w", newline="") as sortie: # FICHIER_SORTIE
    ecrivain = csv.DictWriter(sortie, fieldnames=COLONNES)
    ecrivain.writeheader()
    ecrivain.writerows(lignes)

# Le dictionnaire des colonnes : ce que mesure chacune, son unité, comment
# elle est calculée (à joindre à tout envoi du tableau).
# with open(chemins.fichier(DOSSIER_SORTIE, "dictionnaire_des_colonnes.csv"), "w", newline="", encoding="utf-8") as f:
with open(os.path.join(OUTPUT_PATH, "dictionnaire_des_colonnes.csv"), "w", newline="", encoding="utf-8") as f:
    ecrivain = csv.writer(f)
    ecrivain.writerow(["colonne", "ce_que_la_colonne_mesure", "unite", "comment_c_est_calcule"])
    for colonne in COLONNES:
        ecrivain.writerow([colonne, *DEFINITIONS[colonne]])

# La provenance : de quoi retrouver comment ce tableau a été produit.
provenance = {
    "video": NOM_VIDEO,
    "date": datetime.datetime.now().isoformat(timespec="seconds"),
    "masques_lus": MASKS_PATH, #DOSSIER_MASQUES,
    "images_lues": OUTPUT_IMAGES, #DOSSIER_IMAGES,
    "nb_images_avec_masque": len(fichiers),
    "nb_lignes": len(lignes),
    "animaux_suivis": sorted({ligne["numero_animal_suivi"] for ligne in lignes}),
    "temps": reglages_temps,
    "colonnes": COLONNES,
    "reglages": {"TAILLE_MAX_NETTETE": TAILLE_MAX_NETTETE, "EROSION_BORD": EROSION_BORD,
                 "SEUIL_BLANC_ECRASE": SEUIL_BLANC_ECRASE,
                 "RAYON_HALO": RAYON_HALO, "NB_PIXELS_MIN": NB_PIXELS_MIN},
    "script": os.path.basename(__file__),
    "script_sha256_16": hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16],
}
json.dump(provenance, open(OUTPUT_JSON, "w"), ensure_ascii=False, indent=1) # FICHIER_PROVENANCE
