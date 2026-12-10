#!/usr/bin/env python3
"""Rôle   : le récapitulatif de FLAIR : une ligne par vidéo.
Entrée : les fichiers de 1_flair_output/ et le classeur des vols (.xlsx, lecture seule).
Sortie : <date>_<nom>_recap.csv et photo_id/recap_videos.csv.
Usage  : python recap_videos.py <nom>
"""
import csv
import datetime
import json
import os
import re
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "config"))
import chemins  # arborescence par date : config/chemins.py
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "2_frame_selection"))
from forme_masques import lire_pistes, pistes_petites  # le même calcul des petits que la sélection

# les colonnes de recap_videos.csv, dans l'ordre
COLONNES = ["video", "nom_traitement", "site", "zone", "mission", "date_vol", "drone", "duree_video_s",
            "largeur_px", "hauteur_px", "images_par_seconde_video", "debit_mbit_s", "debut_extrait_s",
            "duree_analysee_s", "temps_etape1_min", "temps_etape2_min", "boites_sam_clip", "secondes_avec_boite",
            "pistes_proposees", "masques_proposes_total", "besoin_annoter", "pistes_gardees",
            "masques_justes_total", "images_chevauchement_pistes", "mere_avec_petit", "laura_reflets",
            "laura_quality_check", "laura_nb_individus", "laura_meme_individu_tout_le_vol",
            "laura_meme_individu_autre_vol", "laura_nb_individus_identifies", "laura_id_dugong",
            "flair_trouve_sans_annotation", "coherence_flair_laura", "remarque", "video_lue", "date_recap",
            "commit_code"]
# colonnes remplies à la main dans recap_videos.csv : le programme les garde quand il réécrit la ligne
A_LA_MAIN = ["laura_nb_individus_identifies", "laura_id_dugong", "remarque"]
RE_VOL = re.compile(r"^MAN_[A-Z0-9]+_([A-Z]+)\d*_M\d+_F\d+_\d{4}_[A-Z]$")      # la zone est dans le nom du vol

# IoU entre deux pistes gardées, sur la même image, au-dessus duquel on
# compte un chevauchement (deux pistes sur le même animal)
SEUIL_CHEVAUCHEMENT = 0.5
# les masques sont redessinés 4 fois plus petits pour calculer les IoU
# (assez précis pour repérer un chevauchement, 16 fois plus rapide)
REDUCTION = 4


def masque(polys, forme):
    """Redessine des polygones en masque, REDUCTION fois plus petit (calcul plus rapide).

    Args:
        polys (list): polygones d'un animal sur une image (listes de points [x, y], pixels des images 1920).
        forme (tuple): (hauteur, largeur) du masque réduit.

    Returns:
        np.ndarray: masque booléen.
    """
    m = np.zeros(forme, dtype=np.uint8)
    for p in polys:
        if len(p) >= 3:
            cv2.fillPoly(m, [np.array(p, dtype=np.int32) // REDUCTION], 1)
    return m.astype(bool)


def iou(a, b):
    """Mesure le recouvrement de deux masques.

    Args:
        a, b (np.ndarray): masques booléens de même taille.

    Returns:
        float: pixels communs / pixels réunis (IoU) ; 0.0 si les deux sont vides.
    """
    union = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / union if union else 0.0


def lignes_feuille(classeur, feuille):
    """Lit une feuille du classeur des vols.

    Args:
        classeur (openpyxl.Workbook): classeur ouvert.
        feuille (str): nom de la feuille.

    Returns:
        list[dict]: une ligne par vol ou par vidéo, toutes les valeurs en texte.
    """
    lignes = [["" if v is None else str(v).strip() for v in r] for r in classeur[feuille].iter_rows(values_only=True)]
    i = next(k for k, l in enumerate(lignes) if "Flight_id" in l)        # l'en-tête n'est pas toujours la 1re ligne
    return [dict(zip(lignes[i], l)) for l in lignes[i + 1:]]


def lire_csv(chemin):
    """Lit un CSV séparé par des virgules, ou des points-virgules s'il a été enregistré par un tableur français.

    Args:
        chemin (str): fichier CSV.

    Returns:
        list[dict]: les lignes ; liste vide si le fichier n'existe pas.
    """
    if not os.path.exists(chemin):
        return []
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        sep = ";" if ";" in f.readline() else ","
        f.seek(0)
        return list(csv.DictReader(f, delimiter=sep))


def annotation_manuelle(site, mission, video):
    """Lit dans le classeur des vols ce qui concerne le vol et la vidéo.

    Args:
        site (str): « sangihe » ou « um ».
        mission (str): nom du vol.
        video (str): nom du fichier vidéo sans extension.

    Returns:
        dict: colonne du récapitulatif -> valeur ; seulement la zone si le classeur manque.
    """
    zone = RE_VOL.match(mission)
    L = {"zone": zone.group(1).capitalize() if zone else ""}
    classeur = chemins.CLASSEURS.get(site, "")
    if os.path.exists(classeur):
        from openpyxl import load_workbook
        wb = load_workbook(classeur, read_only=True, data_only=True)
        prefixe = {"sangihe": "Sangihe", "um": "Um"}[site]
        vol = next((l for l in lignes_feuille(wb, f"{prefixe}_MAN_flights") if l.get("Flight_id") == mission), {})
        # la date du vol est celle écrite dans le nom de son dossier (AAAAMMJJ)
        date = re.search(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)",
                         vol.get("Directory_scientific") or vol.get("Directory_Communication") or "")
        L.update({"date_vol": "-".join(date.groups()) if date else "", "drone": vol.get("Drone_type", ""),
                  "laura_reflets": vol.get("Glare", "")})
        lignes = [l for l in lignes_feuille(wb, f"{prefixe}_videos_with_dugongs")
                  if l.get("Flight_id") == mission and l.get("Video_id") == video]
        if lignes:
            l = lignes[0]
            nb = l.get("nb_individuals", "")
            L.update({"laura_quality_check": l.get("quality_check", ""),
                      "laura_nb_individus": nb[:-2] if nb.endswith(".0") else nb,
                      "laura_meme_individu_tout_le_vol": l.get("same_individual_tracked_in_entire_flight", ""),
                      "laura_meme_individu_autre_vol": l.get("same_individual_tracked_in_other_flight", "")})
        else:
            L["laura_quality_check"] = "absente du classeur"
    return L


def ligne_video(nom):
    """Mesure une vidéo passée dans FLAIR et écrit sa ligne.

    Args:
        nom (str): nom de la vidéo, ou son identifiant <date>_<nom>.

    Returns:
        None ; écrit <date>_<nom>_recap.csv dans le dossier de la vidéo et met à jour recap_videos.csv
        (colonne nom_traitement = l'identifiant <date>_<nom>).
    """
    site, nom = chemins.trouver(nom)      # nom = <date>_<nom> à partir d'ici : c'est la clé de la vidéo
    D = chemins.flair(nom)
    L = {"nom_traitement": nom, "site": site}

    # --- la vidéo d'entrée ---
    # début et cadence de l'extrait
    temps = json.load(open(chemins.fichier(D, "temps.json"))) if os.path.exists(chemins.fichier(D, "temps.json")) else {}
    video = chemins.video_d_origine(nom)
    mission = chemins.mission(video) if video else ""     # nom du vol chez Laura, pour son classeur
    L["mission"] = mission
    L["video"] = os.path.splitext(os.path.basename(video))[0] if video else ""
    L["video_lue"] = video if os.path.exists(video) else "introuvable"
    if os.path.exists(video):
        sortie = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                 "stream=width,height,avg_frame_rate,bit_rate,duration", "-of", "json", video],
                                capture_output=True, text=True).stdout
        info = json.loads(sortie or "{}")
        flux = (info.get("streams") or [{}])[0]
        num, den = (flux.get("avg_frame_rate", "0/1").split("/") + ["1"])[:2]
        # durée de la PISTE VIDÉO : celle du fichier compte aussi les sous-titres DJI, arrondis à la seconde
        L.update({"duree_video_s": round(float(flux.get("duration", 0)), 1),
                  "largeur_px": flux.get("width", ""), "hauteur_px": flux.get("height", ""),
                  "images_par_seconde_video": round(float(num) / float(den or 1), 2),
                  "debit_mbit_s": round(int(flux.get("bit_rate", 0)) / 1e6, 1)})
    L["debut_extrait_s"] = temps.get("debut_s", "")

    # --- temps de traitement (écrit par les lanceurs) ---
    fichier_temps = chemins.fichier(D, "temps_traitement.txt")
    if os.path.exists(fichier_temps):
        for ligne in open(fichier_temps):
            etape, secondes = ligne.split()[:2]
            L[f"temps_{etape}_min"] = round(int(secondes) / 60, 1)

    # --- étape 1 : boîtes SAM 2 + CLIP ---
    boites = ([l.split(",") for l in open(chemins.fichier(D, "keep_boxes.txt"))]
              if os.path.exists(chemins.fichier(D, "keep_boxes.txt")) else [])
    L["boites_sam_clip"] = len(boites)
    L["secondes_avec_boite"] = len({b[0] for b in boites})

    images_par_s = temps.get("images_par_seconde", 10)
    hauteur_1920 = int(round(int(L.get("hauteur_px") or 1080) * 1920 / int(L.get("largeur_px") or 1920) / 2) * 2)
    forme = (hauteur_1920 // REDUCTION, 1920 // REDUCTION)

    proposees = lire_pistes(chemins.fichier(D, "masques_proposes"))
    L["pistes_proposees"] = len(proposees)
    L["masques_proposes_total"] = sum(len(im) for im in proposees.values())
    if proposees:
        toutes = sorted({i for im in proposees.values() for i in im})
        L["duree_analysee_s"] = round((toutes[-1] - toutes[0] + 1) / images_par_s, 1)

    # --- étape 2 : pistes gardées par l'opérateur (ou suivies depuis ses points) ---
    gardees = lire_pistes(chemins.fichier(D, "masques_gardes"))
    etape2_faite = os.path.isdir(chemins.fichier(D, "masques_gardes"))
    L["besoin_annoter"] = "oui" if os.path.exists(chemins.fichier(D, "points.json")) else ("non" if etape2_faite else "")
    L["pistes_gardees"] = len(gardees) if etape2_faite else ""
    L["masques_justes_total"] = sum(len(im) for im in gardees.values()) if etape2_faite else ""

    # --- pistes qui se chevauchent, sur les pistes gardées (signe d'un changement d'animal possible) ---
    chevauchements = 0
    for i in sorted({i for images in gardees.values() for i in images}):     # image par image, pour la mémoire
        actuels = {p: masque(images[i], forme) for p, images in gardees.items() if i in images}
        if any(iou(actuels[a], actuels[b]) > SEUIL_CHEVAUCHEMENT for a in actuels for b in actuels if a < b):
            chevauchements += 1
    L["images_chevauchement_pistes"] = chevauchements if etape2_faite else ""

    # --- mère accompagnée d'un petit : une piste nettement plus courte que la plus longue de la vidéo ---

    if etape2_faite and gardees:
        L["mere_avec_petit"] = "oui" if pistes_petites(gardees) else "non"

    L.update(annotation_manuelle(site, mission, L["video"]))

    # --- cohérence FLAIR / annotation manuelle ---
    if etape2_faite:
        L["flair_trouve_sans_annotation"] = "oui" if (len(gardees) > 0 and L["besoin_annoter"] == "non") else "non"
        avis = str(L.get("laura_quality_check", "")).strip().lower()      # l'annotation porte parfois « yes (baby) »
        if avis.startswith(("yes", "no")) and avis != "absente du classeur":
            L["coherence_flair_laura"] = "oui" if (L["flair_trouve_sans_annotation"] == "oui") == avis.startswith("yes") else "non"

    L["date_recap"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    # version du code qui a fait la ligne (vide sans git, ou hors d'un dépôt)
    try:
        L["commit_code"] = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "--short", "HEAD"],
                                          capture_output=True, text=True).stdout.strip()
    except OSError:                      # git absent : le récapitulatif doit être écrit quand même
        L["commit_code"] = ""

    anciennes = lire_csv(chemins.RECAP)
    meme_video = [l for l in anciennes if l.get("nom_traitement") == nom]      # une clé <date>_<nom> = un seul dossier
    if meme_video:
        L.update({c: meme_video[0].get(c) or "" for c in A_LA_MAIN})
        if not os.path.isdir(chemins.fichier(D, "masques_proposes")):    # effacés à la validation : on garde les chiffres déjà écrits
            L.update({c: meme_video[0].get(c) or "" for c in ("pistes_proposees", "masques_proposes_total", "duree_analysee_s")})
    anciennes = [l for l in anciennes if l not in meme_video]

    with open(chemins.fichier(D, "recap.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, COLONNES)
        w.writeheader()
        w.writerow(L)

    # écrit à côté puis renommé : une coupure ne détruit pas les cases remplies à la main
    with open(chemins.RECAP + ".tmp", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, COLONNES, extrasaction="ignore")
        w.writeheader()
        w.writerows(anciennes + [L])
    os.replace(chemins.RECAP + ".tmp", chemins.RECAP)

    for k in COLONNES:
        if L.get(k, "") != "":
            print(f"{k:32s} {L[k]}")
    print(f"-> {chemins.fichier(D, 'recap.csv')} et {chemins.RECAP}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit("Usage : python recap_videos.py <nom de la vidéo>")
    ligne_video(sys.argv[1])
