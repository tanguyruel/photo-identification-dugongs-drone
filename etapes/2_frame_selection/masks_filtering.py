"""Rôle   : écarte les masques (en 1920) qui ratent un seuil absolu et compte les raisons.
Entrée : les masques de FLAIR et infos_masques.csv.
Sortie : les masques gardés, la raison de chaque image écartée, les bilans.
Usage  : python seuils_absolus_masques.py <nom> [...] --sortie DOSSIER
"""
import argparse, csv, datetime, hashlib, json, os, re, subprocess, sys

import cv2
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
#sys.path.insert(0, ICI)
from orienter_masques import analyser_forme, dessiner_seul, MARGE_DESSIN, SURFACE_MIN
from forme_masques import contact_bord_pct, lire_pistes, pistes_petites, CONTACT_BORD_MAX_PCT, SEUIL_PETIT

RECOUVREMENT_MAX = 5.0     # part maximale du masque dans un autre masque, en % (5 exactement passe)
SURFACE_MIN_1920 = SURFACE_MIN // 4   # 500 px : le minimum de orienter_masques (2 000 px en 4K) ramené en 1920
IOU_MIN = 0.7
# les seuils, dans l'ordre du décompte « premier échec »
ECHECS = ["morceaux", "recouvrement", "sens", "bord", "iou", "premiere_image", "jeune"]
# raison de l'écart (premier seuil raté, dans l'ordre de ECHECS) -> nom de colonne des bilans
COLONNES_RAISONS = {"plusieurs_morceaux": "ecartes_plusieurs_morceaux", "recouvert": "ecartes_recouverts",
                    "sens_non_fiable": "ecartes_sens_non_fiable", "coupe_par_le_bord": "ecartes_coupes_par_le_bord",
                    "iou_sous_le_seuil": "ecartes_iou_sous_le_seuil",
                    "iou_vide_premiere_image": "ecartes_premiere_image_de_la_piste",
                    "piste_jeune": "ecartes_piste_jeune", "passe": "passent"}

'''def nom_complet(court):
    """Retrouve l'identifiant <date>_<nom> d'une vidéo rangée.

    Args:
        court (str): identifiant, nom sans la date, ou fin du nom.

    Returns:
        str: l'identifiant ; arrêt s'il y a 0 ou plusieurs dossiers qui conviennent (donner alors l'identifiant complet).
    """
    sys.path.insert(0, os.path.join(ICI, "..", "..", "config"))
    import chemins
    noms = {chemins.nom_depuis_dossier(d) for d in chemins.dossiers_flair()}
    # <date>_<nom> exact, ou <nom> sans la date, ou la fin du nom
    trouves = sorted(n for n in noms if n == court or n[9:] == court or n.endswith("_" + court))
    if court in trouves:
        return court
    if len(trouves) != 1:
        sys.exit(f"STOP : {len(trouves)} dossier(s) FLAIR pour « {court} » ({', '.join(trouves)}) : donner le nom "
                 f"complet de la vidéo.")
    return trouves[0]'''


RACINE_VIDEOS = "/marbec-data/megafauna-deep/indonesia"   # si temps.json contient un chemin relatif


def ident_de(flair):
    """<date>_<nom> déduit du dossier <date>_<nom>_1_flair_output."""
    return os.path.basename(os.path.normpath(flair)).removesuffix("_1_flair_output")


"""def lire_infos(nom, racine_infos=None):
    '''Lit infos_masques.csv d'une vidéo ; le fabrique s'il manque.

    Args:
        nom (str): nom de la vidéo, entier ou coupé (retrouvé par nom_complet).
        racine_infos (str | None): dossier de <vidéo>_infos_masques.csv (tests) ; None = dossier FLAIR de la vidéo.

    Returns:
        dict: {(piste, image): dict(temps_s, morceaux, recouvrement_pct, iou, reflets_pct, nettete, longueur)}.
    '''
    if racine_infos:
        chemin = os.path.join(racine_infos, f"{nom}_infos_masques.csv")
    else:
        sys.path.insert(0, os.path.join(ICI, "..", "..", "config"))
        import chemins
        complet = nom_complet(nom)
        chemin = chemins.fichier(chemins.fichier(chemins.flair(complet), "infos_masques"), "infos_masques.csv")
        if not os.path.exists(chemin):
            subprocess.run([sys.executable, os.path.join(ICI, "..", "1_flair", "stat", "infos_masques.py"), complet],
                           check=True)
    nb = lambda x: None if x == "" else float(x)
    with open(chemin, newline="", encoding="utf-8") as f:
        return {(int(r["numero_animal_suivi"]), int(r["numero_image"])): dict(
                    temps_s=nb(r["temps_dans_la_video_s"]), morceaux=r["masque_nombre_de_morceaux"],
                    recouvrement_pct=nb(r["masque_dans_autres_masques_%"]) or 0.0,
                    iou=nb(r["masque_iou_avec_image_precedente"]), reflets_pct=nb(r["masque-bord_reflets_%"]),
                    nettete=nb(r["masque-bord_nettete_laplacien"]), longueur=nb(r["masque_longueur_px"]))
                for r in csv.DictReader(f)}"""
def lire_infos(flair):
    i = ident_de(flair)
    chemin = os.path.join(flair, f"{i}_infos_masques", f"{i}_infos_masques.csv")
    if not os.path.exists(chemin):
        sys.exit(f"STOP : {chemin} introuvable (lancer infos_masques.py d'abord).")
    nb = lambda x: None if x == "" else float(x)
    with open(chemin, newline="", encoding="utf-8") as f:
        return {(int(r["numero_animal_suivi"]), int(r["numero_image"])): dict(
                    temps_s=nb(r["temps_dans_la_video_s"]), morceaux=r["masque_nombre_de_morceaux"],
                    recouvrement_pct=nb(r["masque_dans_autres_masques_%"]) or 0.0,
                    iou=nb(r["masque_iou_avec_image_precedente"]), reflets_pct=nb(r["masque-bord_reflets_%"]),
                    nettete=nb(r["masque-bord_nettete_laplacien"]), longueur=nb(r["masque_longueur_px"]))
                for r in csv.DictReader(f)}



def mesurer_masque(polygones, taille_image):
    """Mesure, sur le masque entier en 1920, ce que lisent les deux seuils de forme.

    Args:
        polygones (list): polygones de FLAIR (pixels 1920).
        taille_image (tuple): (largeur, hauteur) des images de FLAIR.

    Returns:
        dict | None: sens ("oui" ou "non" : tête fiable), contact (% du contour au bord de l'image) ; None si le masque
        a moins de SURFACE_MIN_1920 pixels.
    """
    masque = dessiner_seul(polygones)
    forme = analyser_forme(masque, SURFACE_MIN_1920)
    if forme is None:
        return None
    origine = np.vstack([np.asarray(p, np.float64) for p in polygones]).min(axis=0) - MARGE_DESSIN
    return dict(sens="oui" if forme["fiable"] else "non", contact=contact_bord_pct(masque, origine, taille_image))


"""def lire_taille_image(nom, racine_infos=None):
    '''Donne la taille des images de FLAIR d'une vidéo (commande ffmpeg « scale=1920:-2 »).

    Args:
        nom (str): nom de la vidéo.
        racine_infos (str | None): dossier des tests (images de 1920 x 1080) ; None = lire la vidéo d'origine.

    Returns:
        tuple: (1920, hauteur) ; arrêt si la vidéo est introuvable ou illisible.
    '''
    if racine_infos:
        return 1920, 1080
    sys.path.insert(0, os.path.join(ICI, "..", "..", "config"))
    import chemins
    video = chemins.video_d_origine(nom_complet(nom))
    cap = cv2.VideoCapture(video)
    largeur, hauteur = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    if not largeur or not hauteur:
        sys.exit(f"STOP : {nom} : vidéo d'origine introuvable ou illisible : {video}")
    return 1920, 2 * round(hauteur * 960 / largeur)"""
def lire_taille_image(flair):
    i = ident_de(flair)
    with open(os.path.join(flair, f"{i}_temps.json"), encoding="utf-8") as f:
        video = os.path.join(RACINE_VIDEOS, json.load(f)["video"])   # inchangé si le chemin est absolu
    cap = cv2.VideoCapture(video)
    largeur, hauteur = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    if not largeur or not hauteur:
        sys.exit(f"STOP : vidéo d'origine introuvable ou illisible : {video}")
    return 1920, 2 * round(hauteur * 960 / largeur)


def dossier_des_masques(nom, racine_infos=None):
    """Donne le dossier des masques élagués d'une vidéo.

    Args:
        nom (str): nom de la vidéo.
        racine_infos (str | None): dossier de <vidéo>_masques/ (tests) ; None = dossiers FLAIR.

    Returns:
        str: dossier des fichiers frame_<n>.npy.
    """
    """if racine_infos:
        return os.path.join(racine_infos, f"{nom}_masques")
    sys.path.insert(0, os.path.join(ICI, "..", "..", "config"))
    import chemins
    complet = nom_complet(nom)
    return chemins.fichier(chemins.flair(complet), "masques_gardes")"""
    i = ident_de(flair)
    return os.path.join(flair, f"{i}_masques_gardes")


"""def lire_formes(nom, infos, racine_infos=None):
    '''Mesure la forme de chaque masque d'un seul morceau et peu recouvert.

    Args:
        nom (str): nom de la vidéo.
        infos (dict): sortie de lire_infos.
        racine_infos (str | None): dossier de <vidéo>_masques/frame_<n>.npy (tests) ; None = masques élagués de FLAIR.

    Returns:
        dict: {(piste, image): sortie de mesurer_masque ; None aussi si le masque est absent du fichier}.
    '''
    sys.path.insert(0, os.path.join(ICI, "..", "..", "config"))
    import chemins
    dossier = dossier_des_masques(nom, racine_infos)
    taille = lire_taille_image(nom, racine_infos)
    formes, lu, polygones = {}, None, {}
    for p, n in sorted(infos, key=lambda c: (c[1], c[0])):          # image par image : chaque fichier lu une fois
        i = infos[(p, n)]
        if i["morceaux"] != "1" or i["recouvrement_pct"] > RECOUVREMENT_MAX:
            continue
        if n != lu:
            lu, polygones = n, np.load(chemins.fichier(dossier, f"frame_{n}.npy"), allow_pickle=True).item()
        formes[(p, n)] = mesurer_masque(polygones[p], taille) if polygones.get(p) else None
    return formes"""
def lire_formes(flair, infos):
    i = ident_de(flair)
    dossier = dossier_des_masques(flair)
    taille = lire_taille_image(flair)
    formes, lu, polygones = {}, None, {}
    for p, n in sorted(infos, key=lambda c: (c[1], c[0])):
        inf = infos[(p, n)]
        if inf["morceaux"] != "1" or inf["recouvrement_pct"] > RECOUVREMENT_MAX:
            continue
        if n != lu:
            lu, polygones = n, np.load(os.path.join(dossier, f"{i}_frame_{n}.npy"), allow_pickle=True).item()
        formes[(p, n)] = mesurer_masque(polygones[p], taille) if polygones.get(p) else None
    return formes


def trier(video, formes, infos, iou_min=IOU_MIN, petits=()):
    """Applique les seuils absolus aux masques d'une vidéo.

    Args:
        video (str): nom de la vidéo.
        formes (dict): sortie de lire_formes.
        infos (dict): sortie de lire_infos.
        iou_min (float): IoU minimal avec l'image d'avant (défaut IOU_MIN = 0,7).
        petits (iterable): pistes « petit » de la vidéo (forme_masques.pistes_petites).

    Returns:
        list[dict]: un dict par masque, avec sa raison d'écart ou « passe ».
    """
    out = []
    for (p, n) in sorted(infos):
        i, c = infos[(p, n)], formes.get((p, n))
        calcule = (p, n) in formes                  # non : plusieurs morceaux ou recouvert
        echecs = dict(morceaux=i["morceaux"] != "1",
                      recouvrement=i["recouvrement_pct"] > RECOUVREMENT_MAX,
                      # tête non fiable, ou masque trop petit pour le dire
                      sens=calcule and (c is None or c["sens"] != "oui"),
                      bord=c is not None and c["contact"] > CONTACT_BORD_MAX_PCT,
                      iou=i["iou"] is not None and i["iou"] < iou_min,
                      premiere_image=i["iou"] is None,
                      # décidé plus bas, piste par piste
                      jeune=False)
        if echecs["morceaux"]:
            raison = "plusieurs_morceaux"
        elif echecs["recouvrement"]:
            raison = "recouvert"
        elif echecs["sens"]:
            raison = "sens_non_fiable"
        elif echecs["bord"]:
            raison = "coupe_par_le_bord"
        elif echecs["iou"]:
            raison = "iou_sous_le_seuil"
        elif echecs["premiere_image"]:
            raison = "iou_vide_premiere_image"
        else:
            raison = "passe"
        out.append(dict(video=video, piste=p, image=n, temps_s=i["temps_s"], raison=raison, echecs=echecs,
                        sens_fiable="" if c is None else c["sens"],
                        contact_bord_pct=None if c is None else c["contact"],
                        reflets_pct=i["reflets_pct"], nettete_laplacien=i["nettete"],
                        iou_avec_image_precedente=i["iou"], masque_d_avant="", longueur_px=i["longueur"]))
    # pour un IoU sous le seuil : le masque d'avant (même piste, image - 1) était-il déjà
    # écarté, par un autre seuil ou par un IoU sous le seuil lui aussi ?
    raisons = {(m["piste"], m["image"]): m["raison"] for m in out}
    for m in out:
        if m["raison"] == "iou_sous_le_seuil":
            r = raisons.get((m["piste"], m["image"] - 1), "")
            m["masque_d_avant"] = ("ecarte_par_un_autre_seuil" if r in ("plusieurs_morceaux", "recouvert", "sens_non_fiable", "coupe_par_le_bord")
                                   else ("aussi_sous_le_seuil" if r == "iou_sous_le_seuil" else ""))
    # dernier seuil : toute la piste d'un petit est écartée
    for m in out:
        m["echecs"]["jeune"] = m["piste"] in petits
        if m["echecs"]["jeune"] and m["raison"] == "passe":
            m["raison"] = "piste_jeune"
    return out


def compter(masques, cles):
    """Compte les masques par groupe : départ, écartés par chaque seuil, gardés.

    Args:
        masques (list[dict]): sortie de trier.
        cles (list[str]): ["video"] ou ["video", "piste"].

    Returns:
        list[dict]: une ligne par groupe.
    """
    groupes = {}
    for m in masques:
        groupes.setdefault(tuple(m[c] for c in cles), []).append(m)
    rows = []
    for g, ms in groupes.items():
        r = dict(zip(cles, g))
        r["depart"] = len(ms)
        for raison, col in COLONNES_RAISONS.items():
            r[col] = sum(1 for m in ms if m["raison"] == raison)
        passes = [m for m in ms if m["raison"] == "passe"]
        r["passent_dont_nettete_vide"] = sum(1 for m in passes if m["nettete_laplacien"] is None)
        r["iou_sous_le_seuil_dont_masque_d_avant_ecarte_par_un_autre_seuil"] = sum(1 for m in ms
            if m["masque_d_avant"] == "ecarte_par_un_autre_seuil")
        r["iou_sous_le_seuil_dont_masque_d_avant_aussi_sous_le_seuil"] = sum(1 for m in ms if m["masque_d_avant"] == "aussi_sous_le_seuil")
        r["part_passee"] = len(passes) / len(ms)
        if "piste" in cles:                                    # décision « jeune » : un résultat par piste
            r["piste_jeune"] = "oui" if ms[0]["echecs"]["jeune"] else "non"
        for e in ECHECS:                                       # sévérité de chaque seuil, indépendante de l'ordre
            r[f"echec_{e}_au_total"] = sum(1 for m in ms if m["echecs"][e])
            r[f"echec_{e}_a_lui_seul"] = sum(1 for m in ms if m["echecs"][e] and sum(m["echecs"].values()) == 1)
        rows.append(r)
    ordre = {v: i for i, v in enumerate(dict.fromkeys(r["video"] for r in rows))}   # vidéos dans l'ordre de lecture
    return sorted(rows, key=lambda r: (ordre[r["video"]], r.get("piste", 0)))   # puis pistes, sans mélanger les vidéos


def ecrire(fichier, rows, colonnes=None):
    """Écrit des lignes dans un CSV, décimaux à 4 chiffres.

    Args:
        fichier (str): CSV à écrire.
        rows (list[dict]): lignes.
        colonnes (list[str] | None): colonnes ; None = clés de la première ligne.

    Returns:
        None.
    """
    cols = colonnes or list(dict.fromkeys(k for r in rows for k in r))
    with open(fichier, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if x is None else round(x, 4) if isinstance(x, float) else x) for k, x in r.items()})

 
            
def principal(argv=None):
    """Applique les seuils absolus et écrit masques_apres_seuils_absolus.csv et les comptes dans un dossier neuf.

    Args:
        argv (list[str] | None): options (voir --help) ; None = ligne de commande.

    Returns:
        list[dict]: les masques, avec leur raison.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("videos", nargs="+", help="noms (ou <date>_<nom>) des vidéos validées (dossiers FLAIR)")
    ap.add_argument("--sortie", required=True, help="dossier à créer (jamais écrasé)")
    ap.add_argument("--iou-min", type=float, default=IOU_MIN,
                    help=f"IoU minimal avec l'image d'avant (défaut {IOU_MIN} ; strictement en dessous = écarté)")
    ap.add_argument("flairs", nargs="+", help="dossiers <date>_<nom>_1_flair_output")
    """ap.add_argument("--racine-infos",
                    help="(tests) dossier contenant <vidéo>_infos_masques.csv et <vidéo>_masques/ à la place des "
                    "dossiers FLAIR")"""
    a = ap.parse_args(argv)
    if os.path.exists(a.sortie):
        sys.exit(f"STOP : {a.sortie} existe déjà (rien n'est écrasé).")
    sys.path.insert(0, os.path.join(ICI, "..", "..", "config"))
    import chemins
    masques = []
    for flair in a.flairs:
        v = ident_de(flair)
        infos = lire_infos(flair)
        petits = pistes_petites(lire_pistes(dossier_des_masques(flair)))
        masques += trier(v, lire_formes(flair, infos), infos, a.iou_min, petits) 
    """for v in a.videos:
        v = v if a.racine_infos else nom_complet(v)                 # la clé de la vidéo : <date>_<nom>
        infos = lire_infos(v, a.racine_infos)
        petits = pistes_petites(lire_pistes(dossier_des_masques(v, a.racine_infos)))
        masques += trier(v, lire_formes(v, infos, a.racine_infos), infos, a.iou_min, petits)"""
    par_video, par_piste = compter(masques, ["video"]), compter(masques, ["video", "piste"])
    os.makedirs(a.sortie)
    cols_passent = ["video", "piste", "image", "temps_s", "sens_fiable", "contact_bord_pct",
        "reflets_pct", "nettete_laplacien", "iou_avec_image_precedente", "longueur_px"]
    ecrire(os.path.join(a.sortie, "masques_apres_seuils_absolus.csv"), [m for m in masques if m["raison"] == "passe"],
           cols_passent)
    ecrire(os.path.join(a.sortie, "tous_les_masques_avec_raison.csv"), masques,
           cols_passent[:4] + ["raison", "masque_d_avant"] + cols_passent[4:])
    ecrire(os.path.join(a.sortie, "bilan_par_video.csv"), par_video)
    ecrire(os.path.join(a.sortie, "bilan_par_piste.csv"), par_piste)
    json.dump({"version": 6,
               "regle": "seuils absolus un morceau, recouvrement <= 5 %, sens de la tete fiable, "
                   "animal non coupe par le bord (> 2 % du contour), tout sur le masque entier en 1920, IoU avec l'image d'avant >= iou_min, "
                   "premiere image de la piste retiree, piste petite ecartee (longueur mediane < seuil_petit fois celle de la plus grande piste de la video)",
               "ordre_du_decompte": ECHECS, "iou_min": a.iou_min, "seuil_petit": SEUIL_PETIT,
               "pistes_jeunes": [f"{b['video']} piste {b['piste']}" for b in par_piste if b["piste_jeune"] == "oui"],
               "date": datetime.datetime.now().isoformat(timespec="seconds"), "videos": a.flairs,
               "empreintes": {f: hashlib.sha256(open(os.path.join(ICI, f), "rb").read()).hexdigest()[:16]
                   for f in ("seuils_absolus_masques.py", "orienter_masques.py", "forme_masques.py") if os.path.exists(os.path.join(ICI, f))}},
              open(os.path.join(a.sortie, "provenance.json"), "w"), indent=2, ensure_ascii=False)
    print(f"IoU minimal : {a.iou_min} ; petit sous {SEUIL_PETIT} fois la plus grande piste ; "
        f"ordre : plusieurs morceaux -> recouvert -> sens de la tête -> bord -> "
          f"IoU -> 1re image -> piste jeune")
    for b in par_video:
        print(f"  {b['video']} : {b['depart']} au départ -> {b['ecartes_plusieurs_morceaux']} plusieurs morceaux, "
              f"{b['ecartes_recouverts']} recouverts, {b['ecartes_sens_non_fiable']} sens non fiable, "
              f"{b['ecartes_coupes_par_le_bord']} coupés par le bord, "
              f"{b['ecartes_iou_sous_le_seuil']} IoU sous le seuil, {b['ecartes_premiere_image_de_la_piste']} 1re image, "
                  f"{b['ecartes_piste_jeune']} piste jeune -> {b['passent']} passent ({100 * b['part_passee']:.0f} %)")
    print(f"total : {sum(b['depart'] for b in par_video)} au départ -> {sum(b['passent'] for b in par_video)} passent "
          f"; écrit : {a.sortie}")
    return masques


if __name__ == "__main__":
    principal()
