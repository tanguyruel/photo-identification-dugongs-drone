"""Rôle   : mesure les 4 critères du score et les reflets sur la zone du dos.
Entrée : les recadrages orientés et leurs masques.
Sortie : <date>_<nom>_mesures_zone.csv, une ligne par image.
Usage  : python mesures_zone.py --recadrages-dossier DOSSIER --sortie DOSSIER [--threads N]

Est-ce que ce script est bien nécessaire ou est-ce qu'on peut le combiner avec un autre ?

Création du dossier <nom_video>_mesures
python3 etapes/2_frame_selection/3_measuring_zone.py 20251111_DJI_0507

A lancer après 2_reframing_oriented.py

A AMELIORER:

"""
import argparse, csv, datetime, hashlib, json, os, sys
import numpy as np
import cv2
# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import forme_masques as S
#sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "config"))
# import chemins

L_REF = 400
ZONE = S.ZONES["mesure"]
SEUIL_SATURE = 240
# rayon du halo autour des pixels saturés, en px à L_REF = 400 px de corps (noyau carré de côté 2 r + 1 ; 2 = noyau 5x5)
RAYON_HALO = 2
# aplatissement de l'éclairage : sigma = 5 % de la longueur (comme le notebook SIFT de référence, version 2)
PART_FOND = 0.05
ZONE_MIN = 500                         # zone ou pixels valides en dessous : mesures impossibles
MESURES = ["reflets_zone_pct", "ln_rouge_sur_vert", "ln_v_laplacien", "contraste_zone", "solidite"]
COLONNES = ["video", "piste", "image", "temps_s"] + MESURES
NAN = float("nan")


def normaliser(bgr, masque):
    """Ramène un recadrage et son masque à une longueur de corps commune (L_REF = 400 px).

    Args:
        bgr (np.ndarray): recadrage BGR.
        masque (np.ndarray): masque du corps.

    Returns:
        tuple: (recadrage redimensionné, masque booléen).
    """
    # l'animal est à l'horizontale : sa longueur est la largeur du masque
    cols = np.nonzero(masque.any(axis=0))[0]
    L = int(cols.max() - cols.min() + 1)
    # tous les animaux sont ramenés à la même longueur, pour être comparables
    s = L_REF / float(L)
    b = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    m = cv2.resize(masque.astype(np.float32), (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA) > 0.5
    return b, m


def aplatir(f, m):
    """Retire l'éclairage lent de l'image, dans le masque.

    Args:
        f (np.ndarray): image en niveaux de gris (float32).
        m (np.ndarray): masque booléen.

    Returns:
        np.ndarray: f moins son fond (flou gaussien masqué, sigma = PART_FOND x L_REF), nul hors du masque.
    """
    # le fond = la lumière moyenne autour de chaque pixel, calculée sur l'animal seul
    mm, sig = m.astype(np.float32), PART_FOND * L_REF
    fond = cv2.GaussianBlur(f * mm, (0, 0), sig) / (cv2.GaussianBlur(mm, (0, 0), sig) + 1e-6)
    # on la retire : il reste les détails de la peau
    return (f - fond) * mm


def mesurer_zone(bgr, masque):
    """Mesure un recadrage : les 4 critères du score et les reflets.

    Args:
        bgr (np.ndarray): recadrage BGR.
        masque (np.ndarray): masque du corps.

    Returns:
        dict: une valeur par colonne de MESURES ; nan si la zone du dos est trop petite.
    """
    b, m = normaliser(bgr, masque)
    f = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # la zone du dos : sans les deux bouts ni les bords
    zone = S.zone_de_mesure(m, **ZONE)
    # les pixels presque blancs (reflets) et leur halo ne servent pas aux mesures
    sature = cv2.dilate((f >= SEUIL_SATURE).astype(np.uint8), np.ones((2 * RAYON_HALO + 1,) * 2, np.uint8)) > 0
    valide = zone & ~sature
    # une mesure impossible reste vide
    o = dict.fromkeys(MESURES, NAN)
    # solidité : à quel point la silhouette est pleine, nageoires retirées
    o["solidite"] = S.forme_sans_nageoires(S.masque_commun(masque))
    if int(zone.sum()) < ZONE_MIN:
        return o
    # reflets : part de la zone presque blanche
    o["reflets_zone_pct"] = 100.0 * float((f[zone] >= SEUIL_SATURE).mean())
    if int(valide.sum()) < ZONE_MIN:
        return o
    # netteté : variance du laplacien, sur l'image à l'éclairage aplati
    plat = aplatir(f, m)
    p1, p998 = np.percentile(plat[m], [1, 99.8])
    B = (np.clip((plat - p1) / (p998 - p1 + 1e-6), 0, 1) * 255).astype(np.uint8)
    lap_b = cv2.Laplacian(B, cv2.CV_64F)[cv2.erode(valide.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0]
    o["ln_v_laplacien"] = float(np.log(lap_b.var())) if lap_b.size and lap_b.var() > 0 else NAN
    # profondeur : rouge sur vert (l'eau absorbe vite le rouge)
    r, g = b[:, :, 2].astype(np.float32)[valide].mean(), b[:, :, 1].astype(np.float32)[valide].mean()
    o["ln_rouge_sur_vert"] = float(np.log(max(r, 1e-6) / max(g, 1e-6)))
    # contraste : écart entre pixels clairs et sombres, rapporté à la luminosité
    q25, q75 = np.percentile(plat[valide], [25, 75])
    o["contraste_zone"] = float(q75 - q25) / float(f[valide].mean())
    return o


"""def principal(argv=None):
    '''Mesure tous les recadrages d'un dossier et écrit mesures_zone.csv dans un dossier neuf.

    Args:
        argv (list[str] | None): options (voir --help) ; None = ligne de commande.

    Returns:
        None.
    '''
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--recadrages-dossier", required=True)
    ap.add_argument("--sortie", required=True, help="dossier à créer (jamais écrasé)")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    cv2.setNumThreads(max(1, a.threads))
    # la liste des recadrages à mesurer
    chemin = chemins.fichier(a.recadrages_dossier, "recadrages_orientes.csv")
    if not os.path.exists(chemin):
        sys.exit(f"STOP : {chemin} introuvable.")
    if os.path.exists(a.sortie):
        sys.exit(f"STOP : {a.sortie} existe déjà (rien n'est écrasé).")
    with open(chemin, newline="", encoding="utf-8") as f:
        lignes = {(l["video"], int(l["piste"]), int(l["image"])): l for l in csv.DictReader(f)}
    os.makedirs(a.sortie)
    t0, ecrites = datetime.datetime.now(), 0
    with open(chemins.fichier(a.sortie, "mesures_zone.csv"), "w", newline="", encoding="utf-8") as sortie:
        w = csv.DictWriter(sortie, COLONNES)
        w.writeheader()
        for cle in sorted(lignes):                    # par vidéo, puis piste, puis numéro d'image
            l = lignes[cle]
            img = cv2.imread(os.path.join(a.recadrages_dossier, l["fichier_recadrage"]), cv2.IMREAD_UNCHANGED)
            try:
                masque = np.load(os.path.join(a.recadrages_dossier, l["fichier_masque"]))
            except OSError:
                masque = None
            # fichier abîmé : on le signale et on continue
            if img is None or masque is None or img.shape[:2] != masque.shape or not masque.any():
                print(f"  non mesuré (fichier illisible ou masque vide) : {cle}", flush=True)
                continue
            bgr = img[:, :, :3] if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            m = mesurer_zone(bgr, masque > 0)
            w.writerow({**dict(video=cle[0], piste=cle[1], image=cle[2], temps_s=l["temps_s"]),
                        **{k: ("" if isinstance(v, float) and np.isnan(v) else (round(v, 5) if isinstance(v, float) else v)) for k,
                           v in m.items()}})
            ecrites += 1
            if ecrites % 100 == 0:
                print(f"  {ecrites} masques mesurés ({(datetime.datetime.now() - t0).seconds} s)", flush=True)
    with open(chemins.fichier(a.sortie, "parametres.json"), "w", encoding="utf-8") as f:
        json.dump({"L_REF": L_REF, "zone": ZONE, "rayon_halo": RAYON_HALO, "SEUIL_SATURE": SEUIL_SATURE,
                   "ZONE_MIN": ZONE_MIN, "lignes_ecrites": ecrites, "recadrages_dossier": a.recadrages_dossier,
                   "date": datetime.datetime.now().isoformat(timespec="seconds"), "duree_s": (datetime.datetime.now() - t0).seconds,
                   "empreinte_programme": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]},
                       f, indent=2, ensure_ascii=False)
    print(f"total : {ecrites} masques mesurés ; écrit : {a.sortie}")"""

    
    
# =============
# Meure zone
# =============

ROOT = "/marbec-data/megafauna-deep/indonesia"
DATA = os.path.join(ROOT, "Data/MAN") # A renommer en DATA un de ces jours
OUTPUT = os.path.join(ROOT, "photoID/SANGIHE") # A modifier pour être généralisable

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("video", help="<date>_<nom> de vidéos passées par FLAIR et 1_masks_thresholding")
#ap.add_argument("--recadrages-dossier", required=True)
#ap.add_argument("--sortie", required=True, help="dossier à créer (jamais écrasé)")
ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()

cv2.setNumThreads(max(1, a.threads))

VIDEO = a.video
REFRAMED_DIR = os.path.join(OUTPUT, VIDEO, f"{VIDEO}_2_frame_selection", f"{VIDEO}_recadrages")
REFRAMED_CSV = os.path.join(REFRAMED_DIR, "recadrages_orientes.csv")
if not os.path.exists(REFRAMED_CSV): # a.masques_csv
    sys.exit(f"STOP : {REFRAMED_CSV} introuvable.") # a.masques_csv
# on n'écrase jamais un résultat

MEASURE_DIR = os.path.join(OUTPUT, VIDEO, f"{VIDEO}_2_frame_selection", f"{VIDEO}_mesures")
#if os.path.exists(MEASURE_DIR): # a.sortie
    #sys.exit(f"STOP : {MEASURE_DIR} existe déjà (rien n'est écrasé).") # a.sortie


with open(REFRAMED_CSV, newline="", encoding="utf-8") as f:
    lignes = {(l["video"], int(l["piste"]), int(l["image"])): l for l in csv.DictReader(f)}
os.makedirs(MEASURE_DIR, exist_ok=True)

with open(os.path.join(OUTPUT, VIDEO, f"{VIDEO}_1_flair_output", f"{VIDEO}_temps.json"), encoding="utf-8") as f:
    reglages_temps = json.load(f)

t0, ecrites = datetime.datetime.now(), 0

with open(os.path.join(MEASURE_DIR, "mesures_zone.csv"), "w", newline="", encoding="utf-8") as sortie:
    w = csv.DictWriter(sortie, COLONNES)
    w.writeheader()
    for cle in sorted(lignes):                    # par vidéo, puis piste, puis numéro d'image
        l = lignes[cle]
        img = cv2.imread(os.path.join(REFRAMED_DIR, l["image_file"]), cv2.IMREAD_UNCHANGED) # f"{VIDEO}_recadrages"
        try:
            masque = np.load(os.path.join(REFRAMED_DIR, l["mask_file"])) # f"{VIDEO}_masques"
        except OSError:
            masque = None
        # fichier abîmé : on le signale et on continue
        if img is None or masque is None or img.shape[:2] != masque.shape or not masque.any():
            print(f"  non mesuré (fichier illisible ou masque vide) : {cle}", flush=True)
            continue
        bgr = img[:, :, :3] if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        m = mesurer_zone(bgr, masque > 0)
        
        # pour pallier à la colonne vide
        temps_s = l["temps_s"]
        if temps_s == "":
            image = cle[2]      # numéro d'image
            temps_s = round((reglages_temps["debut_s"] + image / reglages_temps["images_par_seconde"]) * 10) / 10
            
        w.writerow({**dict(video=cle[0], piste=cle[1], image=cle[2], temps_s=temps_s), # temps_s=l["temps_s"]
                    **{k: ("" if isinstance(v, float) and np.isnan(v) else (round(v, 5) if isinstance(v, float) else v)) for k,
                       v in m.items()}})
        ecrites += 1
        if ecrites % 100 == 0:
            print(f"  {ecrites} masques mesurés ({(datetime.datetime.now() - t0).seconds} s)", flush=True)
with open(os.path.join(MEASURE_DIR, "parametres.json"), "w", encoding="utf-8") as f:
    json.dump({"L_REF": L_REF, "zone": ZONE, "rayon_halo": RAYON_HALO, "SEUIL_SATURE": SEUIL_SATURE,
               "ZONE_MIN": ZONE_MIN, "lignes_ecrites": ecrites, "recadrages_dossier": REFRAMED_DIR,
               "date": datetime.datetime.now().isoformat(timespec="seconds"), "duree_s": (datetime.datetime.now() - t0).seconds,
               "empreinte_programme": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]},
                   f, indent=2, ensure_ascii=False)
print(f"total : {ecrites} masques mesurés ; écrit : {MEASURE_DIR}")
    

"""if __name__ == "__main__":
    principal()"""
