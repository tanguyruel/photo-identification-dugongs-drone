#!/usr/bin/env python3
"""Rôle   : écarte les images à reflets, note les autres et garde le top 10 % de chaque piste.
Entrée : <date>_<nom>_mesures_zone.csv.
Sortie : <date>_<nom>_scores_simples.csv, _top10_par_piste.csv, _parametres.json.
Usage  : python score_simple.py --mesures-dossier DOSSIER --sortie DOSSIER --reflets-max 8

A lancer après 3_measuring_zone.py

ERREUR A TRAITER
Traceback (most recent call last):
  File "/marbec-data/megafauna-deep/indonesia/photoID/photo-ID_dugongs_drone/etapes/2_frame_selection/4_score_computation.py", line 302, in <module>
    ecrire(fichier(SCORE_DIR, "scores_simples.csv"), lignes) # a.sortie
           ^^^^^^^
NameError: name 'fichier' is not defined

A AMELIORER:

"""
import argparse, csv, datetime, glob, hashlib, json, math, os, sys
import numpy as np

# ICI = os.path.dirname(os.path.abspath(__file__))
#sys.path.insert(0, ICI)
#sys.path.insert(0, os.path.join(ICI, "..", "..", "config"))
#from chemins import fichier

PART, MINIMUM = 0.10, 40
# les 4 critères, à poids égaux : (nom affiché, colonne de mesures_zone.csv, signe : +1 = plus grand est meilleur)
CRITERES = [("profondeur", "ln_rouge_sur_vert", +1),
            ("netteté", "ln_v_laplacien", +1),
            ("solidité", "solidite", +1),
            ("contraste de la zone", "contraste_zone", -1)]
COLONNES_MESURES = sorted({c[1] for c in CRITERES} | {"video", "piste", "image", "temps_s"})
PLAFOND_Z = 3.0
REFLETS_MAX = 8

def lire_mesures(dossier):
    """Lit le fichier <date>_<nom>_mesures_zone.csv d'un dossier (ou de ses sous-dossiers).

    Args:
        dossier (str): dossier de sortie de mesures_zone.py.

    Returns:
        dict: {(vidéo, piste): images valides (sortie de preparer)}.
    """
    # un seul tableau de mesures, ou un par sous-dossier
    chemins = sorted(glob.glob(os.path.join(glob.escape(dossier), "*mesures_zone.csv"))) or \
        sorted(glob.glob(os.path.join(glob.escape(dossier), "*", "*mesures_zone.csv")))
    if not chemins:
        sys.exit(f"STOP : aucun fichier *mesures_zone.csv dans {dossier}.")
    brut = {}
    for chemin in chemins:
        with open(chemin, newline="", encoding="utf-8") as f:
            lecteur = csv.DictReader(f)
            manque = [c for c in COLONNES_MESURES if c not in lecteur.fieldnames]
            if manque:
                sys.exit(f"STOP : colonnes absentes de {chemin} : {manque}")
            for l in lecteur:
                if not l.get("ecarte"):          # colonne des anciennes mesures : images alors écartées sur le masque
                    brut.setdefault((l["video"], int(l["piste"])), []).append(l)
    return {cle: preparer(ls) for cle, ls in sorted(brut.items())}


def preparer(lignes):
    """Met les lignes d'une piste en tableaux, sans les images dont un critère manque ni les doublons.

    Args:
        lignes (list[dict]): lignes de mesures_zone.csv d'une piste.

    Returns:
        dict: image, temps, brut ({critère: valeurs}), reflets (% de pixels saturés, nan si absent).
    """
    vus, ls = set(), []
    # chaque image une seule fois
    for l in lignes:
        if l["image"] not in vus:
            vus.add(l["image"])
            ls.append(l)

    def nombre(l, c):
        """Lit une valeur décimale dans une ligne.

        Args:
            l (dict): ligne.
            c (str): colonne.

        Returns:
            float: la valeur, ou nan si elle est vide ou absente.
        """
        try:
            return float(l[c])
        except ValueError:
            return np.nan
    brut = {c: np.array([nombre(l, c) for l in ls]) for _, c, _ in CRITERES}
    # on ne note que les images dont les 4 mesures existent
    ok = np.all([np.isfinite(v) for v in brut.values()], axis=0) if ls else np.zeros(0, bool)
    # % de pixels saturés de la zone, gardé tel quel (nan si colonne absente ou vide) pour le filtre de score_simple.py
    # --reflets-max ; aucun autre programme ne s'en sert
    reflets = np.array([float(l["reflets_zone_pct"]) if l.get("reflets_zone_pct", "") not in ("", None) else np.nan for l in ls])
    return {"image": np.array([int(l["image"]) for l in ls], int)[ok],
            "temps": np.array([float(l["temps_s"]) for l in ls])[ok],
            "brut": {c: v[ok] for c, v in brut.items()}, "reflets": reflets[ok]}


def z_oriente(piste):
    """Calcule les z des critères dans une piste.

    Args:
        piste (dict): sortie de preparer (ou de garder_sous_reflets).

    Returns:
        np.ndarray: matrice images x critères des z, plafonnés à ±3, signés pour que plus grand = meilleur.
    """
    n = len(piste["image"])
    Z = np.zeros((n, len(CRITERES)))
    # note = écart à la moyenne de la piste, en écarts-types, limité à ±3 ; plus elle est haute, mieux c'est
    for j, (_, col, signe) in enumerate(CRITERES):
        x = piste["brut"][col]
        sd = x.std() if n else 0.0
        Z[:, j] = signe * (np.zeros(n) if sd < 1e-12 else np.clip((x - x.mean()) / sd, -PLAFOND_Z, PLAFOND_Z))
    return Z


def rangs(score, images):
    """Range les images par score.

    Args:
        score (np.ndarray): score de chaque image.
        images (np.ndarray): numéro de chaque image (départage les égalités : la plus petite d'abord).

    Returns:
        np.ndarray: rang de chaque image (1 = meilleur score).
    """
    # le meilleur score d'abord ; à égalité, la première image
    ordre = np.lexsort((images, -score))
    r = np.empty(len(score), int)
    r[ordre] = np.arange(1, len(score) + 1)
    return r


def taille_top(n, part=PART, minimum=MINIMUM):
    """Donne la taille du top d'une piste.

    Args:
        n (int): nombre d'images notées.
        part (float): part gardée (défaut PART = 10 %).
        minimum (int): taille minimale (défaut MINIMUM = 40).

    Returns:
        int: part x n arrondi au-dessus, au moins minimum, au plus n.
    """
    return min(n, max(int(math.ceil(part * n - 1e-9)), minimum))


def garder_sous_reflets(p, reflets_max, cle=""):
    """Applique le filtre des reflets de la zone du dos à une piste.

    Args:
        p (dict): sortie de preparer.
        reflets_max (float): seuil en % (strict).
        cle: nom de la piste, pour le message d'erreur.

    Returns:
        dict: même forme que p, images gardées seulement ; arrêt si une valeur de reflets manque.
    """
    if np.isnan(p["reflets"]).any():
        sys.exit("STOP : reflets_zone_pct absent ou vide dans mesures_zone.csv (piste %s) : le filtre des reflets est "
                 "impossible (rien n'est deviné)." % (cle,))
    ok = p["reflets"] < reflets_max
    return {"image": p["image"][ok], "temps": p["temps"][ok], "brut": {c: v[ok] for c, v in p["brut"].items()},
            "reflets": p["reflets"][ok]}


def noter(pistes, part=PART, minimum=MINIMUM, reflets_max=None):
    """Calcule le score de chaque image, son rang dans la piste, et le top.

    Args:
        pistes (dict): {(vidéo, piste): sortie de preparer}.
        part (float): part du top (défaut 10 %).
        minimum (int): taille minimale du top (défaut 40).
        reflets_max (float | None): seuil de reflets appliqué avant les z ; None = pas de filtre.

    Returns:
        list[dict]: une ligne par image notée (z de chaque critère, score, rang, dans_le_top oui / non).
    """
    lignes = []
    for (video, piste), p in sorted(pistes.items()):
        # 1. le seuil des reflets, avant de comparer les images entre elles
        if reflets_max is not None:
            p = garder_sous_reflets(p, reflets_max, "%s p%s" % (video, piste))
        if not len(p["image"]):
            continue
        # 2. les 4 notes, calculées à l'intérieur de la piste
        Z = z_oriente(p)
        # 3. le score est leur somme
        score = Z.sum(axis=1)
        rang = rangs(score, p["image"])
        # 4. la taille du top : 10 % de la piste, au moins 40 images
        k = taille_top(len(score), part, minimum)
        for i in np.argsort(rang):
            lignes.append({"video": video, "piste": piste, "image": int(p["image"][i]), "temps_s": float(p["temps"][i]),
                           **{"z_" + c.replace(" ", "_").replace("é", "e"): round(float(Z[i, j]), 4) for j,
                              (c, _, _) in enumerate(CRITERES)},
                           "score": round(float(score[i]), 4), "rang": int(rang[i]),
                           "dans_le_top": "oui" if rang[i] <= k else "non"})
    return lignes


def ecrire(chemin, lignes):
    """Écrit des lignes dans un CSV.

    Args:
        chemin (str): CSV à écrire.
        lignes (list[dict]): lignes.

    Returns:
        None.
    """
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)


"""def principal(argv=None):
    '''Calcule le score et le top, et écrit scores_simples.csv et top10_par_piste.csv dans un dossier neuf.

    Args:
        argv (list[str] | None): options (voir --help) ; None = ligne de commande.

    Returns:
        None.
    '''
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mesures-dossier", required=True)
    ap.add_argument("--sortie", required=True, help="dossier à créer (jamais écrasé)")
    ap.add_argument("--part", type=float, default=PART)
    ap.add_argument("--minimum", type=int, default=MINIMUM)
    ap.add_argument("--reflets-max", type=float, default=None,
                    help="seuil absolu : garder les images dont reflets_zone_pct < ce nombre (%%), avant les z "
                    "(méthode courante : 8) ; défaut = pas de filtre")
    a = ap.parse_args(argv)
    if os.path.exists(a.sortie):
        sys.exit(f"STOP : {a.sortie} existe déjà (rien n'est écrasé).")
    # lire les mesures, noter, puis écrire
    pistes = lire_mesures(a.mesures_dossier)
    lignes = noter(pistes, a.part, a.minimum, a.reflets_max)
    if not lignes:
        sys.exit("STOP : aucune image notée.")
    os.makedirs(a.sortie)
    ecrire(fichier(a.sortie, "scores_simples.csv"), lignes)
    ecrire(fichier(a.sortie, "top10_par_piste.csv"), [l for l in lignes if l["dans_le_top"] == "oui"])
    # images valides AVANT le filtre des reflets
    valides = {f"{v} p{p}": len(pistes[(v, p)]["image"]) for v, p in sorted(pistes)}
    par_piste = {k: 0 for k in valides}
    for l in lignes:
        par_piste[f"{l['video']} p{l['piste']}"] += 1
    ecartees_reflets = {k: valides[k] - par_piste[k] for k in valides} if a.reflets_max is not None else {}
    with open(fichier(a.sortie, "parametres.json"), "w", encoding="utf-8") as f:
        json.dump({"criteres": [c[0] for c in CRITERES], "poids": "égaux", "plafond_z": PLAFOND_Z, "part": a.part, "minimum": a.minimum,
                   "mesures_dossier": a.mesures_dossier,
                   "reflets_max_pct": a.reflets_max, "frames_ecartees_par_les_reflets": ecartees_reflets,
                   "frames_notees_par_piste": par_piste, "date": datetime.datetime.now().isoformat(timespec="seconds"),
                   "empreinte_programme": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]},
                       f, indent=2, ensure_ascii=False)
    for cle, n in par_piste.items():
        reste = f", {ecartees_reflets[cle]} écartées par les reflets sur {valides[cle]}" if a.reflets_max is not None else ""
        print(f"{cle} : {n} images notées, top = {taille_top(n, a.part, a.minimum)}{reste}"
            + (" (AUCUNE image ne passe le filtre des reflets)" if n == 0 else ""))
    print("écrit :", a.sortie)"""

    
# ===========
# Calcul du score
# ===========

ROOT = "/marbec-data/megafauna-deep/indonesia"
#DATA = os.path.join(ROOT, "Data/MAN") # A renommer en DATA un de ces jours
OUTPUT = os.path.join(ROOT, "photoID/SANGIHE") # A modifier pour être généralisable


ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("video", help="<date>_<nom> de vidéos passées par FLAIR et 1_masks_thresholding")
#ap.add_argument("--mesures-dossier", required=True)
#ap.add_argument("--sortie", required=True, help="dossier à créer (jamais écrasé)")
ap.add_argument("--part", type=float, default=PART)
ap.add_argument("--minimum", type=int, default=MINIMUM)
ap.add_argument("--reflets-max", type=float, default=REFLETS_MAX,
                help="seuil absolu : garder les images dont reflets_zone_pct < ce nombre (%%), avant les z "
                "(méthode courante : 8)")
a = ap.parse_args()

VIDEO = a.video
MEASURE_DIR = os.path.join(OUTPUT, VIDEO, f"{VIDEO}_2_frame_selection", f"{VIDEO}_mesures")
#MEASURE_CSV = os.path.join(MEASURE_DIR, "mesures_zone.csv")

SCORE_DIR = os.path.join(OUTPUT, VIDEO, f"{VIDEO}_2_frame_selection", f"{VIDEO}_score")
#if os.path.exists(a.sortie):
#    sys.exit(f"STOP : {a.sortie} existe déjà (rien n'est écrasé).")
    
# lire les mesures, noter, puis écrire
pistes = lire_mesures(MEASURE_DIR) # a.mesures_dossier
lignes = noter(pistes, a.part, a.minimum, a.reflets_max)
if not lignes:
    sys.exit("STOP : aucune image notée.")
    
    
os.makedirs(SCORE_DIR, exist_ok=True) # a.sortie
#ecrire(fichier(SCORE_DIR, "scores_simples.csv"), lignes) # a.sortie
#ecrire(fichier(SCORE_DIR, "top10_par_piste.csv"), [l for l in lignes if l["dans_le_top"] == "oui"]) # a.sortie
ecrire(os.path.join(SCORE_DIR, "scores_simples.csv"), lignes)
ecrire(os.path.join(SCORE_DIR, "top10_par_piste.csv"), [l for l in lignes if l["dans_le_top"] == "oui"])

# images valides AVANT le filtre des reflets
valides = {f"{v} p{p}": len(pistes[(v, p)]["image"]) for v, p in sorted(pistes)}
par_piste = {k: 0 for k in valides}
for l in lignes:
    par_piste[f"{l['video']} p{l['piste']}"] += 1
ecartees_reflets = {k: valides[k] - par_piste[k] for k in valides} if a.reflets_max is not None else {}
with open(os.path.join(SCORE_DIR, "parametres.json"), "w", encoding="utf-8") as f:
    json.dump({"criteres": [c[0] for c in CRITERES], "poids": "égaux", "plafond_z": PLAFOND_Z, "part": a.part, "minimum": a.minimum,
               "mesures_dossier": MEASURE_DIR, #a.mesures_dossier,
               "reflets_max_pct": a.reflets_max, "frames_ecartees_par_les_reflets": ecartees_reflets,
               "frames_notees_par_piste": par_piste, "date": datetime.datetime.now().isoformat(timespec="seconds"),
               "empreinte_programme": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]},
                   f, indent=2, ensure_ascii=False)
for cle, n in par_piste.items():
    reste = f", {ecartees_reflets[cle]} écartées par les reflets sur {valides[cle]}" if a.reflets_max is not None else ""
    print(f"{cle} : {n} images notées, top = {taille_top(n, a.part, a.minimum)}{reste}"
        + (" (AUCUNE image ne passe le filtre des reflets)" if n == 0 else ""))
print("écrit :", SCORE_DIR) #  a.sortie



"""if __name__ == "__main__":
    principal()"""
