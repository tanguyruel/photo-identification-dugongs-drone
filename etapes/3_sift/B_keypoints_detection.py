"""Rôle   : compare par SIFT toutes les images d'une même piste, dans les deux sens.
Entrée : la liste du top et les recadrages.
Sortie : <date>_<nom>_paires.npz, _images.csv, _qualite_par_image.csv, _planches/, _resume.md, _parametres.json.
Usage  : python points_cles_dans_la_piste.py --scores-csv CSV --recadrages-dossier D --sortie D

Remplace points_cles_dans la piste.py

A AMELIORER:
Déclarer les variables au début

"""
import argparse, csv, datetime, hashlib, itertools, json, multiprocessing, os, sys, time
import numpy as np
import cv2

#ICI = os.path.dirname(os.path.abspath(__file__))
#sys.path.insert(0, ICI)
import fonctions_sift as ST
#sys.path.insert(0, os.path.join(ICI, "..", "..", "config"))
#import chemins

ECARTS = (1.0, 5.0)     # écart de temps minimal (s) entre deux frames partenaires


#def construire(a):
def construire(video, sift_dir, scores_csv):
    """Rassemble les images notées qui ont un recadrage.

    Args:
        a (argparse.Namespace): options (scores_csv, recadrages_dossier).

    Returns:
        tuple: (images (dicts video, piste, image, temps_s, fichier, masque), rangées piste par piste ; {piste: images
            sans recadrage}).
    """
    # le recadrage et le masque de chaque image, retrouvés par vidéo, piste et numéro
    rec = {(l["video"], str(int(float(l["piste"]))), int(float(l["image"]))): l
        # for l in ST.lire_csv(chemins.fichier(a.recadrages_dossier, "recadrages_orientes.csv"))}
        for l in ST.lire_csv(os.path.join(sift_dir, f"{video}_recadrages_orientes.csv"))}
    # les images à comparer, rangées piste par piste
    notees = {}
    for l in ST.lire_csv(scores_csv): #a.scores_csv
        notees.setdefault(ST.cle(l["video"], l["piste"]), set()).add((int(float(l["image"])), float(l["temps_s"])))
    images, sans = [], {}
    for k in sorted(notees):
        for image, temps in sorted(notees[k]):
            r = rec.get((k[0], k[1], image))
            # pas de recadrage pour cette image : on la compte et on passe
            if r is None:
                sans[k] = sans.get(k, 0) + 1
                continue
            images.append(dict(video=k[0], piste=k[1], image=image, temps_s=temps,
                               #fichier=os.path.join(a.recadrages_dossier, r["fichier_recadrage"]),
                               #masque=os.path.join(a.recadrages_dossier, r["fichier_masque"])))
                               fichier=os.path.join(sift_dir, r["image_file"]),
                               masque=os.path.join(sift_dir, r["mask_file"])))
    return images, sans


def paires(images):
    """Liste toutes les paires d'images d'une même piste.

    Args:
        images (list[dict]): images rangées piste par piste.

    Returns:
        tuple[np.ndarray, np.ndarray]: (I, J), indices des paires i < j.
    """
    I, J = [np.zeros(0, int)], [np.zeros(0, int)]
    # les images sont déjà triées : on avance une piste à la fois
    for _, grp in itertools.groupby(range(len(images)), key=lambda n: (images[n]["video"], images[n]["piste"])):
        idx = np.array(list(grp))
        # chaque paire une seule fois (A avec B, pas B avec A)
        x, y = np.triu_indices(len(idx), 1)
        I.append(idx[x]), J.append(idx[y])
    return np.concatenate(I), np.concatenate(J)


def _paquet(p):
    """Compare un paquet de paires dans un processus (calcul en parallèle).

    Args:
        p (list): couples (i, j).

    Returns:
        np.ndarray: (n, 4) : inliers et appariements de Lowe de i vers j, puis de j vers i.
    """
    app = cv2.BFMatcher(cv2.NORM_L2)
    sortie = np.zeros((len(p), 4), np.int32)
    for n, (i, j) in enumerate(p):
        # on compare dans les deux sens : le résultat n'est pas forcément le même
        d1, d2 = ST.sens_detail(int(i), int(j), app), ST.sens_detail(int(j), int(i), app)
        sortie[n] = (d1["inliers"], len(d1["src"]), d2["inliers"], len(d2["src"]))
    return sortie


def qualite(images, I, J, res, dt):
    """Résume chaque image : avec combien d'autres images de sa piste elle s'apparie bien.

    Args:
        images (list[dict]): images.
        I, J (np.ndarray): indices des paires.
        res (np.ndarray): sortie de _paquet pour toutes les paires.
        dt (np.ndarray): écart de temps de chaque paire (s).

    Returns:
        tuple: (inliers du meilleur sens de chaque paire, {écart minimal: (partenaires, inliers, appariements de Lowe,
            paires > 3)}).
    """
    # pour chaque paire, on retient le meilleur des deux sens
    inl = np.maximum(res[:, 0], res[:, 2])
    low = np.where(res[:, 0] >= res[:, 2], res[:, 1], res[:, 3])
    sortie = {}
    # puis pour chaque image, sur ses partenaires assez éloignés dans le temps : combien, et leurs totaux
    for e in ECARTS:
        m = dt >= e
        n_, s_, l_, p_ = (np.zeros(len(images)) for _ in range(4))
        for idx in (I[m], J[m]):
            np.add.at(n_, idx, 1), np.add.at(s_, idx, inl[m]), np.add.at(l_, idx, low[m]), np.add.at(p_, idx, inl[m] > ST.SEUIL)
        sortie[e] = (n_, s_, l_, p_)
    return inl, sortie


def dessiner(images, i, j, echelle, app, fond=0):
    """Dessine une paire dans son meilleur sens : images côte à côte, points-clés, un trait par inlier.

    Args:
        images (list[dict]): images.
        i, j (int): indices de la paire.
        echelle (float): agrandissement.
        app: cv2.BFMatcher.
        fond (int): gris du vide sous l'image la moins haute (0 noir, 255 blanc).

    Returns:
        tuple: (image dessinée, inliers, appariements de Lowe).
    """
    ij, ji = ST.sens_detail(i, j, app), ST.sens_detail(j, i, app)
    # on dessine le sens qui a le plus d'inliers
    de, vers, d = (i, j, ij) if ij["inliers"] >= ji["inliers"] else (j, i, ji)
    vues = []
    # chaque image : en gris, avec ses points-clés, coupée au plus près de l'animal
    for k in (de, vers):
        im, m = ST.pretraiter(images[k]["fichier"], images[k]["masque"])
        kp, _ = ST.points_sift(im, m)
        ys, xs = np.nonzero(m)
        x0, y0, x1, y1 = max(0, xs.min() - 12), max(0, ys.min() - 12), min(im.shape[1], xs.max() + 12), min(im.shape[0], ys.max() + 12)
        vue = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        for q in kp:
            cv2.circle(vue, (int(q.pt[0]), int(q.pt[1])), 2, (0, 200, 255), 1)
        vues.append((vue[y0:y1, x0:x1], x0, y0))
    # les deux vues côte à côte
    (A, xa, ya), (B, xb, yb) = vues
    haut = max(A.shape[0], B.shape[0])
    A, B = (cv2.copyMakeBorder(c, 0, haut - c.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(fond, fond, fond)) for c in (A, B))
    toile = cv2.resize(np.hstack([A, B]), None, fx=echelle, fy=echelle, interpolation=cv2.INTER_CUBIC)
    # un trait vert par inlier
    for p, q, ok in zip(d["src"], d["dst"], d["ok"]):
        if ok:
            cv2.line(toile, (int((p[0] - xa) * echelle), int((p[1] - ya) * echelle)),
                     (int((q[0] - xb + A.shape[1]) * echelle), int((q[1] - yb) * echelle)), (0, 255, 0), 1, cv2.LINE_AA)
    nom = lambda k: "%s p%s image %d (%.1f s)" % (images[k]["video"], images[k]["piste"], images[k]["image"],
                                                  images[k]["temps_s"])
    # un bandeau en haut dit quelles images on regarde
    bandeau = np.full((34, toile.shape[1], 3), 30, np.uint8)
    cv2.putText(bandeau,
                "A = %s   B = %s   |   %d inliers (traits verts) sur %d appariements de Lowe" % (nom(de), nom(vers), d["inliers"], len(d["ok"])),
                (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bandeau, toile]), d["inliers"], len(d["ok"])


def planches(images, I, J, inl, dt, a, sortie):
    """Fait une planche par piste avec ses meilleures paires, pour vérifier à l'œil.

    Args:
        images (list[dict]): images.
        I, J (np.ndarray): indices des paires.
        inl (np.ndarray): inliers de chaque paire.
        dt (np.ndarray): écart de temps de chaque paire (s).
        a (argparse.Namespace): options (nb_paires, ecart_planche, echelle).
        sortie (str): dossier de sortie.

    Returns:
        dict: {piste: [(i, j, inliers)]} des paires dessinées ; écrit <planches>/<piste>.png.
    """
    os.makedirs(os.path.join(sortie, "planches")) #chemins.fichiers
    app = cv2.BFMatcher(cv2.NORM_L2)
    vid = np.array([im["video"] + "_p" + im["piste"] for im in images])
    choisies = {}
    for k in sorted(set(vid)):
        # les paires de cette piste, assez éloignées dans le temps
        m = np.nonzero((vid[I] == k) & (dt >= a.ecart_planche))[0]
        if not len(m):
            continue
        # celles qui ont le plus d'inliers
        haut = m[np.argsort(-inl[m], kind="stable")[:a.nb_paires]]
        figs = [dessiner(images, int(I[p]), int(J[p]), a.echelle, app) for p in haut]
        largeur = max(f[0].shape[1] for f in figs)
        #cv2.imwrite(os.path.join(chemins.fichier(sortie, "planches"), k + ".png"),
        cv2.imwrite(os.path.join(sortie, "planches", k + ".png"),
                    np.vstack([cv2.copyMakeBorder(f[0], 0, 6, 0, largeur - f[0].shape[1], cv2.BORDER_CONSTANT) for f in figs]))
        choisies[k] = [(int(I[p]), int(J[p]), f[1]) for p, f in zip(haut, figs)]
    return choisies


"""def main(argv=None):
    '''Lance SIFT dans chaque piste et écrit les sorties dans un dossier neuf.

    Args:
        argv (list[str] | None): options (voir --help) ; None = ligne de commande.

    Returns:
        None.
    '''
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-csv", required=True)
    ap.add_argument("--recadrages-dossier", required=True)
    ap.add_argument("--sortie", required=True)
    ap.add_argument("--points", type=int, default=ST.POINTS,
                    help="points-clés les plus contrastés gardés par image (défaut 100)")
    ap.add_argument("--taille-max", type=float, default=None,
                    help="taille maximale (px) des points-clés ; défaut : fonctions_sift.REGLAGES")
    ap.add_argument("--nb-paires", type=int, default=3,
                    help="meilleures paires dessinées par piste sur sa planche (défaut 3)")
    ap.add_argument("--ecart-planche", type=float, default=5.0,
                    help="écart minimal (s) entre les deux images d'une paire dessinée, pour éviter les quasi-doublons "
                    "(défaut 5)")
    ap.add_argument("--echelle", type=float, default=1.5, help="agrandissement des planches (défaut 1,5)")
    ap.add_argument("--processus", type=int, default=4)
    ap.add_argument("--estimer", action="store_true",
                    help="n'écrit rien : compte les images et les paires et estime la durée")
    a = ap.parse_args(argv)
    # on n'écrase jamais un résultat
    if os.path.exists(a.sortie) and not a.estimer:
        sys.exit("REFUS : %s existe déjà (jamais écrasé)" % a.sortie)
    # les réglages donnés en ligne de commande remplacent ceux par défaut
    ST.REGLAGES["points"] = a.points
    if a.taille_max is not None:
        ST.REGLAGES["taille_max_px"] = a.taille_max
    # 1. les images du top, rangées piste par piste
    images, sans = construire(a)
    # 2. toutes les paires d'images d'une même piste (jamais entre deux pistes)
    I, J = paires(images)
    par_piste = {}
    for im in images:
        par_piste[(im["video"], im["piste"])] = par_piste.get((im["video"], im["piste"]), 0) + 1
    print("%d images, %d pistes, %d paires à comparer dans les deux sens ; images par piste : %s ; images sans "
          "recadrage : %s" % (len(images), len(par_piste), len(I), {"%s p%s" % k: v for k, v in par_piste.items()},
                              {"%s p%s" % k: v for k, v in sans.items()} or "aucune"),
          flush=True)
    # --estimer : on s'arrête avant le calcul
    if a.estimer:
        print("estimation (mesurée à 150 points, 16 cœurs : extraction 36 s pour 2 057 images, 275 s pour 1,753 M de "
              "paires ; non remesurée à 100 points) : environ %.0f min avec %d processus" % (
              (36 * len(images) / 2057 + 275 * len(I) / 1.753e6) * 16 / a.processus / 60, a.processus))
        return
    os.makedirs(a.sortie)
    t0 = time.time()
    # 3. les points-clés de chaque image, calculés une seule fois
    with multiprocessing.get_context("fork").Pool(a.processus) as pool:
        ext = pool.map(ST._extraire_tuple, [(im["fichier"], im["masque"]) for im in images], chunksize=8)
    ST.PTS, ST.DES, ST.LONG = [e[0] for e in ext], [e[1] for e in ext], [e[2] for e in ext]
    npts = [len(p) for p in ST.PTS]
    assert max(npts) <= a.points, "STOP : une image a plus de %d points" % a.points
    print("SIFT fait : %d images, %.0f s ; points par image : médiane %d, mini %d, maxi %d" % (
        len(images), time.time() - t0, np.median(npts), min(npts), max(npts)),
          flush=True)
    # 4. la comparaison des paires, par paquets de 2 000, en parallèle
    with multiprocessing.get_context("fork").Pool(a.processus) as pool:
        paquets = [list(zip(I[k:k + 2000], J[k:k + 2000])) for k in range(0, len(I), 2000)]
        blocs = []
        for n, r in enumerate(pool.imap(_paquet, paquets), 1):
            blocs.append(r)
            if n % max(1, len(paquets) // 20) == 0:
                print("  %3d %%  (%d / %d paires, %.0f s)" % (100 * n // len(paquets), sum(len(b) for b in blocs), len(I), time.time() - t0),
                      flush=True)
    res = np.concatenate(blocs) if blocs else np.zeros((0, 4), np.int32)
    T = np.array([im["temps_s"] for im in images])
    dt = np.abs(T[I] - T[J])
    # 5. on enregistre toutes les paires : le matching s'en sert à l'étape 4
    np.savez_compressed(chemins.fichier(a.sortie, "paires.npz"), i=I, j=J, inliers_i_vers_j=res[:, 0],
                        lowe_i_vers_j=res[:, 1], inliers_j_vers_i=res[:, 2], lowe_j_vers_i=res[:, 3], dt=dt)
    # 6. les tableaux par image
    inl, q = qualite(images, I, J, res, dt)
    with open(chemins.fichier(a.sortie, "qualite_par_image.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["indice", "video", "piste", "image", "temps_s", "points_sift"]
            + [x + "_ecart%gs" % e for e in ECARTS for x in ("n_partenaires", "inliers_moyens", "inliers_total", "appariements_lowe_total", "part_sup3")])
        for n, im in enumerate(images):
            w.writerow([n, im["video"], im["piste"], im["image"], im["temps_s"], npts[n]] + [round(float(v), 4)
                for e in ECARTS for v in (q[e][0][n], q[e][1][n] / max(q[e][0][n], 1), q[e][1][n], q[e][2][n], q[e][3][n] / max(q[e][0][n], 1))])
    with open(chemins.fichier(a.sortie, "images.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["indice", "video", "piste", "image", "temps_s", "points_sift"])
        for n, im in enumerate(images):
            w.writerow([n, im["video"], im["piste"], im["image"], im["temps_s"], npts[n]])
    # 7. le résumé par piste (resume.md)
    md = ["| piste | images | paires (écart >= 1 s) | part > %d inliers | médiane | 99e centile | maximum |" % ST.SEUIL,
          "|---|---|---|---|---|---|---|"]
    vid = np.array([im["video"] + " p" + im["piste"] for im in images])
    for k in sorted(set(vid)):
        m = (vid[I] == k) & (dt >= 1.0)
        x = inl[m]
        md.append("| %s | %d | %d | %s | %s | %s | %s |" % (k, int((vid == k).sum()), int(m.sum()),
                                                            "%.2f %%" % (100 * np.mean(x > ST.SEUIL)) if len(x) else "-",
                                                            "%.0f" % np.median(x) if len(x) else "-",
                                                            "%.0f" % np.percentile(x, 99) if len(x) else "-",
                                                            int(x.max()) if len(x) else "-"))
    md += ["",
           "Le seuil de %d inliers vient des tests à 150 et 50 points : DESCRIPTIF seulement ici (non recalibré à %d "
           "points : il faudrait des paires d'animaux différents, que ce programme ne calcule pas)." % (ST.SEUIL, a.points)]
    # 8. les planches, pour contrôler à l'œil
    choisies = planches(images, I, J, inl, dt, a, a.sortie)
    md += ["",
           "Planches (`planches/<piste>.png`) : les %d paires à %g s ou plus d'écart avec le plus d'inliers, par piste "
           ":" % (a.nb_paires, a.ecart_planche)]
    md += ["- %s : %s" % (k, ", ".join("image %d x image %d = %d inliers" % (images[i]["image"], images[j]["image"], n) for i, j, n in v)) for k,
           v in choisies.items()]
    open(chemins.fichier(a.sortie, "resume.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    # les réglages et les versions, pour pouvoir refaire le calcul
    json.dump(dict(reglages_sift=ST.REGLAGES, points=a.points, ecarts_s=list(ECARTS), seuil_descriptif=ST.SEUIL,
                   opencv=cv2.__version__, numpy=np.__version__, images=len(images), pistes=len(par_piste),
                   paires=int(len(I)),
                   images_par_piste={"%s|%s" % k: v for k, v in par_piste.items()},
                       sans_recadrage={"%s|%s" % k: v for k, v in sans.items()}, scores_csv=a.scores_csv, recadrages=a.recadrages_dossier, processus=a.processus,
                   duree_s=round(time.time() - t0), date=datetime.datetime.now().isoformat(timespec="seconds"),
                   empreinte_programme=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16],
                   empreinte_fonctions_sift=hashlib.sha256(open(ST.__file__, "rb").read()).hexdigest()[:16]),
              open(chemins.fichier(a.sortie, "parametres.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n".join(md))
    print("écrit :", a.sortie)"""


# =========
# keypoints detection
# =========

ROOT = "/marbec-data/megafauna-deep/indonesia"
# DATA = os.path.join(ROOT, "Data/MAN") # A renommer en DATA un de ces jours
OUTPUT = os.path.join(ROOT, "photoID/SANGIHE") # A modifier pour être généralisable
    
ap = argparse.ArgumentParser()
ap.add_argument("video", help="<date>_<nom> de vidéos passées par FLAIR et frame_selection")
"""ap.add_argument("--scores-csv", required=True)
ap.add_argument("--recadrages-dossier", required=True)
ap.add_argument("--sortie", required=True)"""
ap.add_argument("--points", type=int, default=ST.POINTS,
                help="points-clés les plus contrastés gardés par image (défaut 100)")
ap.add_argument("--taille-max", type=float, default=None,
                help="taille maximale (px) des points-clés ; défaut : fonctions_sift.REGLAGES")
ap.add_argument("--nb-paires", type=int, default=3,
                help="meilleures paires dessinées par piste sur sa planche (défaut 3)")
ap.add_argument("--ecart-planche", type=float, default=5.0,
                help="écart minimal (s) entre les deux images d'une paire dessinée, pour éviter les quasi-doublons "
                "(défaut 5)")
ap.add_argument("--echelle", type=float, default=1.5, help="agrandissement des planches (défaut 1,5)")
ap.add_argument("--processus", type=int, default=16) # 4
ap.add_argument("--estimer", action="store_true",
                help="n'écrit rien : compte les images et les paires et estime la durée")
a = ap.parse_args()

VIDEO = a.video
SIFT_DIR = os.path.join(OUTPUT, VIDEO, f"{VIDEO}_3_sift_output")

# a.scores-csv
INPUT_CSV = os.path.join(OUTPUT, VIDEO, f"{VIDEO}_2_frame_selection", f"{VIDEO}_score", "top10_par_piste.csv")
#a.recadrages-dossier
INPUT_IMAGES = [os.path.join(SIFT_DIR, f"{VIDEO}_recadrages_orientes.csv")]
# a.sortie
KEYPOINTS_DIR = os.path.join(SIFT_DIR, f"{VIDEO}_points")

"""# on n'écrase jamais un résultat
if os.path.exists(a.sortie) and not a.estimer:
    sys.exit("REFUS : %s existe déjà (jamais écrasé)" % a.sortie)"""

# les réglages donnés en ligne de commande remplacent ceux par défaut
ST.REGLAGES["points"] = a.points
if a.taille_max is not None:
    ST.REGLAGES["taille_max_px"] = a.taille_max
    
# 1. les images du top, rangées piste par piste
images, sans = construire(VIDEO, SIFT_DIR, INPUT_CSV) # a

# 2. toutes les paires d'images d'une même piste (jamais entre deux pistes)
I, J = paires(images)
par_piste = {}
for im in images:
    par_piste[(im["video"], im["piste"])] = par_piste.get((im["video"], im["piste"]), 0) + 1
print("%d images, %d pistes, %d paires à comparer dans les deux sens ; images par piste : %s ; images sans "
      "recadrage : %s" % (len(images), len(par_piste), len(I), {"%s p%s" % k: v for k, v in par_piste.items()},
                          {"%s p%s" % k: v for k, v in sans.items()} or "aucune"),
      flush=True)
# --estimer : on s'arrête avant le calcul
if a.estimer:
    print("estimation (mesurée à 150 points, 16 cœurs : extraction 36 s pour 2 057 images, 275 s pour 1,753 M de "
          "paires ; non remesurée à 100 points) : environ %.0f min avec %d processus" % (
          (36 * len(images) / 2057 + 275 * len(I) / 1.753e6) * 16 / a.processus / 60, a.processus))
    #return
os.makedirs(KEYPOINTS_DIR, exist_ok=True) # a.sortie

t0 = time.time()
# 3. les points-clés de chaque image, calculés une seule fois
with multiprocessing.get_context("fork").Pool(a.processus) as pool:
    ext = pool.map(ST._extraire_tuple, [(im["fichier"], im["masque"]) for im in images], chunksize=8)
ST.PTS, ST.DES, ST.LONG = [e[0] for e in ext], [e[1] for e in ext], [e[2] for e in ext]
npts = [len(p) for p in ST.PTS]
assert max(npts) <= a.points, "STOP : une image a plus de %d points" % a.points
print("SIFT fait : %d images, %.0f s ; points par image : médiane %d, mini %d, maxi %d" % (
    len(images), time.time() - t0, np.median(npts), min(npts), max(npts)),
      flush=True)

# 4. la comparaison des paires, par paquets de 2 000, en parallèle
with multiprocessing.get_context("fork").Pool(a.processus) as pool:
    paquets = [list(zip(I[k:k + 2000], J[k:k + 2000])) for k in range(0, len(I), 2000)]
    blocs = []
    for n, r in enumerate(pool.imap(_paquet, paquets), 1):
        blocs.append(r)
        if n % max(1, len(paquets) // 20) == 0:
            print("  %3d %%  (%d / %d paires, %.0f s)" % (100 * n // len(paquets), sum(len(b) for b in blocs), len(I), time.time() - t0),
                  flush=True)
res = np.concatenate(blocs) if blocs else np.zeros((0, 4), np.int32)
T = np.array([im["temps_s"] for im in images])
dt = np.abs(T[I] - T[J])

# 5. on enregistre toutes les paires : le matching s'en sert à l'étape 4
np.savez_compressed(os.path.join(KEYPOINTS_DIR, f"{VIDEO}_paires.npz"), i=I, j=J, inliers_i_vers_j=res[:, 0],
                    lowe_i_vers_j=res[:, 1], inliers_j_vers_i=res[:, 2], lowe_j_vers_i=res[:, 3], dt=dt)

# 6. les tableaux par image
inl, q = qualite(images, I, J, res, dt)
with open(os.path.join(KEYPOINTS_DIR, f"{VIDEO}_qualite_par_image.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["indice", "video", "piste", "image", "temps_s", "points_sift"]
        + [x + "_ecart%gs" % e for e in ECARTS for x in ("n_partenaires", "inliers_moyens", "inliers_total", "appariements_lowe_total", "part_sup3")])
    for n, im in enumerate(images):
        w.writerow([n, im["video"], im["piste"], im["image"], im["temps_s"], npts[n]] + [round(float(v), 4)
            for e in ECARTS for v in (q[e][0][n], q[e][1][n] / max(q[e][0][n], 1), q[e][1][n], q[e][2][n], q[e][3][n] / max(q[e][0][n], 1))])
with open(os.path.join(KEYPOINTS_DIR, f"{VIDEO}_images.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["indice", "video", "piste", "image", "temps_s", "points_sift"])
    for n, im in enumerate(images):
        w.writerow([n, im["video"], im["piste"], im["image"], im["temps_s"], npts[n]])
        
# 7. le résumé par piste (resume.md)
md = ["| piste | images | paires (écart >= 1 s) | part > %d inliers | médiane | 99e centile | maximum |" % ST.SEUIL,
      "|---|---|---|---|---|---|---|"]
vid = np.array([im["video"] + " p" + im["piste"] for im in images])
for k in sorted(set(vid)):
    m = (vid[I] == k) & (dt >= 1.0)
    x = inl[m]
    md.append("| %s | %d | %d | %s | %s | %s | %s |" % (k, int((vid == k).sum()), int(m.sum()),
                                                        "%.2f %%" % (100 * np.mean(x > ST.SEUIL)) if len(x) else "-",
                                                        "%.0f" % np.median(x) if len(x) else "-",
                                                        "%.0f" % np.percentile(x, 99) if len(x) else "-",
                                                        int(x.max()) if len(x) else "-"))
md += ["",
       "Le seuil de %d inliers vient des tests à 150 et 50 points : DESCRIPTIF seulement ici (non recalibré à %d "
       "points : il faudrait des paires d'animaux différents, que ce programme ne calcule pas)." % (ST.SEUIL, a.points)]

# 8. les planches, pour contrôler à l'œil
choisies = planches(images, I, J, inl, dt, a, KEYPOINTS_DIR)
md += ["",
       "Planches (`planches/<piste>.png`) : les %d paires à %g s ou plus d'écart avec le plus d'inliers, par piste "
       ":" % (a.nb_paires, a.ecart_planche)]
md += ["- %s : %s" % (k, ", ".join("image %d x image %d = %d inliers" % (images[i]["image"], images[j]["image"], n) for i, j, n in v)) for k,
       v in choisies.items()]

open(os.path.join(KEYPOINTS_DIR, f"{VIDEO}_resume.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
# les réglages et les versions, pour pouvoir refaire le calcul
json.dump(dict(reglages_sift=ST.REGLAGES, points=a.points, ecarts_s=list(ECARTS), seuil_descriptif=ST.SEUIL,
               opencv=cv2.__version__, numpy=np.__version__, images=len(images), pistes=len(par_piste),
               paires=int(len(I)),
               images_par_piste={"%s|%s" % k: v for k, v in par_piste.items()},
                   sans_recadrage={"%s|%s" % k: v for k, v in sans.items()}, scores_csv=INPUT_CSV, recadrages=INPUT_IMAGES, processus=a.processus,
               duree_s=round(time.time() - t0), date=datetime.datetime.now().isoformat(timespec="seconds"),
               empreinte_programme=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16],
               empreinte_fonctions_sift=hashlib.sha256(open(ST.__file__, "rb").read()).hexdigest()[:16]),
          open(os.path.join(KEYPOINTS_DIR, f"{VIDEO}_parametres.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n".join(md))
print("écrit :", KEYPOINTS_DIR)


    
"""if __name__ == "__main__":
    main()"""
