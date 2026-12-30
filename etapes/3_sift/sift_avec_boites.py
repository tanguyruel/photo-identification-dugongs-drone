"""Rôle   : lance l'étape 3 ou 4 en cherchant les points-clés dans une boîte tracée à la main, pour les pistes qui en ont une.
Entrée : un CSV de boîtes (video, piste, image, x0, y0, x1, y1 : pixels de l'image de 700 px) et les options de l'étape.
Sortie : celles de l'étape, plus <dossier de sortie>/boites_appliquees.csv (la zone de chaque piste à boîte).
Usage  : python sift_avec_boites.py --boites B.csv --etape 3|4 <options de l'étape> | --autotest
"""
# La boîte est notée en fractions du masque (0 = bord gauche ou haut, 1 = bord droit ou bas), puis reportée sur chaque image
# de la piste, élargie de 30 px. Les autres pistes ne changent pas, et les filtres de la chaîne restent les mêmes.
# Une seule fonction de la chaîne est remplacée le temps de l'étape : fonctions_sift._extraire_tuple. Cela marche tant que les
# étapes l'appellent par pool.map avec un pool « fork » ; l'autotest le vérifie.
import argparse, csv, importlib, os, sys
import numpy as np
import cv2

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
sys.path.insert(0, os.path.join(ICI, "..", "4_matching"))     # apparier_entre_pistes.py
sys.path.insert(0, os.path.join(ICI, "..", "..", "config"))
import fonctions_sift as ST
import chemins

MARGE_PX = 30.0
ZONES_DES_MASQUES = {}      # chemin absolu d'un masque -> zone de sa piste (fractions) ; rempli avant de créer les processus
EXTRAIRE_ORIGINALE = None   # la fonction de la chaîne, gardée pour les pistes sans boîte


def lire(chemin):
    """Lit un fichier CSV.

    Args:
        chemin (str): le fichier.

    Returns:
        tuple: (les noms de colonnes, les lignes sous forme de dictionnaires).
    """
    with open(chemin, encoding="utf-8", newline="") as f:
        lecteur = csv.DictReader(f)
        return lecteur.fieldnames or [], list(lecteur)


def lire_les_boites(chemin):
    """Lit le CSV des boîtes dessinées.

    Args:
        chemin (str): CSV avec video, piste, image, x0, y0, x1, y1 (pixels de l'image prétraitée à 700 px).

    Returns:
        dict: {(video, piste): [(image, (x0, y0, x1, y1))]} ; une piste peut avoir une boîte sur plusieurs images.
    """
    colonnes, lignes = lire(chemin)
    manque = {"video", "piste", "image", "x0", "y0", "x1", "y1"} - set(colonnes)
    if manque:
        sys.exit("STOP : colonnes absentes de %s : %s" % (chemin, sorted(manque)))
    boites = {}
    for l in lignes:
        b = tuple(int(float(l[c])) for c in ("x0", "y0", "x1", "y1"))
        if not (0 <= b[0] < b[2] and 0 <= b[1] < b[3]):
            sys.exit("STOP : boîte impossible (il faut 0 <= x0 < x1 et 0 <= y0 < y1) : %s" % l)
        boites.setdefault((l["video"], str(int(float(l["piste"])))), []).append((int(float(l["image"])), b))
    return boites


def etendue_du_masque(m):
    """Cherche le rectangle qui entoure le masque.

    Args:
        m (np.ndarray): le masque prétraité, non nul dans l'animal.

    Returns:
        tuple: (x_min, y_min, largeur, hauteur) en pixels.
    """
    ys, xs = np.nonzero(m)
    return xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1


def boite_en_fractions(boite, m):
    """Note une boîte en fractions de l'étendue du masque.

    Args:
        boite (tuple): (x0, y0, x1, y1) en pixels de l'image.
        m (np.ndarray): le masque prétraité de cette image.

    Returns:
        tuple: (u0, v0, u1, v1) ; 0 = bord gauche ou haut du masque, 1 = bord droit ou bas.
    """
    x_min, y_min, largeur, hauteur = etendue_du_masque(m)
    x0, y0, x1, y1 = boite
    return ((x0 - x_min) / largeur, (y0 - y_min) / hauteur, (x1 - x_min) / largeur, (y1 - y_min) / hauteur)


def zone_de_la_piste(fractions):
    """Réunit les boîtes d'une piste en une seule zone : la plus petite boîte qui les contient toutes.

    Args:
        fractions (list): une boîte (u0, v0, u1, v1) par image dessinée.

    Returns:
        tuple: (u0, v0, u1, v1).
    """
    a = np.array(fractions)
    return (a[:, 0].min(), a[:, 1].min(), a[:, 2].max(), a[:, 3].max())


def zone_sur_l_image(zone, m, marge_px):
    """Reporte la zone sur une image, élargie de marge_px de chaque côté et ramenée dans l'image.

    Args:
        zone (tuple): (u0, v0, u1, v1) en fractions du masque.
        m (np.ndarray): le masque prétraité de l'image visée.
        marge_px (float): l'élargissement de chaque côté, en pixels.

    Returns:
        tuple: (x0, y0, x1, y1) en pixels entiers, arrondis vers l'extérieur.
    """
    x_min, y_min, largeur, hauteur = etendue_du_masque(m)
    h, w = m.shape
    u0, v0, u1, v1 = zone
    return (max(0, int(np.floor(x_min + u0 * largeur - marge_px))), max(0, int(np.floor(y_min + v0 * hauteur - marge_px))),
            min(w, int(np.ceil(x_min + u1 * largeur + marge_px))), min(h, int(np.ceil(y_min + v1 * hauteur + marge_px))))


def points_sift_dans_la_zone(im, m, zone_px):
    """Cherche les points-clés comme fonctions_sift.points_sift, mais SIFT ne regarde que dans la zone.

    Args:
        im (np.ndarray): l'image prétraitée.
        m (np.ndarray): le masque prétraité ; la distance au bord reste mesurée sur le masque entier.
        zone_px (tuple): (x0, y0, x1, y1) en pixels de l'image.

    Returns:
        tuple: (les points-clés OpenCV gardés, les plus contrastés ; les descripteurs, ou None s'il n'y en a pas).
    """
    R = ST.REGLAGES
    x0, y0, x1, y1 = zone_px
    decoupe = np.zeros_like(m)
    decoupe[y0:y1, x0:x1] = m[y0:y1, x0:x1]
    sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=R["contraste"], edgeThreshold=R["arete"])
    kp = list(sift.detect(im, decoupe))
    bord = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 3)
    kp = [q for q in kp if R["taille_min_px"] <= q.size <= R["taille_max_px"] and bord[int(q.pt[1]), int(q.pt[0])] >= q.size]
    kp = sorted(kp, key=lambda q: -q.response)[:R["points"]]
    kp, des = sift.compute(im, kp) if kp else ([], None)
    return list(kp), des


def extraire_avec_la_boite(t):
    """Remplace fonctions_sift._extraire_tuple : zone pour les pistes à boîte, chaîne inchangée pour les autres.

    Args:
        t (tuple): (fichier_image, fichier_masque).

    Returns:
        tuple: (les coordonnées des points, N x 2 ; les descripteurs, ou None ; le plus grand côté du masque en px).
    """
    fichier, masque = t
    zone = ZONES_DES_MASQUES.get(os.path.abspath(masque))
    if zone is None:
        return EXTRAIRE_ORIGINALE(t)
    im, m = ST.pretraiter(fichier, masque)
    kp, des = points_sift_dans_la_zone(im, m, zone_sur_l_image(zone, m, MARGE_PX))
    longueur = int(max(np.ptp(np.nonzero(m)[1]) + 1, np.ptp(np.nonzero(m)[0]) + 1))
    return np.float32([q.pt for q in kp]).reshape(-1, 2), des, longueur


def preparer_les_zones(boites, dossiers):
    """Calcule la zone de chaque piste à boîte et repère les masques de ses images.

    Args:
        boites (dict): le résultat de lire_les_boites.
        dossiers (list[str]): les dossiers de recadrages (chacun contient recadrages_orientes.csv), tels que donnés à l'étape.

    Returns:
        tuple: (zones {(video, piste): (u0, v0, u1, v1)} ; masques {chemin absolu du masque: (video, piste)}).
    """
    fichiers, masques, videos = {}, {}, set()
    for d in dossiers:
        for l in lire(chemins.fichier(d, "recadrages_orientes.csv"))[1]:
            k = (l["video"], str(int(float(l["piste"]))))
            videos.add(k[0])
            if k in boites:
                masque = os.path.join(d, l["fichier_masque"])
                masques[os.path.abspath(masque)] = k
                fichiers[(k, int(float(l["image"])))] = (os.path.join(d, l["fichier_recadrage"]), masque)
    zones = {}
    for k, dessinees in boites.items():
        if k[0] not in videos:      # boîte d'une autre vidéo : dite à l'écran, puis laissée de côté
            print("boîte laissée de côté (vidéo absente des recadrages donnés) : %s p%s" % k)
            continue
        fractions = []
        for image, boite in dessinees:
            if (k, image) not in fichiers:
                sys.exit("STOP : la boîte de la piste %s p%s est dessinée sur l'image %d, absente des recadrages donnés" % (k[0], k[1], image))
            fractions.append(boite_en_fractions(boite, ST.pretraiter(*fichiers[(k, image)])[1]))
        zones[k] = zone_de_la_piste(fractions)
    return zones, masques


def ecrire_boites_appliquees(sortie, boites, zones):
    """Écrit dans le dossier de sortie la zone utilisée pour chaque piste, pour pouvoir refaire le calcul.

    Args:
        sortie (str): le dossier de sortie de l'étape.
        boites (dict): le résultat de lire_les_boites.
        zones (dict): le résultat de preparer_les_zones.

    Returns:
        str: le fichier écrit.
    """
    chemin = chemins.fichier(sortie, "boites_appliquees.csv")
    with open(chemin, "x", encoding="utf-8", newline="") as f:      # "x" : jamais d'écrasement
        w = csv.writer(f)
        w.writerow(["video", "piste", "images_dessinees", "u0", "v0", "u1", "v1", "marge_px"])
        for (video, piste), z in zones.items():
            w.writerow([video, piste, " ".join(str(i) for i, _ in boites[(video, piste)])] + [round(float(x), 4) for x in z] + [MARGE_PX])
    return chemin


def main(argv=None):
    """Lance une étape de la chaîne avec les boîtes.

    Args:
        argv (list[str] | None): les options (voir l'en-tête). None = la ligne de commande.

    Returns:
        None.
    """
    global EXTRAIRE_ORIGINALE, MARGE_PX
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--boites", required=True, help="CSV des boîtes : video, piste, image, x0, y0, x1, y1")
    ap.add_argument("--etape", required=True, choices=("3", "4"))
    ap.add_argument("--recadrages-dossier", required=True, nargs="+")
    ap.add_argument("--marge-px", type=float, default=MARGE_PX, help="élargissement de la zone de chaque côté (défaut 30)")
    ap.add_argument("--sortie", help="dossier de sortie de l'étape")
    ap.add_argument("--estimer", action="store_true", help="n'écrit rien")
    a, reste = ap.parse_known_args(argv)
    reste += (["--sortie", a.sortie] if a.sortie else []) + (["--estimer"] if a.estimer else [])
    MARGE_PX = a.marge_px
    boites = lire_les_boites(a.boites)
    zones, masques = preparer_les_zones(boites, a.recadrages_dossier)
    ZONES_DES_MASQUES.clear()
    ZONES_DES_MASQUES.update({m: zones[k] for m, k in masques.items()})
    print("pistes limitées à une boîte : %s ; %d images" % (", ".join("%s p%s" % k for k in zones) or "aucune", len(masques)), flush=True)
    etape = importlib.import_module("points_cles_dans_la_piste" if a.etape == "3" else "apparier_entre_pistes")
    EXTRAIRE_ORIGINALE = ST._extraire_tuple
    ST._extraire_tuple = extraire_avec_la_boite
    try:
        etape.main(["--recadrages-dossier", *a.recadrages_dossier, *reste])
    finally:
        ST._extraire_tuple = EXTRAIRE_ORIGINALE        # la chaîne reprend sa fonction
    if a.sortie and zones and not a.estimer:
        print("écrit :", ecrire_boites_appliquees(a.sortie, boites, zones))


def autotest():
    """Vérifie, avec des images inventées, la zone, le report sur l'image et les deux étapes de la chaîne.

    Args:
        Aucun.

    Returns:
        None. Échoue (assert) si un contrôle est faux.
    """
    import contextlib, io, tempfile
    rng = np.random.RandomState(0)
    H, W = 200, 300
    # une image très texturée (taches), un masque en ellipse
    bruit = cv2.GaussianBlur(rng.rand(H, W).astype(np.float32), (0, 0), 2.0)
    img = (255 * (bruit - bruit.min()) / (bruit.max() - bruit.min())).astype(np.uint8)
    masque = np.zeros((H, W), np.uint8)
    cv2.ellipse(masque, (W // 2, H // 2), (130, 70), 0, 0, 360, 1, -1)
    # 1. une boîte -> fractions -> zone sur une image deux fois plus grande, avec la marge
    m = np.zeros((100, 200), np.uint8); m[10:90, 20:180] = 255          # masque de 160 x 80 px, coin en (20, 10)
    assert boite_en_fractions((60, 30, 100, 50), m) == (0.25, 0.25, 0.5, 0.5), "fractions"
    assert zone_de_la_piste([(0.2, 0.2, 0.4, 0.4), (0.3, 0.1, 0.6, 0.3)]) == (0.2, 0.1, 0.6, 0.4), "union des boîtes"
    m2 = np.zeros((200, 400), np.uint8); m2[20:180, 40:360] = 255        # le même masque, deux fois plus grand
    assert zone_sur_l_image((0.25, 0.25, 0.5, 0.5), m2, 0) == (120, 60, 200, 100), "report sur une image deux fois plus grande"
    assert zone_sur_l_image((0.25, 0.25, 0.5, 0.5), m2, 30) == (90, 30, 230, 130), "marge de 30 px"
    # 2. avec la zone = toute l'image, les points sont ceux de la chaîne
    im, mk = img, masque * 255
    toutes = points_sift_dans_la_zone(im, mk, (0, 0, W, H))[0]
    chaine = ST.points_sift(im, mk)[0]
    assert len(toutes) > 20 and [q.pt for q in toutes] == [q.pt for q in chaine], "zone = tout : mêmes points que la chaîne"
    # 3. avec la moitié droite : tous les points sont dans la zone (les deux listes sont plafonnées à 100 points)
    moitie = points_sift_dans_la_zone(im, mk, (W // 2, 0, W, H))[0]
    assert len(moitie) > 0 and min(q.pt[0] for q in moitie) >= W // 2 - 1, "zone = moitié droite"
    assert min(q.pt[0] for q in toutes) < W // 2 - 1, "sans zone, il y a aussi des points à gauche"
    # 4. les deux étapes, sur des fichiers inventés : la piste 1 a une boîte, la piste 2 non
    with tempfile.TemporaryDirectory() as tmp:
        d = os.path.join(tmp, "rec"); os.makedirs(d)
        lignes, notes = [], []
        for piste in (1, 2):
            for image in (1, 2, 3):
                bruit = cv2.GaussianBlur(np.random.RandomState(10 * piste + image).rand(H, W).astype(np.float32), (0, 0), 2.0)
                g = (255 * (bruit - bruit.min()) / (bruit.max() - bruit.min())).astype(np.uint8)
                nom = "p%d_i%d" % (piste, image)
                cv2.imwrite(os.path.join(d, nom + ".png"), g)
                np.save(os.path.join(d, nom + ".npy"), masque.astype(bool))
                lignes.append(dict(video="v", piste=piste, image=image, temps_s=10.0 * image, fichier_recadrage=nom + ".png", fichier_masque=nom + ".npy"))
                notes.append(dict(video="v", piste=piste, image=image, temps_s=10.0 * image))
        for nom, rows in (("recadrages_orientes.csv", lignes), ("scores.csv", notes)):
            with open(os.path.join(tmp if nom == "scores.csv" else d, nom), "w", newline="") as f:
                w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
        for nom, contenu in (("sans.csv", ""), ("avec.csv", "v,1,1,200,60,300,140\nautre_video,1,1,0,0,10,10\n")):
            open(os.path.join(tmp, nom), "w").write("video,piste,image,x0,y0,x1,y1\n" + contenu)
        open(os.path.join(tmp, "identites.csv"), "w").write("video,piste,animal,vol,source\nv,1,A,vol1,test\nv,2,B,vol1,test\n")
        nb, nb4 = {}, {}
        for nom in ("sans", "avec"):
            sortie = os.path.join(tmp, "sortie_" + nom)
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--boites", os.path.join(tmp, nom + ".csv"), "--etape", "3", "--scores-csv", os.path.join(tmp, "scores.csv"),
                      "--recadrages-dossier", d, "--sortie", sortie, "--processus", "2", "--nb-paires", "1"])
            nb[nom] = {(l["piste"], l["image"]): int(l["points_sift"]) for l in lire(os.path.join(sortie, "images.csv"))[1]}
            assert ST._extraire_tuple is not extraire_avec_la_boite, "la fonction de la chaîne est rendue"
            # l'étape 4 : ST.PTS garde les points des images comparées entre pistes
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--boites", os.path.join(tmp, nom + ".csv"), "--etape", "4", "--dossiers-sift", sortie, "--scores-csv", os.path.join(tmp, "scores.csv"),
                      "--recadrages-dossier", d, "--identites", os.path.join(tmp, "identites.csv"), "--sortie", os.path.join(tmp, "match_" + nom), "--processus", "2"])
            nb4[nom] = sorted(len(p) for p in ST.PTS)
        assert set(nb4["sans"]) == {100} and min(nb4["avec"]) < 100 == max(nb4["avec"]), "étape 4 : la piste à boîte a moins de points : %s %s" % (nb4["sans"], nb4["avec"])
        with contextlib.redirect_stdout(io.StringIO()):      # --estimer sur un résultat sans boîte : rien à y écrire
            main(["--boites", os.path.join(tmp, "avec.csv"), "--etape", "3", "--scores-csv", os.path.join(tmp, "scores.csv"),
                  "--recadrages-dossier", d, "--sortie=" + os.path.join(tmp, "sortie_sans"), "--estimer"])
        piste2 = [k for k in nb["sans"] if k[0] == "2"]
        piste1 = [k for k in nb["sans"] if k[0] == "1"]
        assert all(nb["sans"][k] == nb["avec"][k] for k in piste2), "la piste sans boîte ne change pas"
        assert all(0 < nb["avec"][k] < nb["sans"][k] for k in piste1), "la piste à boîte a moins de points : %s %s" % (nb["sans"], nb["avec"])
        ecrit = lire(os.path.join(tmp, "sortie_avec", "boites_appliquees.csv"))[1]
        assert len(ecrit) == 1 and ecrit[0]["piste"] == "1" and not os.path.exists(os.path.join(tmp, "sortie_sans", "boites_appliquees.csv")), "boites_appliquees.csv"
    print("autotest OK : fractions, report, mêmes points que la chaîne avec toute l'image ; étapes 3 et 4 (piste à boîte : %s points au lieu de %s à l'étape 3, "
          "%s au lieu de %s à l'étape 4 ; piste sans boîte inchangée)" % (sorted(nb["avec"].values())[:3], sorted(nb["sans"].values())[:3], nb4["avec"][:3], nb4["sans"][:3]))


if __name__ == "__main__":
    if "--autotest" in sys.argv:
        autotest()
    else:
        main()
