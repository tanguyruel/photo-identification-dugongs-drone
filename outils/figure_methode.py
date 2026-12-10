"""Rôle   : fabrique les images des README à partir de résultats déjà calculés.
Entrée : une sélection (<date>_<vidéo>_2_frame_selection/) ou un matching.
Sortie : une image .jpg.
Usage  : python figure_methode.py <sélection> <image.jpg> | <matching> <image.jpg> --animal <nom>
"""
import argparse, collections, csv, os, sys
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "etapes", "2_frame_selection"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "etapes", "3_sift"))
import fonctions_sift as ST
import forme_masques as S
import mesures_zone as M
import points_cles_dans_la_piste as SA
import recadrages_orientes as RO
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config"))
import chemins

REFLETS_MAX = 8.0          # le même seuil que lancer_selection.sh
VERT, ROSE = (0, 255, 0), (255, 0, 255)


def lire(*chemin):
    """Lit un fichier CSV.

    Args:
        *chemin (str): dossier, puis les sous-dossiers et le fichier SANS le <date>_<nom>_ du début (ajouté sous un dossier de vidéo).

    Returns:
        list[dict]: une ligne par dictionnaire.
    """
    p = chemin[0]
    for morceau in chemin[1:]:
        p = chemins.fichier(p, morceau)
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cle(ligne):
    """Désigne une image.

    Args:
        ligne (dict): ligne d'un tableau (video, piste, image).

    Returns:
        tuple: (vidéo, piste, numéro).
    """
    return ligne["video"], ligne["piste"], ligne["image"]


def choisir(dossier):
    """Choisit les deux exemples par une règle fixe, jamais à l'œil.

    Args:
        dossier (str): sortie de lancer_selection.sh.

    Returns:
        tuple: (image de rang 1, image écartée aux reflets médians) dans la piste qui perd le plus d'images aux reflets.
    """
    # les images refusées à cause des reflets, piste par piste
    ecartees = collections.defaultdict(list)
    for l in lire(dossier, "mesures", "mesures_zone.csv"):
        if l["reflets_zone_pct"] and float(l["reflets_zone_pct"]) >= REFLETS_MAX:
            ecartees[cle(l)[:2]].append(l)
    if not ecartees:
        sys.exit("STOP : aucune image écartée pour reflets dans cette sélection.")
    # on montre la piste qui en a le plus
    piste = max(ecartees, key=lambda k: len(ecartees[k]))
    rejetees = sorted(ecartees[piste], key=lambda l: float(l["reflets_zone_pct"]))
    # son image la mieux notée, et une image refusée « moyenne »
    gardee = next(l for l in lire(dossier, "score", "scores_simples.csv") if cle(l)[:2] == piste and l["rang"] == "1")
    return gardee, rejetees[len(rejetees) // 2]


def recadrage(dossier, ligne, montrer_reflets=False):
    """Lit le recadrage d'une image et dessine dessus la zone du dos.

    Args:
        dossier (str): sortie de lancer_selection.sh.
        ligne (dict): image voulue.
        montrer_reflets (bool): colorer en rose les pixels saturés de la zone.

    Returns:
        tuple: (recadrage RGB seul, recadrage RGB avec la zone).
    """
    r = next(l for l in lire(dossier, "recadrages", "recadrages_orientes.csv") if cle(l) == cle(ligne))
    base = chemins.fichier(dossier, "recadrages")
    bgr = cv2.imread(os.path.join(base, r["fichier_recadrage"]))
    masque = np.load(os.path.join(base, r["fichier_masque"])) > 0
    b, m = M.normaliser(bgr, masque)
    zone = S.zone_de_mesure(m, **S.ZONES["mesure"])
    annote = b.copy()
    if montrer_reflets:
        annote[zone & (cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) >= M.SEUIL_SATURE)] = ROSE
    cv2.drawContours(annote, cv2.findContours(zone.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, VERT, 2)
    return b[:, :, ::-1], annote[:, :, ::-1]


def image_et_masque(ligne):
    """Relit dans la vidéo l'image sur laquelle FLAIR a fait le masque.

    Args:
        ligne (dict): image voulue.

    Returns:
        tuple: (image entière RGB en 1920 avec un cadre sur l'animal, zoom RGB avec le contour du masque).
    """
    dossier_masques, video, temps = RO.chemin_de_la_video(ligne["video"])
    n = int(ligne["image"])
    cap = RO.ImagesFlair(video, temps)
    # on avance dans la vidéo jusqu'à l'image voulue
    for _ in range(n + 1):
        if not cap.grab():
            sys.exit(f"STOP : image {n} absente de la vidéo.")
    image = cap.retrieve()[1]
    # ramenée à 1 920 px de large, la taille à laquelle FLAIR a fait les masques
    image = cv2.resize(image, (RO.LARGEUR, int(round(image.shape[0] * RO.LARGEUR / image.shape[1]))),
                       interpolation=cv2.INTER_AREA)
    cap.release()
    polygones = [np.asarray(p, np.int32) for p in
        np.load(chemins.fichier(dossier_masques, f"frame_{n}.npy"), allow_pickle=True).item()[int(ligne["piste"])]]
    # le zoom autour de l'animal, et le cadre sur l'image entière
    x, y, l, h = cv2.boundingRect(np.vstack(polygones))
    marge = max(l, h) // 3
    contour = image.copy()
    cv2.polylines(contour, polygones, True, VERT, 2)
    zoom = contour[max(0, y - marge):y + h + marge, max(0, x - marge):x + l + marge]
    cv2.rectangle(image, (x - marge, y - marge), (x + l + marge, y + h + marge), VERT, 4)
    return image[:, :, ::-1], zoom[:, :, ::-1]


def principal(dossier, sortie):
    """Compose les cinq vignettes et écrit l'image, sans jamais écraser.

    Args:
        dossier (str): sortie de lancer_selection.sh.
        sortie (str): image .jpg à écrire.

    Returns:
        None.
    """
    if os.path.exists(sortie):
        sys.exit(f"STOP : {sortie} existe déjà.")
    # on choisit les deux images, puis on dessine les 5 vignettes
    gardee, rejetee = choisir(dossier)
    entiere, zoom = image_et_masque(gardee)
    nu, avec_zone = recadrage(dossier, gardee)
    _, reflets = recadrage(dossier, rejetee, montrer_reflets=True)
    figure = plt.figure(figsize=(13, 6.5))
    grille = figure.add_gridspec(2, 6)
    pour_cent = ("%.0f" % float(rejetee["reflets_zone_pct"]))
    for place, image, titre in ((grille[0, :3], entiere, "1. Image du drone"), (grille[0, 3:], zoom, "2. Masque trouvé par FLAIR"),
                                (grille[1, :2], nu, "3. Recadré en 4K, tête à droite"),
                                    (grille[1, 2:4], avec_zone, "4. Gardée : la zone du dos est mesurée"),
                                (grille[1, 4:], reflets, f"5. Écartée : reflets (en rose) sur {pour_cent} % du dos")):
        axe = figure.add_subplot(place)
        axe.imshow(image)
        axe.set_title(titre, fontsize=11)
        axe.axis("off")
    figure.tight_layout()
    figure.savefig(sortie, dpi=120)
    print(f"écrit : {sortie} ; gardée {cle(gardee)} ; écartée {cle(rejetee)}")


def paires_communes(dossier, animal, sortie):
    """Dessine les points communs entre deux pistes d'un même animal, sans jamais écraser.

    La règle est fixe : la meilleure paire dans un même vol, et la meilleure entre deux vols différents.

    Args:
        dossier (str): sortie de lancer_appariement.sh.
        animal (str): nom de l'animal dans identites_pistes.csv.
        sortie (str): image à écrire.

    Returns:
        None.
    """
    if os.path.exists(sortie):
        sys.exit(f"STOP : {sortie} existe déjà.")
    vol = {f"{l['video']} p{l['piste']}": l["vol"] for l in lire(dossier, "entrees", "identites_pistes.csv")}
    justes = [l for l in lire(dossier, "top5_interpistes", "top5_interpistes_par_piste.csv")
              if l["animal_piste"] == animal and l["animal_autre"] == animal]
    choisies = []
    # la meilleure paire du même vol, et la meilleure entre deux vols
    for titre, meme_vol in (("Même vol", True), ("Deux vols différents", False)):
        lot = [l for l in justes if (vol[l["piste"]] == vol[l["autre_piste"]]) == meme_vol]
        if lot:
            choisies.append((titre, max(lot, key=lambda l: int(l["inliers"]))))
    if not choisies:
        sys.exit(f"STOP : aucune paire entre deux pistes de « {animal} ».")
    images, _ = SA.construire(argparse.Namespace(scores_csv=os.path.join(dossier, "top10_fusion.csv"),
                                                 recadrages_dossier=os.path.join(dossier, "entrees")))
    par_nom = {(f"{im['video']} p{im['piste']}", im["image"]): im for im in images}
    figure, axes = plt.subplots(len(choisies), 1, figsize=(11, 3.6 * len(choisies)), squeeze=False)
    # on recalcule les points des deux images pour dessiner les traits
    for axe, (titre, l) in zip(axes[:, 0], choisies):
        deux = [par_nom[l["piste"], int(l["image"])], par_nom[l["autre_piste"], int(l["autre_image"])]]
        ext = [ST.extraire(im["fichier"], im["masque"]) for im in deux]
        ST.PTS, ST.DES, ST.LONG = [e[0] for e in ext], [e[1] for e in ext], [e[2] for e in ext]
        dessin, inliers, _ = SA.dessiner(deux, 0, 1, 1.5, cv2.BFMatcher(cv2.NORM_L2))
        axe.imshow(dessin[34:, :, ::-1])     # sans le bandeau, qui nomme les vidéos
        axe.set_title(f"{titre} : {inliers} points communs (traits verts)", fontsize=11)
        axe.axis("off")
        print(f"{titre} : {l['piste']} x {l['autre_piste']} ; {inliers} inliers recalculés, {l['inliers']} dans le tableau")
    figure.tight_layout()
    figure.savefig(sortie, dpi=120)
    print(f"écrit : {sortie}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dossier")
    ap.add_argument("sortie")
    ap.add_argument("--animal", help="dessine les points communs entre deux pistes de cet animal")
    a = ap.parse_args()
    if a.animal:
        paires_communes(a.dossier, a.animal, a.sortie)
    else:
        principal(a.dossier, a.sortie)
