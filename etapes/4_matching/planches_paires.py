"""Rôle   : dessine les paires du matching, pour les juger à l'œil.
Entrée : le dossier d'un lancement du matching (apparier_entre_pistes/ et top5_interpistes/).
Sortie : planches_intra/<piste>.jpg (les 20 paires dans la piste) et planches_inter/<piste>.jpg (le top 5 entre pistes).
Usage  : python planches_paires.py <dossier du lancement> [--echelle 1.0] [--exemple IMAGE.jpg] [--candidates IMAGE.jpg]
"""
import argparse, json, os, sys, unicodedata
import numpy as np
import cv2
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
sys.path.insert(0, os.path.join(ICI, "..", "3_sift"))
import fonctions_sift as ST
import points_cles_dans_la_piste as SA
from apparier_entre_pistes import nom_piste


def planche(images, lignes, echelle, fond=0):
    """Empile des paires dessinées, chacune sous son titre.

    Args:
        images (list[dict]): toutes les images.
        lignes (list[tuple]): (titre, indice i, indice j, inliers écrits dans le tableau).
        echelle (float): agrandissement.
        fond (int): gris du vide sous l'image la moins haute.

    Returns:
        tuple: (image de la planche, nombre de paires dont les inliers diffèrent de ceux du tableau).
    """
    app, figures, ecarts = cv2.BFMatcher(cv2.NORM_L2), [], 0
    for titre, i, j, attendu in lignes:
        # les points-clés ne sont calculés qu'une fois par image
        for g in (i, j):
            if g not in ST.PTS:
                ST.PTS[g], ST.DES[g], ST.LONG[g] = ST.extraire(images[g]["fichier"], images[g]["masque"])
        figure, inliers, _ = SA.dessiner(images, i, j, echelle, app, fond)
        ecarts += inliers != attendu
        bandeau = np.full((30, figure.shape[1], 3), 90, np.uint8)
        # OpenCV ne sait pas écrire les accents
        texte = unicodedata.normalize("NFKD", titre).encode("ascii", "ignore").decode()
        cv2.putText(bandeau, texte, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        figures.append(np.vstack([bandeau, figure]))
    largeur = max(f.shape[1] for f in figures)
    return np.vstack([cv2.copyMakeBorder(f, 0, 12, 0, largeur - f.shape[1], cv2.BORDER_CONSTANT) for f in figures]), ecarts


def ecrire_image(chemin, image):
    """Écrit une image JPEG et arrête si l'écriture échoue.

    Args:
        chemin (str): fichier à écrire.
        image (np.ndarray): image BGR.

    Returns:
        None.
    """
    if not cv2.imwrite(chemin, image, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        sys.exit("STOP : écriture impossible : %s" % chemin)


def exemple(images, indice, groupes, chemin):
    """Dessine la paire la plus forte de chaque groupe, avec un titre lisible, pour le README.

    Args:
        images (list[dict]): toutes les images.
        indice (dict): {(piste, numéro d'image): indice}.
        groupes (list[tuple]): (titre, lignes du top 5 parmi lesquelles choisir) ; un groupe vide est sauté.
        chemin (str): image JPEG à écrire.

    Returns:
        None ; arrêt si tous les groupes sont vides.
    """
    # la police livrée avec matplotlib sait écrire les accents, partout
    police = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 26)
    vues = []
    for titre, choix in groupes:
        if not choix:
            continue
        l = max(choix, key=lambda x: int(x["inliers"]))
        i, j = indice[(l["piste"], int(l["image"]))], indice[(l["autre_piste"], int(l["autre_image"]))]
        # on enlève le bandeau technique et on met un titre lisible
        figure, ecarts = planche(images, [("", i, j, int(l["inliers"]))], 1.5, fond=255)
        if ecarts:
            sys.exit("STOP : les images ont changé depuis le calcul, pas d'image d'exemple")
        figure = figure[64:-12]
        bandeau = Image.new("RGB", (figure.shape[1], 48), (255, 255, 255))
        ImageDraw.Draw(bandeau).text((10, 8), "%s : %s points communs (traits verts)" % (titre, l["inliers"]),
                                     fill=(0, 0, 0), font=police)
        vues.append(np.vstack([np.array(bandeau), figure]))
    if not vues:
        sys.exit("STOP : aucune paire à montrer dans le top 5 : pas d'image")
    largeur = max(v.shape[1] for v in vues)
    ecrire_image(chemin, np.vstack([cv2.copyMakeBorder(v, 0, 12, 0, largeur - v.shape[1], cv2.BORDER_CONSTANT,
                                                       value=(255, 255, 255)) for v in vues]))


def principal(argv=None):
    """Dessine les deux séries de planches d'un lancement du matching, sans rien écraser.

    Args:
        argv (list[str] | None): options (voir --help) ; None = ligne de commande.

    Returns:
        None ; arrêt en erreur si une paire redessinée n'a pas les inliers du tableau.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("lancement", help="dossier <sortie> donné à lancer_appariement.sh")
    ap.add_argument("--echelle", type=float, default=1.0, help="agrandissement des images (défaut 1)")
    ap.add_argument("--exemple", help="écrit seulement cette image d'exemple (meilleures paires d'un même animal)")
    ap.add_argument("--candidates", help="écrit seulement l'image des paires les plus fortes entre pistes sans identité")
    a = ap.parse_args(argv)
    appariement = os.path.join(a.lancement, "apparier_entre_pistes")
    dossiers = {"intra": os.path.join(a.lancement, "planches_intra"), "inter": os.path.join(a.lancement, "planches_inter")}
    image_seule = a.exemple or a.candidates
    for d in [image_seule] if image_seule else dossiers.values():
        if os.path.exists(d):
            sys.exit("REFUS : %s existe déjà (jamais écrasé)" % d)
    with open(os.path.join(appariement, "parametres.json"), encoding="utf-8") as f:
        par = json.load(f)
    # mêmes réglages SIFT et mêmes images que le calcul
    ST.REGLAGES.update(par["reglages_sift"])
    ST.PTS, ST.DES, ST.LONG = {}, {}, {}
    images = []
    for sc, rd in zip(par["scores_csv"], par["recadrages"]):
        images += SA.construire(argparse.Namespace(scores_csv=sc, recadrages_dossier=rd))[0]
    indice = {(nom_piste(im), im["image"]): g for g, im in enumerate(images)}

    top5 = ST.lire_csv(os.path.join(a.lancement, "top5_interpistes", "top5_interpistes_par_piste.csv"))
    if a.exemple:
        return exemple(images, indice, [(titre, [l for l in top5 if l["categorie"] == categorie]) for titre, categorie in
                                        (("Même vol", "même animal, même vol"),
                                         ("Deux vols différents", "même animal, autre vol"))], a.exemple)
    if a.candidates:
        vol = {"%s p%d" % (l["video"], int(float(l["piste"]))): l["vol"] for l in ST.lire_identites(par["identites"])}
        sans_nom = [l for l in top5 if l["animal_piste"] == l["animal_autre"] == "inconnu"]
        return exemple(images, indice, [
            ("Animaux non identifiés, même vol", [l for l in sans_nom if vol[l["piste"]] == vol[l["autre_piste"]]]),
            ("Animaux non identifiés, deux vols différents",
             [l for l in sans_nom if vol[l["piste"]] != vol[l["autre_piste"]]])], a.candidates)

    series = {"intra": {}, "inter": {}}
    for l in ST.lire_csv(os.path.join(appariement, "selection_paires_intra.csv")):
        # le nombre d'inliers en premier : le texte de droite peut être coupé sur de petites images
        titre = "%s inliers | paire %s dans la piste %s | %.0f s d'ecart" % (
            l["inliers"], l["rang"], l["piste"], abs(float(l["temps_i_s"]) - float(l["temps_j_s"])))
        series["intra"].setdefault(l["piste"], []).append(
            (titre, indice[(l["piste"], int(l["image_i"]))], indice[(l["piste"], int(l["image_j"]))], int(l["inliers"])))
    for l in top5:
        titre = "%s inliers | rang %s | %s (%s) contre %s (%s)" % (
            l["inliers"], l["rang"], l["piste"], l["animal_piste"], l["autre_piste"], l["animal_autre"])
        series["inter"].setdefault(l["piste"], []).append(
            (titre, indice[(l["piste"], int(l["image"]))], indice[(l["autre_piste"], int(l["autre_image"]))],
             int(l["inliers"])))

    ecarts = 0
    for serie, pistes in series.items():
        os.makedirs(dossiers[serie])
        for piste, lignes in sorted(pistes.items()):
            image, n = planche(images, lignes, a.echelle)
            ecarts += n
            ecrire_image(os.path.join(dossiers[serie], piste.replace(" ", "_") + ".jpg"), image)
        print("%d planches dans %s" % (len(pistes), dossiers[serie]), flush=True)
    if ecarts:
        sys.exit("ATTENTION : %d paire(s) redessinée(s) avec d'autres inliers que le tableau : "
                 "les images ont changé depuis le calcul" % ecarts)


if __name__ == "__main__":
    principal()
