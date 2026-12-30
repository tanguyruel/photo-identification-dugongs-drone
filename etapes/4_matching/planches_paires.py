"""Rôle   : dessine les paires du matching, pour les juger à l'œil.
Entrée : le dossier d'un lancement du matching (apparier_entre_pistes/ et top5_interpistes/).
Sortie : planches_intra/<piste>.jpg (les 20 paires dans la piste) et planches_inter/<piste>.jpg (le top 5 entre pistes).
         Avec --oui-doute : un PDF, la paire d'images la plus forte de chaque couple de pistes à vérifier.
Usage  : python planches_paires.py <dossier du lancement> [--echelle 1.0] [--exemple IMAGE.jpg] [--candidates IMAGE.jpg] [--oui-doute FICHIER.pdf]
"""
import argparse, json, os, sys, unicodedata
import numpy as np
import cv2
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
sys.path.insert(0, os.path.join(ICI, "..", "3_sift"))
sys.path.insert(0, os.path.join(ICI, "..", "..", "config"))
import fonctions_sift as ST
from fichiers_csv import lire_csv
import points_cles_dans_la_piste as SA
from apparier_entre_pistes import nom_lisible_de_la_piste
from tableau_candidates import animal_de_chaque_piste, lire_identites
from tableau_pistes import lire_les_deux_tableaux
from regle_meme_individu import est_identifie, repondre


def empiler_les_paires(images, lignes, echelle, fond=0):
    """Empile des paires dessinées, chacune sous son titre.

    Args:
        images (list[dict]): toutes les images.
        lignes (list[tuple]): (titre, indice i, indice j, inliers écrits dans le tableau).
        echelle (float): l'agrandissement.
        fond (int): le gris du vide sous l'image la moins haute.

    Returns:
        tuple: (l'image de la planche, le nombre de paires dont les inliers diffèrent de ceux du tableau).
    """
    app, figures, ecarts = cv2.BFMatcher(cv2.NORM_L2), [], 0
    for titre, i, j, attendu in lignes:
        # les points-clés ne sont calculés qu'une fois par image
        for g in (i, j):
            if g not in ST.PTS:
                ST.PTS[g], ST.DES[g], ST.LONG[g] = ST.extraire_les_points_cles(images[g]["fichier"], images[g]["masque"])
        figure, inliers, _ = SA.dessiner_une_paire(images, i, j, echelle, app, fond)
        ecarts += inliers != attendu
        # OpenCV ne sait pas écrire les accents
        texte = unicodedata.normalize("NFKD", titre).encode("ascii", "ignore").decode()
        # le dessin est élargi quand il est plus étroit que son titre : les noms de pistes restent entiers
        manque = cv2.getTextSize(texte, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] + 16 - figure.shape[1]
        figure = cv2.copyMakeBorder(figure, 0, 0, 0, max(0, manque), cv2.BORDER_CONSTANT, value=(fond,) * 3)
        bandeau = np.full((30, figure.shape[1], 3), 90, np.uint8)
        cv2.putText(bandeau, texte, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        figures.append(np.vstack([bandeau, figure]))
    largeur = max(f.shape[1] for f in figures)
    return np.vstack([cv2.copyMakeBorder(f, 0, 12, 0, largeur - f.shape[1], cv2.BORDER_CONSTANT) for f in figures]), ecarts


def ecrire_image(chemin, image):
    """Écrit une image JPEG. Le programme s'arrête si l'écriture échoue.

    Args:
        chemin (str): le fichier à écrire.
        image (np.ndarray): l'image BGR.

    Returns:
        None.
    """
    if not cv2.imwrite(chemin, image, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        sys.exit("STOP : écriture impossible : %s" % chemin)


def dessiner_la_paire_la_plus_forte(images, indice, groupes, chemin):
    """Dessine la paire la plus forte de chaque groupe, avec un titre lisible, pour le README.

    Args:
        images (list[dict]): toutes les images.
        indice (dict): {(piste, numéro d'image): indice}.
        groupes (list[tuple]): (titre, les lignes du top 5 où choisir). Un groupe vide est sauté.
        chemin (str): l'image JPEG à écrire.

    Returns:
        None. Le programme s'arrête si tous les groupes sont vides.
    """
    # la police livrée avec matplotlib sait écrire les accents
    police = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 26)
    vues = []
    for titre, choix in groupes:
        if not choix:
            continue
        l = max(choix, key=lambda x: int(x["inliers"]))
        i, j = indice[(l["piste"], int(l["image"]))], indice[(l["autre_piste"], int(l["autre_image"]))]
        # on enlève le bandeau technique et on met un titre lisible
        figure, ecarts = empiler_les_paires(images, [("", i, j, int(l["inliers"]))], 1.5, fond=255)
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


def lister_les_couples_a_verifier(noms, top, moyenne, animaux):
    """Garde les couples de pistes à juger à l'œil : réponse « oui » ou « doute » et identité non connue.

    Args:
        noms (list[str]): les pistes, "<vidéo> p<numéro>".
        top, moyenne (np.ndarray): les tableaux de tableau_pistes.
        animaux (dict): {piste: animal} ; regle_meme_individu.est_identifie dit lesquels comptent.

    Returns:
        list[tuple]: (réponse, a, b), les « oui » d'abord, puis par meilleure paire et par moyenne décroissantes.
        Seuls les couples de deux vidéos différentes dont au moins une piste n'est pas identifiée sont gardés.
    """
    video = [n.rsplit(" p", 1)[0] for n in noms]
    couples = []
    for a in range(len(noms)):
        for b in range(a + 1, len(noms)):
            connus = all(est_identifie(animaux.get(noms[k], "inconnu")) for k in (a, b))
            if video[a] == video[b] or connus or np.isnan(top[a, b]):
                continue
            reponse = repondre(top[a, b], moyenne[a, b])
            if reponse != "non":
                couples.append((reponse, a, b))
    return sorted(couples, key=lambda c: (c[0] != "oui", -top[c[1], c[2]], -moyenne[c[1], c[2]]))


def dessiner_les_couples_a_verifier(images, indice, appariement, identites, chemin, echelle, par_page=3):
    """Écrit un PDF : pour chaque couple à vérifier, sa paire d'images qui a le plus d'inliers.

    Args:
        images (list[dict]): toutes les images.
        indice (dict): {(piste, numéro d'image): indice}.
        appariement (str): le dossier apparier_entre_pistes/ (lancement fait avec TOUTES_LES_IMAGES=1).
        identites (str): le CSV des identités du lancement.
        chemin (str): le PDF à écrire.
        echelle (float): l'agrandissement des images.
        par_page (int): le nombre de couples par page.

    Returns:
        None. Le programme s'arrête s'il n'y a aucun couple, ou si les images ont changé depuis le calcul.
    """
    noms, top, moyenne = lire_les_deux_tableaux(appariement)
    animaux = animal_de_chaque_piste(lire_identites(identites))
    couples = lister_les_couples_a_verifier(noms, top, moyenne, animaux)
    if not couples:
        sys.exit("STOP : aucun couple « oui » ou « doute » sans identité : pas de PDF")
    image_de = {int(l["indice_global"]): (noms.index(l["piste"]), indice[(l["piste"], int(l["image"]))])
                for l in lire_csv(os.path.join(appariement, "frames_par_piste.csv"))}
    z = np.load(os.path.join(appariement, "paires_interpistes.npz"))
    I, J = z["indice_i"], z["indice_j"]
    inliers = np.maximum(z["inliers_i_vers_j"], z["inliers_j_vers_i"])
    # couple de pistes de chaque paire d'images ; on ne garde que les paires des couples à dessiner
    piste = np.full(max(image_de) + 1, -1, np.int32)
    piste[list(image_de)] = [p for p, _ in image_de.values()]
    u, v = piste[I], piste[J]
    code = np.minimum(u, v) * len(noms) + np.maximum(u, v)
    gardees = np.flatnonzero(np.isin(code, [a * len(noms) + b for _, a, b in couples]))
    code = code[gardees]

    dire = lambda k: noms[k] if animaux.get(noms[k], "inconnu") == "inconnu" else "%s (%s)" % (noms[k], animaux[noms[k]])
    planches = []
    for rang, (reponse, a, b) in enumerate(couples, 1):
        siennes = gardees[code == a * len(noms) + b]
        k = siennes[np.argmax(inliers[siennes])]
        titre = "%d/%d %s | %d inliers, moyenne %.2f | %s contre %s" % (
            rang, len(couples), reponse.upper(), top[a, b], moyenne[a, b], dire(a), dire(b))
        planche, ecarts = empiler_les_paires(images, [(titre, image_de[int(I[k])][1], image_de[int(J[k])][1],
                                                       int(inliers[k]))], echelle, fond=255)
        if ecarts:
            sys.exit("STOP : les images ont changé depuis le calcul, pas de PDF")
        planches.append(Image.fromarray(planche[:, :, ::-1].copy()))
    pages = []
    for debut in range(0, len(planches), par_page):
        groupe = planches[debut:debut + par_page]
        page = Image.new("RGB", (max(p.width for p in groupe), sum(p.height for p in groupe)), (255, 255, 255))
        y = 0
        for p in groupe:
            page.paste(p, (0, y))
            y += p.height
        pages.append(page)
    pages[0].save(chemin, "PDF", save_all=True, append_images=pages[1:])
    print("écrit : %s (%d couples, dont %d « oui », %d pages)"
          % (chemin, len(couples), sum(c[0] == "oui" for c in couples), len(pages)), flush=True)


def dessiner_les_planches(argv=None):
    """Dessine les deux séries de planches d'un lancement du matching, sans rien écraser.

    Args:
        argv (list[str] | None): les options (voir --help). None = la ligne de commande.

    Returns:
        None. Le programme s'arrête en erreur si une paire redessinée n'a pas les inliers du tableau.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("lancement", help="dossier <sortie> donné à lancer_appariement.sh")
    ap.add_argument("--echelle", type=float, default=1.0, help="agrandissement des images (défaut 1)")
    ap.add_argument("--exemple", help="écrit seulement cette image d'exemple (meilleures paires d'un même animal)")
    ap.add_argument("--candidates", help="écrit seulement l'image des paires les plus fortes entre pistes sans identité")
    ap.add_argument("--oui-doute", help="écrit seulement le PDF des couples « oui » ou « doute » sans identité connue")
    a = ap.parse_args(argv)
    appariement = os.path.join(a.lancement, "apparier_entre_pistes")
    dossiers = {"intra": os.path.join(a.lancement, "planches_intra"), "inter": os.path.join(a.lancement, "planches_inter")}
    image_seule = a.exemple or a.candidates or a.oui_doute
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
        images += SA.rassembler_les_images(argparse.Namespace(scores_csv=sc, recadrages_dossier=rd))[0]
    indice = {(nom_lisible_de_la_piste(im), im["image"]): g for g, im in enumerate(images)}

    if a.oui_doute:
        return dessiner_les_couples_a_verifier(images, indice, appariement, par["identites"], a.oui_doute, a.echelle)
    top5 = lire_csv(os.path.join(a.lancement, "top5_interpistes", "top5_interpistes_par_piste.csv"))
    if a.exemple:
        return dessiner_la_paire_la_plus_forte(images, indice, [(titre, [l for l in top5 if l["categorie"] == categorie]) for titre, categorie in
                                        (("Même vol", "même animal, même vol"),
                                         ("Deux vols différents", "même animal, autre vol"))], a.exemple)
    if a.candidates:
        vol = {"%s p%d" % (l["video"], int(float(l["piste"]))): l["vol"] for l in ST.lire_identites(par["identites"])}
        sans_nom = [l for l in top5 if l["animal_piste"] == l["animal_autre"] == "inconnu"]
        return dessiner_la_paire_la_plus_forte(images, indice, [
            ("Animaux non identifiés, même vol", [l for l in sans_nom if vol[l["piste"]] == vol[l["autre_piste"]]]),
            ("Animaux non identifiés, deux vols différents",
             [l for l in sans_nom if vol[l["piste"]] != vol[l["autre_piste"]]])], a.candidates)

    series = {"intra": {}, "inter": {}}
    for l in lire_csv(os.path.join(appariement, "selection_paires_intra.csv")):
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
            image, n = empiler_les_paires(images, lignes, a.echelle)
            ecarts += n
            ecrire_image(os.path.join(dossiers[serie], piste.replace(" ", "_") + ".jpg"), image)
        print("%d planches dans %s" % (len(pistes), dossiers[serie]), flush=True)
    if ecarts:
        sys.exit("ATTENTION : %d paire(s) redessinée(s) avec d'autres inliers que le tableau : "
                 "les images ont changé depuis le calcul" % ecarts)


if __name__ == "__main__":
    dessiner_les_planches()
