"""Rôle   : cherche les points-clés SIFT d'une image seulement dans une boîte tracée à la main, quand une cicatrice n'en a pas reçu.
Entrée : le dossier des recadrages d'une vidéo, une piste, un numéro d'image et la boîte (pixels de l'image de 700 px).
Sortie : dans --sortie, la figure des points et un CSV (un point par ligne) ; sans --boite, l'image quadrillée. Rien n'est écrasé.
Usage  : python boite_cicatrice_sift.py --recadrages-dossier D --piste P --image I --sortie S [--boite X0 Y0 X1 Y1] | --autotest
"""
import argparse, csv, glob, os, sys, tempfile
from collections import Counter
import numpy as np
import cv2
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fonctions_sift as ST


def points_gardes(im, m, R, boite=None):
    """Garde les points-clés SIFT comme fonctions_sift.points_sift, avec la détection limitée à une boîte si on en donne une.

    Args:
        im (np.ndarray): image prétraitée, uint8.
        m (np.ndarray): masque prétraité, uint8 (255 dans l'animal).
        R (dict): réglages (contraste, arete, taille_max_px, points).
        boite (tuple ou None): (x0, y0, x1, y1) en pixels de l'image ; la distance au bord reste mesurée sur le masque entier.

    Returns:
        list: points-clés OpenCV, du plus contrasté au moins contrasté.
    """
    zone = m
    if boite is not None:
        x0, y0, x1, y1 = boite
        zone = np.zeros_like(m)
        zone[y0:y1, x0:x1] = m[y0:y1, x0:x1]
    sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=R["contraste"], edgeThreshold=R["arete"])
    bord = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 3)
    kp = [q for q in sift.detect(im, zone) if q.size <= R["taille_max_px"] and bord[int(q.pt[1]), int(q.pt[0])] >= q.size]
    return sorted(kp, key=lambda q: -q.response)[:R["points"]]


def cle(q):
    """Identifie un point-clé par sa position et sa taille (un même endroit peut porter plusieurs points, un par orientation).

    Args:
        q (cv2.KeyPoint): le point-clé.

    Returns:
        tuple: (x, y, taille) arrondis au dixième de pixel.
    """
    return (round(q.pt[0], 1), round(q.pt[1], 1), round(q.size, 1))


def chemins_de_l_image(dossier, piste, image):
    """Cherche la ligne du CSV de recadrages et rend les chemins du recadrage et de son masque.

    Args:
        dossier (str): dossier qui contient *_recadrages_orientes.csv.
        piste (int): numéro de piste.
        image (int): numéro d'image.

    Returns:
        tuple: (chemin du recadrage PNG, chemin du masque .npy).
    """
    csvs = glob.glob(os.path.join(dossier, "*_recadrages_orientes.csv"))
    if len(csvs) != 1:
        sys.exit("STOP : il faut un seul *_recadrages_orientes.csv dans " + dossier)
    with open(csvs[0], newline="") as f:
        for l in csv.DictReader(f):
            if int(float(l["piste"])) == piste and int(float(l["image"])) == image:
                return os.path.join(dossier, l["fichier_recadrage"]), os.path.join(dossier, l["fichier_masque"])
    sys.exit("STOP : piste %d, image %d absentes de %s" % (piste, image, csvs[0]))


def preparer(dossier, piste, image):
    """Prépare l'image comme SIFT la reçoit, avec ses points actuels, et vérifie qu'ils sont ceux de fonctions_sift.points_sift.

    Args:
        dossier (str): dossier qui contient *_recadrages_orientes.csv.
        piste (int): numéro de piste.
        image (int): numéro d'image.

    Returns:
        tuple: (image prétraitée, masque prétraité, réglages, points actuels).
    """
    fichier_image, fichier_masque = chemins_de_l_image(dossier, piste, image)
    im, m = ST.pretraiter(fichier_image, fichier_masque)
    tops = points_gardes(im, m, ST.REGLAGES)
    de_reference, _ = ST.points_sift(im, m)
    communs = sum((Counter(map(cle, tops)) & Counter(map(cle, de_reference))).values())
    print("image %dx%d px ; points actuels : %d ; communs avec fonctions_sift.points_sift : %d sur %d" % (im.shape[1], im.shape[0], len(tops), communs, len(de_reference)))
    return im, m, ST.REGLAGES, tops


def boite_du_rectangle(extents, forme):
    """Convertit le rectangle tracé à la souris en boîte de pixels entiers, ramenée dans l'image.

    Args:
        extents (tuple): (xmin, xmax, ymin, ymax) tracés à la souris (activer_le_trace).
        forme (tuple): (hauteur, largeur) de l'image.

    Returns:
        tuple: (x0, y0, x1, y1) ; lève ValueError si aucun rectangle n'est tracé.
    """
    xmin, xmax, ymin, ymax = extents
    h, w = forme
    boite = (max(0, int(np.floor(xmin))), max(0, int(np.floor(ymin))), min(w, int(np.ceil(xmax))), min(h, int(np.ceil(ymax))))
    if boite[2] - boite[0] < 2 or boite[3] - boite[1] < 2:
        raise ValueError("Aucune boîte : clique et glisse sur l'image pour tracer un rectangle.")
    return boite


def verifier_boite(boite, forme):
    """Arrête le programme si la boîte donnée en ligne de commande sort de l'image.

    Args:
        boite (list): [x0, y0, x1, y1] en pixels de l'image de 700 px.
        forme (tuple): (hauteur, largeur) de l'image.

    Returns:
        tuple: la boîte (x0, y0, x1, y1).
    """
    x0, y0, x1, y1 = boite
    h, w = forme
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        sys.exit("STOP : boîte %s hors de l'image de %d x %d px (il faut 0 <= x0 < x1 <= %d et 0 <= y0 < y1 <= %d)" % (boite, w, h, w, h))
    return (x0, y0, x1, y1)


def chemin_neuf(dossier, nom):
    """Donne le chemin d'un fichier de sortie et arrête le programme s'il existe déjà.

    Args:
        dossier (str): dossier de sortie.
        nom (str): nom du fichier.

    Returns:
        str: le chemin.
    """
    chemin = os.path.join(dossier, nom)
    if os.path.exists(chemin):
        sys.exit("STOP : " + chemin + " existe déjà (rien n'est écrasé)")
    return chemin


def fond(ax, im, tops, titre):
    """Dessine sur ax l'image que SIFT reçoit, sa grille (traits épais tous les 50 px, fins tous les 10 px) et les points actuels.

    Args:
        ax (matplotlib.axes.Axes): le dessin.
        im (np.ndarray): image prétraitée.
        tops (list): points actuels (cercles orange).
        titre (str): titre de la figure.

    Returns:
        None.
    """
    h, w = im.shape
    ax.imshow(im, cmap="gray", vmin=0, vmax=255)
    ax.set_xticks(range(0, w + 1, 50))
    ax.set_yticks(range(0, h + 1, 50))
    ax.set_xticks(range(0, w + 1, 10), minor=True)
    ax.set_yticks(range(0, h + 1, 10), minor=True)
    ax.grid(True, which="major", color="#999999", lw=0.6)
    ax.grid(True, which="minor", color="#555555", lw=0.25)
    ax.set_xlabel("x (pixels de l'image de 700 px)")
    ax.set_ylabel("y (pixels de l'image de 700 px)")
    if tops:
        k = ax.figure.get_figwidth() * 72 / w          # points d'impression par pixel de l'image
        ax.scatter([q.pt[0] for q in tops], [q.pt[1] for q in tops], s=[(q.size * k) ** 2 for q in tops], facecolors="none", edgecolors="orange", linewidths=0.8, label="points actuels (%d)" % len(tops))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_title(titre)


def dessiner(im, tops, boite, trouves, titre, chemin):
    """Écrit l'image avec la grille, les points actuels, la boîte et les points trouvés dans la boîte.

    Args:
        im (np.ndarray): image prétraitée.
        tops (list): points actuels (orange).
        boite (tuple): (x0, y0, x1, y1), tracée en jaune.
        trouves (list): points trouvés dans la boîte (vert).
        titre (str): titre de la figure.
        chemin (str): fichier PNG à écrire.

    Returns:
        None.
    """
    h, w = im.shape
    fig = Figure(figsize=(14, 14 * h / w + 1.3))
    ax = fig.subplots()
    fond(ax, im, tops, titre)
    if trouves:
        k = fig.get_figwidth() * 72 / w
        ax.scatter([q.pt[0] for q in trouves], [q.pt[1] for q in trouves], s=[(q.size * k) ** 2 for q in trouves], facecolors="none", edgecolors="lime", linewidths=1.6, label="points trouvés dans la boîte (%d)" % len(trouves))
    if boite is not None:
        x0, y0, x1, y1 = boite
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="yellow", lw=1.5, label="boîte"))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=False)
    fig.savefig(chemin, dpi=110, bbox_inches="tight")


def ecrire_resultats(im, m, R, tops, piste, image, boite, sortie):
    """Refait SIFT dans la boîte, écrit la figure et le CSV des points trouvés.

    Args:
        im (np.ndarray): image prétraitée.
        m (np.ndarray): masque prétraité.
        R (dict): réglages.
        tops (list): points actuels.
        piste (int): numéro de piste.
        image (int): numéro d'image.
        boite (tuple): (x0, y0, x1, y1).
        sortie (str): dossier de sortie (créé s'il manque).

    Returns:
        str: chemin de la figure écrite.
    """
    os.makedirs(sortie, exist_ok=True)
    suffixe = "%d_%d_%d_%d_%d_%d" % ((piste, image) + tuple(boite))
    trouves = points_gardes(im, m, R, boite)
    dans_top = {cle(q) for q in tops}
    dans_boite = sum(boite[0] <= q.pt[0] < boite[2] and boite[1] <= q.pt[1] < boite[3] for q in tops)
    print("boîte %s : %d points parmi les %d actuels ; avec la détection limitée à la boîte : %d points" % (boite, dans_boite, len(tops), len(trouves)))
    figure = chemin_neuf(sortie, "image_boite_%s.png" % suffixe)
    fichier_csv = chemin_neuf(sortie, "points_boite_%s.csv" % suffixe)
    dessiner(im, tops, boite, trouves, "Piste %d, image %d : détection limitée à la boîte" % (piste, image), figure)
    with open(fichier_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rang_dans_la_boite", "x_px", "y_px", "taille_px", "contraste", "dans_le_top_100_actuel"])
        for rang, q in enumerate(trouves, 1):
            w.writerow([rang, round(q.pt[0], 1), round(q.pt[1], 1), round(q.size, 1), round(q.response, 6), "oui" if cle(q) in dans_top else "non"])
    return figure


def activer_le_trace(fig, ax, forme):
    """Permet de tracer la boîte à la souris sur une figure ipympl, sans redessiner l'image pendant le glissement.

    Pendant le glissement, le navigateur dessine seul un cadre gris (message « rubberband » d'ipympl, celui de l'outil de zoom) ; au relâchement, le rectangle jaune est dessiné une fois.
    Un nouveau glissement remplace la boîte ; un simple clic ne change rien.

    Args:
        fig (matplotlib.figure.Figure): la figure.
        ax (matplotlib.axes.Axes): l'axe qui montre l'image.
        forme (tuple): (hauteur, largeur) de l'image.

    Returns:
        dict: {"extents": None, puis (xmin, xmax, ymin, ymax) en pixels de l'image après chaque tracé}.
    """
    h, w = forme
    trace, debut = dict(extents=None), []
    jaune = ax.add_patch(Rectangle((0, 0), 0, 0, fill=False, edgecolor="yellow", linewidth=2, visible=False))

    def appui(e):
        """Note le point de départ du tracé."""
        debut[:] = [(e.x, e.y, e.xdata, e.ydata)] if e.inaxes is ax and e.button == 1 else []

    def mouvement(e):
        """Montre le cadre gris pendant le glissement."""
        if debut:
            fig.canvas.send_event("rubberband", x0=debut[0][0], y0=debut[0][1], x1=e.x, y1=e.y)

    def relache(e):
        """Garde la boîte et la dessine en jaune."""
        if not debut:
            return
        fig.canvas.send_event("rubberband", x0=-1, y0=-1, x1=-1, y1=-1)             # efface le cadre gris
        xb, yb = ax.transData.inverted().transform((e.x, e.y))                       # marche aussi si la souris est sortie de l'image
        x0, x1 = sorted(np.clip([debut[0][2], xb], 0, w))
        y0, y1 = sorted(np.clip([debut[0][3], yb], 0, h))
        debut.clear()
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        trace["extents"] = (x0, x1, y0, y1)
        jaune.set_bounds(x0, y0, x1 - x0, y1 - y0)
        jaune.set_visible(True)
        fig.canvas.draw_idle()

    for nom, f in [("button_press_event", appui), ("motion_notify_event", mouvement), ("button_release_event", relache)]:
        fig.canvas.mpl_connect(nom, f)
    return trace


def ouvrir_la_carte(dossier, piste, image):
    """Dans un carnet JupyterLab (après %matplotlib widget) : affiche l'image quadrillée, où l'opérateur trace la boîte à la souris.

    Args:
        dossier (str): dossier qui contient *_recadrages_orientes.csv.
        piste (int): numéro de piste.
        image (int): numéro d'image.

    Returns:
        dict: la carte (image, masque, réglages, points actuels, boîte tracée) ; à garder dans une variable et à passer à lancer_dans_la_boite.
    """
    import matplotlib.pyplot as plt
    im, m, R, tops = preparer(dossier, piste, image)
    fig, ax = plt.subplots(figsize=(14, 14 * im.shape[0] / im.shape[1] + 1.3))
    fig.canvas.toolbar_visible = False          # la barre d'outils (zoom, déplacement) prendrait les clics du tracé
    fig.canvas.header_visible = False
    fond(ax, im, tops, "Piste %d, image %d : trace une boîte à la souris autour de la zone à regarder" % (piste, image))
    trace = activer_le_trace(fig, ax, im.shape)
    return dict(im=im, m=m, R=R, tops=tops, piste=piste, image=image, dossier=dossier, trace=trace)


def lancer_dans_la_boite(carte, sortie):
    """Lit la boîte tracée, refait SIFT dedans, écrit la figure et le CSV, affiche la figure et la commande qui refait la même chose.

    Args:
        carte (dict): ce que rend ouvrir_la_carte.
        sortie (str): dossier de sortie.

    Returns:
        None.
    """
    from IPython.display import Image, display
    boite = boite_du_rectangle(carte["trace"]["extents"] or (0, 0, 0, 0), carte["im"].shape)
    figure = ecrire_resultats(carte["im"], carte["m"], carte["R"], carte["tops"], carte["piste"], carte["image"], boite, sortie)
    print("Pour refaire la même chose en ligne de commande :")
    print("%s %s --recadrages-dossier %s --piste %d --image %d --sortie %s_bis --boite %d %d %d %d" % ((sys.executable, os.path.abspath(__file__), carte["dossier"], carte["piste"], carte["image"], sortie) + boite))
    display(Image(figure))


def autotest():
    """Contrôle sur une image inventée : sept taches fortes hors boîte, une tache faible dans la boîte, un animal rectangulaire.

    Args:
        Aucun.

    Returns:
        None. Échoue (assert) si un contrôle est faux.
    """
    R = dict(contraste=0.02, arete=30, taille_max_px=40.0, points=5)
    im = np.full((300, 700), 100, np.uint8)
    m = np.zeros_like(im)
    m[20:280, 20:680] = 255
    for x, y in [(100, 80), (200, 200), (300, 100), (400, 220), (500, 90), (150, 150), (30, 150)]:
        cv2.circle(im, (x, y), 6, 255, -1)
    cv2.circle(im, (550, 150), 6, 140, -1)
    im = cv2.GaussianBlur(im, (0, 0), 2)
    boite = (520, 120, 580, 180)
    bord = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    sans = points_gardes(im, m, R)
    avec = points_gardes(im, m, R, boite)
    proche = lambda pts: any(abs(q.pt[0] - 550) < 8 and abs(q.pt[1] - 150) < 8 for q in pts)
    assert 0 < len(sans) <= R["points"], "sans boîte : au plus %d points" % R["points"]
    assert not proche(sans), "sans boîte : la tache faible ne doit pas être dans les %d premiers" % R["points"]
    assert avec and all(boite[0] <= q.pt[0] < boite[2] and boite[1] <= q.pt[1] < boite[3] for q in avec), "avec boîte : tous les points dans la boîte"
    assert proche(avec), "avec boîte : la tache faible reçoit un point"
    assert all(bord[int(q.pt[1]), int(q.pt[0])] >= q.size for q in sans + avec), "distance au bord mesurée sur le masque entier"
    assert boite_du_rectangle((10.4, 50.2, 20.1, 60.9), im.shape) == (10, 20, 51, 61), "rectangle tracé : arrondi vers l'extérieur"
    assert boite_du_rectangle((-5, 900, -3, 400), im.shape) == (0, 0, 700, 300), "rectangle tracé : ramené dans l'image"
    try:
        boite_du_rectangle((0, 0, 0, 0), im.shape)
        raise AssertionError("rectangle vide : doit être refusé")
    except ValueError:
        pass
    from matplotlib.backend_bases import MouseEvent
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.imshow(im)
    ax.set_xlim(0, 700)
    ax.set_ylim(300, 0)
    canvas.draw()
    messages = []
    canvas.send_event = lambda nom, **k: messages.append(nom)      # remplace le navigateur
    trace = activer_le_trace(fig, ax, im.shape)

    def souris(nom, xy, bouton=1):                                  # la souris donne des pixels entiers : 1 pixel = environ 1,4 px de l'image
        x, y = ax.transData.transform(xy)
        canvas.callbacks.process(nom, MouseEvent(nom, canvas, x, y, bouton))
    souris("button_press_event", (100.4, 50.2)); souris("motion_notify_event", (200, 100)); souris("button_release_event", (300.7, 150.9))
    assert np.allclose(trace["extents"], (100.4, 300.7, 50.2, 150.9), atol=2) and messages == ["rubberband", "rubberband"], "glissement : un cadre pendant le mouvement, puis effacé au relâchement"
    souris("button_press_event", (400, 100)); souris("button_release_event", (400, 100))
    assert np.allclose(trace["extents"], (100.4, 300.7, 50.2, 150.9), atol=2), "un simple clic ne change pas la boîte"
    souris("button_press_event", (650, 250)); souris("button_release_event", (900, 400))
    assert np.allclose(trace["extents"], (650, 700, 250, 300), atol=2), "souris sortie de l'image : boîte ramenée dans l'image"
    with tempfile.TemporaryDirectory() as t:
        figure = ecrire_resultats(im, m, R, sans, 4, 424, boite, t)
        lignes = open(glob.glob(os.path.join(t, "points_boite_*.csv"))[0]).read().splitlines()
        assert os.path.getsize(figure) > 1000 and len(lignes) == 1 + len(avec), "figure et CSV écrits, un point par ligne"
        assert all(l.endswith(",non") for l in lignes[1:]), "les points de la tache faible n'étaient pas dans les points actuels"
    print("autotest OK : sans boîte %d points (tache faible absente), avec boîte %d points (tache faible présente), figure et CSV écrits" % (len(sans), len(avec)))


def main():
    """Lit les options et écrit la figure quadrillée, ou les points de la boîte.

    Args:
        Aucun (la ligne de commande).

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(description="SIFT limité à une boîte tracée à la main.")
    ap.add_argument("--recadrages-dossier", help="dossier qui contient *_recadrages_orientes.csv")
    ap.add_argument("--piste", type=int)
    ap.add_argument("--image", type=int)
    ap.add_argument("--sortie", help="dossier de sortie")
    ap.add_argument("--boite", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="boîte en pixels de l'image de 700 px (lue sur la figure quadrillée)")
    ap.add_argument("--autotest", action="store_true")
    a = ap.parse_args()
    if a.autotest:
        return autotest()
    if None in (a.recadrages_dossier, a.piste, a.image, a.sortie):
        ap.error("il faut --recadrages-dossier, --piste, --image et --sortie")
    im, m, R, tops = preparer(a.recadrages_dossier, a.piste, a.image)
    if a.boite is None:
        os.makedirs(a.sortie, exist_ok=True)
        dessiner(im, tops, None, [], "Piste %d, image %d : image reçue par SIFT et ses %d points" % (a.piste, a.image, len(tops)), chemin_neuf(a.sortie, "image_%d_%d_quadrillage.png" % (a.piste, a.image)))
        print("Lire sur la figure les coordonnées de la boîte, puis relancer avec --boite X0 Y0 X1 Y1 (ou tracer la boîte à la souris dans le carnet).")
        return
    ecrire_resultats(im, m, R, tops, a.piste, a.image, verifier_boite(a.boite, im.shape), a.sortie)


if __name__ == "__main__":
    main()
