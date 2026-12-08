#!/usr/bin/env python3
"""Rôle   : vérifie la géométrie des recadrages : taille, tête à droite, bord de l'image.
Entrée : des données fictives, créées par le test.
Sortie : des lignes « OK » ; arrêt au premier contrôle raté.
Usage  : python tests/test_recadrages_orientes.py
"""
import csv, json, os, subprocess, sys, tempfile
import numpy as np
import cv2

ICI = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "etapes", "2_frame_selection"))   # dossier des programmes testés
sys.path.insert(0, ICI)
import recadrages_orientes as RO
from orienter_masques import orienter, charger_masque, analyser_forme


def verifier(condition, message):
    """Affiche OK ou STOP pour message ; arrête le test si condition est fausse."""
    print(("OK   " if condition else "STOP ") + message)
    if not condition:
        sys.exit(1)


def ellipse(cx, cy, a, b, n=120):
    """Rend les n points d'une ellipse de centre (cx, cy) et de demi-axes a, b."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + a * np.cos(t), cy + b * np.sin(t)], axis=1)


def dugong(angle=0.0, centre=(800.0, 500.0)):
    """Rend les polygones d'un dugong fictif tourné de angle degrés et placé en centre, en pixels 1920."""
    formes = [ellipse(300, 150, 150, 50), np.array([[430, 140], [520, 140], [520, 160], [430, 160]], float),
              ellipse(540, 150, 15, 60)]
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    R = np.array([[c, -s], [s, c]])
    return [(f - [300, 150]) @ R.T + np.array(centre, float) for f in formes]


def image_4k(polys, echelle=2.0):
    """Rend une image 4K fictive : fond en dégradé, corps rouge, pédoncule et nageoire bleus (pour savoir où est la tête)."""
    x = np.linspace(90, 130, 3840, dtype=np.float32)
    img = np.repeat(np.stack([x, x, x], axis=1)[None, :, :], 2160, axis=0).astype(np.uint8)
    for k, p in enumerate(polys):
        cv2.fillPoly(img, [np.round(p * echelle).astype(np.int32)], (40, 40, 200) if k == 0 else (200, 40, 40))
    return img


class FauxCap:
    """Imite cv2.VideoCapture : get(), grab(), retrieve(), release()."""
    def __init__(self, image, fps=30.0, nb=20):
        """Crée une fausse vidéo qui rend toujours image (fps images par seconde, nb images)."""
        self.image, self.fps, self.nb, self.courant = image, fps, nb, -1

    def get(self, prop):
        """Rend la cadence ou la largeur de la fausse vidéo selon prop."""
        return {cv2.CAP_PROP_FPS: self.fps, cv2.CAP_PROP_FRAME_WIDTH: float(self.image.shape[1])}.get(prop, 0.0)

    def release(self):
        """Ne fait rien (comme cv2.VideoCapture.release)."""
        pass

    def grab(self):
        """Passe à l'image suivante ; rend False en fin de vidéo."""
        if self.courant + 1 >= self.nb:
            return False
        self.courant += 1
        return True

    def retrieve(self):
        """Rend (True, image courante)."""
        return True, self.image


def fabriquer_masques(dossier, polys, images=(0, 3)):
    """Écrit un frame_<n>.npy fictif ({1: polys}) dans dossier pour chaque n de images."""
    os.makedirs(dossier)
    for n in images:
        np.save(os.path.join(dossier, f"frame_{n}.npy"), {1: polys}, allow_pickle=True)


def iou(a, b):
    """Rend l'IoU de deux masques booléens a et b."""
    return float((a & b).sum()) / max(1, float((a | b).sum()))


POLYS = dugong(35.0)
IMG = image_4k(POLYS)
infos, corps = RO.corps_oriente(POLYS, 2.0)
origine = np.vstack(POLYS).min(axis=0) - RO.MARGE_DESSIN              # expression indépendante de RO.origine_du_masque
verifier(infos is not None and set(np.unique(corps)) <= {0, 1},
         "animal fictif : orienté, corps en 0/1")
_, corps2 = RO.corps_oriente([p + [700.0, 0.0] for p in POLYS], 2.0)
verifier(abs(int(corps2.sum()) - int(corps.sum())) <= 0.01 * corps.sum(),
         "décalé de 700 px : aire du corps %d contre %d" % (corps2.sum(), corps.sum()))
verifier(np.allclose(RO.origine_du_masque(POLYS), origine), "origine_du_masque = min des sommets - MARGE_DESSIN")

# 0. masque très mince (40 x 12 px) : l'érosion ne laisse qu'une ligne -> écarté, pas de division par zéro
#    Pourquoi : un seul masque de ce genre arrêtait toute la chaîne.
mince = [np.array([[100, 100], [140, 100], [140, 112], [100, 112]], float)]
verifier(RO.corps_oriente(mince, 2.0) == (None, None), "masque mince : écarté")

# 1. recadrage 4K : même résultat qu'un appel direct de orienter() (à l'échelle de travail 2)
#    Pourquoi : la transformation reportée sur l'image de la vidéo est vérifiée au pixel près.
forme = (int(np.ceil((np.vstack(POLYS)[:, 1].max() - origine[1] + RO.MARGE_DESSIN) * 2.0)) + 1,
         int(np.ceil((np.vstack(POLYS)[:, 0].max() - origine[0] + RO.MARGE_DESSIN) * 2.0)) + 1)
masque = charger_masque([p - origine for p in POLYS], forme, 2.0)
direct = orienter(masque, RO.MARGE_PX, analyser_forme(masque))["infos"]
M, taille = RO.matrice(infos, origine, 2.0)
R = np.array([[infos["matrice_a"], infos["matrice_b"]], [infos["matrice_c"], infos["matrice_d"]]])
# translation dans les coordonnées du masque redessiné
t_travail = M[:, 2] + R @ (2.0 * origine)
verifier(np.allclose(t_travail, [direct["matrice_tx"], direct["matrice_ty"]], atol=2e-3),
         "translation = appel direct de orienter() (%s contre %s)" % (np.round(t_travail, 3),
                                                                                 [direct["matrice_tx"], direct["matrice_ty"]]))
verifier(taille == (direct["recadrage_largeur_px"], direct["recadrage_hauteur_px"]),
         "taille %s = appel direct" % (taille,))

# 2. géométrie : le corps (rétréci de MARGE_PX) coïncide avec l'animal entier redessiné sur l'image 4K, passé par la
#    même matrice, puis rétréci
#    Pourquoi : un décalage de quelques pixels ferait mesurer la zone du dos au mauvais endroit ; un décalage de 6 px
#    est détecté.
plein = np.zeros((2160, 3840), np.uint8)
for p in POLYS:
    cv2.fillPoly(plein, [np.round(p * 2.0).astype(np.int32)], 255)
corps_pad = corps > 0
noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RO.MARGE_PX + 1,) * 2)


def iou_geometrie(matrice_testee):
    """Rend l'IoU entre le corps recadré et l'animal entier passé par matrice_testee (pour détecter un décalage)."""
    # on rétrécit avant de découper : le bord du recadrage est plus près du corps que l'érosion
    cible = cv2.warpAffine(cv2.erode(plein, noyau), matrice_testee, taille, flags=cv2.INTER_NEAREST) > 0
    xs = np.nonzero(corps_pad.any(axis=0))[0]
    # on laisse de côté la bande de la coupe au cou, où l'érosion du corps coupé diffère
    a, b = xs.min() + 14, xs.max() + 1
    return iou(cible[:, a:b], corps_pad[:, a:b])


bon = iou_geometrie(M)
M6 = M.copy()
M6[:, 2] += 6
verifier(bon >= 0.97, "géométrie : IoU corps / animal redessiné = %.3f (>= 0,97)" % bon)
verifier(iou_geometrie(M6) < bon - 0.02,
         "géométrie : un décalage de 6 px est détecté (IoU %.3f contre %.3f)" % (iou_geometrie(M6), bon))

with tempfile.TemporaryDirectory() as t:
    masques = os.path.join(t, "masques")
    fabriquer_masques(masques, POLYS)
    lignes = [dict(video="DJI_0507", piste=1, image=n, temps_s=n / 30.0) for n in (0, 3)]
    s4k = os.path.join(t, "s4k")
    lig4, c4 = RO.traiter_video("DJI_0507", lignes, "faux.mp4", masques, s4k, ouvrir=lambda chemin: FauxCap(IMG))
    verifier(len(lig4) == 2 and not any(c4.values()), "2 masques recadrés, aucun écarté : %s" % c4)
    rec4 = cv2.imread(os.path.join(s4k, lig4[0]["fichier_recadrage"]), cv2.IMREAD_UNCHANGED)
    m4 = np.load(os.path.join(s4k, lig4[0]["fichier_masque"]))
    verifier(rec4.ndim == 3 and rec4.shape[2] == 3 and m4.dtype == bool and m4.shape == rec4.shape[:2],
             "PNG en couleur et masque booléen de même taille : %s, %s" % (rec4.shape, m4.shape))
    verifier((rec4.shape[1], rec4.shape[0]) == taille, "taille du recadrage %s = taille annoncée %s" % (rec4.shape[:2], taille))
    # 3. la tête à droite : la queue, passée par la transformation du recadrage, tombe à gauche, et le corps est là
    #    Pourquoi : la zone du dos se compte depuis la tête ; avec la tête du mauvais côté, la zone serait inversée.
    queue = np.vstack(POLYS[1:]).mean(axis=0) * 2.0                  # centre de la queue, en pixels 4K
    x_queue = float((M[:, :2] @ queue + M[:, 2])[0])
    verifier(x_queue < taille[0] / 2, "tête à droite : queue à x = %.0f, sur %d px de large" % (x_queue, taille[0]))
    rouge = (rec4[:, :, 2] > 150) & (rec4[:, :, 0] < 100)
    verifier(rouge.sum() > 1000, "corps présent dans le recadrage")
    # 6. masque absent, image absente
    #    Pourquoi : un fichier manquant est compté au lieu d'être ignoré.
    _, c = RO.traiter_video("DJI_0507", [dict(lignes[0], piste=2)], "faux.mp4", masques,
                            os.path.join(t, "s_sans_masque"), ouvrir=lambda chemin: FauxCap(IMG))
    verifier(c["sans_masque"] == 1, "piste absente du fichier de masques : comptée (%s)" % c)
    _, c = RO.traiter_video("DJI_0507", [dict(lignes[0], image=50)], "faux.mp4", masques,
                            os.path.join(t, "s_sans_image"), ouvrir=lambda chemin: FauxCap(IMG, nb=10))
    verifier(c["sans_image"] == 1, "image après la fin de la vidéo : comptée (%s)" % c)

    # 7. principal() de bout en bout (vidéo et chemins simulés) et refus
    #    Pourquoi : on lance le programme entier : fichiers écrits, dossier existant refusé.
    ancien = (RO.chemin_de_la_video, RO.nom_complet, RO.ImagesFlair)
    RO.chemin_de_la_video, RO.nom_complet, RO.ImagesFlair = (lambda nom: (masques, "faux.mp4", {})), (lambda v: v), (lambda chemin, temps: FauxCap(IMG))
    try:
        entree = os.path.join(t, "entree.csv")
        with open(entree, "w", newline="") as f:
            w = csv.DictWriter(f, ["video", "piste", "image", "temps_s"])
            w.writeheader()
            w.writerows(lignes)
        sortie = os.path.join(t, "sortie")
        RO.principal(["--masques-csv", entree, "--sortie", sortie])
        with open(os.path.join(sortie, "recadrages_orientes.csv"), newline="") as f:
            lecteur = csv.DictReader(f)
            rows = list(lecteur)
        prov = json.load(open(os.path.join(sortie, "provenance.json")))
        verifier(lecteur.fieldnames == RO.COLONNES and len(rows) == 2 and all(os.path.exists(os.path.join(sortie, r["fichier_recadrage"])) for r in rows),
                 "tableau : %d colonnes, 2 lignes, fichiers présents" % len(RO.COLONNES))
        verifier(prov["recadrages"] == 2 and prov["marge_erosion_px"] == RO.MARGE_PX and "recadrages_orientes.py" in prov["empreintes"],
                 "provenance.json : comptes, érosion, empreintes")

        def doit_s_arreter(argv, mot):
            """Lance principal(argv) et vérifie qu'il s'arrête avec un message qui contient mot."""
            try:
                RO.principal(argv)
            except SystemExit as e:
                verifier(mot in str(e), "refus : %s" % mot)
                return
            verifier(False, "devait s'arrêter : " + mot)
        doit_s_arreter(["--masques-csv", entree, "--sortie", sortie], "existe déjà")
        doit_s_arreter(["--masques-csv", os.path.join(t, "rien.csv"), "--sortie", os.path.join(t, "x")], "introuvable")
        vide = os.path.join(t, "vide.csv")
        with open(vide, "w") as f:
            f.write("video,piste,image,temps_s\n")
        doit_s_arreter(["--masques-csv", vide, "--sortie", os.path.join(t, "z")], "aucune vidéo")
    finally:
        RO.chemin_de_la_video, RO.nom_complet, RO.ImagesFlair = ancien

# 8. vraie vidéo à 29,97 images/s : le lecteur rend les mêmes images que la commande ffmpeg de FLAIR
#    Pourquoi : le masque n n'a de sens que sur l'image n ; une image voisine ferait mesurer les reflets à côté.
with tempfile.TemporaryDirectory() as t:
    video = os.path.join(t, "v.avi")
    ecrit = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 30000 / 1001, (320, 240))
    for k in range(60):
        ecrit.write(np.full((240, 320, 3), 10 + 4 * k, np.uint8))     # le niveau de gris dit le numéro d'image
    ecrit.release()
    numero = lambda image: int(round((float(image.mean()) - 10) / 4))
    for debut in (0.0, 0.5):
        subprocess.run([RO.ffmpeg(), "-v", "error", "-ss", str(debut), "-i", video, "-vf", "fps=10,scale=160:-2", "-q:v", "2",
                        "-start_number", "0", os.path.join(t, "%05d.jpg")], check=True)
        flair = [numero(cv2.imread(os.path.join(t, f))) for f in sorted(os.listdir(t)) if f.endswith(".jpg")]
        lecteur, lu = RO.ImagesFlair(video, dict(debut_s=debut, images_par_seconde=10)), []
        while lecteur.grab():
            lu.append(numero(lecteur.retrieve()[1]))
        lecteur.release()
        verifier(len(lu) > 10 and lu == flair, "début %.1f s : %d images, les mêmes que FLAIR %s" % (debut, len(lu), lu[:6]))
        for f in os.listdir(t):
            if f.endswith(".jpg"):
                os.remove(os.path.join(t, f))
print("OK")
