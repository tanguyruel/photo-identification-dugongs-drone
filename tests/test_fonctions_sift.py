"""Rôle   : vérifie les fonctions SIFT et leurs inliers contre ceux du notebook SIFT de référence.
Entrée : des données fictives, créées par le test.
Sortie : des lignes « OK » ; arrêt au premier contrôle raté.
Usage  : python tests/test_fonctions_sift.py
"""
import os, sys, tempfile
import numpy as np
import cv2
ICI = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "etapes", "3_sift"))   # dossier des programmes testés
sys.path.insert(0, ICI)
import fonctions_sift as S

n = 0
def controle(nom, cond):
    """Vérifie la condition cond et affiche « OK n : nom » (arrêt sinon)."""
    global n
    assert cond, "ÉCHEC : " + nom
    n += 1
    print("OK %d : %s" % (n, nom))

def base(rng, h=420, w=800):
    """Rend un fond texturé fictif (bruit flouté) de taille h x w."""
    return cv2.GaussianBlur((rng.random((h, w)) * 255).astype(np.float32), (0, 0), 2.0)

def vue(b, angle, echelle, rng, bruit=6):
    """Rend une vue du fond b tournée de angle, mise à l'échelle echelle et bruitée."""
    M = cv2.getRotationMatrix2D((b.shape[1] / 2, b.shape[0] / 2), angle, echelle)
    return np.clip(cv2.warpAffine(b, M, (b.shape[1], b.shape[0]), borderMode=cv2.BORDER_REFLECT) * 1.0 + rng.normal(0, bruit, b.shape), 0, 255).astype(np.uint8)

def masque(h=420, w=800):
    """Rend un masque elliptique booléen de taille h x w."""
    m = np.zeros((h, w), np.uint8); cv2.ellipse(m, (w // 2, h // 2), (w // 2 - 40, h // 2 - 40), 0, 0, 360, 1, -1); return m.astype(bool)

# --- catégories
#    Pourquoi : la catégorie d'une paire (même piste, même animal, animaux différents) dit si ses inliers comptent comme
#    un vrai ou un faux appariement.
a = dict(video="V1", piste="1", animal="x", vol="M1", temps_s=1.0)
def d(**k):
    """Rend une image fictive (dict) : celle de base, modifiée par les champs k."""
    return {**a, **k}
controle("catégorie A : même vidéo et même piste, coupée à 1 s",
         S.categorie(a, d(temps_s=1.5)) == "A_moins_1s" and S.categorie(a, d(temps_s=3.0)) == "A_1s_et_plus")
controle("catégories B1 / B2 : même animal, vidéos différentes, même vol ou non",
         S.categorie(a, d(video="V2")) == "B1" and S.categorie(a, d(video="V2", vol="M2")) == "B2")
controle("catégories C / D : animaux différents, même vidéo ou non ; même animal même vidéo piste différente = non "
         "compté",
         S.categorie(a, d(piste="2", animal="y")) == "C" and S.categorie(a, d(video="V2", animal="y")) == "D" and S.categorie(a, d(piste="2")) is None)
controle("identité inconnue : comptée seulement en A",
         S.categorie(d(animal="inconnu"), d(video="V2")) is None and S.categorie(d(animal="inconnu"), d(temps_s=9.0)) == "A_1s_et_plus")

with tempfile.TemporaryDirectory() as tmp:
    # --- équivalence avec le notebook SIFT de référence : 3 vues du même fond (fictif) + 3 autres fonds
    #    Pourquoi : les étapes 3 et 4 utilisent ces fonctions ; on vérifie qu'elles trouvent les mêmes inliers que le
    #    notebook SIFT de référence.
    rng = np.random.default_rng(5)
    dossier, dm = os.path.join(tmp, "img"), os.path.join(tmp, "msk"); os.makedirs(dossier); os.makedirs(dm)
    b1, b2 = base(rng), base(rng)
    vues = [("a1", vue(b1, 0, 1.0, rng)), ("a2", vue(b1, 4, 1.04, rng)), ("a3", vue(b1, -6, 0.97, rng)),
            ("b1", vue(b2, 0, 1.0, rng)), ("b2", vue(b2, 5, 1.03, rng)), ("c1", vue(base(rng), 0, 1.0, rng))]
    for nom, im in vues:
        cv2.imwrite(os.path.join(dossier, nom + ".png"), im); np.save(os.path.join(dm, nom + ".npy"), masque())
    # inliers du notebook SIFT de référence (programme retiré du dépôt), relevés sur ces 15 paires, OpenCV 4.10.0
    # shortcut: valeurs liées à la version d'OpenCV ; si OpenCV change, les relever de nouveau avant de conclure à une
    # erreur
    ref = {("a1", "a2"): 91, ("a1", "a3"): 85, ("a2", "a3"): 87, ("b1", "b2"): 64}
    ref = {(x, y): ref.get((x, y), 0) for i,
           x in enumerate(["a1", "a2", "a3", "b1", "b2", "c1"]) for y in ["a1", "a2", "a3", "b1", "b2", "c1"][i + 1:]}
    noms = [v[0] for v in vues]
    S.REGLAGES.update(points=150, taille_max_px=10.0)     # réglages avec lesquels la référence a été relevée
    ext = [S.extraire(os.path.join(dossier, x + ".png"), os.path.join(dm, x + ".npy")) for x in noms]
    S.PTS, S.DES, S.LONG = [e[0] for e in ext], [e[1] for e in ext], [e[2] for e in ext]
    mine = {}
    for i in range(len(noms)):
        for j in range(i + 1, len(noms)):
            mine[(noms[i], noms[j])] = max(S.sens_detail(a, b, cv2.BFMatcher(cv2.NORM_L2))["inliers"] for a, b in ((i, j), (j, i)))
    ref = {tuple(sorted(k)): v for k, v in ref.items()}; mine = {tuple(sorted(k)): v for k, v in mine.items()}
    controle("mêmes inliers que le notebook SIFT de référence sur les 15 paires fictives", ref == mine)
    S.REGLAGES.update(points=S.POINTS, taille_max_px=S.TAILLE_MAX_PX)
    controle("réglages de la chaîne : 100 points les plus contrastés, 7 px au plus", (S.POINTS, S.TAILLE_MAX_PX) == (100, 7.0))
    controle("le contrôle est utile : au moins une paire de vues du même fond a plus de 3 inliers, et une paire de "
             "fonds différents moins de 3", max(mine[("a1", "a2")], mine[("a1", "a3")]) > 3 and mine[("a1", "c1")] <= 3)
print("\n%d contrôles sur données fictives, tous OK." % n)
