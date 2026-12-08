"""Rôle   : vérifie SIFT dans chaque piste : paires, inliers, sorties.
Entrée : des données fictives, créées par le test.
Sortie : des lignes « OK » ; arrêt au premier contrôle raté.
Usage  : python tests/test_points_cles_dans_la_piste.py
"""
import csv, json, os, sys, tempfile
import numpy as np
import cv2
ICI = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "etapes", "3_sift"))   # dossier des programmes testés
sys.path.insert(0, ICI)
import points_cles_dans_la_piste as S
import fonctions_sift as ST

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

with tempfile.TemporaryDirectory() as tmp:
    rng = np.random.default_rng(7)
    fonds = {"V1": base(rng), "V2": base(rng)}          # deux pistes d'animaux différents
    N = 12                                              # frames par piste, 1 image / 2 s : écarts de 2 s à 22 s
    rec = os.path.join(tmp, "rec"); os.makedirs(os.path.join(rec, "recadrages")); os.makedirs(os.path.join(rec, "masques"))
    lignes, notees = [], []
    for v, fond in fonds.items():
        for i in range(1, N + 1):
            nom = "%s_%d" % (v, i)
            cv2.imwrite(os.path.join(rec, "recadrages", nom + ".png"), vue(fond, rng.normal(0, 3), 1 + rng.normal(0, 0.02), rng)); np.save(os.path.join(rec, "masques", nom + ".npy"), masque())
            lignes.append(dict(video=v, piste="1", image=i, temps_s=2 * i, fichier_recadrage="recadrages/%s.png" % nom,
                               fichier_masque="masques/%s.npy" % nom))
            notees.append([v, 1, i, 2 * i, 0.0, i])
    notees.append(["V1", 1, 99, 200, 0.0, 99])           # frame notée SANS recadrage : doit être comptée à part
    with open(os.path.join(rec, "recadrages_orientes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0])); w.writeheader(); w.writerows(lignes)
    sc = os.path.join(tmp, "notees.csv")
    with open(sc, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "piste", "image", "temps_s", "score", "rang"]); w.writerows(notees)
    argv = ["--scores-csv", sc, "--recadrages-dossier", rec, "--processus", "2", "--nb-paires", "2"]

    # --- construction et paires
    #    Pourquoi : cette étape ne compare que des images d'une même piste ; une paire entre deux pistes changerait
    #    ses chiffres.
    a = S.argparse.Namespace(scores_csv=sc, recadrages_dossier=rec)
    images, sans = S.construire(a)
    I, J = S.paires(images)
    controle("images : 24 frames avec recadrage, la frame sans recadrage est comptée à part (V1 p1 : 1)",
             len(images) == 2 * N and sans == {("V1", "1"): 1})
    controle("paires : toutes les paires d'une même piste (2 x 66 = 132), jamais entre deux pistes",
             len(I) == 2 * N * (N - 1) // 2 and all(images[i]["video"] == images[j]["video"] and i < j for i,
                                                    j in zip(I, J)))

    # --- mêmes inliers que fonctions_sift.py avec 100 points
    #    Pourquoi : les étapes 3 et 4 utilisent la même fonction fonctions_sift.sens_detail ; on vérifie qu'elles trouvent
    #    les mêmes inliers.
    ST.REGLAGES["points"] = 100
    ext = [ST.extraire(im["fichier"], im["masque"]) for im in images]
    ST.PTS, ST.DES, ST.LONG = [e[0] for e in ext], [e[1] for e in ext], [e[2] for e in ext]
    controle("100 points au plus par image (SIFT trouve plus de 100 points sur ces textures : la limite agit)",
             max(len(p) for p in ST.PTS) == 100)
    paq = S._paquet(list(zip(I[:8], J[:8])))
    bf = cv2.BFMatcher(cv2.NORM_L2)
    ref = [[ST.sens_detail(int(a), int(b), bf)["inliers"] for a, b in ((i, j), (j, i))] for i, j in zip(I[:8], J[:8])]
    controle("mêmes inliers dans les deux sens que fonctions_sift.sens_detail sur 8 paires",
             all(paq[k, 0] == ref[k][0] and paq[k, 2] == ref[k][1] for k in range(8)))
    controle("appariements de Lowe >= inliers dans chaque sens",
             (paq[:, 1] >= paq[:, 0]).all() and (paq[:, 3] >= paq[:, 2]).all())

    # --- programme entier
    #    Pourquoi : on lance le programme entier : il écrit toutes ses sorties, refuse un dossier existant et n'écrit
    #    rien avec --estimer.
    sortie = os.path.join(tmp, "sortie")
    S.main(argv + ["--sortie", sortie])
    attendus = {"parametres.json", "images.csv", "paires.npz", "qualite_par_image.csv", "resume.md", "planches"}
    controle("programme entier : fichiers de sortie et dossier planches", attendus <= set(os.listdir(sortie)))
    p = np.load(os.path.join(sortie, "paires.npz"))
    controle("paires.npz : 132 paires, écart dt = différence des temps",
             len(p["i"]) == 132 and np.allclose(p["dt"],
                                                np.abs(np.array([im["temps_s"] for im in images])[p["i"]] - np.array([im["temps_s"] for im in images])[p["j"]])))
    q = list(csv.DictReader(open(os.path.join(sortie, "qualite_par_image.csv"), encoding="utf-8")))
    controle("qualité par image : 24 lignes, 11 partenaires à 1 s ou plus, au plus 100 points",
             len(q) == 24 and all(int(float(r["n_partenaires_ecart1s"])) == 11 and int(r["points_sift"]) <= 100 for r in q))
    controle("qualité par image : partenaires à 5 s ou plus = 11 moins ceux à 2 s et 4 s (7 au milieu de la piste, 9 "
             "aux bords)", all(7 <= int(float(r["n_partenaires_ecart5s"])) <= 9 for r in q))
    controle("fond commun dans une piste : les inliers moyens sont nettement positifs",
             np.mean([float(r["inliers_moyens_ecart1s"]) for r in q]) > 10)
    controle("succès <= essais : total d'inliers <= total d'appariements de Lowe",
             all(float(r["inliers_total_ecart1s"]) <= float(r["appariements_lowe_total_ecart1s"]) for r in q))
    pl = sorted(os.listdir(os.path.join(sortie, "planches")))
    controle("planches : une image PNG par piste (V1_p1, V2_p1), lisible",
             pl == ["V1_p1.png", "V2_p1.png"] and cv2.imread(os.path.join(sortie, "planches", pl[0])) is not None)
    im = cv2.imread(os.path.join(sortie, "planches", "V1_p1.png"))
    controle("planche : 2 paires empilées (plus haute qu'une paire seule, bandeau compris)",
             im.shape[0] > 2 * 34 and im.shape[1] > 400)
    par = json.load(open(os.path.join(sortie, "parametres.json"), encoding="utf-8"))
    controle("parametres.json : 100 points, empreintes des deux programmes, images sans recadrage notées",
             par["points"] == 100 and par["reglages_sift"]["points"] == 100 and len(par["empreinte_programme"]) == 16 and par["sans_recadrage"] == {"V1|1": 1})
    try:
        S.main(argv + ["--sortie", sortie]); refuse = False
    except SystemExit:
        refuse = True
    controle("un dossier de sortie existant n'est jamais écrasé", refuse)
    S.main(argv + ["--sortie", os.path.join(tmp, "jamais"), "--estimer"])
    controle("--estimer n'écrit rien", not os.path.exists(os.path.join(tmp, "jamais")))
print("\n%d contrôles sur données fictives, tous OK." % n)
