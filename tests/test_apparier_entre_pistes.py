"""Rôle   : vérifie la sélection des paires et SIFT entre pistes (deux du même « animal »).
Entrée : des données fictives, créées par le test.
Sortie : des lignes « OK » ; arrêt au premier contrôle raté.
Usage  : python tests/test_apparier_entre_pistes.py
"""
import csv, json, os, sys, tempfile
import numpy as np
import cv2
ICI = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "etapes", "4_matching"))   # dossier des programmes testés
sys.path.insert(0, ICI)
sys.path.insert(0, os.path.join(ICI, "..", "3_sift"))   # fonctions_sift.py et points_cles_dans_la_piste.py sont dans 3_sift/
import apparier_entre_pistes as S
import points_cles_dans_la_piste as SA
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

def lire(chemin):
    """Lit le CSV chemin ; rend ses lignes."""
    return list(csv.DictReader(open(chemin, encoding="utf-8")))

with tempfile.TemporaryDirectory() as tmp:
    rng = np.random.default_rng(11)
    b1, b3 = base(rng), base(rng)
    fonds = {"V1": b1, "V2": b1, "V3": b3}
    N = 12
    rec = os.path.join(tmp, "rec"); os.makedirs(os.path.join(rec, "recadrages")); os.makedirs(os.path.join(rec, "masques"))
    lignes, notees = [], []
    for v, fond in fonds.items():
        for i in range(1, N + 1):
            nom = "%s_%d" % (v, i)
            cv2.imwrite(os.path.join(rec, "recadrages", nom + ".png"), vue(fond, rng.normal(0, 3), 1 + rng.normal(0, 0.02), rng)); np.save(os.path.join(rec, "masques", nom + ".npy"), masque())
            lignes.append(dict(video=v, piste="1", image=i, temps_s=2 * i, fichier_recadrage="recadrages/%s.png" % nom,
                               fichier_masque="masques/%s.npy" % nom))
            notees.append([v, 1, i, 2 * i, 0.0, i])
    with open(os.path.join(rec, "recadrages_orientes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0])); w.writeheader(); w.writerows(lignes)
    sc = os.path.join(tmp, "notees.csv")
    with open(sc, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "piste", "image", "temps_s", "score", "rang"]); w.writerows(notees)
    idc = os.path.join(tmp, "ident.csv")
    with open(idc, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "piste", "animal", "vol", "source"]); w.writerows([["V1", 1, "n9", "A", ""], ["V2", 1, "n9", "B", ""], ["V3", 1, "autre", "C", ""]])
    sift = os.path.join(tmp, "sift")
    SA.main(["--scores-csv", sc, "--recadrages-dossier", rec, "--sortie", sift, "--processus", "2", "--nb-paires", "1"])
    ST.PTS, ST.DES, ST.LONG = [], [], []
    argv = ["--dossiers-sift", sift, "--scores-csv", sc, "--recadrages-dossier", rec, "--identites", idc, "--paires", "5",
            "--top-inter", "5", "--processus", "2"]

    # --- sélection
    #    Pourquoi : les frames comparées entre pistes viennent de cette sélection ; elle est reproductible et respecte
    #    l'écart de 5 s.
    a = S.argparse.Namespace(scores_csv=sc, recadrages_dossier=rec)
    images, _ = SA.construire(a)
    p = np.load(os.path.join(sift, "paires.npz"))
    sel = S.selection(images, p, 5, 5.0)
    controle("sélection : 3 pistes, 5 paires chacune, toutes à 5 s ou plus d'écart",
             sorted(sel) == ["V1 p1", "V2 p1", "V3 p1"] and all(len(s["paires"]) == 5 for s in sel.values())
             and all(abs(images[i]["temps_s"] - images[j]["temps_s"]) >= 5 for s in sel.values() for i, j,
                     _ in s["paires"]))
    controle("sélection : inliers décroissants, frames sans doublon (au plus 10) et uniquement de la piste",
             all([v for _, _, v in s["paires"]] == sorted([v for _, _, v in s["paires"]], reverse=True) and len(s["frames"]) == len(set(s["frames"])) <= 10
             and all(images[f]["video"] + " p1" == k for f in s["frames"]) for k, s in sel.items()))
    controle("sélection : reproductible (même départage)", S.selection(images, p, 5, 5.0) == sel)
    controle("sélection : égalités à la coupure comptées (au moins 1 : la paire de la coupure elle-même)",
             all(s["egalites_a_la_coupure"] >= 1 for s in sel.values()))

    # --- programme entier
    #    Pourquoi : deux pistes du même animal sortent en tête l'une de l'autre, et une piste n'est jamais comparée à
    #    elle-même.
    sortie = os.path.join(tmp, "sortie")
    S.main(argv + ["--sortie", sortie])
    attendus = {"resume.md", "selection_par_piste.csv", "selection_paires_intra.csv", "frames_par_piste.csv",
                "matrice_inliers_total.csv", "matrice_paires.csv", "matrice_inliers_moyen.csv", "matrice_part_sup3.csv",
                "top20_interpistes_par_piste.csv", "paires_interpistes.npz", "parametres.json"}
    controle("programme entier : les 11 fichiers de sortie existent", attendus <= set(os.listdir(sortie)))
    fr = {k: len(v["frames"]) for k, v in sel.items()}
    nbm = lire(os.path.join(sortie, "matrice_paires.csv"))
    ligne = lambda m, a_: next(r for r in m if r["piste"] == a_)
    controle("paires inter-pistes : produit des nombres de frames, jamais intra-piste (diagonale vide)",
             int(float(ligne(nbm, "V1 p1")["V2 p1"])) == fr["V1 p1"] * fr["V2 p1"] and ligne(nbm, "V1 p1")["V1 p1"] == "" and int(float(ligne(nbm, "V3 p1")["V1 p1"])) == fr["V1 p1"] * fr["V3 p1"])
    tot = lire(os.path.join(sortie, "matrice_inliers_total.csv"))
    controle("matrice des totaux symétrique",
             all(ligne(tot, x)[y] == ligne(tot, y)[x] for x in ("V1 p1", "V2 p1", "V3 p1") for y in ("V1 p1", "V2 p1", "V3 p1") if x != y))
    moy = lire(os.path.join(sortie, "matrice_inliers_moyen.csv"))
    controle("même fond (V1 x V2) : inliers moyens par paire nettement plus grands qu'avec un autre fond (V1 x V3)",
             float(ligne(moy, "V1 p1")["V2 p1"]) > 3 * float(ligne(moy, "V1 p1")["V3 p1"]) + 1)
    top = lire(os.path.join(sortie, "top20_interpistes_par_piste.csv"))
    controle("top inter-pistes : 5 lignes par piste, inliers décroissants, jamais la même piste",
             all(len([t for t in top if t["piste"] == k]) == 5 for k in sel) and
             all([int(t["inliers"]) for t in top if t["piste"] == k] == sorted([int(t["inliers"]) for t in top if t["piste"] == k], reverse=True) for k in sel) and all(t["piste"] != t["autre_piste"] for t in top))
    controle("top inter-pistes de V1 : la meilleure paire est avec V2 (même fond), catégorie B2 (même animal, vols "
             "différents) ; avec V3 ce serait D",
             [t for t in top if t["piste"] == "V1 p1"][0]["autre_piste"] == "V2 p1" and [t for t in top if t["piste"] == "V1 p1"][0]["categorie"] == "B2")
    # mêmes inliers que fonctions_sift.sens_detail pour 3 paires du fichier
    q = np.load(os.path.join(sortie, "paires_interpistes.npz"))
    sous = [0, len(q["local_i"]) // 2, len(q["local_i"]) - 1]
    ext = {g: ST.extraire(images[g]["fichier"], images[g]["masque"]) for k in sous for g in (int(q["indice_i"][k]), int(q["indice_j"][k]))}
    ok = True
    for k in sous:
        gi, gj = int(q["indice_i"][k]), int(q["indice_j"][k])
        ST.PTS, ST.DES, ST.LONG = [ext[gi][0], ext[gj][0]], [ext[gi][1], ext[gj][1]], [ext[gi][2], ext[gj][2]]
        r = [ST.sens_detail(a, b, cv2.BFMatcher(cv2.NORM_L2))["inliers"] for a, b in ((0, 1), (1, 0))]
        ok &= (r[0] == q["inliers_i_vers_j"][k] and r[1] == q["inliers_j_vers_i"][k])
    controle("mêmes inliers dans les deux sens que fonctions_sift.sens_detail sur 3 paires", ok)
    par = json.load(open(os.path.join(sortie, "parametres.json"), encoding="utf-8"))
    controle("parametres.json : 100 points, départage écrit, empreintes des trois programmes",
             par["points"] == 100 and len(par["departage"]) == 4 and all(len(par[k]) == 16 for k in ("empreinte_programme", "empreinte_fonctions_sift", "empreinte_points_cles")))
    try:
        S.main(argv + ["--sortie", sortie]); refuse = False
    except SystemExit:
        refuse = True
    controle("un dossier de sortie existant n'est jamais écrasé", refuse)
    try:
        S.main(argv + ["--sortie", os.path.join(tmp, "autre"), "--points", "150"]); refuse = False
    except SystemExit:
        refuse = True
    controle("refus si --dossiers-sift a été calculé avec un autre nombre de points",
             refuse and not os.path.exists(os.path.join(tmp, "autre")))
    S.main(argv + ["--sortie", os.path.join(tmp, "jamais"), "--estimer"])
    controle("--estimer n'écrit rien", not os.path.exists(os.path.join(tmp, "jamais")))

    # --- plusieurs dossiers de SIFT : V1+V2 dans un dossier, V3 dans un autre -> mêmes matrices qu'avec un seul
    #    dossier
    #    Pourquoi : un lot réparti en plusieurs dossiers donne le même résultat qu'un seul dossier.
    sc12, sc3 = os.path.join(tmp, "notees12.csv"), os.path.join(tmp, "notees3.csv")
    for chemin, garder in ((sc12, ("V1", "V2")), (sc3, ("V3",))):
        with open(chemin, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["video", "piste", "image", "temps_s", "score", "rang"]); w.writerows([l for l in notees if l[0] in garder])
    sift12, sift3 = os.path.join(tmp, "sift12"), os.path.join(tmp, "sift3")
    SA.main(["--scores-csv", sc12, "--recadrages-dossier", rec, "--sortie", sift12, "--processus", "2", "--nb-paires",
             "1"])
    SA.main(["--scores-csv", sc3, "--recadrages-dossier", rec, "--sortie", sift3, "--processus", "2", "--nb-paires", "1"])
    ST.PTS, ST.DES, ST.LONG = [], [], []
    argv2 = ["--dossiers-sift", sift12, sift3, "--scores-csv", sc12, sc3, "--recadrages-dossier", rec, rec, "--identites", idc,
             "--paires", "5", "--top-inter", "5", "--processus", "2"]
    sortie2 = os.path.join(tmp, "sortie2")
    S.main(argv2 + ["--sortie", sortie2])
    controle("deux dossiers de SIFT : matrice des totaux et top inter-pistes identiques à un seul dossier",
             lire(os.path.join(sortie2, "matrice_inliers_total.csv")) == tot and lire(os.path.join(sortie2, "top20_interpistes_par_piste.csv")) == top)
    try:
        S.main(["--dossiers-sift", sift, sift3, "--scores-csv", sc, sc3, "--recadrages-dossier", rec, rec, "--identites", idc, "--sortie", os.path.join(tmp, "doublon"), "--processus", "2"]); refuse = False
    except SystemExit:
        refuse = True
    controle("refus si une même piste est dans deux dossiers de SIFT",
             refuse and not os.path.exists(os.path.join(tmp, "doublon")))
print("\n%d contrôles sur données fictives, tous OK." % n)
