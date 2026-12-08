#!/usr/bin/env python3
"""Rôle   : vérifie le score à poids égaux, le top 10 % et le filtre des reflets.
Entrée : des données fictives, créées par le test.
Sortie : des lignes « OK » ; arrêt au premier contrôle raté.
Usage  : python tests/test_score_simple.py
"""
import hashlib
import csv, os, sys, tempfile
import numpy as np

ICI = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "etapes", "2_frame_selection"))   # dossier des programmes testés
sys.path.insert(0, ICI)
import score_simple as S

rng = np.random.default_rng(20261120)
with tempfile.TemporaryDirectory() as t:
    mes = os.path.join(t, "mesures"); os.makedirs(mes)
    # les colonnes d'un ancien mesures_zone.csv, plus larges que les 4 critères : elles sont ignorées
    colonnes = ["contraste_zone", "ecarte", "image", "largeur_bord_px", "ln_bruit_laplacien", "ln_rouge_sur_vert",
                "ln_v_laplacien", "longueur_px", "perimetre_sur_enveloppe", "piste", "snr_laplacien", "solidite",
                "temps_s", "video"]
    with open(os.path.join(mes, "mesures_zone.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, colonnes); w.writeheader()
        for video, piste, n in (("DJI_9001_M1", 1, 120), ("DJI_9001_M1", 2, 25), ("DJI_9002_M2", 3, 400)):
            for im in range(n):
                l = {c: round(float(rng.normal(1, 0.3)), 5) for c in colonnes}
                l.update(video=video, piste=piste, image=im * 3, temps_s=im * 0.3, ecarte="")
                if im == 5:
                    l["ecarte"] = "trop petit"          # frame écartée : ne doit pas être notée
                w.writerow(l)
    S.principal(["--mesures-dossier", mes, "--sortie", os.path.join(t, "s")])
    lignes = list(csv.DictReader(open(os.path.join(t, "s", "scores_simples.csv"))))
    top = list(csv.DictReader(open(os.path.join(t, "s", "top10_par_piste.csv"))))

    # 1. tailles du top : 10 % arrondi au-dessus, au moins 40, jamais plus que la piste
    #    Pourquoi : la taille du top fixe le nombre d'images envoyées à SIFT.
    compte = {}
    for l in top:
        compte[(l["video"], int(l["piste"]))] = compte.get((l["video"], int(l["piste"])), 0) + 1
    assert compte == {("DJI_9001_M1", 1): 40, ("DJI_9001_M1", 2): 24, ("DJI_9002_M2", 3): 40}, compte
    print("1. tailles du top (119 frames -> 40 ; 24 -> 24 ; 399 -> 40) : OK")

    # 2. même top et même fichier de scores qu'avec les anciennes versions du score (empreintes)
    #    Pourquoi : le score a été sorti d'un programme d'exploration puis allégé ; il donne exactement le même top.
    obtenu = {(l["video"], int(l["piste"]), int(l["image"])) for l in top}
    assert len(obtenu) == 104 and hashlib.sha256(repr(sorted(obtenu)).encode()).hexdigest()[:16] == "f0a8b27e2c18b3c5", len(obtenu)
    assert hashlib.sha256(open(os.path.join(t, "s", "scores_simples.csv"), "rb").read()).hexdigest()[:16] == "3f275d032a7d7f4a"
    print(f"2. top ({len(obtenu)} frames) et scores_simples.csv identiques à ceux d'avant : OK")

    # 3. score = somme des 4 z ; z plafonnés à ±3 ; frame écartée absente
    #    Pourquoi : le score est la somme de 4 z plafonnés ; une frame écartée n'est pas notée.
    for l in lignes:
        z = [float(l[k]) for k in l if k.startswith("z_")]
        assert len(z) == 4 and abs(sum(z) - float(l["score"])) < 1e-3 and max(abs(v) for v in z) <= 3.0
    assert not any(int(l["image"]) == 15 for l in lignes), "frame écartée notée"
    print("3. score = somme des 4 z, plafond ±3, frame écartée ignorée : OK")

    # 4. dossier de sortie existant : refus
    #    Pourquoi : relancer n'efface pas un résultat déjà écrit.
    try:
        S.principal(["--mesures-dossier", mes, "--sortie", os.path.join(t, "s")]); raise AssertionError("écrasé")
    except SystemExit:
        print("4. sortie existante non écrasée : OK")

    # 5-8. filtre des reflets : reflets_zone_pct < 8 STRICT, avant les z
    #    Pourquoi : les images à 8 % de reflets ou plus sortent avant le calcul des z ; sinon elles changeraient la note
    #    des autres.
    import json
    mes2 = os.path.join(t, "mesures2"); os.makedirs(mes2)
    with open(os.path.join(mes2, "mesures_zone.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, colonnes + ["reflets_zone_pct"]); w.writeheader()
        for video, piste, n in (("DJI_9003_M3", 1, 100), ("DJI_9003_M3", 2, 60)):
            for im in range(n):
                l = {c: round(float(rng.normal(1, 0.3)), 5) for c in colonnes}
                # piste 1 : image 0 = 8,0 (doit sortir), 1 = 7,99 (doit rester), puis moitié sous le seuil ; piste 2 :
                # toutes à 12 %
                r = 8.0 if im == 0 else (7.99 if im == 1 else (0.5 if im % 2 == 0 else 20.0)) if piste == 1 else 12.0
                l.update(video=video, piste=piste, image=im, temps_s=im * 0.1, ecarte="", reflets_zone_pct=r)
                w.writerow(l)
    S.principal(["--mesures-dossier", mes2, "--sortie", os.path.join(t, "s2"), "--reflets-max", "8"])
    l2 = list(csv.DictReader(open(os.path.join(t, "s2", "scores_simples.csv"))))
    images = sorted(int(l["image"]) for l in l2)
    attendu = [1] + [i for i in range(2, 100) if i % 2 == 0]
    assert images == attendu, (images[:6], len(images))
    print(f"5. seuil strict : 8,0 % écartée, 7,99 % gardée, {len(images)} frames notées sur 100 : OK")
    for k in ("z_profondeur", "z_nettete", "z_solidite", "z_contraste_de_la_zone"):
        assert abs(np.mean([float(l[k]) for l in l2])) < 0.05, k        # centrés sur les frames gardées, pas sur toutes
    print("6. z recalculés sur les frames gardées (moyenne ≈ 0) : OK")
    pj = json.load(open(os.path.join(t, "s2", "parametres.json")))
    assert pj["reflets_max_pct"] == 8.0 and pj["frames_ecartees_par_les_reflets"] == {"DJI_9003_M3 p1": 100 - len(attendu), "DJI_9003_M3 p2": 60}, pj
    assert pj["frames_notees_par_piste"]["DJI_9003_M3 p2"] == 0 and not any(l["piste"] == "2" for l in l2)
    print("7. piste entièrement sous le filtre : aucune ligne inventée, comptes écartés dans parametres.json : OK")
    try:
        S.principal(["--mesures-dossier", mes, "--sortie", os.path.join(t, "s3"), "--reflets-max", "8"]); raise AssertionError("filtre sans colonne")
    except SystemExit as e:
        assert "reflets_zone_pct" in str(e), e
        print("8. colonne reflets absente : STOP (rien deviné) : OK")
print("TOUS LES CONTRÔLES OK")
