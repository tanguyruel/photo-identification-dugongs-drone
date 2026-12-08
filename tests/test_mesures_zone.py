"""Rôle   : vérifie le sens et la stabilité de chaque mesure de la zone du dos.
Entrée : des données fictives, créées par le test.
Sortie : des lignes « OK » ; arrêt au premier contrôle raté.
Usage  : python tests/test_mesures_zone.py
"""
import csv, json, os, sys, tempfile
import numpy as np
import cv2
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "etapes", "2_frame_selection")))
import forme_masques as Z
import mesures_zone as M

ECHECS = []


def verifier(nom, condition, detail=""):
    """Affiche OK ou ECHEC pour nom (detail en plus) et note l'échec dans ECHECS."""
    print(("OK    " if condition else "ECHEC ") + nom + (" : " + str(detail) if detail else ""))
    if not condition:
        ECHECS.append(nom)


def scene(L=800, flou=0.0, contraste=1.0, bruit=2.0, rouge=1.0, plateau_pct=0.0, cicatrices=80, bandes=0.0, peau=140.0,
          bande_tete=False, graine=1):
    """Fabrique une scène fictive (corps de longueur L, tête à droite, flou, contraste, bruit, teinte, reflets, cicatrices...) ; rend (recadrage BGR, masque booléen)."""
    h, W, H = int(0.40 * L), L + 80, int(0.40 * L) + 80
    rng = np.random.default_rng(graine)
    masque = np.zeros((H, W), np.uint8)
    cv2.ellipse(masque, (W // 2, H // 2), (L // 2, h // 2), 0, 0, 360, 1, -1)
    masque = masque > 0
    img = np.full((H, W), peau, np.float32)
    ep = max(1, int(round(L / 400)))
    for _ in range(cicatrices):
        x, y, ang, ln = rng.uniform(0.2 * L, 0.8 * L) + 40, rng.uniform(0.35 * h, 0.65 * h) + 40, rng.uniform(0, np.pi), rng.uniform(0.05, 0.12) * L
        cv2.line(img, (int(x), int(y)), (int(x + ln * np.cos(ang)), int(y + ln * np.sin(ang))), float(peau + 45), ep,
                 cv2.LINE_AA)
    if bandes:
        img += bandes * np.sin(2 * np.pi * np.arange(W)[None, :] / (0.15 * L)).astype(np.float32)
    # rayure nette et claire tout près de la tête (hors zone)
    if bande_tete:
        x1 = int(np.nonzero(masque.any(axis=0))[0].max())
        img[int(0.40 * H):int(0.60 * H), x1 - int(0.03 * L):x1 - int(0.02 * L)] = 250.0
    img = peau + (img - peau) * contraste
    if flou:
        img = cv2.GaussianBlur(img, (0, 0), flou * L / 800.0)
    img = img + rng.normal(0, bruit, img.shape).astype(np.float32)
    if plateau_pct:
        zone = Z.zone_de_mesure(masque, **Z.ZONES["mesure"])
        cible, compte = int(plateau_pct / 100.0 * zone.sum()), 0
        for c in sorted(np.nonzero(zone.any(axis=0))[0], key=lambda c: abs(c - W // 2)):
            for y in np.nonzero(zone[:, c])[0]:
                if compte < cible:
                    img[y, c] = 255.0
                    compte += 1
    bgr = np.zeros((H, W, 3), np.float32)
    bgr[..., 0], bgr[..., 1], bgr[..., 2] = img * 1.05, img, img * rouge
    if plateau_pct:
        bgr[img >= 255.0] = 255.0
    fond = np.array([130.0, 100.0, 60.0], np.float32)
    bgr = np.where(masque[..., None], bgr, fond[None, None, :])
    return np.clip(bgr, 0, 255).astype(np.uint8), masque


def mesure(**kw):
    """Fabrique une scène avec les réglages kw et rend ses mesures (mesurer_zone)."""
    bgr, masque = scene(**kw)
    return M.mesurer_zone(bgr, masque)


# 1. le flou ajouté baisse la netteté (ln de la variance du Laplacien)
#    Pourquoi : sur une image plus floue, la netteté mesurée baisse ; sinon elle ne servirait pas à trier.
v = [mesure(flou=f)["ln_v_laplacien"] for f in (0.0, 1.0, 2.0, 3.0)]
verifier("flou croissant : la netteté décroît strictement", all(v[i] > v[i + 1] for i in range(3)),
         [round(x, 2) for x in v])
# 2. rien hors de la zone : une rayure nette et claire tout près de la tête ne change pas le contraste de la zone
#    Pourquoi : seule la zone du dos est mesurée ; une rayure près de la tête ne change pas la note.
m0, m1 = mesure(flou=1.0), mesure(flou=1.0, bande_tete=True)
verifier("rayure hors zone : contraste_zone inchangé (écart < 5 %)",
         abs(m1["contraste_zone"] - m0["contraste_zone"]) <= 0.05 * abs(m0["contraste_zone"]),
         (round(m0["contraste_zone"], 3), round(m1["contraste_zone"], 3)))
print("      (information : ln_v_laplacien avec et sans rayure hors zone :", round(m0["ln_v_laplacien"], 3),
      round(m1["ln_v_laplacien"], 3), "; l'étirement aux centiles couple cette mesure à l'ensemble du corps)")
# 3. teinte : le rapport rouge/vert baisse comme ln(rouge)
#    Pourquoi : le critère de profondeur suppose que le rouge baisse avec la profondeur d'eau ; on vérifie qu'il suit
#    ln(rouge).
r = [mesure(rouge=x)["ln_rouge_sur_vert"] for x in (1.0, 0.8, 0.6)]
verifier("rouge atténué : ln(R/G) décroît", r[0] > r[1] > r[2], [round(x, 3) for x in r])
verifier("rouge x 0,6 : variation de ln(R/G) = ln 0,6 à 0,08 près", abs((r[2] - r[0]) - np.log(0.6)) <= 0.08,
         round(r[2] - r[0], 3))
# 4. reflets : un plateau saturé de 5 % de la zone est retrouvé ; une peau claire sous 240 n'est pas un reflet
#    Pourquoi : le filtre des reflets (< 8 %) compte les pixels saturés, pas une peau simplement claire.
p = mesure(plateau_pct=5.0)
verifier("plateau saturé de 5 % : reflets de la zone entre 3,5 et 6,5 %", 3.5 <= p["reflets_zone_pct"] <= 6.5,
         round(p["reflets_zone_pct"], 2))
c = mesure(peau=225.0, cicatrices=0, bruit=1.0)
verifier("peau claire (gris 225) : 0 % de reflets", c["reflets_zone_pct"] == 0.0, c["reflets_zone_pct"])
# 5. bout en bout sur des fichiers fictifs : deux vidéos, toutes les images mesurées, refus d'écraser
#    Pourquoi : on lance le programme entier : toutes les colonnes sont écrites et un dossier existant est refusé.
with tempfile.TemporaryDirectory() as tmp:
    dossier = os.path.join(tmp, "rec")
    lignes = []
    for video in ("V1", "V2"):
        os.makedirs(os.path.join(dossier, video, "recadrages"), exist_ok=True)
        os.makedirs(os.path.join(dossier, video, "masques"), exist_ok=True)
        for n in range(1, 21):
            bgr, masque = scene(L=500, flou=0.5 * (n % 4), graine=n)
            nom = f"{video}_p1_{n:05d}"
            cv2.imwrite(os.path.join(dossier, video, "recadrages", nom + ".png"),
                        np.dstack([bgr, np.full(bgr.shape[:2], 255, np.uint8)]))
            np.save(os.path.join(dossier, video, "masques", nom + ".npy"), masque)
            lignes.append(dict(video=video, piste=1, image=n, temps_s=n / 10,
                               fichier_recadrage=f"{video}/recadrages/{nom}.png",
                               fichier_masque=f"{video}/masques/{nom}.npy"))
    with open(os.path.join(dossier, "recadrages_orientes.csv"), "w", newline="", encoding="utf-8") as f:
        w_ = csv.DictWriter(f, list(lignes[0]))
        w_.writeheader()
        w_.writerows(lignes)
    sortie = os.path.join(tmp, "sortie")
    M.principal(["--recadrages-dossier", dossier, "--sortie", sortie])
    lus = list(csv.DictReader(open(os.path.join(sortie, "mesures_zone.csv"), encoding="utf-8")))
    verifier("bout en bout : les 40 images des 2 vidéos sont mesurées",
             len(lus) == 40 and {r["video"] for r in lus} == {"V1", "V2"}, len(lus))
    verifier("bout en bout : toutes les colonnes présentes", list(lus[0]) == M.COLONNES)
    verifier("bout en bout : les 4 critères du score sont renseignés partout",
             all(r[c] != "" for r in lus for c in ("ln_rouge_sur_vert", "ln_v_laplacien", "solidite", "contraste_zone")))
    parametres = json.load(open(os.path.join(sortie, "parametres.json"), encoding="utf-8"))
    verifier("bout en bout : parametres.json note L_REF et le nombre de lignes",
             parametres["L_REF"] == 400 and parametres["lignes_ecrites"] == 40)
    try:
        M.principal(["--recadrages-dossier", dossier, "--sortie", sortie])
        verifier("bout en bout : refuse d'écraser un dossier existant", False)
    except SystemExit:
        verifier("bout en bout : refuse d'écraser un dossier existant", True)

print("\nTOUT EST OK" if not ECHECS else "\nÉCHECS : " + ", ".join(ECHECS))
sys.exit(1 if ECHECS else 0)
