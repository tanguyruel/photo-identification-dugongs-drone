"""Rôle   : vérifie les seuils absolus, les raisons d'écart et les comptes.
Entrée : des données fictives, créées par le test.
Sortie : des lignes « OK » ; arrêt au premier contrôle raté.
Usage  : python tests/test_seuils_absolus_masques.py
"""
# Données fictives et résultat attendu (écrits avant de lancer le test) :
#   Test de seuils_absolus_masques.py sur des fichiers FICTIFS (rien ne vient des données du stage). Lancer
#   : python test_seuils_absolus_masques.py -> OK
#
#   Vidéo fictive DJI_0507 : piste 1 = 12 images (0 à 11), piste 2 = 4 images (0 à 3), piste 3 = 2 images (0 et 1). Les
#   fichiers sont écrits avec des fins de ligne \r\n, comme ceux de Python sur le serveur.
#   Les trois pistes ont des masques de même taille : aucun petit (les petits sont testés à part, scénarios 11 et 12).
#   Ce qu'on attend (raison de l'écart = PREMIER seuil raté, dans l'ordre : plusieurs morceaux -> recouvert -> sens de
#     la tête -> IoU -> première image -> piste jeune) :
#     (1,0)  IoU vide, sens fiable                          -> première image de la piste
#     (1,1)  IoU 0,9                                        -> passe
#     (1,2)  IoU 0,7 EXACTEMENT                             -> passe (strictement sous 0,7 seulement)
#     (1,3)  forme symétrique (sens non fiable)             -> sens non fiable
#     (1,4)  IoU 0,55, masque d'avant (1,3) écarté par le sens        -> IoU sous le seuil, masque d'avant
#     « ecarte_par_un_autre_seuil »
#     (1,5)  IoU 0,65, masque d'avant (1,4) sous le seuil             -> IoU sous le seuil, « aussi_sous_le_seuil »
#     (1,6)  IoU 0,95                                       -> passe
#     (1,7)  IoU 0,4, masque d'avant (1,6) bon              -> IoU sous le seuil, masque d'avant non écarté (case vide)
#     (1,8)  IoU 0,45, masque d'avant (1,7) sous le seuil   -> IoU sous le seuil, « aussi_sous_le_seuil »
#     (1,9)  IoU 0,9, netteté VIDE                          -> passe (netteté vide gardée)
#     (1,10) deux morceaux -> plusieurs morceaux ; (1,11) recouvert à 50 % -> recouvert
#     (2,0)  IoU vide                                       -> première image ; (2,1) et (2,2) passent
#     (2,3)  masque absent de frame_3.npy, IoU 0,8          -> sens non fiable (rien à orienter)
#     (3,0)  IoU vide ET sens non fiable                    -> compté « sens non fiable » (le seuil de qualité passe
#     avant le cas technique), mais ECHOUE aussi à la première image
#     (3,1)  IoU 0,9                                        -> passe (son masque d'avant est écarté, mais son IoU est
#     bon) ; recouvert à 5 % EXACTEMENT                    -> passe (strictement au-dessus de 5 % seulement)
import csv, json, os, subprocess, sys, tempfile

import numpy as np

ICI = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "etapes", "2_frame_selection"))   # dossier des programmes testés
COLS_INFOS = ["numero_animal_suivi", "numero_image", "temps_dans_la_video_s", "masque_iou_avec_image_precedente",
              "masque-bord_reflets_%", "masque-bord_nettete_laplacien", "masque_longueur_px", "masque_nombre_de_morceaux",
              "masque_dans_autres_masques_%"]
# (piste, image, IoU, netteté, forme du masque : "oui" dugong, "non" ellipse, None absent du fichier,
#  nombre de morceaux, recouvrement en %)
LIGNES = [(1, 0, None, 120.0, "oui", 1, 0), (1, 1, 0.9, 120.0, "oui", 1, 0), (1, 2, 0.7, 120.0, "oui", 1, 0),
          (1, 3, 0.9, 120.0, "non", 1, 0), (1, 4, 0.55, 120.0, "oui", 1, 0), (1, 5, 0.65, 120.0, "oui", 1, 0),
          (1, 6, 0.95, 120.0, "oui", 1, 0), (1, 7, 0.4, 120.0, "oui", 1, 0), (1, 8, 0.45, 120.0, "oui", 1, 0),
          (1, 9, 0.9, None, "oui", 1, 0), (1, 10, 0.9, 120.0, "oui", 2, 0), (1, 11, 0.9, 120.0, "oui", 1, 50),
          (2, 0, None, 90.0, "oui", 1, 0), (2, 1, 0.8, 90.0, "oui", 1, 0), (2, 2, 0.8, 90.0, "oui", 1, 0),
          (2, 3, 0.8, 90.0, None, 1, 0), (3, 0, None, 80.0, "non", 1, 0), (3, 1, 0.9, 80.0, "oui", 1, 5)]
ATTENDU = {(1, 0): "iou_vide_premiere_image", (1, 1): "passe", (1, 2): "passe", (1, 3): "sens_non_fiable",
           (1, 4): "iou_sous_le_seuil", (1, 5): "iou_sous_le_seuil", (1, 6): "passe",
           (1, 7): "iou_sous_le_seuil", (1, 8): "iou_sous_le_seuil", (1, 9): "passe", (1, 10): "plusieurs_morceaux", (1, 11): "recouvert",
           (2, 0): "iou_vide_premiere_image", (2, 1): "passe", (2, 2): "passe", (2, 3): "sens_non_fiable",
           (3, 0): "sens_non_fiable", (3, 1): "passe"}


def ellipse(cx, cy, a, b, n=120):
    """Rend les n points d'une ellipse de centre (cx, cy) et de demi-axes a, b."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + a * np.cos(t), cy + b * np.sin(t)], axis=1)


# polygones en pixels 1920 : un dugong (tête à gauche, pédoncule, nageoire caudale) et une ellipse, sans sens
FORMES = {"oui": [ellipse(300, 150, 150, 50), np.array([[430, 140], [520, 140], [520, 160], [430, 160]], float),
                  ellipse(540, 150, 45, 70)],
          "non": [ellipse(300, 150, 150, 50)]}


def ecrire_entrees(dossier, lignes):
    """Écrit dans dossier l'infos_masques.csv et les masques frame_<n>.npy de DJI_0507 ; lignes : comme LIGNES, avec la longueur en plus."""
    os.makedirs(os.path.join(dossier, "DJI_0507_masques"))
    images = {}
    with open(os.path.join(dossier, "DJI_0507_infos_masques.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, COLS_INFOS)
        w.writeheader()
        for p, n, iou, nettete, forme, morceaux, recouvert, longueur in lignes:
            images.setdefault(n, {})
            if forme:
                images[n][p] = FORMES[forme]
            w.writerow(dict(zip(COLS_INFOS, [p, n, n / 10, "" if iou is None else iou, 0.5,
                                             "" if nettete is None else nettete, longueur, morceaux, recouvert])))
    for n, masques in images.items():
        np.save(os.path.join(dossier, "DJI_0507_masques", f"frame_{n}.npy"), masques, allow_pickle=True)


def fabriquer(dossier):
    """Écrit les entrées fictives de LIGNES (toutes les longueurs à 500 px)."""
    ecrire_entrees(dossier, [l + (500.0,) for l in LIGNES])


def fabriquer_taille(dossier, pistes, fusionnes=()):
    """Écrit les entrées du scénario de la piste jeune ; pistes : {piste: {image: longueur}} ; fusionnes : masques en deux morceaux."""
    ecrire_entrees(dossier, [(p, n, None if n == 0 else 0.9, 100.0, "oui", 2 if (p, n) in fusionnes else 1, 0, L)
                             for p, d in pistes.items() for n, L in d.items()])


def lancer(i, s, *plus):
    """Lance le programme sur les entrées i et la sortie s (options en plus : plus) ; rend le résultat de subprocess.run."""
    return subprocess.run([sys.executable, os.path.join(ICI, "seuils_absolus_masques.py"), "DJI_0507", "--sortie", s, "--racine-infos", i, *plus],
                          capture_output=True, text=True)


def lire(s, nom):
    """Lit le CSV nom du dossier s ; rend ses lignes."""
    with open(os.path.join(s, nom), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


with tempfile.TemporaryDirectory() as t:
    i, s = os.path.join(t, "infos"), os.path.join(t, "sortie")
    fabriquer(i)
    r = lancer(i, s)
    assert r.returncode == 0, r.stdout + r.stderr
    # 1. les masques qui passent : 4 de la piste 1, 2 de la piste 2, 1 de la piste 3 ; l'IoU 0,7 exactement passe,
    #    le recouvrement de 5 % exactement aussi ; netteté vide gardée ; tous à sens fiable
    #    Pourquoi : un masque qui passe tous les seuils est gardé, même à la valeur limite (IoU de 0,7 exactement).
    p = lire(s, "masques_apres_seuils_absolus.csv")
    assert [(int(x["piste"]), int(x["image"])) for x in p] == [(1, 1), (1, 2), (1, 6), (1, 9), (2, 1), (2, 2), (3, 1)], [(x["piste"], x["image"]) for x in p]
    assert all(x["sens_fiable"] == "oui" for x in p)
    assert [x["nettete_laplacien"] for x in p] == ["120.0", "120.0", "120.0", "", "90.0", "90.0", "80.0"], [x["nettete_laplacien"] for x in p]
    # 2. la raison de chaque masque de départ, dont le masque absent du fichier (2,3) et la première image à sens non
    #    fiable (3,0) comptés « sens »
    #    Pourquoi : chaque masque écarté a la raison du premier seuil raté, pour savoir pourquoi il manque.
    t_all = lire(s, "tous_les_masques_avec_raison.csv")
    assert {(int(x["piste"]), int(x["image"])): x["raison"] for x in t_all} == ATTENDU
    # 3. le masque d'avant d'un IoU sous le seuil
    #    Pourquoi : l'IoU compare à l'image d'avant ; on vérifie que c'est la bonne image qui est écartée.
    av = {(int(x["piste"]), int(x["image"])): x["masque_d_avant"] for x in t_all}
    assert (av[(1, 4)], av[(1, 5)], av[(1, 7)], av[(1, 8)]) == ("ecarte_par_un_autre_seuil", "aussi_sous_le_seuil", "", "aussi_sous_le_seuil"), av
    # 4. les bilans (la somme des raisons retombe sur le départ)
    #    Pourquoi : les comptes retombent sur le nombre de départ : aucun masque perdu ni compté deux fois.
    b = lire(s, "bilan_par_video.csv")[0]
    assert (b["depart"], b["ecartes_plusieurs_morceaux"], b["ecartes_recouverts"], b["ecartes_sens_non_fiable"], b["ecartes_iou_sous_le_seuil"], b["ecartes_premiere_image_de_la_piste"], b["passent"]) == ("18", "1", "1", "3", "4", "2", "7"), b
    assert b["passent_dont_nettete_vide"] == "1", b
    assert (b["iou_sous_le_seuil_dont_masque_d_avant_ecarte_par_un_autre_seuil"], b["iou_sous_le_seuil_dont_masque_d_avant_aussi_sous_le_seuil"]) == ("1", "2"), b
    assert abs(float(b["part_passee"]) - 7 / 18) < 1e-3, b
    # 5. la sévérité de chaque seuil, indépendante de l'ordre : (3,0) rate DEUX seuils (sens et première image), donc
    #    n'est « seul » pour aucun des deux
    #    Pourquoi : la sévérité d'un seuil ne dépend pas de l'ordre des seuils.
    assert (b["echec_morceaux_au_total"], b["echec_recouvrement_au_total"], b["echec_sens_au_total"], b["echec_sens_a_lui_seul"]) == ("1", "1", "3", "2"), b
    assert (b["echec_iou_au_total"], b["echec_iou_a_lui_seul"], b["echec_premiere_image_au_total"], b["echec_premiere_image_a_lui_seul"]) == ("4", "4", "3", "2"), b
    bp = {int(x["piste"]): x for x in lire(s, "bilan_par_piste.csv")}
    assert (bp[1]["depart"], bp[1]["passent"], bp[2]["depart"], bp[2]["passent"], bp[2]["ecartes_premiere_image_de_la_piste"], bp[3]["depart"], bp[3]["passent"], bp[3]["ecartes_sens_non_fiable"]) == ("12", "4", "4", "2", "1", "2", "1", "1"), bp
    # 6. un autre seuil d'IoU : 0,5 -> les images (1,4) 0,55 et (1,5) 0,65 passent aussi ; (1,7) 0,4 et (1,8) 0,45
    #    restent écartées
    #    Pourquoi : changer le seuil d'IoU change exactement les masques attendus.
    s2 = os.path.join(t, "sortie2")
    assert lancer(i, s2, "--iou-min", "0.5").returncode == 0
    assert len(lire(s2, "masques_apres_seuils_absolus.csv")) == 9
    # 7. refuse d'écraser un dossier existant
    #    Pourquoi : relancer n'efface pas un résultat déjà écrit.
    r3 = lancer(i, s)
    assert r3.returncode != 0 and "existe déjà" in (r3.stdout + r3.stderr)
    # 8. la forme est mesurée sur le masque entier en 1920 : tête et contact avec le bord de l'image
    #    Pourquoi : ce sont les seuils que ce programme calcule lui-même à partir de la forme.
    sys.path.insert(0, ICI)
    import seuils_absolus_masques as S
    taille = (1920, 1080)
    entier = S.mesurer_masque(FORMES["oui"], taille)
    assert entier["sens"] == "oui" and entier["contact"] == 0.0, entier
    assert S.mesurer_masque(FORMES["non"], taille)["sens"] == "non"
    assert S.mesurer_masque([ellipse(100, 100, 20, 7)], taille) is None            # moins de 500 px
    assert S.mesurer_masque([ellipse(100, 100, 40, 14)], taille) is not None       # environ 1 800 px : orienté
    # la tête (à gauche) sort par le bord gauche : le masque s'arrête à plat sur le bord, comme ceux de FLAIR
    coupe = S.mesurer_masque([np.maximum(p - [180, 0], 0) for p in FORMES["oui"]], taille)
    assert coupe["contact"] > S.CONTACT_BORD_MAX_PCT, coupe
    # la queue seule touche le bord droit : le masque entier est regardé, l'animal est coupé aussi
    queue = S.mesurer_masque([p + [1920 - 585, 500] for p in FORMES["oui"]], taille)
    assert queue["contact"] > S.CONTACT_BORD_MAX_PCT, queue
    # 9. le seuil du bord : raison et valeur limite (2 % exactement passe)
    #    Pourquoi : un masque écarté sur le bord doit porter la bonne raison.
    info = dict(temps_s=0.0, morceaux="1", recouvrement_pct=0.0, iou=0.9, reflets_pct=0.0, nettete=1.0, longueur=500.0)
    formes = {(1, 1): dict(sens="oui", contact=2.1), (1, 2): dict(sens="oui", contact=2.0), (1, 3): None}
    raisons = [m["raison"] for m in S.trier("v", formes, {k: dict(info) for k in formes})]
    assert raisons == ["coupe_par_le_bord", "passe", "sens_non_fiable"], raisons

    # 11. dernier seuil : les PETITS, d'après la taille des masques. Piste 2 à 0,43 de la piste 1 -> petit, toute écartée ;
    #     piste 3 à 0,75 -> adulte (le seuil est 0,70).
    #    Pourquoi : on n'identifie pas les jeunes ; la sélection les repère elle-même, sans récapitulatif.
    i5, s5 = os.path.join(t, "i5"), os.path.join(t, "s5")
    echelles = {1: 1.0, 2: 0.43, 3: 0.75}
    ecrire_entrees(i5, [(p, n, None if n == 0 else 0.9, 100.0, "oui", 1, 0, 435 * e) for p, e in echelles.items() for n in range(5)])
    for n in range(5):
        np.save(os.path.join(i5, "DJI_0507_masques", f"frame_{n}.npy"),
                {p: [poly * e for poly in FORMES["oui"]] for p, e in echelles.items()}, allow_pickle=True)
    r5 = lancer(i5, s5)
    assert r5.returncode == 0, r5.stdout + r5.stderr
    raison = {(int(x["piste"]), int(x["image"])): x["raison"] for x in lire(s5, "tous_les_masques_avec_raison.csv")}
    assert all(raison[(2, n)] == "piste_jeune" for n in range(1, 5)) and all(raison[(p, n)] == "passe" for p in (1, 3) for n in range(1, 5)), raison
    assert [x["piste_jeune"] for x in lire(s5, "bilan_par_piste.csv")] == ["non", "oui", "non"]
    prov = json.load(open(os.path.join(s5, "provenance.json")))
    assert prov["seuil_petit"] == 0.7 and prov["pistes_jeunes"] == ["DJI_0507 piste 2"], prov
    # 12. une seule piste, même petite : jamais écartée
    #    Pourquoi : un animal seul n'a personne à qui être comparé.
    import forme_masques
    assert forme_masques.pistes_petites({1: {0: [ellipse(100, 100, 40, 14)]}}) == []

# 13. nom_complet : l'identifiant <date>_<nom> d'un nom court est cherché sur le disque (aucune liste de vidéos dans le code)
#    Pourquoi : un nom court sans vol désigne un seul dossier rangé ; s'il y en a 0 ou plusieurs, le programme s'arrête
#    au lieu de deviner.
sys.path.insert(0, os.path.join(ICI, "..", "..", "config"))
import chemins
import seuils_absolus_masques as S
with tempfile.TemporaryDirectory() as r:
    ancienne, chemins.RACINE = chemins.RACINE, r
    for date, nom in (("20251105", "DJI_20251105123244_0001_V"), ("20251106", "DJI_0507"), ("20251107", "X_0003_V"),
                      ("20251108", "Y_0003_V")):
        ident = date + "_" + nom
        os.makedirs(os.path.join(r, "photo_id", "site", ident, ident + "_" + chemins.ETAPES["flair"]))
    assert S.nom_complet("0001_V") == "20251105_DJI_20251105123244_0001_V"
    assert S.nom_complet("DJI_0507") == S.nom_complet("20251106_DJI_0507") == "20251106_DJI_0507"
    for court in ("0003_V", "DJI_9999"):                                  # 2 dossiers possibles, puis aucun
        try:
            S.nom_complet(court)
            assert False, court
        except SystemExit as e:
            assert str(e).startswith("STOP") and court in str(e), e
    chemins.RACINE = ancienne

# 14. compter : le bilan par piste garde les vidéos groupées (B lue d'abord, puis A) et range les pistes dans chaque
#    vidéo
#    Pourquoi : l'ancien tri par piste seule mêlait les vidéos (piste 1 de B, piste 1 de A, piste 2 de B...).
def masque(video, piste):
    return {"video": video, "piste": piste, "raison": "passe", "nettete_laplacien": 1.0,
            "masque_d_avant": "",
            "echecs": dict.fromkeys(S.ECHECS, False)}
bilan = S.compter([masque("B", 2), masque("A", 1), masque("B", 1), masque("A", 3)], ["video", "piste"])
assert [(r["video"], r["piste"]) for r in bilan] == [("B", 1), ("B", 2), ("A", 1), ("A", 3)], bilan
print("OK")
