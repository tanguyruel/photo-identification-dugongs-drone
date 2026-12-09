"""Rôle   : lance les vrais lanceurs des étapes 2 à 4 et vérifie les dossiers créés.
Entrée : des données fictives, créées par le test.
Sortie : des lignes « OK » ; arrêt au premier contrôle raté.
Usage  : python tests/test_lanceurs.py
"""
import csv, glob, json, os, subprocess, sys, tempfile, shutil

import cv2
import numpy as np

DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SELECTION = os.path.join(DEPOT, "etapes", "2_frame_selection", "lancer_selection.sh")
APPARIEMENT = os.path.join(DEPOT, "etapes", "4_matching", "lancer_appariement.sh")
COLS_INFOS = ["numero_animal_suivi", "numero_image", "temps_dans_la_video_s", "masque_iou_avec_image_precedente",
              "masque-bord_reflets_%", "masque-bord_nettete_laplacien", "masque_longueur_px", "masque_nombre_de_morceaux",
              "masque_dans_autres_masques_%"]
IMAGES = 12


def ellipse(cx, cy, a, b, n=120):
    """Rend les n points d'une ellipse de centre (cx, cy) et de demi-axes a, b."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + a * np.cos(t), cy + b * np.sin(t)], axis=1)


# un faux dugong en pixels 1920 : corps, pédoncule, nageoire caudale
DUGONG = [ellipse(600, 500, 300, 100), np.array([[860, 480], [1040, 480], [1040, 520], [860, 520]], float),
          ellipse(1080, 500, 90, 140)]


def fabriquer(racine, nom, morceaux=1):
    """Écrit une fausse vidéo et la sortie de FLAIR qui va avec ; morceaux=2 : aucune image ne passera les seuils."""
    vol = "MAN_X_" + nom.split("_")[-1]
    video = os.path.join(racine, "laura", "Sangihe-island-monitoring", "Scientific", "20260101", "Bukide", vol, nom + ".MP4")
    flair = os.path.join(racine, "photo_id", "sangihe", "20260101_" + nom, "1_flair_output")
    masques = os.path.join(flair, "masques_gardes_%s" % nom)
    for d in (os.path.dirname(video), masques, os.path.join(flair, "infos_masques")):
        os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(3)
    bruit = cv2.GaussianBlur((rng.random((1080, 1920)) * 255).astype(np.float32), (0, 0), 3)
    texture = np.clip((bruit - bruit.mean()) * 5 + 120, 20, 220).astype(np.uint8)
    animal = np.zeros((1080, 1920), np.uint8)
    cv2.fillPoly(animal, [p.astype(np.int32) for p in DUGONG], 1)
    image = np.full((1080, 1920, 3), (110, 90, 40), np.uint8)
    image[animal > 0] = cv2.merge([texture, texture, texture])[animal > 0]
    ecrivain = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 10, (1920, 1080))
    for _ in range(IMAGES):
        ecrivain.write(image)
    ecrivain.release()
    with open(os.path.join(flair, "temps_%s.json" % nom), "w") as f:
        json.dump({"video": video, "debut_s": 0, "images_par_seconde": 10}, f)
    with open(os.path.join(flair, "infos_masques", "infos_masques.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS_INFOS)
        for n in range(IMAGES):
            w.writerow([1, n, n * 2.0, "" if n == 0 else 0.9, 0.0, 100.0, 500.0, morceaux, 0])   # 2 s entre deux images
            np.save(os.path.join(masques, "frame_%d.npy" % n), {1: DUGONG}, allow_pickle=True)


def lancer(script, *args):
    """Lance un lanceur sur la fausse racine ; rend le résultat de subprocess.run."""
    return subprocess.run(["bash", script, *args], capture_output=True, text=True, env=ENV)


def lire(chemin):
    """Lit un fichier texte."""
    with open(chemin, encoding="utf-8") as f:
        return f.read()


with tempfile.TemporaryDirectory() as t:
    ENV = dict(os.environ, PHOTOID_TRUEL=t, PY=sys.executable, PYTHONDONTWRITEBYTECODE="1")
    racine = os.path.join(t, "indonesia")
    fabriquer(racine, "V1_M1")
    fabriquer(racine, "V2_M2")
    fabriquer(racine, "V3_M3", morceaux=2)
    dossier = lambda nom, etape: os.path.join(racine, "photo_id", "sangihe", "20260101_" + nom, etape)

    # 1. étape 2 : chaque vidéo reçoit sa sélection ; une vidéo sans image retenue ne bloque pas les autres
    r = lancer(SELECTION, "V1_M1", "V3_M3", "V2_M2")
    journaux = {n: lire(os.path.join(dossier(n, "2_frame_selection"), "chaine.log")) for n in ("V1_M1", "V2_M2", "V3_M3")}
    assert r.returncode == 0, r.stdout + r.stderr + "".join(j[-1500:] for j in journaux.values())
    assert all("=== FIN NORMALE" in j for j in journaux.values())
    assert "aucune image ne passe" in journaux["V3_M3"] and not os.path.exists(os.path.join(dossier("V3_M3", "2_frame_selection"), "score"))
    for n in ("V1_M1", "V2_M2"):
        assert os.path.getsize(os.path.join(dossier(n, "2_frame_selection"), "score", "top10_par_piste.csv")) > 0
    print("1. sélection, une par vidéo : OK")

    # 2. relancer n'écrase rien ; une sélection plus ancienne que les masques est mise de côté, pas supprimée
    r = lancer(SELECTION, "V1_M1")
    assert r.returncode == 3 and "existe déjà" in r.stderr, r.stdout + r.stderr
    plus_vieux = os.path.getmtime(os.path.join(dossier("V3_M3", "2_frame_selection"), "chaine.log")) - 100
    os.utime(os.path.join(dossier("V3_M3", "2_frame_selection"), "chaine.log"), (plus_vieux, plus_vieux))
    r = lancer(SELECTION, "V3_M3")
    assert r.returncode == 0 and len(glob.glob(dossier("V3_M3", "2_frame_selection") + "_ancien_*")) == 1, r.stdout + r.stderr
    print("2. rien n'est écrasé : OK")

    # 3. étapes 3 et 4 : SIFT dans le dossier de chaque vidéo, puis un top 5 par vidéo avec ses seules pistes
    identites = os.path.join(racine, "photo_id", "identites_pistes.csv")
    with open(identites, "w") as f:
        f.write("video,piste,animal,vol,source\nV1_M1,1,A,M1,test\n")
    r = lancer(APPARIEMENT, "divers/sift_a", identites, "V1_M1", "V2_M2")
    journal = os.path.join(racine, "divers", "sift_a", "sift.log")
    assert r.returncode == 0, r.stdout + r.stderr + (lire(journal)[-3000:] if os.path.exists(journal) else "")
    for n in ("V1_M1", "V2_M2"):
        assert "=== FIN NORMALE" in lire(os.path.join(dossier(n, "3_sift_output"), "sift.log"))
        with open(os.path.join(dossier(n, "4_matching_output"), "top5_sift_a.csv"), newline="") as f:
            lignes = list(csv.DictReader(f))
        assert lignes and {l["piste"] for l in lignes} == {n + " p1"}, (n, lignes[:2])
    for serie in ("intra", "inter"):
        assert sorted(os.listdir(os.path.join(racine, "divers", "sift_a", "planches_" + serie))) == ["V1_M1_p1.jpg", "V2_M2_p1.jpg"]
    # l'image d'exemple : deux pistes d'un même animal, dans deux vols
    with open(os.path.join(racine, "divers", "sift_a", "top5_interpistes", "top5_interpistes_par_piste.csv"), newline="") as f:
        lignes = list(csv.DictReader(f))
    for l in lignes:
        l["categorie"] = "même animal, autre vol"
    copie = os.path.join(racine, "divers", "exemple")
    shutil.copytree(os.path.join(racine, "divers", "sift_a"), copie)
    with open(os.path.join(copie, "top5_interpistes", "top5_interpistes_par_piste.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)
    image = os.path.join(copie, "exemple.jpg")
    r = subprocess.run([sys.executable, os.path.join(DEPOT, "etapes", "4_matching", "planches_paires.py"), "divers/exemple",
                        "--exemple", image], capture_output=True, text=True, env=ENV, cwd=racine)
    assert r.returncode == 0 and cv2.imread(image) is not None, r.stdout + r.stderr
    # les candidates : sur le tableau d'origine, V1 a un animal nommé et V2 non : aucune paire entre deux inconnus
    candidates = os.path.join(racine, "divers", "candidates.jpg")
    r = subprocess.run([sys.executable, os.path.join(DEPOT, "etapes", "4_matching", "planches_paires.py"), "divers/sift_a",
                        "--candidates", candidates], capture_output=True, text=True, env=ENV, cwd=racine)
    assert r.returncode != 0 and "aucune paire à montrer" in r.stderr, r.stdout + r.stderr
    for l in lignes:
        l["animal_piste"] = l["animal_autre"] = "inconnu"
    with open(os.path.join(copie, "top5_interpistes", "top5_interpistes_par_piste.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)
    r = subprocess.run([sys.executable, os.path.join(DEPOT, "etapes", "4_matching", "planches_paires.py"), "divers/exemple",
                        "--candidates", candidates], capture_output=True, text=True, env=ENV, cwd=racine)
    assert r.returncode == 0 and cv2.imread(candidates) is not None, r.stdout + r.stderr
    print("3. SIFT, matching et planches : OK")

    # 4. un second matching réutilise le SIFT de chaque vidéo et garde le tableau précédent
    ENV["TOUTES_LES_IMAGES"] = "1"
    r = lancer(APPARIEMENT, "divers/sift_b", identites, "V1_M1", "V2_M2")
    del ENV["TOUTES_LES_IMAGES"]
    assert r.returncode == 0 and r.stdout.count("déjà fait") == 2, r.stdout + r.stderr
    comptes = {}
    for lancement in ("sift_a", "sift_b"):
        with open(os.path.join(racine, "divers", lancement, "apparier_entre_pistes", "parametres.json")) as f:
            comptes[lancement] = json.load(f)["frames"]
    with open(os.path.join(racine, "divers", "sift_b", "top10_fusion.csv")) as f:
        retenues = len(f.read().splitlines()) - 1
    assert comptes["sift_b"] == retenues >= comptes["sift_a"], (comptes, retenues)
    assert sorted(os.listdir(dossier("V1_M1", "4_matching_output"))) == ["top5_sift_a.csv", "top5_sift_b.csv"]
    r = lancer(APPARIEMENT, "divers/sift_b", identites, "V1_M1")
    assert r.returncode == 3, r.stdout + r.stderr
    print("4. second lancement : OK")

    # 5. sélection refaite : l'ancien SIFT est mis de côté et refait, sans bloquer le lot
    plus_tard = os.path.getmtime(os.path.join(dossier("V1_M1", "3_sift_output"), "sift.log")) + 100
    os.utime(os.path.join(dossier("V1_M1", "2_frame_selection"), "score", "top10_par_piste.csv"), (plus_tard, plus_tard))
    r = lancer(APPARIEMENT, "divers/sift_c", identites, "V1_M1", "V2_M2")
    assert r.returncode == 0 and r.stdout.count("déjà fait") == 1, r.stdout + r.stderr
    assert len(glob.glob(dossier("V1_M1", "3_sift_output") + "_ancien_*")) == 1
    print("5. SIFT périmé refait : OK")

    # 6. une seule piste au total : aucun couple à classer, un tableau vide et pas de plantage
    r = lancer(APPARIEMENT, "divers/sift_d", identites, "V1_M1")
    assert r.returncode == 0, r.stdout + r.stderr + lire(os.path.join(racine, "divers", "sift_d", "sift.log"))[-2000:]
    assert len(lire(os.path.join(dossier("V1_M1", "4_matching_output"), "top5_sift_d.csv")).splitlines()) == 1
    print("6. une seule piste : OK")
print("TOUT EST OK")
