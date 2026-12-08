"""Rôle   : le seul endroit qui connaît l'arborescence des données.
Entrée : le nom d'une vidéo (et son chemin si elle est nouvelle).
Sortie : le dossier d'une étape pour cette vidéo.
Usage  : importé par les programmes ; python chemins.py <flair|selection|sift|matching|images> <nom> [vidéo]
"""
import glob
import json
import os
import sys
import tempfile

# Racine des données : la variable PHOTOID_TRUEL si elle existe, sinon le serveur, sinon le Mac.
TRUEL = os.environ.get("PHOTOID_TRUEL") or next(
    (r for r in ("/marbec-data/megafauna-deep/truel", os.path.expanduser("~/dugong-data/truel")) if os.path.isdir(r)),
    "/marbec-data/megafauna-deep/truel")
RACINE = os.path.join(TRUEL, "indonesia")
CHECKPOINTS = os.path.join(RACINE, "checkpoints")       # poids de SAM 2 (à côté de venv_flair)
# Noms des dossiers SOUS la racine (relatifs : les fonctions les joignent à RACINE au
# moment de l'appel ; les commandes de main.py partent de RACINE)
DONNEES_REL = os.path.join("data", "man")          # liens vers les vidéos d'origine : <site>/<mission>/<vidéo>
MISSIONS_REL = "photo_id"                          # résultats : <site>/<mission>/<vidéo>/<numéro>_<étape>
# ce qui n'appartient à aucune vidéo (matching entre toutes les vidéos, journaux SLURM)
DIVERS_REL = "divers"
# rempli par l'opérateur, lu par main.py : video,chemin,pistes,verdict
VIDEOS_REL = os.path.join(MISSIONS_REL, "videos_a_traiter.csv")
# identités déjà connues (video,piste,animal,vol,source), pour SIFT et matching
IDENTITES_REL = os.path.join(MISSIONS_REL, "identites_pistes.csv")
DONNEES = os.path.join(RACINE, DONNEES_REL)
MISSIONS = os.path.join(RACINE, MISSIONS_REL)
# classeurs des vols (annotation manuelle)
CLASSEURS = {"sangihe": os.path.join(DONNEES, "Sangihe-island_MAN_flights.xlsx"),
             "um": os.path.join(DONNEES, "Um-island-MAN_flights.xlsx")}
RECAP = os.path.join(MISSIONS, "recap_videos.csv")   # une ligne par vidéo passée dans FLAIR
# nom court -> dossier de l'étape, dans le dossier de la vidéo
ETAPES = {"flair": "1_flair_output", "selection": "2_frame_selection", "sift": "3_sift_output",
          "matching": "4_matching_output"}


def depuis_video(video):
    """Lit le site et la mission dans le chemin d'une vidéo.

    Args:
        video (str): chemin du fichier vidéo.

    Returns:
        tuple[str, str]: (site « sangihe » ou « um », mission).
    """
    morceaux = video.replace("\\", "/").split("/")
    vols = [m for m in morceaux[:-1] if m.startswith("MAN_")]       # à Um la vidéo est dans un sous-dossier du vol
    mission = vols[-1] if vols else os.path.basename(os.path.dirname(video))
    # chemin de type data/man/<site>/<mission>/
    if "man" in morceaux and morceaux.index("man") + 1 < len(morceaux) - 2:
        site = morceaux[morceaux.index("man") + 1]
    else:
        site = "um" if ("um-island" in video.lower() or "_UM_" in mission) else "sangihe"
    return site, mission


def dossiers_flair(nom="*"):
    """Liste les dossiers 1_flair_output rangés, sans s'arrêter sur leur nombre.

    Args:
        nom (str): motif glob du nom de la vidéo : un nom exact, ou "*" (défaut) pour toutes les vidéos.

    Returns:
        list[str]: chemins <racine>/photo_id/<site>/<mission>/<nom>/1_flair_output, triés.
    """
    return sorted(glob.glob(os.path.join(glob.escape(RACINE), MISSIONS_REL, "*", "*", nom, ETAPES["flair"])))


def trouver(nom):
    """Retrouve une vidéo déjà rangée, par son dossier 1_flair_output.

    Args:
        nom (str): nom de la vidéo.

    Returns:
        tuple[str, str]: (site, mission) ; arrêt s'il n'y a pas exactement un dossier.
    """
    trouves = dossiers_flair(nom)
    if len(trouves) != 1:
        sys.exit(f"STOP : {len(trouves)} dossier(s) {ETAPES['flair']} pour « {nom} » sous "
                 f"{os.path.join(RACINE, MISSIONS_REL)}/*/*/ ; "
                 "donner le chemin de la vidéo pour une nouvelle vidéo.")
    morceaux = trouves[0].split(os.sep)
    return morceaux[-4], morceaux[-3]


def dossier_video(nom, video=None):
    """Donne le dossier d'une vidéo : photo_id/<site>/<mission>/<nom>/.

    Args:
        nom (str): nom de la vidéo.
        video (str | None): chemin de la vidéo, à donner pour une nouvelle vidéo.

    Returns:
        str: chemin du dossier.
    """
    site, mission = depuis_video(video) if video else trouver(nom)
    return os.path.join(RACINE, MISSIONS_REL, site, mission, nom)


def dossier(etape, nom, video=None):
    """Donne le dossier d'une étape pour une vidéo.

    Args:
        etape (str): flair, selection, sift ou matching (sinon arrêt).
        nom (str): nom de la vidéo.
        video (str | None): comme pour dossier_video.

    Returns:
        str: chemin du dossier.
    """
    if etape not in ETAPES:
        sys.exit(f"STOP : étape « {etape} » inconnue (attendu : {', '.join(ETAPES)}).")
    return os.path.join(dossier_video(nom, video), ETAPES[etape])


def flair(nom, video=None):
    """Donne le dossier 1_flair_output (images extraites, masques, vidéo de tracking, récapitulatif).

    Args:
        nom (str): nom de la vidéo.
        video (str | None): comme pour dossier_video.

    Returns:
        str: chemin du dossier.
    """
    return dossier("flair", nom, video)


def images_1920(nom, video=None):
    """Donne le dossier des images extraites par ffmpeg (1920 px de large).

    Args:
        nom (str): nom de la vidéo.
        video (str | None): comme pour dossier_video.

    Returns:
        str: chemin du dossier.
    """
    return os.path.join(flair(nom, video), "images_1920")


def video_d_origine(nom):
    """Retrouve la vidéo d'origine d'une vidéo passée dans FLAIR.

    Args:
        nom (str): nom de la vidéo.

    Returns:
        str: chemin écrit par FLAIR dans temps_<nom>.json ;
        s'il n'existe plus, le lien rangé dans data/man/<site>/<mission> ; "" si temps_<nom>.json manque ou ne donne pas
        la vidéo.
        Le chemin rendu peut ne pas exister : à l'appelant de le vérifier.
    """
    fichier = os.path.join(flair(nom), f"temps_{nom}.json")
    if not os.path.exists(fichier):
        return ""
    with open(fichier, encoding="utf-8") as f:
        video = json.load(f).get("video", "")
    if not video:
        return ""
    if not os.path.exists(video):   # vidéo déplacée depuis le passage dans FLAIR
        video = os.path.join(RACINE, DONNEES_REL, *trouver(nom), os.path.basename(video))
    return video


def _test():
    """Vérifie les fonctions sur un faux arbre : vidéo retrouvée par son nom, nom absent et étape inconnue refusés.

    Returns:
        None ; arrêt si un contrôle échoue.
    """
    global RACINE
    ancienne = RACINE
    with tempfile.TemporaryDirectory() as r:
        RACINE = r
        os.makedirs(os.path.join(r, "photo_id", "sangihe", "MAN_X_M1", "V1", "1_flair_output"))
        assert trouver("V1") == ("sangihe", "MAN_X_M1")
        assert dossier("sift", "V1") == os.path.join(r, "photo_id", "sangihe", "MAN_X_M1", "V1", "3_sift_output")
        assert flair("V1").endswith("MAN_X_M1/V1/1_flair_output")
        assert images_1920("V1").endswith("MAN_X_M1/V1/1_flair_output/images_1920")
        assert video_d_origine("V1") == ""                                    # temps_V1.json pas encore écrit
        with open(os.path.join(flair("V1"), "temps_V1.json"), "w") as f:
            json.dump({"video": "/ancien/chemin/V1.MP4"}, f)                  # chemin d'avant un déplacement
        assert video_d_origine("V1") == os.path.join(r, "data", "man", "sangihe", "MAN_X_M1", "V1.MP4")
        ici = os.path.join(r, "data", "man", "sangihe", "MAN_X_M1", "V1.MP4")
        os.makedirs(os.path.dirname(ici))
        open(ici, "w").close()
        with open(os.path.join(flair("V1"), "temps_V1.json"), "w") as f:
            json.dump({"video": ici}, f)                                      # chemin encore valide : gardé tel quel
        assert video_d_origine("V1") == ici
        with open(os.path.join(flair("V1"), "temps_V1.json"), "w") as f:
            json.dump({"debut_s": 0}, f)                                      # ancien fichier sans la clé video
        assert video_d_origine("V1") == ""
        assert dossiers_flair() == [flair("V1")] and dossiers_flair("absent") == []
        for faux in (lambda: trouver("absent"), lambda: dossier("megadescriptor", "V1")):
            try:
                faux()
                raise AssertionError("aurait dû s'arrêter")
            except SystemExit:
                pass
    RACINE = ancienne
    print("test OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        _test()
        sys.exit()
    if len(sys.argv) < 3 or sys.argv[1] not in tuple(ETAPES) + ("images",):
        sys.exit("Usage : python chemins.py <flair|selection|sift|matching|images> <nom> [chemin de la "
                 "vidéo]  |  --test")
    video = sys.argv[3] if len(sys.argv) > 3 else None
    print(images_1920(sys.argv[2], video) if sys.argv[1] == "images" else dossier(sys.argv[1], sys.argv[2], video))
