"""Rôle   : le seul endroit qui connaît l'arborescence des données.
Entrée : le nom d'une vidéo (et son chemin si elle est nouvelle).
Sortie : le dossier d'une étape pour cette vidéo.
Usage  : importé par les programmes ; python chemins.py <flair|selection|sift|matching|images> <nom> [vidéo]
"""
import glob
import json
import os
import re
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
DONNEES_REL = os.path.join("data", "man")          # classeurs de Laura (les vidéos restent chez elle, jamais touchées)
RESULTATS_REL = "photo_id"                          # résultats : <site>/<date>_<vidéo>/<numéro>_<étape>
# ce qui n'appartient à aucune vidéo (matching entre toutes les vidéos, journaux SLURM)
DIVERS_REL = "divers"
# rempli par l'opérateur, lu par main.py : video,chemin,pistes,verdict
VIDEOS_REL = os.path.join(RESULTATS_REL, "videos_a_traiter.csv")
# identités déjà connues (video,piste,animal,vol,source), pour SIFT et matching
IDENTITES_REL = os.path.join(RESULTATS_REL, "identites_pistes.csv")
DONNEES = os.path.join(RACINE, DONNEES_REL)
RESULTATS = os.path.join(RACINE, RESULTATS_REL)
# classeurs des vols (annotation manuelle)
CLASSEURS = {"sangihe": os.path.join(DONNEES, "Sangihe-island_MAN_flights.xlsx"),
             "um": os.path.join(DONNEES, "Um-island-MAN_flights.xlsx")}
RECAP = os.path.join(RESULTATS, "recap_videos.csv")   # une ligne par vidéo passée dans FLAIR
# nom court -> dossier de l'étape, dans le dossier de la vidéo
ETAPES = {"flair": "1_flair_output", "selection": "2_frame_selection", "sift": "3_sift_output",
          "matching": "4_matching_output"}


DATE_VOL = re.compile(r"/Scientific/(\d{8})/")     # dossier du vol chez Laura : .../Scientific/AAAAMMJJ/...


def depuis_video(video):
    """Lit le site et la date du vol dans le chemin d'une vidéo de Laura (ces dossiers ne sont jamais modifiés).

    Args:
        video (str): chemin de la vidéo, ex. .../Sangihe-island-monitoring/Scientific/20251105/Bukide/Dika/<vol>/<vidéo>.MP4 ;
        un raccourci est suivi jusqu'au vrai chemin.

    Returns:
        tuple[str, str]: (site « sangihe » ou « um », date AAAAMMJJ) ; arrêt si le chemin n'a pas de dossier Scientific/AAAAMMJJ.
    """
    for chemin in (os.path.realpath(video), video):
        chemin = chemin.replace("\\", "/")
        date = DATE_VOL.search(chemin)
        if date:
            return ("um" if "um-island" in chemin.lower() else "sangihe"), date.group(1)
    sys.exit(f"STOP : pas de dossier Scientific/AAAAMMJJ dans le chemin de la vidéo : {video}")


def mission(video):
    """Lit le nom du vol (dossier MAN_...) dans le chemin d'une vidéo ; il sert au classeur de Laura, plus aux dossiers.

    Args:
        video (str): chemin de la vidéo.

    Returns:
        str: nom du vol ; à Um la vidéo est dans un sous-dossier du vol, on prend le dernier dossier MAN_.
    """
    morceaux = video.replace("\\", "/").split("/")
    vols = [m for m in morceaux[:-1] if m.startswith("MAN_")]
    return vols[-1] if vols else os.path.basename(os.path.dirname(video))


def dossiers_flair(nom="*"):
    """Liste les dossiers 1_flair_output rangés, sans s'arrêter sur leur nombre.

    Args:
        nom (str): motif glob du nom de la vidéo : un nom exact, ou "*" (défaut) pour toutes les vidéos.

    Returns:
        list[str]: chemins <racine>/photo_id/<site>/<date>_<nom>/1_flair_output, triés.
    """
    return sorted(glob.glob(os.path.join(glob.escape(RACINE), RESULTATS_REL, "*", "????????_" + nom, ETAPES["flair"])))


def trouver(nom):
    """Retrouve une vidéo déjà rangée, par son dossier 1_flair_output.

    Args:
        nom (str): nom de la vidéo.

    Returns:
        tuple[str, str]: (site, date AAAAMMJJ) ; arrêt s'il n'y a pas exactement un dossier.
    """
    trouves = dossiers_flair(nom)
    if len(trouves) != 1:
        sys.exit(f"STOP : {len(trouves)} dossier(s) {ETAPES['flair']} pour « {nom} » sous "
                 f"{os.path.join(RACINE, RESULTATS_REL)}/*/ ; "
                 "donner le chemin de la vidéo pour une nouvelle vidéo.")
    morceaux = trouves[0].split(os.sep)
    return morceaux[-3], morceaux[-2][:8]      # .../<site>/<date>_<nom>/1_flair_output


def dossier_video(nom, video=None):
    """Donne le dossier d'une vidéo : photo_id/<site>/<date>_<nom>/.

    Args:
        nom (str): nom de la vidéo.
        video (str | None): chemin de la vidéo, à donner pour une nouvelle vidéo.

    Returns:
        str: chemin du dossier.
    """
    site, date = depuis_video(video) if video else trouver(nom)
    return os.path.join(RACINE, RESULTATS_REL, site, f"{date}_{nom}")


def nom_depuis_dossier(dossier_flair):
    """Retrouve le nom d'une vidéo (sans la date) à partir de son dossier 1_flair_output.

    Args:
        dossier_flair (str): chemin <...>/<date>_<nom>/1_flair_output.

    Returns:
        str: le nom, ex. DJI_0356_M111.
    """
    return os.path.basename(os.path.dirname(dossier_flair))[9:]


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
    """Retrouve la vidéo d'origine (chez Laura) d'une vidéo passée dans FLAIR.

    Args:
        nom (str): nom de la vidéo.

    Returns:
        str: chemin écrit par FLAIR dans temps_<nom>.json ; "" si temps_<nom>.json manque ou ne donne pas la vidéo.
        Le chemin rendu peut ne pas exister : à l'appelant de le vérifier.
    """
    fichier = os.path.join(flair(nom), f"temps_{nom}.json")
    if not os.path.exists(fichier):
        return ""
    with open(fichier, encoding="utf-8") as f:
        return json.load(f).get("video", "")


def _test():
    """Vérifie les fonctions sur un faux arbre : date lue chez Laura, vidéo retrouvée par son nom, nom absent et étape inconnue refusés.

    Returns:
        None ; arrêt si un contrôle échoue.
    """
    global RACINE
    ancienne = RACINE
    chez_laura = "/x/Sangihe-island-monitoring/Scientific/20251105/Bukide/Dika/MAN_X_M1/V1.MP4"
    assert depuis_video(chez_laura) == ("sangihe", "20251105") and mission(chez_laura) == "MAN_X_M1"
    assert depuis_video("/x/Um-island-monitoring/Scientific/20260101/Um/MAN_UM_M2/V1.MP4") == ("um", "20260101")
    with tempfile.TemporaryDirectory() as r:
        RACINE = r
        os.makedirs(os.path.join(r, "photo_id", "sangihe", "20251105_V1", "1_flair_output"))
        assert trouver("V1") == ("sangihe", "20251105")
        assert dossier("sift", "V1") == os.path.join(r, "photo_id", "sangihe", "20251105_V1", "3_sift_output")
        assert dossier("sift", "V2", chez_laura) == os.path.join(r, "photo_id", "sangihe", "20251105_V2", "3_sift_output")
        assert flair("V1").endswith("sangihe/20251105_V1/1_flair_output")
        assert images_1920("V1").endswith("20251105_V1/1_flair_output/images_1920")
        assert nom_depuis_dossier(flair("V1")) == "V1"
        assert video_d_origine("V1") == ""                                    # temps_V1.json pas encore écrit
        with open(os.path.join(flair("V1"), "temps_V1.json"), "w") as f:
            json.dump({"video": chez_laura}, f)
        assert video_d_origine("V1") == chez_laura                            # rendu tel quel, même s'il n'existe pas ici
        with open(os.path.join(flair("V1"), "temps_V1.json"), "w") as f:
            json.dump({"debut_s": 0}, f)                                      # ancien fichier sans la clé video
        assert video_d_origine("V1") == ""
        assert dossiers_flair() == [flair("V1")] and dossiers_flair("absent") == []
        for faux in (lambda: trouver("absent"), lambda: dossier("megadescriptor", "V1"),
                     lambda: depuis_video("/x/sans/date/V1.MP4")):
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
