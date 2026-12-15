"""Rôle   : le seul endroit qui connaît l'arborescence des données.
Entrée : le nom d'une vidéo (et son chemin si elle est nouvelle).
Sortie : le dossier d'une étape pour cette vidéo.
Usage  : importé par les programmes ; python chemins.py <flair|selection|sift|matching|images|id> <nom> [vidéo]
"""
import glob
import json
import os
import re
import sys
import tempfile

# Racine des données : la variable PHOTOID_TRUEL si elle existe, sinon le serveur, sinon le Mac.
"""TRUEL = os.environ.get("PHOTOID_TRUEL") or next(
    (r for r in ("/marbec-data/megafauna-deep/truel", os.path.expanduser("~/dugong-data/truel")) if os.path.isdir(r)),
    "/marbec-data/megafauna-deep/truel")"""
#RACINE = os.path.join(TRUEL, "indonesia")
#CHECKPOINTS = os.path.join(RACINE, "checkpoints")       # poids de SAM 2 (à côté de venv_flair)
# Noms des dossiers SOUS la racine (relatifs : les fonctions les joignent à RACINE au
# moment de l'appel ; les commandes de main.py partent de RACINE)
# DONNEES_REL = os.path.join("data", "man")          # classeurs de Laura (les vidéos restent chez elle, jamais touchées)
# RESULTATS_REL = "photo_id"                          # résultats : <site>/<date>_<vidéo>/<date>_<vidéo>_<numéro>_<étape>
# ce qui n'appartient à aucune vidéo (matching entre toutes les vidéos, journaux SLURM)
# DIVERS_REL = "divers"
# rempli par l'opérateur, lu par main.py : video,chemin,pistes,verdict
# VIDEOS_REL = os.path.join(RESULTATS_REL, "videos_a_traiter.csv")
# identités déjà connues (video,piste,animal,vol,source), pour SIFT et matching
#IDENTITES_REL = os.path.join(RESULTATS_REL, "identites_pistes.csv")
#DONNEES = os.path.join(RACINE, DONNEES_REL)
#RESULTATS = os.path.join(RACINE, RESULTATS_REL)
# classeurs des vols (annotation manuelle)
#CLASSEURS = {"sangihe": os.path.join(DONNEES, "Sangihe-island_MAN_flights.xlsx"),
#             "um": os.path.join(DONNEES, "Um-island-MAN_flights.xlsx")}
# RECAP = os.path.join(RESULTATS, "recap_videos.csv")   # une ligne par vidéo passée dans FLAIR
# nom court -> dossier de l'étape, dans le dossier de la vidéo
ETAPES = {"flair": "1_flair_output", "selection": "2_frame_selection", "sift": "3_sift_output",
          "matching": "4_matching_output"}

ROOT = "/marbec-data/megafauna-deep/indonesia"
DATA = os.path.join(ROOT, "Data/MAN") # A renommer en DATA un de ces jours
OUTPUT = os.path.join(ROOT, "Photoid") # A renommer en photoID un de ces jours

# Etape 1 remplir manuellement le fichier avec les vidéos qu'on veut traiter
# VIDEOS_TO_PROCESS = os.path.join(OUTPUT, "videos_to_process.csv"
VIDEOS_TO_PROCESS = os.path.join("/marbec-data/megafauna-deep/cmonchy/photo_id", "videos_a_traiter.csv")
IDENTITES_REL = os.path.join("/marbec-data/megafauna-deep/cmonchy/photo_id", "identites_pistes.csv")

# Etape 2 remplir automatiquement le fichier avec les vidéos qu'il reste à traiter


DATE_VOL = re.compile(r"/Scientific/(\d{8})/")     # dossier du vol chez Laura : .../Scientific/AAAAMMJJ/...
IDENTIFIANT = re.compile(r"^\d{8}_")               # une vidéo = <date>_<nom sans suffixe de vol> ; ce préfixe est devant TOUS les noms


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
        nom (str): motif glob de la vidéo : un nom exact (DJI_0356), un identifiant exact (20260327_DJI_0356,
        obligatoire si deux vidéos de dates différentes ont le même nom), ou "*" (défaut) pour toutes les vidéos.

    Returns:
        list[str]: chemins <racine>/photo_id/<site>/<date>_<nom>/<date>_<nom>_1_flair_output, triés.
    """
    ident = nom if IDENTIFIANT.match(nom) else "????????_" + nom
    return sorted(glob.glob(os.path.join(glob.escape(RACINE), RESULTATS_REL, "*", ident, ident + "_" + ETAPES["flair"])))


def trouver(nom):
    """Retrouve une vidéo déjà rangée, par son dossier 1_flair_output.

    Args:
        nom (str): nom de la vidéo, ou son identifiant <date>_<nom>.

    Returns:
        tuple[str, str]: (site, identifiant <date>_<nom>) ; arrêt s'il n'y a pas exactement un dossier.
    """
    trouves = dossiers_flair(nom)
    if len(trouves) != 1:
        sys.exit(f"STOP : {len(trouves)} dossier(s) {ETAPES['flair']} pour « {nom} » sous "
                 f"{os.path.join(RACINE, RESULTATS_REL)}/*/ ; "
                 "donner le chemin de la vidéo pour une nouvelle vidéo, ou l'identifiant <date>_<nom> si deux dates ont le même nom.")
    morceaux = trouves[0].split(os.sep)
    return morceaux[-3], morceaux[-2]          # .../<site>/<date>_<nom>/<date>_<nom>_1_flair_output


def dossier_video(nom, video=None):
    """Donne le dossier d'une vidéo : photo_id/<site>/<date>_<nom>/.

    Args:
        nom (str): nom de la vidéo.
        video (str | None): chemin de la vidéo, à donner pour une nouvelle vidéo.

    Returns:
        str: chemin du dossier.
    """
    if video:
        site, date = depuis_video(video)
        # return os.path.join(RACINE, RESULTATS_REL, site, f"{date}_{nom}")
        return os.path.join(OUTPUT, site, f"{date}_{nom}")
    site, ident = trouver(nom)
    # return os.path.join(RACINE, RESULTATS_REL, site, ident)
    return os.path.join(OUTPUT, site, ident)


def identifiant(nom, video=None):
    """Donne l'identifiant d'une vidéo, <date>_<nom> : il est devant tous les noms de dossiers et de fichiers.

    Args:
        nom (str): nom de la vidéo (ou déjà son identifiant).
        video (str | None): chemin de la vidéo, à donner pour une nouvelle vidéo.

    Returns:
        str: ex. 20260327_DJI_0356.
    """
    return os.path.basename(dossier_video(nom, video))


def id_du_dossier(dossier):
    """Lit l'identifiant de la vidéo dans le chemin d'un dossier ou d'un fichier sous photo_id/<site>/.

    Args:
        dossier (str): chemin sous photo_id/<site>/<date>_<nom>/.

    Returns:
        str: l'identifiant <date>_<nom> ; "" si le chemin n'est pas dans un dossier de vidéo (matching entre vidéos, divers).
    """
    morceaux = os.path.abspath(dossier).split(os.sep)
    if RESULTATS_REL in morceaux:
        i = morceaux.index(RESULTATS_REL) + 2          # photo_id / <site> / <date>_<nom>
        if i < len(morceaux) and IDENTIFIANT.match(morceaux[i]):
            return morceaux[i]
    return ""


def fichier(dossier, suffixe):
    """Donne le chemin d'un fichier ou sous-dossier de vidéo : <dossier>/<date>_<nom>_<suffixe>.

    Args:
        dossier (str): dossier qui le contient, sous photo_id/<site>/<date>_<nom>/.
        suffixe (str): le nom sans l'identifiant, ex. recap.csv ou masques_gardes.

    Returns:
        str: le chemin ; hors d'un dossier de vidéo, le suffixe est gardé tel quel (pas d'identifiant à mettre).
    """
    ident = id_du_dossier(dossier)
    return os.path.join(dossier, f"{ident}_{suffixe}" if ident else suffixe)


def nom_depuis_dossier(dossier_flair):
    """Retrouve l'identifiant d'une vidéo à partir de son dossier 1_flair_output.

    Args:
        dossier_flair (str): chemin <...>/<date>_<nom>/1_flair_output.

    Returns:
        str: l'identifiant <date>_<nom>, ex. 20260327_DJI_0356 (clé d'une vidéo : deux dates peuvent avoir le même nom).
    """
    return os.path.basename(os.path.dirname(dossier_flair))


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
    d = dossier_video(nom, video)
    return os.path.join(d, f"{os.path.basename(d)}_{ETAPES[etape]}")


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
    return fichier(flair(nom, video), "images_1920")


def video_d_origine(nom):
    """Retrouve la vidéo d'origine (chez Laura) d'une vidéo passée dans FLAIR.

    Args:
        nom (str): nom de la vidéo.

    Returns:
        str: chemin écrit par FLAIR dans <date>_<nom>_temps.json ; "" si ce fichier manque ou ne donne pas la vidéo.
        Le chemin rendu peut ne pas exister : à l'appelant de le vérifier.
    """
    temps = fichier(flair(nom), "temps.json")
    if not os.path.exists(temps):
        return ""
    with open(temps, encoding="utf-8") as f:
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
        v1 = os.path.join(r, "photo_id", "sangihe", "20251105_V1")
        os.makedirs(os.path.join(v1, "20251105_V1_1_flair_output"))
        os.makedirs(os.path.join(r, "photo_id", "sangihe", "20260214_V3", "20260214_V3_1_flair_output"))
        os.makedirs(os.path.join(r, "photo_id", "sangihe", "20260509_V3", "20260509_V3_1_flair_output"))    # même nom, autre date
        assert trouver("V1") == ("sangihe", "20251105_V1") and trouver("20260509_V3") == ("sangihe", "20260509_V3")
        assert dossier("sift", "V1") == os.path.join(v1, "20251105_V1_3_sift_output")
        assert dossier("sift", "V2", chez_laura) == os.path.join(r, "photo_id", "sangihe", "20251105_V2", "20251105_V2_3_sift_output")
        assert flair("V1") == os.path.join(v1, "20251105_V1_1_flair_output")
        assert images_1920("V1") == os.path.join(flair("V1"), "20251105_V1_images_1920")
        assert identifiant("V1") == "20251105_V1" and identifiant("V2", chez_laura) == "20251105_V2"
        assert id_du_dossier(flair("V1")) == "20251105_V1" and id_du_dossier(os.path.join(r, "divers", "x")) == ""
        assert fichier(flair("V1"), "recap.csv") == os.path.join(flair("V1"), "20251105_V1_recap.csv")
        assert fichier(os.path.join(r, "divers", "x"), "recap.csv") == os.path.join(r, "divers", "x", "recap.csv")
        assert nom_depuis_dossier(flair("V1")) == "20251105_V1"
        assert video_d_origine("V1") == ""                                    # temps.json pas encore écrit
        with open(fichier(flair("V1"), "temps.json"), "w") as f:
            json.dump({"video": chez_laura}, f)
        assert video_d_origine("V1") == chez_laura                            # rendu tel quel, même s'il n'existe pas ici
        with open(fichier(flair("V1"), "temps.json"), "w") as f:
            json.dump({"debut_s": 0}, f)                                      # ancien fichier sans la clé video
        assert video_d_origine("V1") == ""
        assert flair("V1") in dossiers_flair() and len(dossiers_flair()) == 3 and dossiers_flair("absent") == []
        for faux in (lambda: trouver("absent"), lambda: trouver("V3"), lambda: dossier("megadescriptor", "V1"),   # V3 : deux dates, ambigu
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
    if len(sys.argv) < 3 or sys.argv[1] not in tuple(ETAPES) + ("images", "id"):
        sys.exit("Usage : python chemins.py <flair|selection|sift|matching|images|id> <nom> [chemin de la "
                 "vidéo]  |  --test")
    video = sys.argv[3] if len(sys.argv) > 3 else None
    if sys.argv[1] == "id":
        print(identifiant(sys.argv[2], video))
    else:
        print(images_1920(sys.argv[2], video) if sys.argv[1] == "images" else dossier(sys.argv[1], sys.argv[2], video))
