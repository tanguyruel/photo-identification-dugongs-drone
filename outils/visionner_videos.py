"""Rôle   : montre jusqu'à 8 vidéos de tracking côte à côte dans un onglet de JupyterLab.
Entrée : les noms des vidéos.
Sortie : une page affichée sous la cellule du carnet.
Usage  : from visionner_videos import grille ; grille(["VIDEO_1", "VIDEO_2"])
"""
import html
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config"))
import chemins  # noqa: E402

MAX_VIDEOS = 8      # au-delà, les vidéos deviennent trop petites pour juger le tracking


def adresse(chemin, racine, prefixe):
    """Donne l'adresse web d'un fichier servi par JupyterLab.

    JupyterLab refuse un .mp4 ouvert directement par son adresse (403) ; la même adresse lue par une balise
    <video> d'une page JupyterLab passe.

    Args:
        chemin (str): fichier sur le disque, sous racine.
        racine (str): dossier racine de JupyterLab (celui que montre son explorateur de fichiers).
        prefixe (str): début de l'adresse, ex. /user/truel/.

    Returns:
        str: ex. /user/truel/files/indonesia/.../20260327_DJI_0881_tracked.mp4 ; arrêt si chemin est hors de racine.
    """
    rel = os.path.relpath(os.path.abspath(chemin), os.path.abspath(racine))
    if rel.startswith(".."):
        sys.exit(f"STOP : {chemin} est hors du dossier de JupyterLab ({racine})")
    return prefixe.rstrip("/") + "/files/" + "/".join(rel.split(os.sep))


def page(videos, racine, prefixe, colonnes=4):
    """Fabrique la page HTML de la grille de vidéos.

    Args:
        videos (list[tuple[str, str]]): (titre, chemin du fichier vidéo), 8 au plus.
        racine (str): dossier racine de JupyterLab.
        prefixe (str): début de l'adresse, ex. /user/truel/.
        colonnes (int): nombre de vidéos par ligne.

    Returns:
        str: HTML (titre au-dessus de chaque vidéo, commandes de lecture, plein écran possible) ; arrêt au-delà de
        MAX_VIDEOS ou si une vidéo manque.
    """
    if not 1 <= len(videos) <= MAX_VIDEOS:
        sys.exit(f"STOP : {len(videos)} vidéos ; de 1 à {MAX_VIDEOS} par onglet (couper la liste en plusieurs appels)")
    manquantes = [c for _, c in videos if not os.path.isfile(c)]
    if manquantes:
        sys.exit("STOP : vidéo(s) introuvable(s) : " + ", ".join(manquantes))
    cases = "".join(
        f'<div><div style="font:600 14px sans-serif;margin:0 0 4px">{html.escape(titre)}</div>'
        f'<video controls preload="metadata" style="width:100%;background:#000" '
        f'src="{html.escape(adresse(chemin, racine, prefixe))}"></video></div>'
        for titre, chemin in videos)
    return f'<div style="display:grid;grid-template-columns:repeat({colonnes},1fr);gap:10px">{cases}</div>'


def video_de_tracking(nom):
    """Donne le fichier de la vidéo de tracking d'une vidéo passée dans FLAIR.

    Args:
        nom (str): nom de la vidéo, ex. DJI_0881, ou son identifiant <date>_<nom>.

    Returns:
        str: <1_flair_output>/<date>_<nom>_tracked.mp4.
    """
    return chemins.fichier(chemins.flair(nom), "tracked.mp4")


def grille(noms, colonnes=4):
    """Affiche, dans une cellule de carnet JupyterLab, les vidéos de tracking des vidéos nommées.

    Args:
        noms (list[str]): noms des vidéos (8 au plus), ex. ["DJI_0881_M151", "DJI_0863_M148"].
        colonnes (int): nombre de vidéos par ligne.

    Returns:
        IPython.display.HTML: la grille, affichée par la cellule.
    """
    from IPython.display import HTML
    prefixe = os.environ.get("JUPYTERHUB_SERVICE_PREFIX", "/")
    racine = os.environ.get("PHOTOID_RACINE_JUPYTER", chemins.TRUEL)   # racine de l'explorateur de JupyterLab
    return HTML(page([(n, video_de_tracking(n)) for n in noms], racine, prefixe, colonnes))
