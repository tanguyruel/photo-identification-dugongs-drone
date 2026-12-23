"""Rôle   : petits outils communs à main.py et aux fichiers « avancement » des étapes (journaux, sbatch, consignes).
Entrée : des chemins de journaux, la vidéo et le fichier des vidéos rempli par l'opérateur.
Sortie : des textes (commandes, consignes) ; rien n'est écrit ni lancé.
Usage  : importé par main.py et par etapes/*/avancement_*.py
"""
import csv
import io
import os
import shlex

# colonnes du fichier des vidéos rempli par l'opérateur (resultats/videos_a_traiter.csv)
CHAMPS = ["video", "chemin", "pistes", "verdict"]


def chemin_du_code(chemins, *morceaux):
    """Écrit le chemin d'un fichier du dépôt, vu depuis le dossier de travail.

    Args:
        chemins (module): config/chemins.py.
        *morceaux (str): le chemin dans le dépôt, ex. "etapes", "1_flair", "lancer_segmentation_etape1.sh".

    Returns:
        str: ex. etapes/1_flair/lancer_segmentation_etape1.sh, ou code/etapes/… si le dépôt est cloné sous code/.
    """
    return os.path.normpath(os.path.join(chemins.CODE_REL, *morceaux))


def texte_du_fichier(fichier):
    """Lit un fichier texte.

    Args:
        fichier (str): le chemin du fichier.

    Returns:
        str: son texte. Les caractères illisibles sont remplacés.
    """
    with open(fichier, encoding="utf-8", errors="replace") as f:
        return f.read()


def derniere_ligne_du_journal(journal):
    """Lit la dernière ligne d'un journal de calcul. Elle dit si le calcul est fini.

    Args:
        journal (str): le chemin du journal.

    Returns:
        str: la dernière ligne, ou "" si le journal est vide.
    """
    return (texte_du_fichier(journal).rstrip().splitlines() or [""])[-1]


def sbatch_gpu(divers, travail, memoire, duree, *arguments):
    """Écrit la commande SLURM d'un calcul sur GPU, à lancer depuis photoID.

    Args:
        divers (str): le dossier des journaux SLURM, depuis photoID.
        travail (str): le nom du travail SLURM.
        memoire (str): la mémoire demandée, ex. "48G".
        duree (str): la durée maximale, ex. "02:00:00".
        *arguments (str): le script, puis ses arguments. Bash les reçoit.

    Returns:
        str: la commande sbatch.
    """
    return (f"sbatch --job-name={travail} --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem={memoire} "
            f"--time={duree} "
            f"--output={divers}/{travail}_%j.out --wrap {shlex.quote(shlex.join(['bash', *arguments]))}")


def ligne_du_fichier_des_videos(v):
    """Écrit une vidéo comme une ligne du fichier des vidéos.

    Args:
        v (dict): la vidéo, avec les champs video, chemin, pistes et verdict.

    Returns:
        str: la ligne CSV, avec des guillemets si une valeur en demande.
    """
    texte = io.StringIO()
    csv.writer(texte, lineterminator="").writerow([v[k] for k in CHAMPS])
    return texte.getvalue()


def consigne_pour_changer_le_csv(fichier, v, champ, *valeurs):
    """Écrit la consigne pour l'opérateur : quelle ligne du fichier des vidéos changer, et par quoi.

    Args:
        fichier (str): le fichier des vidéos.
        v (dict): la vidéo.
        champ (str): "pistes" ou "verdict".
        *valeurs (tuple): des couples (cas, nouvelle valeur), un par choix possible.

    Returns:
        str: la consigne, sur plusieurs lignes. Sans numéro de ligne si la vidéo n'est pas dans le fichier (essais).
    """
    numero = None
    if os.path.isfile(fichier):
        with open(fichier, newline="", encoding="utf-8") as f:
            numero = next((n for n, l in enumerate(csv.reader(f), 1) if n > 1 and [c.strip() for c in l[:2]] == [v["video"], v["chemin"]]), None)
    lignes = [f"     2. dans {fichier}{f', ligne {numero}' if numero else ''}, remplacer :",
              f"           {ligne_du_fichier_des_videos(v)}"]
    for i, (cas, valeur) in enumerate(valeurs):
        lignes += [f"        {'par' if i == 0 else 'ou'}, {cas} :",
                   f"           {ligne_du_fichier_des_videos(dict(v, **{champ: valeur}))}"]
    return "\n".join(lignes + ["     3. enregistrer, puis relancer main.py"])
