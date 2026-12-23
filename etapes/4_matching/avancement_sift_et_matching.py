"""Rôle   : dit où en sont SIFT et le matching (étapes 3 et 4) d'une vidéo dont le score est fait.
Entrée : le score de la vidéo (parametres.json), les lancements de lancer_appariement.sh dans divers/ et la file SLURM.
Sortie : (genre, message, comparable, a_lancer) ; rien n'est écrit ni lancé.
Usage  : importé par main.py (from avancement_sift_et_matching import avancement_sift_et_matching)
"""
import csv
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # etapes/ : commun.py
from commun import texte_du_fichier  # noqa: E402


# Points-clés dans chaque piste (<date>_<vidéo>_3_sift_output) puis paires entre toutes les pistes (<date>_<vidéo>_4_matching_output),
# lancés ensemble par lancer_appariement.sh, avec le fichier des identités (chemins.IDENTITES_REL).
def lancements_sift_de_la_video(divers, nom, depuis):
    """Cherche les lancements de lancer_appariement.sh qui contiennent la vidéo.

    Args:
        divers (str): le dossier divers (chemin complet), où chercher.
        nom (str): l'identifiant <date>_<nom> de la vidéo.
        depuis (float): la date du score. Un lancement plus ancien ne compte pas.

    Returns:
        tuple[list, list]: les journaux finis, puis les journaux non finis (divers/*/sift.log et divers/*/*/sift.log).
    """
    finis, ouverts = [], []
    for niveau in (["*"], ["*", "*"]):
        for journal in glob.glob(os.path.join(glob.escape(divers), *niveau, "sift.log")):
            try:
                with open(os.path.join(os.path.dirname(journal), "top10_fusion.csv"), newline="", encoding="utf-8") as f:
                    videos = {ligne["video"] for ligne in csv.DictReader(f)}
            except (OSError, ValueError, KeyError, csv.Error):
                continue   # fusion absente ou illisible : ce lancement ne compte pas
            if nom in videos and os.path.getmtime(journal) >= depuis:
                (finis if "=== FIN NORMALE" in texte_du_fichier(journal) else ouverts).append(journal)
    return finis, ouverts


def avancement_sift_et_matching(chemins, nom, score, file_slurm):
    """Dit où en sont SIFT et le matching (étapes 3 et 4) d'une vidéo dont le score est fait.

    Args:
        chemins (module): config/chemins.py.
        nom (str): l'identifiant <date>_<nom> de la vidéo.
        score (tuple): (parametres.json, son contenu) du score.
        file_slurm (set | None): les noms des travaux en file.

    Returns:
        tuple: (genre, message, comparable, a_lancer).
        comparable vaut True si la vidéo entre dans le prochain matching.
        a_lancer vaut True si la vidéo n'a pas encore été comparée.
    """
    parametres, p = score
    sift_finis, sift_ouverts = lancements_sift_de_la_video(os.path.join(chemins.RACINE, chemins.DIVERS_REL), nom,
                                                os.path.getmtime(parametres))
    if not sum(n for cle, n in p["frames_notees_par_piste"].items() if cle.startswith(nom + " p")):
        return "VALIDÉE", "score fait (filtre reflets 8 %) ; aucune image sous 8 % de reflets : pas de SIFT", False, False
    if sift_finis:
        return ("VALIDÉE", f"score fait, SIFT fait : {os.path.relpath(os.path.dirname(max(sift_finis, key=os.path.getmtime)), chemins.RACINE)}",
                True, False)
    if "sift" in file_slurm:
        return "ATTENTE", "score fait ; un SIFT est dans la file SLURM", False, False
    if sift_ouverts:
        return "PROBLÈME", (f"SIFT non fini : lire {sift_ouverts[-1]} ; s'il est arrêté, "
                            "renommer ce journal en .log.echec et relancer main.py"), False, False
    return "VALIDÉE", "score fait, SIFT à lancer (commande commune en bas)", True, True
