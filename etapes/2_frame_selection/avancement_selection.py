"""Rôle   : dit où en est la sélection des images (étape 2) d'une vidéo dont le tracking est validé.
Entrée : le dossier <date>_<vidéo>_2_frame_selection (chaine.log, score/parametres.json) et la file SLURM.
Sortie : (genre, message, score, a_lancer) ; rien n'est écrit ni lancé.
Usage  : importé par main.py (from avancement_selection import avancement_selection)
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # etapes/ : commun.py
from commun import texte_du_fichier  # noqa: E402


# Pour une vidéo VALIDÉE : seuils absolus, recadrages 4K, mesures, score (filtre reflets < 8 %), top 10 % par piste.
# Résultats dans <date>_<vidéo>/<date>_<vidéo>_2_frame_selection. Les vidéos à scorer sont regroupées dans UNE commande commune.
def avancement_selection(chemins, nom, video, journal, file_slurm):
    """Dit où en est la sélection des images (étape 2) d'une vidéo validée.

    Args:
        chemins (module): config/chemins.py.
        nom (str): l'identifiant <date>_<nom> de la vidéo.
        video (str): le chemin de la vidéo.
        journal (str): le journal du dernier calcul de l'étape 2 de FLAIR. Une sélection plus ancienne ne compte pas.
        file_slurm (set | None): les noms des travaux en file.

    Returns:
        tuple: (genre, message, score, a_lancer).
        Le score est (parametres.json, son contenu), ou None.
        a_lancer vaut True si la vidéo rejoint la commande commune.
    """
    dossier = chemins.dossier("selection", nom)
    chaine = chemins.fichier(dossier, "chaine.log")
    texte = texte_du_fichier(chaine) if os.path.isfile(chaine) else ""
    if "=== FIN NORMALE" in texte and os.path.getmtime(chaine) >= os.path.getmtime(journal):
        parametres = chemins.fichier(chemins.fichier(dossier, "score"), "parametres.json")
        if not os.path.exists(parametres):
            return "VALIDÉE", "sélection faite : aucune image retenue (seuils ou reflets), pas de SIFT", None, False
        try:
            with open(parametres, encoding="utf-8") as f:
                p = json.load(f)
        except (OSError, ValueError):
            p = {}
        if p.get("reflets_max_pct") == 8 and p.get("frames_notees_par_piste"):
            return "VALIDÉE", "score fait (filtre reflets 8 %)", (parametres, p), False
        return "PROBLÈME", (f"score illisible ou sans le filtre des reflets à 8 % : renommer le dossier {dossier} "
                            "et relancer main.py"), None, False
    if "chaine_score" in file_slurm:
        return "ATTENTE", "une chaîne de score est dans la file SLURM", None, False
    if texte and "=== FIN NORMALE" not in texte:
        return "PROBLÈME", (f"chaîne de score non finie : lire {chaine} ; si elle est arrêtée, "
                            "renommer ce journal en .log.echec et relancer main.py"), None, False
    return "VALIDÉE", "validée, score à lancer (commande commune en bas)", None, True
