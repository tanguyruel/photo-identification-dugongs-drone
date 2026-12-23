"""Rôle   : dit où en est FLAIR (étape 1) pour une vidéo, et la prochaine action : commande, choix de l'opérateur ou attente.
Entrée : la vidéo (ligne du fichier des vidéos), ses journaux et fichiers dans resultats/, la file SLURM.
Sortie : (genre, texte) ; rien n'est écrit ni lancé.
Usage  : importé par main.py (from avancement_flair import avancement_flair)
"""
import glob
import os
import re
import shlex
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # etapes/ : commun.py
from commun import chemin_du_code, consigne_pour_changer_le_csv, derniere_ligne_du_journal, sbatch_gpu, texte_du_fichier  # noqa: E402

REGLAGES_ETAPE1 = ["00:00:00", "00:10:00", "60", "700"]   # début, fin, taille min et max du masque (px à 1920)


# 1a. sbatch étape 1 (GPU) -> PDF des pistes ; 1b. l'OPÉRATEUR choisit les pistes (champ pistes) ;
# 1c. sbatch étape 2 -> vidéo de tracking (si pistes = "aucun" : l'OPÉRATEUR clique d'abord l'animal dans un carnet) ;
# 1d. l'OPÉRATEUR regarde la vidéo de tracking (champ verdict) ; 1e. « valider » (à taper) -> segmentation VALIDÉE.
def avancement_flair(chemins, v, file_slurm):
    """Dit où en est FLAIR pour une vidéo. Regarde d'abord la file SLURM, puis les fichiers.

    Args:
        chemins (module): config/chemins.py.
        v (dict): la vidéo.
        file_slurm (set): les noms des travaux en file.

    Returns:
        tuple[str, str]: (genre, texte).
        Le genre est COMMANDE, OPÉRATEUR, ATTENTE, PROBLÈME ou VALIDÉE.
        Le texte est la commande, la consigne ou l'explication. Pour VALIDÉE, c'est le journal du dernier calcul de l'étape 2 de FLAIR.
    """
    nom, video = v["video"], v["chemin"]
    ident = chemins.identifiant(nom, video)      # <date>_<nom> (date lue dans le chemin de la vidéo) : devant tous les noms
    if {f"flair1_{ident}", f"flair2_{ident}"} & file_slurm:
        return "ATTENTE", "travail dans la file SLURM"
    sortie = chemins.flair(nom, video)
    # les numéros DJI se répètent d'un jour à l'autre : c'est la date qui distingue deux vidéos du même nom.
    # Même nom ET même date (deux drones) : le vol noté par FLAIR doit être celui du chemin
    origine = chemins.video_d_origine(ident) if os.path.isdir(sortie) else ""
    vols = [chemins.mission(os.path.realpath(os.path.join(chemins.RACINE, p))) for p in (origine, video)]
    if origine and all(m.startswith("MAN_") for m in vols) and vols[0] != vols[1]:
        return "PROBLÈME", f"« {ident} » existe déjà pour un autre vol que chemin : {vols[0]} (attendu : {vols[1]})"
    journaux = {n: sorted(glob.glob(os.path.join(glob.escape(sortie), f"{ident}_etape{n}_*.log"))) for n in (1, 2)}
    suivie = os.path.join(sortie, f"{ident}_tracked.mp4")
    etape1 = chemin_du_code(chemins, "etapes", "1_flair", "lancer_segmentation_etape1.sh")
    etape2 = chemin_du_code(chemins, "etapes", "1_flair", "lancer_segmentation_etape2.sh")

    # --- 1a / 1b : avant l'étape 2 (étape 1 à lancer, en cours, ou choix des pistes)
    if not journaux[2]:
        if os.path.exists(suivie):
            return "PROBLÈME", f"vidéo de tracking sans journal d'étape 2 : état à vérifier à la main dans {sortie}"
        pdf = [p for p in (f"{ident}_all_masks.pdf",) if os.path.exists(os.path.join(sortie, p))]
        if journaux[1]:
            fin = derniere_ligne_du_journal(journaux[1][-1])
            # lancer_segmentation_etape1.sh écrit FIN NORMALE ou ÉCHEC ; sans l'un des deux, le calcul n'est pas fini
            if "=== ÉCHEC" in texte_du_fichier(journaux[1][-1]) or (fin.startswith("=== FIN") and not pdf):
                return "PROBLÈME", f"étape 1 en échec ou sans PDF : lire {journaux[1][-1]}"
            if not fin.startswith("=== FIN"):
                return "ATTENTE", f"étape 1 en cours (ou interrompue) : lire {journaux[1][-1]}"
        if not pdf:
            # chemin relatif à photoID, comme les commandes
            if not os.path.isfile(os.path.join(chemins.RACINE, video)):
                return "PROBLÈME", f"vidéo introuvable : {video}"
            return "COMMANDE", sbatch_gpu(chemins.DIVERS_REL, f"flair1_{ident}", "48G", "02:00:00",
                                          etape1, nom, video,
                                          *REGLAGES_ETAPE1)
        if not v["pistes"]:   # 1b : choix de l'opérateur
            return "OPÉRATEUR", (f"1. ouvrir le PDF des pistes : {os.path.join(sortie, pdf[0])}\n"
                                 + consigne_pour_changer_le_csv(os.path.join(chemins.RACINE, chemins.VIDEOS_REL), v, "pistes",
                                               ("si les pistes 2 et 5 sont bonnes (mettre leurs numéros)", "2 5"),
                                               ("si aucune n'est bonne (on cliquera alors l'animal sur quelques images)",
                                                "aucun")))
        mode = ["aucun"] if v["pistes"] == "aucun" else ["garder", ",".join(re.findall(r"\d+", v["pistes"]))]
        return "COMMANDE", sbatch_gpu(chemins.DIVERS_REL, f"flair2_{ident}", "128G", "03:00:00", etape2, ident, *mode)

    # --- 1c : étape 2 lancée (en cours, en échec, carnet d'annotation, ou validée)
    journal = journaux[2][-1]
    fin = derniere_ligne_du_journal(journal)
    if fin.startswith("=== FIN (validé)"):
        # « valider » ne change pas les masques et peut venir après le score :
        # la référence est le dernier calcul d'étape 2 de FLAIR
        calculs = [j for j in journaux[2] if derniere_ligne_du_journal(j).startswith("=== FIN NORMALE")]
        return "VALIDÉE", calculs[-1] if calculs else journal
    if not fin.startswith("=== FIN"):
        if "Traceback" in texte_du_fichier(journal) or "STOP" in fin:
            return "PROBLÈME", f"étape 2 en échec : lire {journal} ; cause corrigée, renommer ce journal en .log.echec et relancer main.py"
        return "ATTENTE", f"étape 2 en cours (ou interrompue) : lire {journal}"
    if "carnet" in fin:   # pistes = "aucun" ou « annoter » : l'opérateur clique l'animal
        points = os.path.join(sortie, f"{ident}_points.json")
        if os.path.exists(points) and os.path.getmtime(points) > os.path.getmtime(journal):
            return "COMMANDE", sbatch_gpu(chemins.DIVERS_REL, f"flair2_{ident}", "128G", "03:00:00", etape2, ident,
                                          "points", points)
        return "OPÉRATEUR", (f"1. ouvrir dans JupyterLab le carnet {os.path.join(sortie, f'{ident}_annotation.ipynb')}\n"
                             f"     2. cliquer l'animal sur chaque image proposée, puis exécuter la 2e cellule\n"
                             f"     3. relancer : python3 {chemin_du_code(chemins, 'main.py')} (rien à changer dans main.py)")
    if not os.path.exists(suivie):
        return "PROBLÈME", f"étape 2 finie sans vidéo de tracking : lire {journal}"

    # --- 1d / 1e : verdict sur la vidéo de tracking. Il porte la date du journal de la vidéo regardée :
    #     un ancien « valide » ne peut pas effacer les images d'une vidéo de tracking plus récente
    repere = re.search(r"\d{8}_\d{6}(?=\.log$)", journal)[0]
    *verdict, vu = v["verdict"].split() or [""]
    if vu != repere:
        return "OPÉRATEUR", (f"1. regarder la vidéo de tracking : {suivie}\n"
                             + consigne_pour_changer_le_csv(os.path.join(chemins.RACINE, chemins.VIDEOS_REL), v, "verdict",
                                           ("si le tracking est bon", f"valide {repere}"),
                                           ("sinon, avec les images où recliquer l'animal (numéros ou m:ss)",
                                            f"annoter 990 1:39 {repere}")))
    return "COMMANDE", shlex.join(["bash", etape2, ident, *(["valider"] if verdict == ["valide"] else verdict)])
