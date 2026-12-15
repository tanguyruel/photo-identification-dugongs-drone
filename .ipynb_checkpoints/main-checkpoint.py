#!/usr/bin/env python3
# PAS NECESSAIRE
"""Rôle   : le seul programme à lancer : dit la prochaine étape de chaque vidéo.
Entrée : videos_a_traiter.csv et les dossiers des vidéos (photo_id/).
Sortie : à l'écran, les commandes et les choix à faire ; rien n'est lancé sans --executer.
Usage  : python3 code/main.py [--executer]
"""
import csv
import datetime
import getpass
import glob
import io
import json
import os
import re
import shlex
import subprocess
import sys

# pas sûr que ce soit nécessaire
# sys.dont_write_bytecode = True   # importer chemins.py ne doit rien écrire à côté du code

# L'OPÉRATEUR remplit un fichier HORS DU DÉPÔT, photo_id/videos_a_traiter.csv (chemins.VIDEOS_REL), une ligne par vidéo :
#   video   : nom unique « numéro_vol » (lettres, chiffres, _ ou -), ex. DJI_0042_M171
#   chemin  : fichier vidéo chez Laura (Data/MAN/.../Scientific/AAAAMMJJ/...), relatif à truel/indonesia ou absolu
#   pistes  : vide = pas encore choisi ; « 2 5 » = numéros des pistes gardées (lus dans le PDF) ;
#             « aucun » = aucune piste bonne : on cliquera l'animal dans un carnet
#   verdict : vide = vidéo de tracking pas encore regardée ; sinon recopier la ligne proposée par le programme :
#             « valide <repère> » (tracking bon) ou « annoter <images> <repère> » (recliquer l'animal sur ces images)
# Les identités déjà connues sont dans photo_id/identites_pistes.csv (chemins.IDENTITES_REL),
# nécessaire pour SIFT et matching.
# Hors du dépôt : modifier ces fichiers sur le serveur ne gêne jamais un git pull.

CHAMPS = ["video", "chemin", "pistes", "verdict"]
REGLES = {"video": r"[A-Za-z0-9_-]+", "chemin": r"[^\"]+", "pistes": r"|aucun|\d+([ ,]+\d+)*",
          # le dernier mot du verdict désigne la vidéo de tracking regardée
          "verdict": r"|(valide|annoter( (\d+:)?\d+)+) \d{8}_\d{6}"}
REGLAGES_ETAPE1 = ["00:00:00", "00:10:00", "60", "700"]   # début, fin, taille min et max du masque (px à 1920)


# ======================================== OUTILS COMMUNS (lecture seule) ========================================
def charger_chemins():
    """Importe config/chemins.py, qui dit où sont les données.

    Returns:
        module: chemins, pris dans le dépôt ou dans le dossier PHOTOID_CODE ; arrêt s'il est introuvable.
    """
    # les racines des données sont dans chemins.py seulement
    candidats = [os.environ.get("PHOTOID_CODE") or os.path.dirname(os.path.abspath(__file__))]
    for code in candidats:
        if os.path.isfile(os.path.join(code, "config", "chemins.py")):
            sys.path.insert(0, os.path.join(code, "config"))
            import chemins
            return chemins
    sys.exit(f"STOP : config/chemins.py introuvable dans {candidats}")


def lire_videos(fichier):
    """Lit le fichier des vidéos rempli par l'opérateur.

    Args:
        fichier (str): chemin de videos_a_traiter.csv.

    Returns:
        list[dict]: une ligne par vidéo (video, chemin, pistes, verdict ; case vide = ""), lignes vides sautées ;
        arrêt si le fichier manque ou si son en-tête n'est pas exactement video,chemin,pistes,verdict.
    """
    if not os.path.isfile(fichier):
        sys.exit(f"STOP : fichier des vidéos introuvable : {fichier}\n  le créer avec la ligne d'en-tête "
                 f"{','.join(CHAMPS)} (exemple : docs/exemples/videos_a_traiter.csv)")
    with open(fichier, newline="", encoding="utf-8") as f:
        lecteur = csv.DictReader(f)
        if lecteur.fieldnames != CHAMPS:
            sys.exit(f"STOP : {fichier} : l'en-tête doit être exactement {','.join(CHAMPS)} (lu : "
                     f"{','.join(lecteur.fieldnames or [])})")
        return [{k: l[k] or "" for k in CHAMPS} for l in lecteur if any((l[k] or "").strip() for k in CHAMPS)]


def verifier_videos(videos):
    """Contrôle les vidéos remplies par l'opérateur avant de s'en servir.

    Args:
        videos (list[dict]): lignes du fichier des vidéos (video, chemin, pistes, verdict).

    Returns:
        list[dict]: copies nettoyées (textes sans espaces autour) ; arrêt à la première erreur (champ manquant, valeur
            refusée, même nom à la même date en double).
    """
    propres = []
    for i, v in enumerate(videos, 1):
        if set(v) != set(CHAMPS):
            sys.exit(f"STOP : fichier des vidéos, vidéo {i} : il faut exactement les champs {', '.join(CHAMPS)}")
        v = {k: str(v[k]).strip() for k in CHAMPS}
        for champ, regle in REGLES.items():
            if not re.fullmatch(regle, v[champ], re.ASCII):
                sys.exit(f"STOP : fichier des vidéos, vidéo {i} : {champ} invalide : « {v[champ]} »")
        propres.append(v)
    # même nom à deux dates = deux vidéos : la date du chemin fait partie de la clé
    cles = [(v["video"], "".join(re.findall(r"/Scientific/(\d{8})/", v["chemin"])[:1])) for v in propres]
    if len(cles) != len(set(cles)):
        sys.exit("STOP : fichier des vidéos : deux fois la même vidéo (même nom, même date)")
    return propres


def lire(fichier):
    """Lit un fichier texte.

    Args:
        fichier (str): chemin.

    Returns:
        str: son texte ; les caractères illisibles sont remplacés.
    """
    with open(fichier, encoding="utf-8", errors="replace") as f:
        return f.read()


def derniere_ligne(journal):
    """Lit la fin d'un journal de calcul, qui dit s'il est fini.

    Args:
        journal (str): chemin du journal.

    Returns:
        str: dernière ligne, ou "" si le journal est vide.
    """
    return (lire(journal).rstrip().splitlines() or [""])[-1]


def sbatch_gpu(divers, travail, memoire, duree, *arguments):
    """Fabrique la commande SLURM d'un calcul sur GPU, lancée depuis truel/indonesia.

    Args:
        divers (str): dossier des journaux SLURM, relatif à truel/indonesia (chemins.DIVERS_REL).
        travail (str): nom du travail SLURM.
        memoire (str): mémoire demandée, ex. "48G".
        duree (str): durée maximale, ex. "02:00:00".
        *arguments (str): script puis ses arguments, passés à bash.

    Returns:
        str: la commande sbatch.
    """
    return (f"sbatch --job-name={travail} --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem={memoire} "
            f"--time={duree} "
            f"--output={divers}/{travail}_%j.out --wrap {shlex.quote(shlex.join(['bash', *arguments]))}")


def travaux_en_file():
    """Lit la file SLURM de l'utilisateur (squeue, lecture seule), pour ne pas relancer un calcul en cours.

    Returns:
        set[str] | None: noms des travaux en file ; None si squeue est indisponible.
    """
    try:
        reponse = subprocess.run(["squeue", "-u", getpass.getuser(), "-h", "-o", "%j"], capture_output=True, text=True,
                                 timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return set(reponse.stdout.split())


def ligne_csv(v):
    """Écrit une vidéo comme une ligne du fichier des vidéos.

    Args:
        v (dict): la vidéo (video, chemin, pistes, verdict).

    Returns:
        str: la ligne CSV, guillemets compris si une valeur en demande.
    """
    texte = io.StringIO()
    csv.writer(texte, lineterminator="").writerow([v[k] for k in CHAMPS])
    return texte.getvalue()


def a_remplacer(fichier, v, champ, *valeurs):
    """Écrit la consigne pour l'opérateur : quelle ligne du fichier des vidéos changer, et par quoi.

    Args:
        fichier (str): fichier des vidéos.
        v (dict): la vidéo.
        champ (str): "pistes" ou "verdict".
        *valeurs (tuple): couples (cas, nouvelle valeur), un par choix possible.

    Returns:
        str: la consigne, sur plusieurs lignes ; sans numéro de ligne si la vidéo n'est pas dans le fichier (essais).
    """
    numero = None
    if os.path.isfile(fichier):
        with open(fichier, newline="", encoding="utf-8") as f:
            numero = next((n for n, l in enumerate(csv.reader(f), 1) if n > 1 and [c.strip() for c in l[:2]] == [v["video"], v["chemin"]]), None)
    lignes = [f"     2. dans {fichier}{f', ligne {numero}' if numero else ''}, remplacer :",
              f"           {ligne_csv(v)}"]
    for i, (cas, valeur) in enumerate(valeurs):
        lignes += [f"        {'par' if i == 0 else 'ou'}, {cas} :",
                   f"           {ligne_csv(dict(v, **{champ: valeur}))}"]
    return "\n".join(lignes + ["     3. enregistrer, puis relancer : python3 code/main.py"])


# ======================== ÉTAPE 1 — FLAIR (etapes/1_flair) : vidéo -> masques de chaque animal ========================
# 1a. sbatch étape 1 (GPU) -> PDF des pistes ; 1b. l'OPÉRATEUR choisit les pistes (champ pistes) ;
# 1c. sbatch étape 2 -> vidéo de tracking (si pistes = "aucun" : l'OPÉRATEUR clique d'abord l'animal dans un carnet) ;
# 1d. l'OPÉRATEUR regarde la vidéo de tracking (champ verdict) ; 1e. « valider » (à taper) -> segmentation VALIDÉE.
def etat(chemins, v):
    """Dit où en est la segmentation (FLAIR) d'une vidéo, d'après ses fichiers.

    Args:
        chemins (module): config/chemins.py.
        v (dict): la vidéo.

    Returns:
        tuple[str, str]: (genre : COMMANDE, OPÉRATEUR, ATTENTE, PROBLÈME ou VALIDÉE ; texte : commande, consigne ou
        explication, ou pour VALIDÉE le journal du dernier calcul d'étape 2 de FLAIR).
    """
    nom, video = v["video"], v["chemin"]
    ident = chemins.identifiant(nom, video)      # <date>_<nom> (date lue dans le chemin de la vidéo) : devant tous les noms
    sortie = chemins.flair(nom, video)
    # les numéros DJI se répètent d'un jour à l'autre : c'est la date qui distingue deux vidéos du même nom.
    # Même nom ET même date (deux drones) : le vol noté par FLAIR doit être celui du chemin
    origine = chemins.video_d_origine(ident) if os.path.isdir(sortie) else ""
    vols = [chemins.mission(os.path.realpath(os.path.join(chemins.RACINE, p))) for p in (origine, video)]
    if origine and all(m.startswith("MAN_") for m in vols) and vols[0] != vols[1]:
        return "PROBLÈME", f"« {ident} » existe déjà pour un autre vol que chemin : {vols[0]} (attendu : {vols[1]})"
    journaux = {n: sorted(glob.glob(os.path.join(glob.escape(sortie), f"{ident}_etape{n}_*.log"))) for n in (1, 2)}
    suivie = os.path.join(sortie, f"{ident}_tracked.mp4")
    etape2 = "code/etapes/1_flair/lancer_segmentation_etape2.sh"

    # --- 1a / 1b : avant l'étape 2 (étape 1 à lancer, en cours, ou choix des pistes)
    if not journaux[2]:
        if os.path.exists(suivie):
            return "PROBLÈME", f"vidéo de tracking sans journal d'étape 2 : état à vérifier à la main dans {sortie}"
        pdf = [p for p in (f"{ident}_all_masks.pdf",) if os.path.exists(os.path.join(sortie, p))]
        if journaux[1]:
            fin = derniere_ligne(journaux[1][-1])
            # lancer_segmentation_etape1.sh écrit FIN NORMALE ou ÉCHEC ; sans l'un des deux, le calcul n'est pas fini
            if "=== ÉCHEC" in lire(journaux[1][-1]) or (fin.startswith("=== FIN") and not pdf):
                return "PROBLÈME", f"étape 1 en échec ou sans PDF : lire {journaux[1][-1]}"
            if not fin.startswith("=== FIN"):
                return "ATTENTE", f"étape 1 en cours (ou interrompue) : lire {journaux[1][-1]}"
        if not pdf:
            # chemin relatif à truel/indonesia, comme les commandes
            if not os.path.isfile(os.path.join(chemins.RACINE, video)):
                return "PROBLÈME", f"vidéo introuvable : {video}"
            return "COMMANDE", sbatch_gpu(chemins.DIVERS_REL, f"flair1_{ident}", "48G", "02:00:00",
                                          "code/etapes/1_flair/lancer_segmentation_etape1.sh", nom, video,
                                          *REGLAGES_ETAPE1)
        if not v["pistes"]:   # 1b : choix de l'opérateur
            return "OPÉRATEUR", (f"1. ouvrir le PDF des pistes : {os.path.join(sortie, pdf[0])}\n"
                                 + a_remplacer(os.path.join(chemins.RACINE, chemins.VIDEOS_REL), v, "pistes",
                                               ("si les pistes 2 et 5 sont bonnes (mettre leurs numéros)", "2 5"),
                                               ("si aucune n'est bonne (on cliquera alors l'animal sur quelques images)",
                                                "aucun")))
        mode = ["aucun"] if v["pistes"] == "aucun" else ["garder", ",".join(re.findall(r"\d+", v["pistes"]))]
        return "COMMANDE", sbatch_gpu(chemins.DIVERS_REL, f"flair2_{ident}", "128G", "03:00:00", etape2, ident, *mode)

    # --- 1c : étape 2 lancée (en cours, en échec, carnet d'annotation, ou validée)
    journal = journaux[2][-1]
    fin = derniere_ligne(journal)
    if fin.startswith("=== FIN (validé)"):
        # « valider » ne change pas les masques et peut venir après le score :
        # la référence est le dernier calcul d'étape 2 de FLAIR
        calculs = [j for j in journaux[2] if derniere_ligne(j).startswith("=== FIN NORMALE")]
        return "VALIDÉE", calculs[-1] if calculs else journal
    if not fin.startswith("=== FIN"):
        if "Traceback" in lire(journal) or "STOP" in fin:
            return "PROBLÈME", f"étape 2 en échec : lire {journal} ; cause corrigée, renommer ce journal en .log.echec et relancer main.py"
        return "ATTENTE", f"étape 2 en cours (ou interrompue) : lire {journal}"
    if "carnet" in fin:   # pistes = "aucun" ou « annoter » : l'opérateur clique l'animal
        points = os.path.join(sortie, f"{ident}_points.json")
        if os.path.exists(points) and os.path.getmtime(points) > os.path.getmtime(journal):
            return "COMMANDE", sbatch_gpu(chemins.DIVERS_REL, f"flair2_{ident}", "128G", "03:00:00", etape2, ident,
                                          "points", points)
        return "OPÉRATEUR", (f"1. ouvrir dans JupyterLab le carnet {os.path.join(sortie, f'{ident}_annotation.ipynb')}\n"
                             f"     2. cliquer l'animal sur chaque image proposée, puis exécuter la 2e cellule\n"
                             f"     3. relancer : python3 code/main.py (rien à changer dans main.py)")
    if not os.path.exists(suivie):
        return "PROBLÈME", f"étape 2 finie sans vidéo de tracking : lire {journal}"

    # --- 1d / 1e : verdict sur la vidéo de tracking. Il porte la date du journal de la vidéo regardée :
    #     un ancien « valide » ne peut pas effacer les images d'une vidéo de tracking plus récente
    repere = re.search(r"\d{8}_\d{6}(?=\.log$)", journal)[0]
    *verdict, vu = v["verdict"].split() or [""]
    if vu != repere:
        return "OPÉRATEUR", (f"1. regarder la vidéo de tracking : {suivie}\n"
                             + a_remplacer(os.path.join(chemins.RACINE, chemins.VIDEOS_REL), v, "verdict",
                                           ("si le tracking est bon", f"valide {repere}"),
                                           ("sinon, avec les images où recliquer l'animal (numéros ou m:ss)",
                                            f"annoter 990 1:39 {repere}")))
    return "COMMANDE", shlex.join(["bash", etape2, ident, *(["valider"] if verdict == ["valide"] else verdict)])


def etape_FLAIR(chemins, v, file_slurm):
    """Étape 1 du pipeline : état de la segmentation d'une vidéo.

    Args:
        chemins (module): config/chemins.py.
        v (dict): la vidéo.
        file_slurm (set | None): travaux en file.

    Returns:
        tuple[str, str]: (genre, message) ; ATTENTE si un travail flair1_ ou flair2_ de la vidéo est en file, sinon la
        sortie de etat.
    """
    ident = chemins.identifiant(v["video"], v["chemin"])
    if {f"flair1_{ident}", f"flair2_{ident}"} & file_slurm:
        return "ATTENTE", "travail dans la file SLURM"
    return etat(chemins, v)


# ===================== ÉTAPE 2 — frame_selection (etapes/2_frame_selection) : masques -> top 10 % =====================
# Pour une vidéo VALIDÉE : seuils absolus, recadrages 4K, mesures, score (filtre reflets < 8 %), top 10 % par piste.
# Résultats dans <date>_<vidéo>/<date>_<vidéo>_2_frame_selection. Les vidéos à scorer sont regroupées dans UNE commande commune (actions).
def etape_frame_selection(chemins, nom, video, journal, file_slurm):
    """Étape 2 du pipeline : état du score d'une vidéo validée, lu dans <date>_<vidéo>_2_frame_selection.

    Args:
        chemins (module): config/chemins.py.
        nom (str): identifiant <date>_<nom> de la vidéo.
        video (str): chemin de la vidéo.
        journal (str): journal du dernier calcul d'étape 2 de FLAIR ; une sélection plus ancienne ne compte pas.
        file_slurm (set | None): travaux en file.

    Returns:
        tuple: (genre, message, score : (parametres.json, contenu) ou None, a_lancer : True si la vidéo rejoint la
            commande commune).
    """
    dossier = chemins.dossier("selection", nom)
    chaine = chemins.fichier(dossier, "chaine.log")
    texte = lire(chaine) if os.path.isfile(chaine) else ""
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


# ========= ÉTAPES 3 et 4 — SIFT et matching (etapes/3_sift, etapes/4_matching) : top 10 % -> top 5 par piste =========
# Points-clés dans chaque piste (<date>_<vidéo>_3_sift_output) puis paires entre toutes les pistes (<date>_<vidéo>_4_matching_output),
# lancés ensemble par lancer_appariement.sh, avec le fichier des identités (chemins.IDENTITES_REL).
def sift_de_la_video(divers, nom, depuis):
    """Cherche les lancements de lancer_appariement.sh qui contiennent la vidéo.

    Args:
        divers (str): dossier divers (absolu) où chercher.
        nom (str): identifiant <date>_<nom> de la vidéo.
        depuis (float): date du score ; un lancement plus ancien ne compte pas.

    Returns:
        tuple[list, list]: (journaux finis, journaux non finis) de divers/*/sift.log et divers/*/*/sift.log.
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
                (finis if "=== FIN NORMALE" in lire(journal) else ouverts).append(journal)
    return finis, ouverts


def etape_SIFT_matching(chemins, nom, score, file_slurm):
    """Étapes 3 et 4 du pipeline : état de SIFT et du matching d'une vidéo dont le score est fait.

    Args:
        chemins (module): config/chemins.py.
        nom (str): identifiant <date>_<nom> de la vidéo.
        score (tuple): (parametres.json, contenu) du score.
        file_slurm (set | None): travaux en file.

    Returns:
        tuple: (genre, message, comparable : True si la vidéo entre dans le prochain matching, a_lancer : True si elle
            n'a pas encore été comparée).
    """
    parametres, p = score
    sift_finis, sift_ouverts = sift_de_la_video(os.path.join(chemins.RACINE, chemins.DIVERS_REL), nom,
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


# ============== LE PIPELINE, VIDÉO PAR VIDÉO : étape 1, puis 2 si validée, puis 3-4 si le score est fait ==============
def actions(chemins, videos, file_slurm, identites=None):
    """Parcourt le pipeline vidéo par vidéo et fait la liste de ce qu'il reste à faire.

    Args:
        chemins (module): config/chemins.py.
        videos (list[dict]): vidéos vérifiées (fichier des vidéos).
        file_slurm (set | None): travaux en file.
        identites (str | None): fichier des identités des pistes, pour SIFT.

    Returns:
        list[dict]: actions (videos, genre, message, commande, titre) : une par vidéo, puis les commandes communes SCORE
            et SIFT.
    """
    file_slurm = file_slurm or set()
    faits = []

    def ajouter(noms, genre, message, titre=None):
        """Ajoute une action à la liste.

        Args:
            noms (list[str]): vidéos concernées.
            genre (str): COMMANDE, OPÉRATEUR, ATTENTE, PROBLÈME ou VALIDÉE.
            message (str): commande ou consigne.
            titre (str | None): None pour une vidéo, « SCORE » ou « SIFT » pour une commande commune.

        Returns:
            None.
        """
        faits.append({"videos": noms, "genre": genre, "message": message, "titre": titre,
                      "commande": message if genre == "COMMANDE" else None})

    a_scorer, comparables, nouvelles = [], [], []
    for v in verifier_videos(videos):
        nom = v["video"]
        ident = chemins.identifiant(nom, v["chemin"])        # <date>_<nom> : la clé de la vidéo après l'étape 1
        genre, message = etape_FLAIR(chemins, v, file_slurm)                              # étape 1
        if genre == "VALIDÉE":
            genre, message, score, a_lancer = etape_frame_selection(chemins, ident, v["chemin"], message, file_slurm)   # étape 2
            if a_lancer:
                a_scorer.append(ident)
            if score:
                genre, message, comparable, a_lancer = etape_SIFT_matching(chemins, ident, score, file_slurm)   # étapes 3-4
                if comparable:
                    comparables.append(ident)
                if a_lancer:
                    nouvelles.append(ident)
        ajouter([nom], genre, message)
    # étape 2, commande commune : une chaîne de score pour toutes les vidéos validées
    if a_scorer:
        wrap = shlex.join(["bash", "code/etapes/2_frame_selection/lancer_selection.sh", *a_scorer])
        ajouter(a_scorer, "COMMANDE",
                "sbatch --job-name=chaine_score --partition=cpu --cpus-per-task=16 --mem=64G --time=24:00:00 "
                f"--output={chemins.DIVERS_REL}/chaine_score_%j.out --wrap {shlex.quote(wrap)}", "SCORE")
    # étapes 3-4, commande commune : dès qu'une vidéo est nouvelle, le matching compare TOUTES les vidéos scorées
    if nouvelles:
        if not identites or not os.path.isfile(os.path.join(chemins.RACINE, identites)):
            ajouter(nouvelles, "OPÉRATEUR",
                    f"déposer le fichier des identités déjà connues (colonnes video,piste,animal,vol,source) : "
                    f"{os.path.join(chemins.RACINE, identites or chemins.IDENTITES_REL)}", "SIFT")
        else:
            sortie = f"{chemins.DIVERS_REL}/sift_{datetime.datetime.now():%Y-%m-%d_%Hh%M%S}"
            wrap = shlex.join(["bash", "code/etapes/4_matching/lancer_appariement.sh", sortie, identites, *comparables])
            ajouter(comparables, "COMMANDE",
                    "sbatch --job-name=sift --partition=cpu --cpus-per-task=16 --mem=64G --time=03:00:00 "
                    f"--output={chemins.DIVERS_REL}/sift_%j.out --wrap {shlex.quote(wrap)}", "SIFT")
    return faits


# ============================================ AFFICHAGE ET LANCEMENT ============================================
def afficher(chemins, faits, file_inconnue=False, executer=False):
    """Met la liste des actions en texte pour l'opérateur.

    Args:
        chemins (module): config/chemins.py.
        faits (list[dict]): sortie de actions.
        file_inconnue (bool): True si la file SLURM n'a pas pu être lue.
        executer (bool): True avec --executer, pour ne pas annoncer « rien n'est lancé ».

    Returns:
        str: le texte affiché.
    """
    entete = ("--executer : les commandes sbatch sont lancées après cette liste ; les autres restent à taper depuis :"
              if executer else "À BLANC : rien n'est lancé. Commandes à taper depuis :")
    texte = [entete, f"  cd {shlex.quote(chemins.RACINE)}", ""]
    if file_inconnue:
        texte.insert(0, "ATTENTION : file SLURM non consultée ; vérifier squeue avant de relancer une commande.")
    for a in faits:
        if a["titre"] is None:
            texte.append(f"{a['videos'][0]}\n  {a['genre']} : {a['message']}")
        elif a["commande"]:
            texte += ["", f"{a['titre']} :", a["commande"]]
        else:
            texte += ["", f"{a['titre']} : {a['message']}"]
    return "\n".join(texte)


def lancer_shell(commande, cwd):
    """Exécute une commande dans un shell.

    Args:
        commande (str): commande.
        cwd (str): dossier de départ.

    Returns:
        int: code de sortie (0 = réussi).
    """
    return subprocess.run(commande, shell=True, cwd=cwd).returncode


def appliquer(faits, racine, executer=False, runner=lancer_shell, dire=lambda texte: None):
    """Lance les commandes sbatch de la liste, dans l'ordre (seulement avec executer=True).

    Args:
        faits (list[dict]): sortie de actions.
        racine (str): dossier de départ des commandes.
        executer (bool): False = à blanc, rien n'est lancé.
        runner (callable): fonction qui exécute une commande (lancer_shell ; remplacée dans les tests).
        dire (callable): fonction qui affiche ce qui est lancé.

    Returns:
        list[tuple]: (action, statut : « lancée », « échec », « à blanc » ou « non lancée ») ; rien n'est lancé après un
            échec.
    """
    resultats, arret = [], False
    for action in faits:
        commande = action["commande"]
        lancable = action["genre"] == "COMMANDE" and bool(commande) and commande.startswith("sbatch ")
        if not lancable:
            # opérateur, attente, problème, ou commande directe (valider, annoter) : jamais lancée
            statut = "non lancée"
        elif not executer:
            statut = "à blanc"
        elif arret:
            statut = "non lancée"
        else:
            dire(f"lance ({', '.join(action['videos'])}) : {commande}")
            statut = "lancée" if runner(commande, racine) == 0 else "échec"
            arret = statut == "échec"
        resultats.append((action, statut))
    return resultats


# ============================================== PROGRAMME PRINCIPAL ==============================================
def main(arguments, videos=None, identites=None):
    """Programme principal : affiche l'état de chaque vidéo et, avec --executer, lance les sbatch.

    Args:
        arguments (list[str]): options de la ligne de commande.
        videos (list[dict] | None): remplace le fichier des vidéos (essais) ; None = chemins.VIDEOS_REL.
        identites (str | None): remplace le fichier des identités (essais) ; None = chemins.IDENTITES_REL.

    Returns:
        None.
    """
    if {"-h", "--help", "--aide"} & set(arguments):
        print(__doc__ + "\n    python3 code/main.py              # à blanc : affiche, ne lance rien"
            "\n    python3 code/main.py --executer   # lance aussi les sbatch")
        return
    executer = "--executer" in arguments
    chemins = charger_chemins()
    # fichier = os.path.join(chemins.RACINE, chemins.VIDEOS_REL)
    fichier = chemins.VIDEOS_TO_PROCESS
    videos = lire_videos(fichier) if videos is None else videos
    identites = chemins.IDENTITES_REL if identites is None else identites
    if not videos:
        sys.exit(f"STOP : aucune vidéo ; en ajouter dans {fichier} (une ligne par vidéo)")
    file_slurm = travaux_en_file()
    if executer and file_slurm is None:   # sans la file, on pourrait lancer deux fois le même travail
        sys.exit("STOP : file SLURM non consultée (squeue indisponible) ; rien n'est lancé.")
    # attendu = os.path.join(chemins.RACINE, "code")
    attendu = chemins.OUTPUT
    ici = os.path.dirname(os.path.abspath(__file__))
    if os.path.realpath(ici) != os.path.realpath(attendu):
        print(f"ATTENTION : ce dépôt est dans {ici}, mais les commandes affichées supposent {attendu} (voir "
              f"README.md).")
        if executer:
            sys.exit("STOP : avec --executer, le dépôt doit être dans " + attendu)
    # calculées UNE fois : ce qui est affiché est ce qui est lancé
    faits = actions(chemins, videos, file_slurm, identites)
    print(afficher(chemins, faits, file_slurm is None, executer))
    if not executer:
        return
    print("\n--executer : lancement des commandes sbatch")
    for action, statut in appliquer(faits, chemins.OUTPUT, False, dire=print):
        if statut in ("lancée", "échec"):
            print(f"  {statut} : {', '.join(action['videos'])}")


if __name__ == "__main__":
    main(sys.argv[1:])
