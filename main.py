#!/usr/bin/env python3
"""Rôle   : le seul programme à lancer : dit la prochaine étape de chaque vidéo.
Entrée : videos_a_traiter.csv et les dossiers des vidéos (resultats/).
Sortie : à l'écran, les commandes et les choix à faire ; rien n'est lancé sans --executer.
Usage  : python3 main.py [--executer]   (depuis photoID ; python3 code/main.py si le dépôt est cloné sous code/)
"""
import csv
import datetime
import getpass
import os
import re
import shlex
import subprocess
import sys

sys.dont_write_bytecode = True   # importer chemins.py ne doit rien écrire à côté du code

# Chaque étape a son fichier « avancement » dans son dossier : il dit où en est la vidéo et la prochaine action.
ICI = os.path.dirname(os.path.abspath(__file__))
for dossier in ("etapes", "etapes/1_flair", "etapes/2_frame_selection", "etapes/4_matching"):
    sys.path.insert(0, os.path.join(ICI, dossier))
from commun import CHAMPS, chemin_du_code, consigne_pour_changer_le_csv, sbatch_gpu  # noqa: E402,F401
from avancement_flair import avancement_flair  # noqa: E402               étape 1 : FLAIR
from avancement_selection import avancement_selection  # noqa: E402         étape 2 : frame_selection
from avancement_sift_et_matching import avancement_sift_et_matching  # noqa: E402   étapes 3 et 4 : SIFT et matching

# L'OPÉRATEUR remplit un fichier HORS DU DÉPÔT, resultats/videos_a_traiter.csv (chemins.VIDEOS_REL), une ligne par vidéo :
#   video   : nom unique « numéro_vol » (lettres, chiffres, _ ou -), ex. DJI_0042_M171
#   chemin  : fichier vidéo chez Laura (Data/MAN/.../Scientific/AAAAMMJJ/...), relatif à photoID ou absolu
#   pistes  : vide = pas encore choisi ; « 2 5 » = numéros des pistes gardées (lus dans le PDF) ;
#             « aucun » = aucune piste bonne : on cliquera l'animal dans un carnet
#   verdict : vide = vidéo de tracking pas encore regardée ; sinon recopier la ligne proposée par le programme :
#             « valide <repère> » (tracking bon) ou « annoter <images> <repère> » (recliquer l'animal sur ces images)
# Les identités déjà connues sont dans resultats/identites_pistes.csv (chemins.IDENTITES_REL),
# nécessaire pour SIFT et matching.
# Hors du dépôt : modifier ces fichiers sur le serveur ne gêne jamais un git pull.

REGLES = {"video": r"[A-Za-z0-9_-]+", "chemin": r"[^\"]+", "pistes": r"|aucun|\d+([ ,]+\d+)*",
          # le dernier mot du verdict désigne la vidéo de tracking regardée
          "verdict": r"|(valide|annoter( (\d+:)?\d+)+) \d{8}_\d{6}"}


# ======================================== OUTILS COMMUNS (lecture seule) ========================================
def charger_chemins():
    """Importe config/chemins.py, qui dit où sont les dossiers.

    Returns:
        module: chemins. Il vient du dépôt, ou du dossier PHOTOID_CODE s'il est donné (essais).
    """
    depot = os.environ.get("PHOTOID_CODE") or os.path.dirname(os.path.abspath(__file__))
    if not os.path.isfile(os.path.join(depot, "config", "chemins.py")):
        sys.exit(f"STOP : config/chemins.py introuvable dans {depot}")
    sys.path.insert(0, os.path.join(depot, "config"))
    import chemins
    return chemins


def lire_videos(fichier):
    """Lit le fichier des vidéos rempli par l'opérateur.

    Args:
        fichier (str): chemin de videos_a_traiter.csv.

    Returns:
        list[dict]: une ligne par vidéo, avec les champs video, chemin, pistes et verdict. Une case vide vaut "".
        Le programme s'arrête si le fichier manque ou si son en-tête n'est pas video,chemin,pistes,verdict.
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
        videos (list[dict]): les lignes du fichier des vidéos.

    Returns:
        list[dict]: les mêmes lignes, sans espaces autour des textes.
        Le programme s'arrête à la première erreur : champ manquant, valeur refusée, ou même vidéo deux fois.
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


def travaux_en_file():
    """Lit la file SLURM de l'utilisateur (squeue), pour ne pas relancer un calcul en cours. Ne change rien.

    Returns:
        set[str] | None: les noms des travaux en file, ou None si squeue n'existe pas.
    """
    try:
        reponse = subprocess.run(["squeue", "-u", getpass.getuser(), "-h", "-o", "%j"], capture_output=True, text=True,
                                 timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return set(reponse.stdout.split())



# ============== LE PIPELINE, VIDÉO PAR VIDÉO : étape 1, puis 2 si validée, puis 3-4 si le score est fait ==============
def lister_les_consignes(chemins, videos, file_slurm, identites=None):
    """Parcourt les vidéos une par une et fait la liste de ce qu'il reste à faire.

    Args:
        chemins (module): config/chemins.py.
        videos (list[dict]): les vidéos vérifiées.
        file_slurm (set | None): les noms des travaux en file.
        identites (str | None): le fichier des identités des pistes, pour SIFT.

    Returns:
        list[dict]: les consignes, avec les champs videos, genre, message, commande et titre.
        Il y a une consigne par vidéo, puis les commandes communes SCORE et SIFT.
    """
    file_slurm = file_slurm or set()
    consignes = []

    def ajouter_une_consigne(noms, genre, message, titre=None):
        """Ajoute une consigne à la liste.

        Args:
            noms (list[str]): les vidéos concernées.
            genre (str): COMMANDE, OPÉRATEUR, ATTENTE, PROBLÈME ou VALIDÉE.
            message (str): la commande ou la consigne.
            titre (str | None): None pour une vidéo seule, « SCORE » ou « SIFT » pour une commande commune.

        Returns:
            None.
        """
        consignes.append({"videos": noms, "genre": genre, "message": message, "titre": titre,
                      "commande": message if genre == "COMMANDE" else None})

    a_scorer, comparables, nouvelles = [], [], []
    for v in verifier_videos(videos):
        nom = v["video"]
        ident = chemins.identifiant(nom, v["chemin"])        # <date>_<nom> : la clé de la vidéo après l'étape 1
        genre, message = avancement_flair(chemins, v, file_slurm)                              # étape 1
        if genre == "VALIDÉE":
            genre, message, score, a_lancer = avancement_selection(chemins, ident, v["chemin"], message, file_slurm)   # étape 2
            if a_lancer:
                a_scorer.append(ident)
            if score:
                genre, message, comparable, a_lancer = avancement_sift_et_matching(chemins, ident, score, file_slurm)   # étapes 3-4
                if comparable:
                    comparables.append(ident)
                if a_lancer:
                    nouvelles.append(ident)
        ajouter_une_consigne([nom], genre, message)
    # étape 2, commande commune : une chaîne de score pour toutes les vidéos validées
    if a_scorer:
        wrap = shlex.join(["bash", chemin_du_code(chemins, "etapes", "2_frame_selection", "lancer_selection.sh"), *a_scorer])
        ajouter_une_consigne(a_scorer, "COMMANDE",
                "sbatch --job-name=chaine_score --partition=cpu --cpus-per-task=16 --mem=64G --time=24:00:00 "
                f"--output={chemins.DIVERS_REL}/chaine_score_%j.out --wrap {shlex.quote(wrap)}", "SCORE")
    # étapes 3-4, commande commune : dès qu'une vidéo est nouvelle, le matching compare TOUTES les vidéos scorées
    if nouvelles:
        if not identites or not os.path.isfile(os.path.join(chemins.RACINE, identites)):
            ajouter_une_consigne(nouvelles, "OPÉRATEUR",
                    f"déposer le fichier des identités déjà connues (colonnes video,piste,animal,vol,source) : "
                    f"{os.path.join(chemins.RACINE, identites or chemins.IDENTITES_REL)}", "SIFT")
        else:
            sortie = f"{chemins.DIVERS_REL}/sift_{datetime.datetime.now():%Y-%m-%d_%Hh%M%S}"
            wrap = shlex.join(["bash", chemin_du_code(chemins, "etapes", "4_matching", "lancer_appariement.sh"), sortie, identites, *comparables])
            ajouter_une_consigne(comparables, "COMMANDE",
                    "sbatch --job-name=sift --partition=cpu --cpus-per-task=16 --mem=64G --time=03:00:00 "
                    f"--output={chemins.DIVERS_REL}/sift_%j.out --wrap {shlex.quote(wrap)}", "SIFT")
    return consignes


# ============================================ AFFICHAGE ET LANCEMENT ============================================
def afficher_les_consignes(chemins, consignes, file_inconnue=False, executer=False):
    """Met la liste des consignes en texte pour l'opérateur.

    Args:
        chemins (module): config/chemins.py.
        consignes (list[dict]): le résultat de lister_les_consignes.
        file_inconnue (bool): True si on n'a pas pu lire la file SLURM.
        executer (bool): True avec --executer. Le texte n'annonce alors plus « rien n'est lancé ».

    Returns:
        str: le texte à afficher.
    """
    entete = ("--executer : les commandes sbatch sont lancées après cette liste ; les autres restent à taper depuis :"
              if executer else "À BLANC : rien n'est lancé. Commandes à taper depuis :")
    texte = [entete, f"  cd {shlex.quote(chemins.RACINE)}", ""]
    if file_inconnue:
        texte.insert(0, "ATTENTION : file SLURM non consultée ; vérifier squeue avant de relancer une commande.")
    for a in consignes:
        if a["titre"] is None:
            texte.append(f"{a['videos'][0]}\n  {a['genre']} : {a['message']}")
        elif a["commande"]:
            texte += ["", f"{a['titre']} :", a["commande"]]
        else:
            texte += ["", f"{a['titre']} : {a['message']}"]
    return "\n".join(texte)


def executer_commande(commande, cwd):
    """Exécute une commande dans un shell.

    Args:
        commande (str): la commande.
        cwd (str): le dossier de départ.

    Returns:
        int: le code de sortie (0 = réussi).
    """
    return subprocess.run(commande, shell=True, cwd=cwd).returncode


def lancer_les_commandes(consignes, racine, executer=False, runner=executer_commande, dire=lambda texte: None):
    """Lance les commandes sbatch de la liste, dans l'ordre. Elle ne lance rien si executer vaut False.

    Args:
        consignes (list[dict]): le résultat de lister_les_consignes.
        racine (str): le dossier de départ des commandes.
        executer (bool): False = à blanc, rien n'est lancé.
        runner (callable): la fonction qui exécute une commande. Les tests la remplacent.
        dire (callable): la fonction qui affiche ce qui est lancé.

    Returns:
        list[tuple]: des couples (consigne, statut). Le statut est « lancée », « échec », « à blanc » ou « non lancée ».
        Après un échec, plus rien n'est lancé.
    """
    resultats, arret = [], False
    for action in consignes:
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
    """Affiche l'état de chaque vidéo et, avec --executer, lance les commandes sbatch.

    Args:
        arguments (list[str]): les options de la ligne de commande.
        videos (list[dict] | None): des vidéos à la place du fichier (essais). None = lire le fichier.
        identites (str | None): un fichier d'identités à la place du fichier habituel (essais). None = le fichier habituel.

    Returns:
        None.
    """
    if {"-h", "--help", "--aide"} & set(arguments):
        print(__doc__ + "\n    python3 main.py              # à blanc : affiche, ne lance rien"
            "\n    python3 main.py --executer   # lance aussi les sbatch")
        return
    executer = "--executer" in arguments
    chemins = charger_chemins()
    fichier = os.path.join(chemins.RACINE, chemins.VIDEOS_REL)
    videos = lire_videos(fichier) if videos is None else videos
    identites = chemins.IDENTITES_REL if identites is None else identites
    if not videos:
        sys.exit(f"STOP : aucune vidéo ; en ajouter dans {fichier} (une ligne par vidéo)")
    file_slurm = travaux_en_file()
    if executer and file_slurm is None:   # sans la file, on pourrait lancer deux fois le même travail
        sys.exit("STOP : file SLURM non consultée (squeue indisponible) ; rien n'est lancé.")
    # calculées UNE fois : ce qui est affiché est ce qui est lancé
    consignes = lister_les_consignes(chemins, videos, file_slurm, identites)
    print(afficher_les_consignes(chemins, consignes, file_slurm is None, executer))
    if not executer:
        return
    os.makedirs(os.path.join(chemins.RACINE, chemins.DIVERS_REL), exist_ok=True)   # SLURM n'écrit pas ses journaux dans un dossier absent
    print("\n--executer : lancement des commandes sbatch")
    for action, statut in lancer_les_commandes(consignes, chemins.RACINE, True, dire=print):
        if statut in ("lancée", "échec"):
            print(f"  {statut} : {', '.join(action['videos'])}")


if __name__ == "__main__":
    main(sys.argv[1:])
