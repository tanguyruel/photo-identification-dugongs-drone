#!/usr/bin/env python3
"""Rôle   : vérifie les décisions de main.py ; rien n'est lancé.
Entrée : des données fictives, créées par le test.
Sortie : des lignes « OK » ; arrêt au premier contrôle raté.
Usage  : python tests/test_main.py
"""
import json
import os
import shlex
import sys
import tempfile

ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # racine du dépôt
os.environ["PHOTOID_CODE"] = ICI                 # config/chemins.py du dépôt
sys.path.insert(0, ICI)
import main as M

chemins = M.charger_chemins()
ancienne = chemins.RACINE


def bilan(chemins, videos, file_slurm, identites=None):
    """Rend le texte que main.py afficherait pour ces vidéos."""
    return M.afficher(chemins, M.actions(chemins, videos, file_slurm, identites), file_slurm is None)


def ecrire(chemin, contenu="x", date=None):
    """Écrit un faux fichier (chemin, contenu), avec une date de modification imposée si date est donnée."""
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    with open(chemin, "w", encoding="utf-8") as f:
        f.write(contenu)
    if date:
        os.utime(chemin, (date, date))


with tempfile.TemporaryDirectory() as r:
    chemins.RACINE = r
    video = os.path.join(r, "laura", "Sangihe-island-monitoring", "Scientific", "20260101", "Bukide", "MAN_X_M1", "V 1.MP4")

    def voir(pistes="", verdict="", chemin=video):
        """État de la fausse vidéo V1 pour des pistes et un verdict donnés (rend (genre, texte))."""
        return M.etat(chemins, dict(video="V1", chemin=chemin, pistes=pistes, verdict=verdict))

    def bil(pistes="2,5", verdict="valide 20260101_000001", **k):
        """Texte affiché par main.py pour la seule vidéo V1."""
        return bilan(chemins, [dict(video="V1", chemin=video, pistes=pistes, verdict=verdict)], k.pop("file", set()),
                       **k)

    # 1. ÉTAPE 1 (FLAIR) : la vidéo traverse tous les états, dans l'ordre où l'opérateur les rencontre.
    #    Pourquoi : à chaque état, main.py affiche une seule action, la suivante ; il ne relance pas un calcul en cours
    #    et ne propose « valider » qu'après le verdict.
    assert voir()[0] == "PROBLÈME"                                  # vidéo absente
    ecrire(video)
    genre, commande = voir()
    assert genre == "COMMANDE" and "code/etapes/1_flair/lancer_segmentation_etape1.sh" in commande
    assert shlex.split(shlex.split(commande)[-1])[3] == video       # un chemin avec espace est transmis intact
    assert voir(chemin=os.path.relpath(video, r))[0] == "COMMANDE"  # chemin relatif à truel/indonesia accepté
    sortie = chemins.flair("V1", video)
    log1 = chemins.fichier(sortie, "etape1_20260101_000000.log")
    ecrire(log1, "=== FLAIR")
    assert voir()[0] == "ATTENTE"                                   # étape 1 en cours
    ecrire(log1, "=== FLAIR\n=== ÉCHEC code 1\netape1 5")
    assert voir()[0] == "PROBLÈME"                                  # étape 1 en échec
    ecrire(log1, "=== FIN NORMALE")
    ecrire(chemins.fichier(sortie, "all_masks.pdf"))
    assert voir()[0] == "OPÉRATEUR"                                 # choix des pistes
    assert "garder 2,5" in voir("2 5")[1] and voir("aucun")[1].endswith("V1 aucun'")
    log2 = chemins.fichier(sortie, "etape2_20260101_000001.log")
    ecrire(log2, "=== FIN (carnet prêt)", 1000)
    assert voir("aucun")[0] == "OPÉRATEUR"                          # carnet d'annotation à remplir
    ecrire(chemins.fichier(sortie, "points.json"), date=1500)
    # points posés après le carnet : étape 2 relancée avec eux
    assert " points " in voir("aucun")[1]
    ecrire(log2, "=== FIN NORMALE", 1000)
    assert voir("2")[0] == "PROBLÈME"                               # étape 2 finie sans vidéo suivie
    ecrire(chemins.fichier(sortie, "tracked.mp4"))
    assert voir("2")[0] == "OPÉRATEUR"                              # vidéo suivie à regarder
    assert voir("2", "valide 20250101_000000")[0] == "OPÉRATEUR"    # verdict d'une vidéo suivie plus ancienne : ignoré
    assert voir("2", "valide 20260101_000001")[1].endswith("V1 valider")
    assert voir("2", "annoter 990 1:39 20260101_000001")[1].endswith("V1 annoter 990 1:39")
    # même nom, même date, autre vol noté par FLAIR
    temps = chemins.fichier(sortie, "temps.json")
    ecrire(temps, json.dumps({"video": video.replace("MAN_X_M1", "MAN_X_M2")}))
    genre, texte = voir("2", "valide 20260101_000001")
    assert genre == "PROBLÈME" and "autre vol" in texte, texte
    ecrire(temps, json.dumps({"video": video}))
    ecrire(log2, "STOP : résultats finaux incomplets, rien n'est effacé")
    assert voir()[0] == "PROBLÈME"                                  # étape 2 en échec
    ecrire(log2, "=== FIN NORMALE", 1000)
    ecrire(chemins.fichier(sortie, "etape2_20260101_000002.log"), "=== FIN (validé)", 3000)
    # un score se compare au calcul des masques, pas à la validation
    assert voir() == ("VALIDÉE", log2)
    print("1. étape 1 (FLAIR), tous les états : OK")

    # 2. MESSAGE À L'OPÉRATEUR : il montre la ligne du fichier des vidéos (avec son numéro) et la ligne à mettre à la
    #    place, seul le champ visé change.
    #    Pourquoi : l'opérateur recopie la ligne proposée, avec la bonne syntaxe et le bon repère de date.
    liste = os.path.join(r, "videos_a_traiter.csv")
    ecrire(liste, "video,chemin,pistes,verdict\nV8,b.MP4,,\nV9,a.MP4,,\n")
    t = M.a_remplacer(liste, dict(video="V9", chemin="a.MP4", pistes="", verdict=""), "pistes", ("cas", "2 5")).split("\n")
    assert "ligne 3" in t[0] and t[1].strip() == "V9,a.MP4,,", t
    assert t[3].strip() == "V9,a.MP4,2 5,", t
    # vidéo absente du fichier : pas de numéro
    assert ", ligne" not in M.a_remplacer(liste, dict(video="V7", chemin="c.MP4", pistes="", verdict=""), "pistes", ("cas", "1")).split("\n")[0]
    assert M.lire_videos(liste) == [dict(video="V8", chemin="b.MP4", pistes="", verdict=""),
                                    dict(video="V9", chemin="a.MP4", pistes="", verdict="")]
    # fichier absent, puis en-tête sans la colonne verdict
    for contenu in (None, "video,chemin,pistes\nV1,a.MP4,\n"):
        faux = os.path.join(r, "faux_videos.csv")
        if contenu:
            ecrire(faux, contenu)
        try:
            M.lire_videos(faux)
            assert False, contenu
        except SystemExit as e:
            assert str(e).startswith("STOP"), e
    print("2. ligne à remplacer, lecture du fichier des vidéos : OK")

    # 3. ÉTAPE 2 (frame_selection) : le score n'est compté que s'il est postérieur aux masques ET filtré à 8 % de
    #    reflets.
    #    Pourquoi : un score plus ancien que les masques, ou fait sans le filtre des reflets, n'est pas celui de la
    #    méthode actuelle ; il n'est pas compté.
    assert "code/etapes/2_frame_selection/lancer_selection.sh" in bil()
    assert "file SLURM non consultée" in bil(file=None)
    assert "lancer_selection.sh" not in bil(file={"chaine_score"})
    assert "travail dans la file" in bil(file={"flair2_20260101_V1"})
    selection = chemins.dossier("selection", "V1", video)
    chaine = chemins.fichier(selection, "chaine.log")
    entete = "=== chaîne score : V1 (2026) ;\n"
    ecrire(chaine, entete + "=== FIN NORMALE (1)\n", 500)           # sélection antérieure aux masques actuels
    assert "lancer_selection.sh 20260101_V1" in bil()
    ecrire(chaine, entete, 1500)
    assert "chaîne de score non finie" in bil()
    ecrire(chaine, entete + "=== FIN NORMALE (1)\n", 1500)
    vide = bil()
    assert "aucune image retenue" in vide and "lancer_" not in vide.split("V1\n")[1]

    def noter(chemin, reflets, cle="20260101_V1 p2", n=10):
        """Écrit un faux parametres.json de score (seuil de reflets, piste, nombre de frames notées)."""
        ecrire(chemin, json.dumps({"reflets_max_pct": reflets, "frames_notees_par_piste": {cle: n}}), 1500)

    score = chemins.fichier(chemins.fichier(selection, "score"), "parametres.json")
    for reflets in (None, 5.0):                                      # sans filtre ou autre seuil
        noter(score, reflets)
        assert "score fait" not in bil() and "renommer le dossier" in bil(), reflets
    noter(score, 8.0)
    assert "score fait" in bil()
    print("3. étape 2 (score) : OK")

    # 4. ÉTAPES 3-4 (SIFT et matching) : commande commune seulement avec le fichier d'identités, et pas deux fois.
    #    Pourquoi : sans le fichier d'identités, les catégories du tableau final sont fausses ; un SIFT déjà fait ou en
    #    cours n'est pas relancé.
    sans_ident = bil()
    assert "lancer_appariement.sh" not in sans_ident and "identités déjà connues" in sans_ident
    ident = os.path.join(r, "identites.csv")
    ecrire(ident, "video,piste,animal,vol,source\n")
    avec = bil(identites=ident)
    assert "code/etapes/4_matching/lancer_appariement.sh" in avec and f"{ident} 20260101_V1" in avec, avec
    assert "lancer_appariement.sh" not in bil(file={"sift"}, identites=ident)
    sift = os.path.join(r, "divers", "sift_x")
    ecrire(os.path.join(sift, "top10_fusion.csv"), "video,piste,image\n20260101_V1,2,1\n", 2000)
    ecrire(os.path.join(sift, "sift.log"), "=== SIFT : x\n", 2000)
    assert "SIFT non fini" in bil(identites=ident)
    ecrire(os.path.join(sift, "sift.log"), "=== SIFT : x\n=== FIN NORMALE (1)\n", 500)   # antérieur au score
    assert "lancer_appariement.sh" in bil(identites=ident)
    ecrire(os.path.join(sift, "sift.log"), "=== SIFT : x\n=== FIN NORMALE (1)\n", 2000)
    fait = bil(identites=ident)
    assert "SIFT fait" in fait and "lancer_appariement.sh" not in fait
    # une 2e vidéo, scorée et jamais comparée : le matching repart avec TOUTES les vidéos scorées
    deux = [dict(video=n, chemin=video.replace("V 1", n), pistes="2,5", verdict="valide 20260101_000001") for n in ("V1", "V2")]
    for nom_v, suite in (("etape1", "000000"), ("etape2", "000001")):
        ecrire(chemins.fichier(chemins.flair("V2", deux[1]["chemin"]), f"{nom_v}_20260101_{suite}.log"), "=== FIN NORMALE", 1000)
    ecrire(chemins.fichier(chemins.flair("V2"), "tracked.mp4"))
    ecrire(chemins.fichier(chemins.flair("V2"), "etape2_20260101_000002.log"), "=== FIN (validé)", 1200)
    ecrire(chemins.fichier(chemins.dossier("selection", "V2"), "chaine.log"), "=== FIN NORMALE\n", 1500)
    noter(chemins.fichier(chemins.fichier(chemins.dossier("selection", "V2"), "score"), "parametres.json"), 8.0, "20260101_V2 p1")
    assert f"{ident} 20260101_V1 20260101_V2" in bilan(chemins, deux, set(), identites=ident)
    noter(score, 8.0, n=0)
    zero = bil(identites=ident)                                      # aucune frame sous 8 % : rien à passer à SIFT
    assert "aucune image" in zero and "lancer_appariement.sh" not in zero
    print("4. étapes 3-4 (SIFT, matching) : OK")

    # 5. FICHIER DES VIDÉOS : les valeurs dangereuses ou mal écrites sont refusées avant toute commande.
    #    Pourquoi : ces valeurs sont recopiées dans des commandes shell ; une valeur mal écrite pourrait lancer autre
    #    chose, et « valider » efface des images.
    for faux in ([dict(video="V1", chemin="x", pistes="", verdict="")] * 2,                  # deux fois la même vidéo
                 [dict(video="V1", chemin="v", pistes="", verdict="valide")],               # verdict sans repère
                 [dict(video="x y", chemin="v", pistes="", verdict="")],                    # espace dans le nom
                 [dict(video="V1", chemin="v", pistes="$(id)", verdict="")],                # commande cachée
                 [dict(video="V1", chemin="v", pistes="")]):                                # champ manquant
        try:
            M.verifier_videos(faux)
        except SystemExit:
            continue
        raise AssertionError(f"accepté : {faux}")
    # même nom à deux dates : deux vidéos différentes, acceptées
    assert len(M.verifier_videos([dict(video="V1", chemin=f"/l/Scientific/{d}/V1.MP4", pistes="", verdict="")
                                  for d in ("20260101", "20260102")])) == 2
    print("5. fichier des vidéos vérifié : OK")

    # 6. --executer sans file SLURM : refus. Pourquoi : sans squeue, main.py ne voit pas les calculs en cours et
    # pourrait lancer deux fois le même.
    M.travaux_en_file = lambda: None
    try:
        M.main(["--executer"], videos=[dict(video="V1", chemin=video, pistes="", verdict="")])
        raise AssertionError("--executer sans file SLURM aurait dû s'arrêter")
    except SystemExit as e:
        assert "file SLURM non consultée" in str(e)
chemins.RACINE = ancienne
print("6. --executer sans file SLURM : refusé : OK")

# 7. appliquer : seules les commandes « sbatch » partent, une fois, dans l'ordre ; un échec arrête tout.
#    Pourquoi : --executer lance seulement les calculs ; les choix de l'opérateur et « valider » (qui efface des images)
#    restent faits à la main.
SB1, SB2, SB3 = "sbatch --job-name=a --wrap 'x'", "sbatch --job-name=b --wrap 'y'", "sbatch --job-name=c --wrap 'z'"
liste = [
    {"videos": ["V1"], "genre": "COMMANDE", "message": SB1, "commande": SB1},
    {"videos": ["V2"], "genre": "OPÉRATEUR", "message": "ouvrir le PDF", "commande": None},
    {"videos": ["V3"], "genre": "COMMANDE", "message": "bash x.sh V3 valider", "commande": "bash x.sh V3 valider"},
    {"videos": ["V4"], "genre": "ATTENTE", "message": "dans la file", "commande": None},
    {"videos": ["V5"], "genre": "PROBLÈME", "message": "à lire", "commande": None},
    {"videos": ["V6"], "genre": "VALIDÉE", "message": "x", "commande": None},
    # commande commune à deux vidéos : lancée UNE fois
    {"videos": ["V7", "V8"], "genre": "COMMANDE", "message": SB2, "commande": SB2},
]


def faux_runner(appels, code=0):
    """Rend un faux lanceur qui note chaque (commande, dossier) et rend code pour SB2, 0 sinon."""
    def run(commande, cwd):
        """Note l'appel et rend le code de sortie simulé."""
        appels.append((commande, cwd))
        return code if commande == SB2 else 0
    return run


appels = []
blanc = M.appliquer(liste, "/racine", executer=False, runner=faux_runner(appels))
assert appels == [] and [s for _, s in blanc].count("à blanc") == 2, (appels, blanc)
appels = []
fait = M.appliquer(liste, "/racine", executer=True, runner=faux_runner(appels))
assert appels == [(SB1, "/racine"), (SB2, "/racine")], appels
assert [s for _, s in fait] == ["lancée", "non lancée", "non lancée", "non lancée", "non lancée", "non lancée", "lancée"], fait
appels = []
echec = M.appliquer(liste + [{"videos": ["V9"], "genre": "COMMANDE", "message": SB3, "commande": SB3}], "/racine",
                    executer=True, runner=faux_runner(appels, code=1))
assert appels == [(SB1, "/racine"), (SB2, "/racine")] and echec[-2][1] == "échec" and echec[-1][1] == "non lancée", (appels, echec)
print("7. appliquer (--executer) : OK")
# 8. les journaux SLURM vont dans le dossier divers donné par chemins.py (DIVERS_REL), relatif à la racine d'où partent
#    les commandes
#    Pourquoi : si l'arborescence change, seul chemins.py doit changer.
assert M.sbatch_gpu(chemins.DIVERS_REL, "flair1_X", "48G", "02:00:00", "a.sh", "X") == (
    "sbatch --job-name=flair1_X --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=02:00:00 "
    f"--output={chemins.DIVERS_REL}/flair1_X_%j.out --wrap 'bash a.sh X'")
print("8. sbatch_gpu : OK")
# 9. le titre de la liste dit vrai : « rien n'est lancé » seulement sans --executer
#    Pourquoi : avec --executer, les sbatch partent juste après.
assert "rien n'est lancé" in M.afficher(chemins, []) and "rien n'est lancé" not in M.afficher(chemins, [], executer=True)
print("9. titre de la liste avec et sans --executer : OK")
# 10. les fichiers d'exemple du dépôt sont lisibles tels quels
#     Pourquoi : on les copie pour démarrer ; un exemple refusé bloquerait le premier lancement.
exemples = os.path.join(os.path.dirname(os.path.abspath(M.__file__)), "docs", "exemples")
assert len(M.verifier_videos(M.lire_videos(os.path.join(exemples, "videos_a_traiter.csv")))) == 4
with open(os.path.join(exemples, "identites_pistes.csv"), encoding="utf-8") as f:
    assert f.readline().strip() == "video,piste,animal,vol,source"
print("10. fichiers d'exemple : OK")
print("TOUT EST OK")
