"""Rôle   : vérifie la ligne d'une vidéo dans le récapitulatif, et que les cases remplies à la main sont gardées.
Entrée : une fausse arborescence et un faux classeur, créés par le test.
Sortie : « OK » ; arrêt au premier contrôle raté.
Usage  : python tests/test_recap_videos.py
"""
import contextlib, csv, io, json, os, sys, tempfile

from openpyxl import Workbook

t = tempfile.TemporaryDirectory()
os.environ["PHOTOID_TRUEL"] = t.name
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "etapes", "1_flair", "stat"))
import recap_videos as M

mission = "MAN_MIN3_BUKIDE1_M151_F2_2026_F"
laura = f"/laura/Sangihe-island-monitoring/Scientific/20260508/Bukide/{mission}/DJI_0001.MP4"   # le vol vient du chemin de Laura
os.makedirs(M.chemins.flair("DJI_0001", laura))   # photo_id/sangihe/20260508_DJI_0001/20260508_DJI_0001_1_flair_output
with open(M.chemins.fichier(M.chemins.flair("DJI_0001"), "temps.json"), "w") as f:
    json.dump({"video": laura}, f)
os.makedirs(M.chemins.DONNEES)
wb = Workbook()
vols = wb.active
vols.title = "Sangihe_MAN_flights"
vols.append(["(ligne de titre)"])
vols.append(["Flight_id", "Drone_type", "Glare", "Directory_scientific"])
vols.append([mission, "Mini 3", "Low", "Scientific/20260508/Bukide"])
videos = wb.create_sheet("Sangihe_videos_with_dugongs")
videos.append(["Flight_id", "Video_id", "quality_check", "nb_individuals", "same_individual_tracked_in_other_flight"])
videos.append([mission, "DJI_0001", "yes", 2, "M6"])
wb.save(M.chemins.CLASSEURS["sangihe"])


def ligne():
    """Refait la ligne de la vidéo et la relit.

    Returns:
        dict: la seule ligne de recap_videos.csv.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        M.ligne_video("DJI_0001")
    lignes = M.lire_csv(M.chemins.RECAP)
    assert len(lignes) == 1, lignes
    return lignes[0]


l = ligne()      # le nom du vol est lu dans le chemin de Laura (temps_<nom>.json), puis retrouvé dans son classeur
assert (l["nom_traitement"], l["mission"], l["site"]) == ("20260508_DJI_0001", mission, "sangihe"), l
assert (l["zone"], l["date_vol"], l["drone"], l["laura_reflets"]) == ("Bukide", "2026-05-08", "Mini 3", "Low"), l
assert (l["laura_nb_individus"], l["laura_meme_individu_autre_vol"], l["remarque"]) == ("2", "M6", ""), l

# l'opérateur remplit à la main, avec un tableur qui enregistre avec « ; »
l.update(remarque="mère avec deux petits", laura_id_dugong="16", drone="faux")
with open(M.chemins.RECAP, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, list(l), delimiter=";")
    w.writeheader()
    w.writerow(l)
l = ligne()
assert (l["remarque"], l["laura_id_dugong"], l["drone"]) == ("mère avec deux petits", "16", "Mini 3"), l
# « valider » efface les masques proposés : refaire la ligne ne doit pas remettre leurs chiffres à zéro
l.update(pistes_proposees="3", masques_proposes_total="40", duree_analysee_s="12.5")
with open(M.chemins.RECAP, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, list(l), delimiter=";")
    w.writeheader()
    w.writerow(l)
l = ligne()      # aucun dossier <date>_<nom>_masques_proposes dans la fausse arborescence
assert (l["pistes_proposees"], l["masques_proposes_total"], l["duree_analysee_s"]) == ("3", "40", "12.5"), l
t.cleanup()
print("OK")
