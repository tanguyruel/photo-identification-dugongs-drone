"""Rôle   : rassemble les recadrages du top et note l'animal et le vol de chaque piste.
Entrée : la liste du top, les dossiers de recadrages et, en option, les identités connues.
Sortie : <date>_<nom>_recadrages_orientes.csv du top (sans <date>_<nom>_ s'il y a plusieurs vidéos) ; identites_pistes.csv si des identités sont données.
Usage  : python preparer_entrees_points_cles.py --top-csv CSV --recadrages D [D ...] --sortie DOSSIER

Remplace preparer_entrees_points_cles.py
A lancer dans .venv: 
python3 etapes/3_sift/A_preparing_files.py 20251111_DJI_0507

"""
import argparse, csv, datetime, glob, json, os, re, sys

#sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
#sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "config"))
#import chemins
from fonctions_sift import lire_csv as lire, lire_identites   # lecteurs communs à SIFT et matching


def cle(l):
    """Fabrique la clé qui désigne une image.

    Args:
        l (dict): ligne avec video, piste, image.

    Returns:
        tuple: (vidéo, piste en texte, image en entier).
    """
    return l["video"], str(int(float(l["piste"]))), int(float(l["image"]))


def vol(video, racine):
    """Trouve le vol d'une vidéo, sans jamais le deviner.

    Args:
        video (str): identifiant <date>_<nom> de la vidéo (ou son nom, s'il n'y a qu'un dossier de ce nom).
        racine (str | None): dossier des résultats (<site>/<date>_<vidéo>), où chercher le vol.

    Returns:
        str: vol, ex. « M171 » ; "" s'il est inconnu sans racine ; arrêt si la vidéo a 0 ou plusieurs dossiers.
        Le vol est lu dans le nom du vol de Laura (dernier _M<n>_), noté dans le chemin d'origine de <date>_<vidéo>_temps.json
        (le nom de la vidéo n'a plus de _M<n>). Un nom qui finit encore par _M<n> donne ce vol sans chercher.
    """
    m = re.search(r"_(M\d+)$", video)
    if m or not racine:
        return m.group(1) if m else ""
    # trouves = glob.glob(os.path.join(glob.escape(racine), "*", video if chemins.IDENTIFIANT.match(video) else "????????_" + video))
    trouves = glob.glob(os.path.join(glob.escape(racine), "*", video if chemins.IDENTIFIANT.match(video) else "????????_" + video)) ###
    if len(trouves) != 1:
        sys.exit("STOP : %s : %s dans %s (vol non déterminé, jamais deviné)" % (video,
                                                                                "plusieurs dossiers" if trouves else "aucun dossier",
                                                                                racine))
    ident = os.path.basename(trouves[0])
    # fichier = os.path.join(trouves[0], ident + "_" + chemins.ETAPES["flair"], ident + "_temps.json")
    fichier = os.path.join(trouves[0], ident + "_1_flair_output", ident + "_temps.json")
    chemin = json.load(open(fichier, encoding="utf-8")).get("video", "") if os.path.exists(fichier) else ""
    nom_vol = [m for m in chemin.replace("\\", "/").split("/") if m.startswith("MAN_")]
    return (re.findall(r"_(M\d+)_", nom_vol[-1]) if nom_vol else [""])[-1]


def noms_en_double(identites, top):
    """Repère un nom périmé du fichier d'identités : un nom sans date ou sans vol, absent du top, qui peut désigner une vidéo du top
    (0001_V contre DJI_AAAAMMJJ_0001_V, DJI_0001 contre DJI_0001_M5). Sans arrêt, sa piste deviendrait
    « inconnu ».

    Args:
        identites (dict[str, str]): {nom de vidéo du fichier d'identités: vol noté (ex. M57), "" s'il est inconnu}.
        top (set[str]): noms de vidéo du top (noms des dossiers FLAIR, jamais périmés).

    Returns:
        list[tuple[str, str]]: paires (nom des identités, nom du top), triées ; vide s'il n'y en a pas.
        Une vidéo du top dont le vol (_M<n> final) diffère du vol noté n'est pas comptée : même numéro DJI, autre vol.
    """
    sans_vol = lambda n: re.sub(r"_M\d+$", "", n)
    vol = lambda n: n[len(sans_vol(n)) + 1:]
    date = chemins.IDENTIFIANT.match ###
    return sorted((a, b) for a, vol_a in identites.items() if a not in top and not date(a) for b in top
                  if (date(b) and b.endswith("_" + sans_vol(a)))      # ancien nom, avec ou sans _M<n>, contre <date>_<nom>
                  or (sans_vol(a) == a and (sans_vol(b) == a or sans_vol(b).endswith("_" + a))
                      and not (vol_a and vol(b) and vol(b) != vol_a)))


"""def main(argv=None):
    '''Prépare les entrées de SIFT : recadrages_orientes.csv et identites_pistes.csv.

    Args:
        argv (list[str] | None): options (voir --help) ; None = ligne de commande.

    Returns:
        None.
    '''
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--top-csv", required=True)
    ap.add_argument("--recadrages", required=True, nargs="+")
    ap.add_argument("--identites-base",
                    help="facultatif (identités déjà connues) : sans lui, aucune identité n'est écrite et le numéro de "
                    "vol n'est pas exigé")
    ap.add_argument("--resultats-racine",
                    help="facultatif : dossier <site>/<date>_<vidéo> (ex. photo_id) où lire le vol des vidéos "
                    "dont le nom n'a pas de _M<n>")
    ap.add_argument("--sortie", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.sortie):
        sys.exit("STOP : %s existe déjà (jamais écrasé)" % a.sortie)
    rec, entete = {}, None
    for d in a.recadrages:
        lignes = lire(chemins.fichier(d, "recadrages_orientes.csv"))
        if not lignes:
            sys.exit("STOP : le recadrages_orientes.csv de %s est vide" % d)
        for l in lignes:
            for c in ("indice_image_video", "statut_orientation", "sens_fiable"):   # anciennes colonnes, que rien ne lit
                l.pop(c, None)
        if entete and list(lignes[0]) != entete:
            sys.exit("STOP : les colonnes du recadrages_orientes.csv de %s diffèrent de celles du premier dossier : les recadrages "
                     "viennent de deux versions du programme, refaire la sélection de ces vidéos" % d)
        entete = list(lignes[0])
        for l in lignes:
            l = dict(l, fichier_recadrage=os.path.abspath(os.path.join(d, l["fichier_recadrage"])),
                     fichier_masque=os.path.abspath(os.path.join(d, l["fichier_masque"])))
            rec[cle(l)] = l     # le dernier dossier l'emporte
    top = lire(a.top_csv)
    manquent = sorted({cle(l) for l in top} - set(rec))
    if manquent:
        sys.exit("STOP : %d image(s) du top sans recadrage, dont %s" % (len(manquent), manquent[:5]))
    garde = [rec[k] for k in sorted({cle(l) for l in top})]
    base = lire_identites(a.identites_base) if a.identites_base else None
    doubles = noms_en_double({l["video"]: l.get("vol", "") for l in base or []}, {l["video"] for l in top})
    # les noms horodatés sont lus en entier ; un ancien nom coupé ferait d'une piste connue une piste « inconnu »
    if doubles:
        sys.exit("STOP : nom périmé dans le fichier d'identités (nom sans date ou sans vol, qui peut désigner une vidéo du top) : %s "
                 "; "
                 "y écrire <date>_<vidéo>, le nom entier du dossier de la vidéo (colonne video)" % doubles)
    connues = {(l["video"], str(int(float(l["piste"])))) for l in base or []}
    # [] = fichier sans aucun animal connu
    nouvelles = sorted({(l["video"], str(int(float(l["piste"])))) for l in top} - connues) if base is not None else []
    vols = {v: vol(v, a.resultats_racine) for v, _ in nouvelles}
    sans_vol = sorted(v for v, m in vols.items() if not m)
    if sans_vol:     # un vol vide classerait plus tard deux pistes « même vol » (B1) à tort
        sys.exit("STOP : vidéo(s) dont le vol (_M<n> du nom du vol de Laura) est introuvable : %s" % sans_vol)
    os.makedirs(a.sortie)
    with open(chemins.fichier(a.sortie, "recadrages_orientes.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, entete)
        w.writeheader()
        w.writerows(garde)
    if base is not None:
        with open(chemins.fichier(a.sortie, "identites_pistes.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, list(base[0]) if base else ["video", "piste", "animal", "vol", "source"])
            w.writeheader()
            w.writerows(base)
            for v, p in nouvelles:
                w.writerow(dict(video=v, piste=p, animal="inconnu", vol=vols[v],
                                source="identité non établie (ajoutée par preparer_entrees_points_cles.py le %s)"
                                    % datetime.date.today().isoformat()))
    json.dump(dict(top_csv=a.top_csv, recadrages=a.recadrages, identites_base=a.identites_base, frames=len(garde),
                   pistes_nouvelles=len(nouvelles), pistes_de_base=len(base or []),
                   date=datetime.datetime.now().isoformat(timespec="seconds")), open(chemins.fichier(a.sortie, "provenance.json"),
                   "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("%d images du top, toutes avec un recadrage ; %d nouvelles pistes (animal inconnu) + %d pistes de base ; "
          "écrit : %s" % (len(garde), len(nouvelles), len(base or []), a.sortie))"""

    
# ======
# Preparing SIFT keypoints
# ======



ROOT = "/marbec-data/megafauna-deep/indonesia"
# DATA = os.path.join(ROOT, "Data/MAN") # A renommer en DATA un de ces jours
OUTPUT = os.path.join(ROOT, "photoID/SANGIHE") # A modifier pour être généralisable


ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("video", help="<date>_<nom> de vidéos passées par FLAIR et frame_selection")
#ap.add_argument("--top-csv", required=True)
#ap.add_argument("--recadrages", required=True, nargs="+")
ap.add_argument("--identites-base",
                help="facultatif (identités déjà connues) : sans lui, aucune identité n'est écrite et le numéro de "
                "vol n'est pas exigé")
"""ap.add_argument("--resultats-racine",
                help="facultatif : dossier <site>/<date>_<vidéo> (ex. photo_id) où lire le vol des vidéos "
                "dont le nom n'a pas de _M<n>")
ap.add_argument("--sortie", required=True)"""
a = ap.parse_args()

VIDEO = a.video
SIFT_DIR = os.path.join(OUTPUT, VIDEO, f"{VIDEO}_3_sift_output") #a.sortie
os.makedirs(SIFT_DIR, exist_ok=True)
#os.chdir(SIFT_DIR)
print("dossier de travail :", os.getcwd())

# a.sortie
INPUT_DIR = os.path.join(OUTPUT, VIDEO, f"{VIDEO}_2_frame_selection")
# a.top-csv
INPUT_CSV = os.path.join(INPUT_DIR, f"{VIDEO}_score", "top10_par_piste.csv")
#a.recadrages
INPUT_IMAGES = [os.path.join(INPUT_DIR, f"{VIDEO}_recadrages")]

#if os.path.exists(a.sortie):
    #sys.exit("STOP : %s existe déjà (jamais écrasé)" % a.sortie)
    
rec, entete = {}, None
# Pour plusieurs vidéos
for d in INPUT_IMAGES: # a.recadrages:
    # print(d)
    lignes = lire(os.path.join(d, "recadrages_orientes.csv"))
    #lignes = lire(os.path.join(INPUT_IMAGES, "recadrages_orientes.csv"))
    if not lignes:
        sys.exit("STOP : le recadrages_orientes.csv de %s est vide" % d)
    for l in lignes:
        for c in ("indice_image_video", "statut_orientation", "sens_fiable"):   # anciennes colonnes, que rien ne lit ### A SUPPRIMER
            l.pop(c, None)
    if entete and list(lignes[0]) != entete:
        sys.exit("STOP : les colonnes du recadrages_orientes.csv de %s diffèrent de celles du premier dossier : les recadrages "
                 "viennent de deux versions du programme, refaire la sélection de ces vidéos" % d)
    entete = list(lignes[0])
    for l in lignes:
        """l = dict(l, fichier_recadrage=os.path.abspath(os.path.join(d, l["fichier_recadrage"])),
                 fichier_masque=os.path.abspath(os.path.join(d, l["fichier_masque"])))"""
        l = dict(l, image_file=os.path.abspath(os.path.join(d, l["image_file"])),
                 mask_file=os.path.abspath(os.path.join(d, l["mask_file"])))
        rec[cle(l)] = l     # le dernier dossier l'emporte
        
top = lire(INPUT_CSV) # a.top_csv
manquent = sorted({cle(l) for l in top} - set(rec))
if manquent:
    sys.exit("STOP : %d image(s) du top sans recadrage, dont %s" % (len(manquent), manquent[:5]))
garde = [rec[k] for k in sorted({cle(l) for l in top})]
base = lire_identites(a.identites_base) if a.identites_base else None

# A retravailler avec un fichier d'identité
"""doubles = noms_en_double({l["video"]: l.get("vol", "") for l in base or []}, {l["video"] for l in top})
# les noms horodatés sont lus en entier ; un ancien nom coupé ferait d'une piste connue une piste « inconnu »
if doubles:
    sys.exit("STOP : nom périmé dans le fichier d'identités (nom sans date ou sans vol, qui peut désigner une vidéo du top) : %s "
             "; "
             "y écrire <date>_<vidéo>, le nom entier du dossier de la vidéo (colonne video)" % doubles)
connues = {(l["video"], str(int(float(l["piste"])))) for l in base or []}
# [] = fichier sans aucun animal connu
nouvelles = sorted({(l["video"], str(int(float(l["piste"])))) for l in top} - connues) if base is not None else []
# vols = {v: vol(v, a.resultats_racine) for v, _ in nouvelles} ###
vols = {v: vol(v) for v, _ in nouvelles}
sans_vol = sorted(v for v, m in vols.items() if not m)

if sans_vol:     # un vol vide classerait plus tard deux pistes « même vol » (B1) à tort
    sys.exit("STOP : vidéo(s) dont le vol (_M<n> du nom du vol de Laura) est introuvable : %s" % sans_vol)
os.makedirs(a.sortie, exist_ok=True)"""

with open(os.path.join(SIFT_DIR, f"{VIDEO}_recadrages_orientes.csv"), "w", encoding="utf-8", newline="") as f: ### RENOMMER .csv
    w = csv.DictWriter(f, entete)
    w.writeheader()
    w.writerows(garde)

if base is not None:
    with open(os.path.join(SIFT_DIR, f"{VIDEO}_identites_pistes.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(base[0]) if base else ["video", "piste", "animal", "vol", "source"])
        w.writeheader()
        w.writerows(base)
        
"""for v, p in nouvelles:
    w.writerow(dict(video=v, piste=p, animal="inconnu", vol=vols[v],
                    source="identité non établie (ajoutée par preparer_entrees_points_cles.py le %s)"
                        % datetime.date.today().isoformat()))
    json.dump(dict(top_csv=INPUT_CSV, recadrages=INPUT_IMAGE, identites_base=a.identites_base, frames=len(garde),
       pistes_nouvelles=len(nouvelles), pistes_de_base=len(base or []),
       date=datetime.datetime.now().isoformat(timespec="seconds")), open(os.path.join(SIFT_DIR, f"{VIDEO}_provenance.json"),
       "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("%d images du top, toutes avec un recadrage ; %d nouvelles pistes (animal inconnu) + %d pistes de base ; "
"écrit : %s" % (len(garde), len(nouvelles), len(base or []), SIFT_DIR)) # a.sortie"""



"""if __name__ == "__main__":
    main()"""
