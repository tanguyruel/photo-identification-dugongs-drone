"""Rôle   : découpe chaque animal gardé en 4K, tête à droite.
Entrée : la liste des masques gardés et la vidéo d'origine.
Sortie : un recadrage et son masque par image, et recadrages_orientes.csv.
Usage  : python recadrages_orientes.py --masques-csv CSV --sortie DOSSIER

Création du dossier <nom_video>_recadrages
Etape un peu longue
python3 etapes/2_frame_selection/2_reframing_oriented.py 20251111_DJI_0507
Remplace recadrages_orientes.py
A lancer après 1_masks_threshlding.py dans .venv

ERREUR A TRAITER


A AMELIORER:
Ne pas recrééer un dossier video dans recadrages
vérifier les fichiers créés et la sortie qui s'affiche
Mettre une erreur si on tente de relancer alors que les recadrages ont déjà été faits
Rajouter une ligne tous les 100 fichiers traités comme dans 3_measuring_zone
"""
import argparse, csv, datetime, hashlib, json, os, shutil, subprocess, sys, time
import numpy as np
import cv2

#ICI = os.path.dirname(os.path.abspath(__file__))
#sys.path.insert(0, ICI)
from orienter_masques import analyser_forme, dessiner_seul, orienter, MARGE_DESSIN
#from seuils_absolus_masques import nom_complet
#sys.path.insert(0, os.path.join(ICI, "..", "..", "config"))
#import chemins

LARGEUR = 1920            # largeur des images de FLAIR et des masques
# pixels retirés au bord du masque, mesurés sur l'image 4K (paquets de référence des encadrants)
MARGE_PX = 12
COLONNES = ["video", "piste", "image", "temps_s",
            "rotation_degres", "echelle_de_travail",
            "matrice_a", "matrice_b", "matrice_c", "matrice_d", "matrice_tx", "matrice_ty", "origine_x_1920", "origine_y_1920",
            "recadrage_largeur_px", "recadrage_hauteur_px","image_file", "mask_file"] # "fichier_recadrage","fichier_masque"]


def ffmpeg():
    """Trouve le programme ffmpeg.

    Returns:
        str: celui du système (celui de FLAIR) ; à défaut celui du paquet imageio-ffmpeg.
    """
    chemin = shutil.which("ffmpeg")
    if chemin:
        return chemin
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


class ImagesFlair:
    """Lit en pleine résolution les images mêmes que FLAIR a extraites : la n-ième est celle du masque n."""

    def __init__(self, chemin_video, temps):
        """Lance la commande ffmpeg de segmenter_la_video.py, sans la réduction à 1 920 px.

        Args:
            chemin_video (str): vidéo d'origine.
            temps (dict): contenu de <date>_<vidéo>_temps.json (debut_s, images_par_seconde).
        """
        cap = cv2.VideoCapture(chemin_video)
        self.largeur, self.hauteur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if not self.largeur or not self.hauteur:
            sys.exit(f"STOP : taille illisible : {chemin_video}")
        # on relit la vidéo comme FLAIR (même début, même cadence) : les numéros d'image concordent
        self.processus = subprocess.Popen([ffmpeg(), "-v", "error", "-ss", str(temps["debut_s"]), "-i", chemin_video,
                                           "-vf", f"fps={temps['images_par_seconde']}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                                          stdout=subprocess.PIPE)
        self.octets = b""

    def get(self, propriete):
        """Rend la largeur de la vidéo, seule propriété demandée par traiter_video.

        Args:
            propriete (int): code de propriété d'OpenCV.

        Returns:
            float: la largeur en pixels pour CAP_PROP_FRAME_WIDTH, 0 sinon.
        """
        return float(self.largeur) if propriete == cv2.CAP_PROP_FRAME_WIDTH else 0.0

    def grab(self):
        """Passe à l'image suivante ; arrêt si ffmpeg a échoué.

        Returns:
            bool: False en fin de vidéo.
        """
        taille = self.largeur * self.hauteur * 3
        self.octets = self.processus.stdout.read(taille)
        if len(self.octets) == taille:
            return True
        if self.processus.wait() != 0:
            sys.exit("STOP : ffmpeg a échoué (message au-dessus).")
        return False

    def retrieve(self):
        """Rend (True, image courante BGR)."""
        return True, np.frombuffer(self.octets, np.uint8).reshape(self.hauteur, self.largeur, 3)

    def release(self):
        """Arrête ffmpeg."""
        self.processus.stdout.close()
        self.processus.kill()
        self.processus.wait()


def chemin_de_la_video(nom):
    """Retrouve les masques et la vidéo d'origine d'une vidéo.

    Args:
        nom (str): nom complet de la vidéo (dossier FLAIR).

    Returns:
        tuple: (dossier des masques élagués de FLAIR, chemin de la vidéo, contenu de <date>_<nom>_temps.json) ; arrêt si la vidéo est
        introuvable.
    """
    # les masques viennent de FLAIR, la vidéo est lue à sa place d'origine
    # flair = chemins.flair(nom)
    flair = os.path.join(OUTPUT, nom, f"{nom}_1_flair_output")
    # video = chemins.video_d_origine(nom)
    if not os.path.exists(flair): # video
        sys.exit(f"STOP : vidéo introuvable : {f'{nom}_temps.json absent ou sans chemin de vidéo'}") # video or 
    with open(os.path.join(flair, f"{nom}_temps.json"), encoding="utf-8") as f:
        temps = json.load(f)
        video = temps.get("video", "")
    return os.path.join(flair, f"{nom}_masques_gardes"), video, temps
    # return chemins.fichier(flair, "masques_gardes"), video, temps
    


def corps_oriente(polygones, echelle):
    """Oriente un masque d'après sa seule forme (tête à droite, queue coupée, bord rétréci).

    Args:
        polygones (list): polygones de FLAIR, en pixels des images 1920.
        echelle (float): passage des pixels 1920 à l'image de travail.

    Returns:
        tuple: (infos d'orientation, masque du corps uint8) ; (None, None) si le masque est trop petit.
    """
    # on dessine le masque, on trouve son axe, puis on le met à l'horizontale, tête à droite
    masque = dessiner_seul(polygones, echelle)
    forme = analyser_forme(masque)
    r = None if forme is None else orienter(masque, MARGE_PX, forme)
    return (None, None) if r is None else (r["infos"], (r["masque_orienté"] > 0).astype(np.uint8))


def origine_du_masque(polygones):
    """Donne le coin haut-gauche du masque redessiné par dessiner_seul.

    Args:
        polygones (list): polygones de FLAIR (pixels 1920).

    Returns:
        np.ndarray: (x, y) de l'origine, en pixels 1920.
    """
    return np.vstack([np.asarray(p, np.float64) for p in polygones]).min(axis=0) - MARGE_DESSIN


def matrice(infos, origine, echelle):
    """Construit la transformation qui passe de l'image de la vidéo au recadrage orienté.

    Args:
        infos (dict): sortie de orienter (matrice_a ... matrice_ty, taille du recadrage).
        origine (np.ndarray): origine du masque (pixels 1920).
        echelle (float): passage des pixels 1920 à l'image de la vidéo.

    Returns:
        tuple: (matrice 2 x 3 pour cv2.warpAffine, (largeur, hauteur) du recadrage).
    """
    # la rotation trouvée sur le masque est reportée sur l'image entière
    R = np.array([[infos["matrice_a"], infos["matrice_b"]], [infos["matrice_c"], infos["matrice_d"]]], float)
    t = np.array([infos["matrice_tx"], infos["matrice_ty"]], float)
    M = np.hstack([R, (t - R @ (echelle * origine))[:, None]])
    return M, (infos["recadrage_largeur_px"], infos["recadrage_hauteur_px"])


def traiter_video(court, lignes, chemin_video, dossier_masques, sortie, *, ouvrir):
    """Fait les recadrages d'une vidéo, tête à droite, à la résolution de la vidéo.

    Args:
        court (str): identifiant <date>_<nom> de la vidéo (nom du sous-dossier de sortie).
        lignes (list[dict]): masques retenus (video, piste, image, temps_s, ...).
        chemin_video (str): vidéo d'origine.
        dossier_masques (str): dossier des masques élagués de FLAIR.
        sortie (str): dossier de sortie (recadrages PNG et masques .npy).
        ouvrir (callable): chemin de la vidéo -> lecteur des images de FLAIR (ImagesFlair ; faux lecteur dans les tests).

    Returns:
        tuple: (lignes du tableau recadrages_orientes.csv, comptes des masques non recadrés : sans_image, sans_masque,
        sans_orientation).
    """
    cap = ouvrir(chemin_video)
    echelle = (cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 3840) / 1920.0
    dossier_png, dossier_npy = os.path.join(sortie, f"{court}_images"), os.path.join(sortie, f"{court}_masks")
    os.makedirs(dossier_png), os.makedirs(dossier_npy)
    # une image peut contenir plusieurs animaux : on les regroupe
    par_image = {}
    for l in lignes:
        par_image.setdefault(int(l["image"]), []).append(l)
    sorties, comptes, courant = [], dict(sans_image=0, sans_masque=0, sans_orientation=0), -1
    for n in sorted(par_image):
        # la vidéo est lue dans l'ordre, jusqu'à la prochaine image utile
        while courant < n and cap.grab():
            courant += 1
        image = None                                                  # reste None si la vidéo finit avant l'image n
        if courant == n:
            ok, brute = cap.retrieve()
            image = brute if ok else None
        if image is None:
            comptes["sans_image"] += len(par_image[n])
            continue
        # les contours de FLAIR pour cette image, un par piste
        # polygones_n = np.load(chemins.fichier(dossier_masques, f"frame_{n}.npy"), allow_pickle=True).item()
        polygones_n = np.load(os.path.join(dossier_masques, f"{court}_frame_{n}.npy"), allow_pickle=True).item()
        for l in par_image[n]:
            p = int(l["piste"])
            if p not in polygones_n:
                comptes["sans_masque"] += 1
                continue
            infos, corps = corps_oriente(polygones_n[p], echelle)
            if infos is None:
                comptes["sans_orientation"] += 1
                continue
            origine = origine_du_masque(polygones_n[p])
            M, taille = matrice(infos, origine, echelle)
            # on tourne et on découpe ; le masque du corps est écrit à part
            recadrage = cv2.warpAffine(image, M, taille, flags=cv2.INTER_CUBIC, borderValue=0)
            nom = f"{court}_p{p}_{n:05d}"
            if not cv2.imwrite(os.path.join(dossier_png, nom + ".png"), recadrage):
                sys.exit(f"STOP : écriture impossible : {nom}.png")
            np.save(os.path.join(dossier_npy, nom + ".npy"), corps > 0)
            sorties.append(dict(video=court, piste=p, image=n, temps_s=l["temps_s"],
                                rotation_degres=infos["rotation_degres"], echelle_de_travail=echelle,
                                matrice_a=infos["matrice_a"], matrice_b=infos["matrice_b"],
                                    matrice_c=infos["matrice_c"], matrice_d=infos["matrice_d"],
                                matrice_tx=infos["matrice_tx"], matrice_ty=infos["matrice_ty"],
                                    origine_x_1920=round(float(origine[0]), 3), origine_y_1920=round(float(origine[1]), 3),
                                recadrage_largeur_px=taille[0], recadrage_hauteur_px=taille[1],
                                image_file=f"{court}_images/{nom}.png", # f"{court}/{court}_recadrages/{nom}.png",
                                mask_file=f"{court}_masks/{nom}.npy")) #f"{court}/{court}_masques/{nom}.npy"))
                                #fichier_recadrage=os.path.join(dossier_png, nom + ".png"),
                                #fichier_masque=os.path.join(dossier_npy, nom + ".npy")))
    cap.release()
    return sorties, comptes


"""def principal(argv=None):
    '''Recadre chaque masque retenu et écrit les recadrages et recadrages_orientes.csv dans un dossier neuf.

    Args:
        argv (list[str] | None): options (voir --help) ; None = ligne de commande.

    Returns:
        None.
    '''
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--masques-csv", required=True,
                    help="tableau avec video, piste, image, temps_s (ex. masques_apres_seuils_absolus.csv)")
    ap.add_argument("--sortie", required=True, help="dossier à créer (jamais écrasé)")
    a = ap.parse_args(argv)
    if not os.path.exists(a.masques_csv):
        sys.exit(f"STOP : {a.masques_csv} introuvable.")
    # on n'écrase jamais un résultat
    if os.path.exists(a.sortie):
        sys.exit(f"STOP : {a.sortie} existe déjà (rien n'est écrasé).")
    with open(a.masques_csv, newline="", encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    par_video = {}
    for l in lignes:
        par_video.setdefault(l["video"], []).append(l)
    videos = list(par_video)                                          # ordre du tableau d'entrée
    if not videos:
        sys.exit("STOP : aucune vidéo à traiter.")
    os.makedirs(a.sortie)
    comptes_total, total = {}, 0
    with open(chemins.fichier(a.sortie, "recadrages_orientes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLONNES)
        w.writeheader()
        # une vidéo après l'autre ; le tableau se remplit au fur et à mesure
        for v in videos:
            t0 = time.time()
            dossier_masques, video, temps = chemin_de_la_video(nom_complet(v))
            sorties, comptes = traiter_video(v, par_video[v], video, dossier_masques, a.sortie,
                                            ouvrir=lambda c: ImagesFlair(c, temps))
            w.writerows(sorties)
            f.flush()
            comptes_total[v], total = comptes, total + len(sorties)
            print(f"  {v} : {len(sorties)} recadrages sur {len(par_video[v])} masques, non recadrés : {comptes}, "
                  f"{time.time() - t0:.0f} s", flush=True)
    # les réglages et la version des programmes, pour savoir d'où viennent les recadrages
    json.dump({"marge_erosion_px": MARGE_PX,
               "fichier_lu": a.masques_csv, "recadrages": total, "non_recadres_par_video": comptes_total,
               "date": datetime.datetime.now().isoformat(timespec="seconds"),
               "empreintes": {f: hashlib.sha256(open(os.path.join(ICI, f), "rb").read()).hexdigest()[:16]
                              for f in ("recadrages_orientes.py", "orienter_masques.py") if os.path.exists(os.path.join(ICI, f))}},
              open(chemins.fichier(a.sortie, "provenance.json"), "w"), indent=2, ensure_ascii=False)
    print(f"total : {total} recadrages ; écrit : {a.sortie}")"""

    
    
# ========
# Recadre les masques retenus
# ========

ROOT = "/marbec-data/megafauna-deep/indonesia"
DATA = os.path.join(ROOT, "Data/MAN") # A renommer en DATA un de ces jours
OUTPUT = os.path.join(ROOT, "photoID/SANGIHE") # A modifier pour être généralisable


ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("video", help="<date>_<nom> de vidéos passées par FLAIR et 1_masks_thresholding")
# ap.add_argument("--masques-csv", required=True,
#                help="tableau avec video, piste, image, temps_s (ex. masques_apres_seuils_absolus.csv)")
# ap.add_argument("--sortie", required=True, help="dossier à créer (jamais écrasé)")
a = ap.parse_args() # argv

VIDEO = a.video
MASKS_CSV = os.path.join(OUTPUT, VIDEO, f"{VIDEO}_2_frame_selection", "masques_apres_seuils_absolus.csv")
if not os.path.exists(MASKS_CSV): # a.masques_csv
    sys.exit(f"STOP : {MASKS_CSV} introuvable.") # a.masques_csv
# on n'écrase jamais un résultat

REFRAMED_DIR = os.path.join(OUTPUT, VIDEO, f"{VIDEO}_2_frame_selection", f"{VIDEO}_recadrages")
#if os.path.exists(REFRAMED_DIR): # a.sortie
    #sys.exit(f"STOP : {REFRAMED_DIR} existe déjà (rien n'est écrasé).") # a.sortie
    
with open(MASKS_CSV, newline="", encoding="utf-8") as f: # a.masques_csv
    lignes = list(csv.DictReader(f))
par_video = {}
for l in lignes:
    par_video.setdefault(l["video"], []).append(l)
videos = list(par_video)                                          # ordre du tableau d'entrée
if not videos:
    sys.exit("STOP : aucune vidéo à traiter.")
os.makedirs(REFRAMED_DIR, exist_ok=True) #a.sortie
comptes_total, total = {}, 0
with open(os.path.join(REFRAMED_DIR, "recadrages_orientes.csv"), "w", newline="", encoding="utf-8") as f: #a.sortie ###
    w = csv.DictWriter(f, COLONNES)
    w.writeheader()
    # une vidéo après l'autre ; le tableau se remplit au fur et à mesure
    for v in videos:
        t0 = time.time()
        dossier_masques, video, temps = chemin_de_la_video(v) # nom_complet(v)
        sorties, comptes = traiter_video(v, par_video[v], video, dossier_masques, REFRAMED_DIR, # a.sortie,
                                        ouvrir=lambda c: ImagesFlair(c, temps))
        w.writerows(sorties)
        f.flush()
        comptes_total[v], total = comptes, total + len(sorties)
        print(f"  {v} : {len(sorties)} recadrages sur {len(par_video[v])} masques, non recadrés : {comptes}, "
              f"{time.time() - t0:.0f} s", flush=True)
# les réglages et la version des programmes, pour savoir d'où viennent les recadrages
json.dump({"marge_erosion_px": MARGE_PX,
           "fichier_lu": MASKS_CSV, "recadrages": total, "non_recadres_par_video": comptes_total, # a.masques_csv
           "date": datetime.datetime.now().isoformat(timespec="seconds"),
           #"empreintes": {f: hashlib.sha256(open(os.path.join(ICI, f), "rb").read()).hexdigest()[:16]
                          #for f in ("recadrages_orientes.py", "orienter_masques.py") if os.path.exists(os.path.join(ICI, f))}
          },
          open(os.path.join(REFRAMED_DIR, "provenance.json"), "w"), indent=2, ensure_ascii=False) # a.sortie
print(f"total : {total} recadrages ; écrit : {REFRAMED_DIR}") # a.sortie

    

"""if __name__ == "__main__":
    principal()"""
