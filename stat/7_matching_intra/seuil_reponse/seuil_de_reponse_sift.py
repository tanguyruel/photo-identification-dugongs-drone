"""Rôle   : dit si un seuil sur la réponse des points SIFT (kp.response) fait perdre des inliers sur les 20 meilleures
         paires d'images d'une piste.
Entrée : les images retenues de la piste (<vidéo>_scores_simples.csv, recadrages orientés et masques).
Sortie : <vidéo>_piste<N>_seuil_de_reponse.png et .pdf, dans stat/<étape>/<mesure>/ du dossier de travail. Rien d'autre n'est écrit.
Usage  : python seuil_de_reponse_sift.py                (la piste d'exemple)
         python seuil_de_reponse_sift.py --video NOM --piste N
         Le script est rangé dans stat/<étape>/<mesure>/.
"""
import argparse, csv, itertools, os, sys
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
from article import article  # noqa: E402
INDONESIA = RACINE
VIDEO, PISTE = "20251105_DJI_20251105123244_0001_V", "1"               # piste d'exemple de toutes les figures
PAIRES = 20                                                            # comme la chaîne (apparier_entre_pistes.py)
PARTS_RETIREES = range(0, 100, 10)     # les seuils retirent 0, 10, ... 90 % des points de toutes les images


def lire_csv(chemin):
    """Lit un CSV séparé par des virgules.

    Args:
        chemin (str): le CSV.

    Returns:
        list[dict]: les lignes.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def comparer(ST, apparieur, i, j):
    """Compare deux images dans les deux sens, comme la chaîne, et garde le meilleur sens.

    Args:
        ST (module): fonctions_sift de la chaîne, dont PTS, DES et LONG sont remplis.
        apparieur (cv2.BFMatcher): l'appariement par force brute.
        i, j (int): les indices des deux images.

    Returns:
        tuple: (inliers du meilleur sens, inliers des deux sens additionnés, appariements de Lowe du meilleur sens).
    """
    aller, retour = ST.sens_detail(i, j, apparieur), ST.sens_detail(j, i, apparieur)
    mieux = aller if aller["inliers"] >= retour["inliers"] else retour
    return mieux["inliers"], aller["inliers"] + retour["inliers"], len(mieux["src"])


def main():
    """Choisit les 20 meilleures paires sans seuil, puis les recompare à chaque seuil et dessine.

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", default=VIDEO)
    ap.add_argument("--piste", default=PISTE)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(DEPOT, "etapes", "3_sift"))
    import fonctions_sift as ST

    ident = a.video
    selection = os.path.join(INDONESIA, "photo_id", "sangihe", ident, ident + "_2_frame_selection")
    recadrages = os.path.join(selection, ident + "_recadrages")
    top = sorted((l for l in lire_csv(os.path.join(selection, ident + "_score", ident + "_scores_simples.csv"))
                  if l["piste"] == a.piste and l["dans_le_top"] == "oui"), key=lambda l: int(l["rang"]))
    crops = {l["image"]: l for l in lire_csv(os.path.join(recadrages, ident + "_recadrages_orientes.csv"))
             if l["piste"] == a.piste}
    points, descripteurs, longueurs = [], [], []
    for l in top:
        image, masque = (os.path.join(recadrages, crops[l["image"]][c]) for c in ("fichier_recadrage",
                                                                                  "fichier_masque"))
        im, m = ST.pretraiter(image, masque)
        kp, des = ST.points_sift(im, m)
        points.append(kp)
        descripteurs.append(des)
        longueurs.append(int(max(np.ptp(np.nonzero(m)[1]) + 1, np.ptp(np.nonzero(m)[0]) + 1)))
    reponses = np.concatenate([[q.response for q in kp] for kp in points])
    ST.LONG = longueurs
    ST.PTS = [np.float32([q.pt for q in kp]).reshape(-1, 2) for kp in points]
    ST.DES = list(descripteurs)
    print("points trouvés pour %d images, réponse de %.4f à %.4f" % (len(top), reponses.min(), reponses.max()),
          flush=True)

    apparieur = cv2.BFMatcher(cv2.NORM_L2)
    notes = {(i, j): comparer(ST, apparieur, i, j) for i, j in itertools.combinations(range(len(top)), 2)}
    # la règle de la chaîne : meilleur sens, puis les deux sens, puis les appariements, puis l'ordre des images
    paires = sorted(notes, key=lambda p: (-notes[p][0], -notes[p][1], -notes[p][2], p))[:PAIRES]
    temps = [float(l["temps_s"]) for l in top]
    ecarts = [abs(temps[i] - temps[j]) for i, j in paires]

    seuils = [0.0] + [float(np.percentile(reponses, part)) for part in PARTS_RETIREES]   # 0 % : rien n'est retiré
    inliers, precision, gardes = [], [], []
    for seuil in seuils:
        garder = [np.array([q.response >= seuil for q in kp], bool) for kp in points]
        ST.PTS = [np.float32([q.pt for q, ok in zip(kp, g) if ok]).reshape(-1, 2) for kp, g in zip(points, garder)]
        ST.DES = [des[g] if des is not None else None for des, g in zip(descripteurs, garder)]
        res = [comparer(ST, apparieur, i, j) for i, j in paires]
        inliers.append(np.mean([r[0] for r in res]))
        total = sum(r[2] for r in res)
        precision.append(100 * sum(r[0] for r in res) / total if total else np.nan)
        gardes.append(np.mean([g.sum() for g in garder]))
        print("seuil %.4f : %.1f points par image, %.1f inliers, %.0f %% des appariements" %
              (seuil, gardes[-1], inliers[-1], precision[-1]), flush=True)
    assert abs(inliers[0] - np.mean([notes[p][0] for p in paires])) < 1e-9, "sans seuil, les paires ont changé"

    fig, axes = plt.subplots(3, 1, figsize=(13, 13), sharex=True)
    for ax, valeurs, nom, couleur in ((axes[0], inliers, "inliers par paire\n(moyenne des 20)", "#0072B2"),
                                      (axes[1], precision, "appariements qui sont\ndes inliers (%)", "#D55E00"),
                                      (axes[2], gardes, "points gardés\npar image", "#999999")):
        ax.plot(seuils, valeurs, "o-", color=couleur)
        ax.set_ylabel(nom)
        ax.set_ylim(0, 105 if "(%)" in nom else max(np.nanmax(valeurs) * 1.15, 1))  # 105 : un % ne dépasse pas 100
    for ax in axes:                                  # nom et nombres de l'axe sous chaque graphe
        ax.set_xlabel("seuil sur la réponse du point (kp.response) : les points en dessous sont retirés")
        ax.tick_params(labelbottom=True)
    fig._legende = ("Inliers selon le seuil sur la réponse des points SIFT",
                    "%s p%s. Les %d meilleures paires d'images parmi les %d images retenues (%d paires), "
                    "choisies sans seuil puis recomparées à chaque seuil. Chaque paire compte son meilleur sens.\n"
                    "Seuils : ceux qui retirent 0, 10, ... 90 %% des points. Les deux images de ces 20 paires sont "
                    "séparées de %.1f à %.1f s (médiane %.1f s)."
                    % (ident, a.piste, len(paires), len(top), len(notes), min(ecarts), max(ecarts), np.median(ecarts)))
    fig._legende_en_haut = True
    sortie = os.path.join(FIGURES, "%s_piste%s_seuil_de_reponse.png" % (ident, a.piste))
    article(fig, sortie)
    print("écrit : %s ; écart entre les images des paires : %.1f à %.1f s" % (sortie, min(ecarts), max(ecarts)))


if __name__ == "__main__":
    main()
