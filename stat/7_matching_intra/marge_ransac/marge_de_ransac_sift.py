"""Rôle   : fait varier un réglage (marge de RANSAC ou seuil de Lowe), l'autre gardé à la valeur de la chaîne.
         À gauche : moyenne des appariements, inliers et rejetés sur des paires d'une même piste.
         À droite : la disposition des points sur l'image top 1, dans 4 cas, comparée à une image typique
         (celle dont le nombre d'inliers avec la top 1 est au milieu, réglages de la chaîne).
         Critères fixés avant la mesure : marge = 1re après laquelle 1 px de plus ajoute moins de 10 % d'inliers ;
         Lowe = seuil où (inliers − rejetés) est le plus grand.
Entrée : <vidéo>_scores_simples.csv, les recadrages orientés et code/etapes/3_sift/fonctions_sift.py (la chaîne).
Sortie : une image PNG (et PDF) dans le dossier du script lancé, et les valeurs à l'écran.
Usage  : python marge_de_ransac_sift.py [--video NOM --piste N]   (Lowe : seuil_de_lowe_sift.py)
"""
import argparse, csv, inspect, os, random, sys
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
VIDEO, PISTE = "20251105_DJI_20251105123244_0001_V", "1"      # piste d'exemple de toutes les figures
TIRAGE, GRAINE = 2000, 0                                      # comparaisons tirées au hasard
NOIR, BLEU, ORANGE = "#000000", "#0072B2", "#E69F00"

REGLAGE = {
    "ransac_px": dict(valeurs=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20], montrees=[1, 5, 10, 20],
                      nom="Marge %g px", axe="marge de RANSAC (en pixels)", fichier="marge_de_ransac",
                      titre="Marge de RANSAC : nombre d'inliers et place des points", fixe="Lowe reste à 0,8.", entete="Seuil de Lowe fixé à 0,8"),
    "lowe": dict(valeurs=[0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00], montrees=[0.60, 0.80, 0.90, 1.00],
                 nom="Lowe %g", axe="seuil du test de Lowe (1 = sans test)", fichier="seuil_de_lowe",
                 titre="Seuil du test de Lowe : nombre d'inliers et place des points", fixe="La marge de RANSAC reste à 5 px.", entete="Marge de RANSAC fixée à 5 px"),
}


def lire_csv(chemin):
    """Lit un CSV séparé par des virgules.

    Args:
        chemin (str): le CSV.

    Returns:
        list[dict]: les lignes.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def critere(cle, valeurs, inliers, rejetes):
    """Applique le critère fixé avant la mesure.

    Args:
        cle (str): "ransac_px" ou "lowe".
        valeurs (list[float]): les valeurs testées.
        inliers, rejetes (list[float]): les moyennes pour chaque valeur.

    Returns:
        float | None: la valeur retenue, ou None si les inliers montent encore à la dernière marge.
    """
    if cle == "lowe":
        return valeurs[int(np.argmax(np.subtract(inliers, rejetes)))]
    for k in range(len(valeurs) - 1):
        if (inliers[k + 1] - inliers[k]) / max(inliers[k], 1e-9) / (valeurs[k + 1] - valeurs[k]) < 0.10:
            return valeurs[k]
    return None


def main(cle="ransac_px", dossier=FIGURES):
    """Cherche les points, mesure les moyennes par valeur du réglage, puis dessine le graphe et les 4 images.

    Args:
        cle (str): le réglage qui varie, "ransac_px" ou "lowe".
        dossier (str): où écrire la figure.

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", default=VIDEO)
    ap.add_argument("--piste", default=PISTE)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(DEPOT, "etapes", "3_sift"))
    import fonctions_sift as ST

    code = inspect.getsource(ST.sens_detail)
    assert 'R["lowe"]' in code and 'R["ransac_px"]' in code, "la chaîne ne lit plus ces deux réglages"
    q, R = REGLAGE[cle], ST.REGLAGES
    reference = R[cle]
    ident = a.video
    selection = os.path.join(INDONESIA, "photo_id", "sangihe", ident, ident + "_2_frame_selection")
    recadrages = os.path.join(selection, ident + "_recadrages")
    utilisees = sorted((l for l in lire_csv(os.path.join(selection, ident + "_score", ident + "_scores_simples.csv"))
                        if l["piste"] == a.piste and l["dans_le_top"] == "oui"), key=lambda l: int(l["rang"]))
    crops = {l["image"]: l for l in lire_csv(os.path.join(recadrages, ident + "_recadrages_orientes.csv"))
             if l["piste"] == a.piste}
    fichiers = [[os.path.join(recadrages, crops[l["image"]][c]) for c in ("fichier_recadrage", "fichier_masque")]
                for l in utilisees]
    ext = [ST.extraire(*f) for f in fichiers]
    ST.PTS, ST.DES, ST.LONG = ([e[k] for e in ext] for k in range(3))
    print("points trouvés pour %d images" % len(ext), flush=True)

    apparieur = cv2.BFMatcher(cv2.NORM_L2)
    avec_la_top1 = sorted((ST.sens_detail(0, j, apparieur)["inliers"], j) for j in range(1, len(ext)))
    autre = avec_la_top1[len(avec_la_top1) // 2][1]
    toutes = [(i, j) for i in range(len(ext)) for j in range(len(ext)) if i != j]
    paires = random.Random(GRAINE).sample(toutes, min(TIRAGE, len(toutes)))

    gardes, inliers, cas = [], [], {}
    for valeur in q["valeurs"]:
        R[cle] = 1.01 if (cle == "lowe" and valeur == 1) else valeur     # 1,00 = sans test de Lowe
        res = [ST.sens_detail(i, j, apparieur) for i, j in paires]
        gardes.append(np.mean([len(r["src"]) for r in res]))
        inliers.append(np.mean([r["inliers"] for r in res]))
        if valeur in q["montrees"]:
            cas[valeur] = ST.sens_detail(0, autre, apparieur)
        print("%s : %.1f appariements, %.1f inliers" % (q["nom"] % valeur, gardes[-1], inliers[-1]), flush=True)
    R[cle] = reference
    rejetes = [g - i for g, i in zip(gardes, inliers)]
    retenu = critere(cle, q["valeurs"], inliers, rejetes)

    im, m = ST.pretraiter(*fichiers[0])
    photo = cv2.imread(fichiers[0][0], cv2.IMREAD_UNCHANGED)[:, :, :3]
    photo = cv2.cvtColor(cv2.resize(photo, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    lignes, colonnes = np.nonzero(m)
    x0, x1, y0, y1 = colonnes.min(), colonnes.max() + 1, lignes.min(), lignes.max() + 1

    haut_image = 8.0 * (y1 - y0) / (x1 - x0)                    # en cm, pour une colonne d'images de 8 cm
    hauteur = max(4 * (haut_image + 0.6), 9.5)                  # en cm ; la figure fait 16 cm de large
    fig = plt.figure(figsize=(13, 13 * hauteur / 16))
    ax = fig.add_axes([0.075, (hauteur - 8.6) / hauteur, 0.43, 6.8 / hauteur])
    ax.plot(q["valeurs"], gardes, "o-", color=NOIR, label="appariements gardés par Lowe")
    ax.plot(q["valeurs"], inliers, "o-", color=BLEU, linewidth=2.5, label="inliers : points bleus")
    ax.plot(q["valeurs"], rejetes, "o-", color=ORANGE, linewidth=2.5, label="rejetés par RANSAC : points orange")
    ax.axvline(reference, color="#888888", linewidth=1, linestyle=":", label="notre réglage")
    ax.set_ylim(0, max(gardes) * 1.08)
    ax.set_xlabel(q["axe"])
    ax.set_ylabel("nombre par comparaison (moyenne)")
    ax.legend(title=q["entete"], loc="lower left", bbox_to_anchor=(0, 1), frameon=False)

    for k, valeur in enumerate(q["montrees"]):
        r = cas[valeur]
        assert r["inliers"] == int(r["ok"].sum()) <= len(r["src"]), "comptes incohérents"
        vue = fig.add_axes([0.54, (hauteur - (k + 1) * (haut_image + 0.6)) / hauteur, 0.46, haut_image / hauteur])
        vue.imshow(photo)
        vue.set_xlim(x0, x1)
        vue.set_ylim(y1, y0)
        vue.axis("off")
        for garde, couleur in ((~r["ok"], ORANGE), (r["ok"], BLEU)):
            vue.scatter(r["src"][garde, 0], r["src"][garde, 1], s=45, color=couleur, edgecolors="white", linewidths=0.3)
        vue.set_title("%s%s : %d inliers sur %d appariements"
                      % (q["nom"] % valeur, " (notre réglage)" if valeur == reference else "", r["inliers"], len(r["src"])))

    if cle == "lowe":
        conclusion = "L'écart entre inliers et rejetés est le plus grand à %g." % retenu
    elif retenu is None:
        conclusion = "Les inliers montent encore de 10 %% par pixel à %g pixels." % q["valeurs"][-2]
    else:
        conclusion = "Les inliers se stabilisent à partir de %g pixels (moins de 10 %% de plus par pixel)." % retenu
    fig._legende = (
        q["titre"],
        "Un appariement relie un point d'une image au point le plus ressemblant d'une autre image. Le test de Lowe le "
        "garde s'il est nettement plus ressemblant que le deuxième (un seuil bas est sévère). RANSAC garde les "
        "appariements qui suivent le même déplacement, à la marge près : ce sont les inliers. %s À droite : l'image la "
        "mieux notée (top 1, image %s) comparée à l'image %s (rang %s), typique par son nombre d'inliers avec la top 1. "
        "À gauche : moyennes de %d comparaisons tirées au hasard (graine %d) entre les %d images utilisées. %s Comme la "
        "chaîne, le programme ne compte aucun inlier si le changement de taille ou la rotation est invraisemblable. "
        "Une seule piste ; aucun autre animal n'est testé. %s p%s."
        % (q["fixe"], utilisees[0]["image"], utilisees[autre]["image"], utilisees[autre]["rang"], len(paires), GRAINE,
           len(ext), conclusion, ident, a.piste))
    sortie = os.path.join(dossier, "%s_piste%s_%s.png" % (ident, a.piste, q["fichier"]))
    article(fig, sortie)
    print("écrit : %s ; autre image %s (rang %s) ; retenu %s" % (sortie, utilisees[autre]["image"],
                                                                utilisees[autre]["rang"], retenu))


if __name__ == "__main__":
    main()
