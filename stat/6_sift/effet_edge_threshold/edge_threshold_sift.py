"""Rôle   : montre ce que change l'edge threshold de SIFT (10, 30 = notre réglage, 100), une figure par image :
         la mieux notée (top 1), et parmi les 10 % les moins bien notées celle où le réglage change le plus de points.
         Mesures : points admissibles, contraste médian des 100 gardés, points qui diffèrent de ceux de notre réglage.
         Descriptif : ne dit pas quel réglage apparie le mieux.
Entrée : <vidéo>_scores_simples.csv, les recadrages orientés, et code/etapes/3_sift/fonctions_sift.py (la chaîne).
Sortie : deux images PNG dans stat/<étape>/<mesure>/ du dossier de travail (rangé dans stat/<étape>/<mesure>/).
Usage  : python edge_threshold_sift.py [--video NOM --piste N]
"""
import argparse, csv, math, os, sys
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import offset_copy

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
from article import article  # noqa: E402
INDONESIA = RACINE
VIDEO, PISTE = "20251105_DJI_20251105123244_0001_V", "1"      # piste d'exemple de toutes les figures
BLEU, ORANGE = "#0072B2", "#E69F00"
VALEURS = ((10, "défaut OpenCV"), (30, "notre réglage"), (100, "tolérant"))
PART = 0.10                                                    # part des images les moins bien notées


def lire_csv(chemin):
    """Lit un CSV séparé par des virgules.

    Args:
        chemin (str): le CSV.

    Returns:
        list[dict]: les lignes.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def chercher(ST, im, m, seuil):
    """Cherche les points avec un edge threshold donné, les autres réglages restant ceux de la chaîne.

    Args:
        ST (module): fonctions_sift de la chaîne.
        im (np.ndarray): l'image prétraitée.
        m (np.ndarray): le masque prétraité.
        seuil (float): l'edge threshold à essayer (« arete » dans les réglages).

    Returns:
        tuple: (les points gardés, leurs identifiants, le nombre de points admissibles).
    """
    avant = dict(ST.REGLAGES)
    ST.REGLAGES.update(arete=seuil, points=10 ** 6)
    try:
        tous = ST.points_sift(im, m)[0]
    finally:
        ST.REGLAGES.update(avant)
    gardes = tous[:avant["points"]]                    # déjà triés du plus contrasté au moins contrasté
    return gardes, [(q.pt, q.size, q.angle) for q in gardes], len(tous)


def entete(fig, ax, titre, texte, poignees=(), depart=30):
    """Place la légende au-dessus du premier graphe et garde titre et explication pour le bas.

    Args:
        fig (matplotlib.figure.Figure): la figure.
        ax (matplotlib.axes.Axes): le premier graphe.
        titre (str): la question posée.
        texte (str): les phrases d'explication, une par ligne.
        poignees (list): les éléments de la légende.
        depart (float): la hauteur de départ au-dessus du graphe, en points.

    Returns:
        None.
    """
    def haut(points):
        return offset_copy(ax.transAxes, fig=fig, y=points, units="points")

    if poignees:
        ax.legend(handles=list(poignees), frameon=False, fontsize=12, loc="lower left", bbox_to_anchor=(0, 1),
                  bbox_transform=haut(depart))
        depart += 19 * len(poignees) + 16
    fig._legende = (titre, texte)  # article() les écrit sous le graphe


def main():
    """Compare les trois réglages et les montre sur la mieux notée et sur l'image où ils changent le plus de points.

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
    lignes = [l for l in lire_csv(os.path.join(selection, ident + "_score", ident + "_scores_simples.csv"))
              if l["piste"] == a.piste]
    crops = {l["image"]: l for l in lire_csv(os.path.join(recadrages, ident + "_recadrages_orientes.csv"))
             if l["piste"] == a.piste}
    rangs = {l["image"]: int(l["rang"]) for l in lignes}
    retenues = [l["image"] for l in lignes if l["dans_le_top"] == "oui"]
    moins_bonnes = sorted(rangs, key=rangs.get)[-math.ceil(PART * len(rangs)):]
    chaine = ST.REGLAGES["arete"]
    assert chaine in [v for v, _ in VALEURS], "le réglage de la chaîne doit être dans les valeurs essayées"

    def preparer(numero):
        image = os.path.join(recadrages, crops[numero]["fichier_recadrage"])
        im, m = ST.pretraiter(image, os.path.join(recadrages, crops[numero]["fichier_masque"]))
        return image, im, m

    bilan, ecarts = [], {}
    for titre, numeros in (("retenues", retenues), ("les moins bien notées", moins_bonnes)):
        admissibles, contrastes, changes = ({v: [] for v, _ in VALEURS} for _ in range(3))
        for numero in numeros:
            _, im, m = preparer(numero)
            essais = {v: chercher(ST, im, m, v) for v, _ in VALEURS}
            assert essais[chaine][1] == [(q.pt, q.size, q.angle) for q in ST.points_sift(im, m)[0]], "écart avec la chaîne"
            for v, (gardes, cles, n) in essais.items():
                admissibles[v].append(n)
                contrastes[v].append(np.median([q.response for q in gardes]))
                changes[v].append(len(set(cles) - set(essais[chaine][1])))
            ecarts[numero] = sum(changes[v][-1] for v, _ in VALEURS)
        if titre == "retenues":
            habituel = {v: (np.median(changes[v]), np.median(contrastes[v])) for v, _ in VALEURS}
        bilan.append("Médianes par image, %d images %s :" % (len(numeros), titre))
        bilan += ["   edge threshold %d : %.0f points admissibles, contraste médian %.3f, %.0f des 100 différents de notre réglage"
                  % (v, np.median(admissibles[v]), np.median(contrastes[v]), np.median(changes[v])) for v, _ in VALEURS]
    print("\n".join(bilan))

    choisie = max(moins_bonnes, key=lambda n: (ecarts[n], rangs[n]))
    exemples = (("top1", min(rangs, key=rangs.get), "la meilleure image",
                 "Image montrée : la mieux notée du dugong (rang 1 sur %d)." % len(rangs)),
                ("mal_notee", choisie, "une image mal notée",
                 "Image montrée : rang %d sur %d. Parmi les %d moins bien notées, c'est celle où le réglage change le plus "
                 "de points." % (rangs[choisie], len(rangs), len(moins_bonnes))))
    vues = []
    for court, numero, quoi, phrase in exemples:
        image, im, m = preparer(numero)
        vues.append((court, numero, quoi, phrase, image, im, {v: chercher(ST, im, m, v) for v, _ in VALEURS}))
    # même axe des contrastes sur les deux figures
    cases = np.linspace(0, max(q.response for e in vues for essai in e[6].values() for q in essai[0]), 40)
    for court, numero, quoi, phrase, image, im, montres in vues:
        ref_points, ref_cles = montres[chaine][0], set(montres[chaine][1])
        photo = cv2.imread(image, cv2.IMREAD_UNCHANGED)[:, :, :3]
        photo = cv2.cvtColor(cv2.resize(photo, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_CUBIC),
                             cv2.COLOR_BGR2RGB)

        fig = plt.figure(figsize=(13, 24))
        grille = fig.add_gridspec(6, 1, height_ratios=[0.7, 1.2] * 3, hspace=0.5)  # la place du titre et de la légende de chaque graphe
        for i, (v, nom) in enumerate(VALEURS):
            gardes, cles, n = montres[v]
            if v < chaine:                                 # orange : les points de notre réglage que ce seuil jette
                bleus = gardes
                oranges = [q for q, c in zip(ref_points, montres[chaine][1]) if c not in set(cles)]
                noms = ["gardé avec %d" % v, "gardé avec %d mais pas avec %d" % (chaine, v)]
                titre = "Réglage %d, plus sévère : %d points trouvés ; %d points de notre réglage disparaissent" % (
                    v, n, len(oranges))
            else:                                          # orange : les points que notre réglage jette et que ce seuil garde
                bleus = [q for q, c in zip(gardes, cles) if c in ref_cles]
                oranges = [q for q, c in zip(gardes, cles) if c not in ref_cles]
                noms = ["gardé avec %d et avec %d" % (v, chaine), "gardé avec %d mais pas avec %d" % (v, chaine)]
                titre = "Réglage %d, moins sévère : %d points trouvés ; %d points nouveaux parmi ceux gardés" % (
                    v, n, len(oranges))
                if v == chaine:
                    noms = ["gardé avec %d (notre réglage)" % v]
                    titre = "Réglage %d, le nôtre : %d points trouvés, les %d plus contrastés sont gardés" % (v, n, len(gardes))
            graphe = fig.add_subplot(grille[2 * i])
            graphe.hist([np.array([q.response for q in groupe]) for groupe in (bleus, oranges)], bins=cases, stacked=True,
                        color=[BLEU, ORANGE], label=noms if v != chaine else [noms[0], "_"])  # "_" : hors légende
            if i == 0:
                premier = graphe
            graphe.set_xlim(0, cases[-1])
            graphe.set_xlabel("contraste du point (plus grand = détail plus marqué)")
            graphe.set_ylabel("nombre de points")
            graphe.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)  # sous le titre, au-dessus du graphe
            graphe.set_title(titre, loc="left", fontsize=12, pad=24)  # pad : la place de la légende
            vue = fig.add_subplot(grille[2 * i + 1])
            vue.imshow(photo)
            vue.axis("off")
            for q in bleus:
                vue.add_patch(plt.Circle(q.pt, q.size / 2, fill=False, linewidth=1.2, color=BLEU))
            for q in oranges:                              # agrandis pour être vus
                vue.add_patch(plt.Circle(q.pt, max(q.size / 2, 6), fill=False, linewidth=2.2, color=ORANGE))
            print("image %s (rang %d), edge threshold %d : %d admissibles, %d en orange" % (numero, rangs[numero], v, n,
                                                                                           len(oranges)))
        bas, haut_v = VALEURS[0][0], VALEURS[-1][0]
        entete(fig, premier, "Effet de l'edge threshold sur les points SIFT : %s" % quoi,
               "Un point SIFT est un petit détail repéré sur la peau du dugong.\n"
               "SIFT jette les points posés le long d'une ligne, car leur position est imprécise.\n"
               "L'edge threshold règle cette sévérité : plus sa valeur est grande, moins SIFT jette de points.\n"
               "La figure essaie %d (valeur par défaut d'OpenCV), %d et %d sur la même image. Nos programmes utilisent %d.\n"
               "En bleu : les points gardés. En orange (cercles agrandis) : ce qui diffère de notre réglage.\n"
               "%s\n"
               "En général (médiane des %d meilleures images) : avec %d au lieu de %d, %.0f points sur 100 changent ; avec %d, %.0f.\n"
               "Contraste médian des points gardés : %.3f avec %d, %.3f avec %d, %.3f avec %d.\n"
               "Exemple : vidéo %s, dugong n° %s (piste %s)."
               % (bas, chaine, haut_v, chaine, phrase, len(retenues), bas, chaine, habituel[bas][0], haut_v, habituel[haut_v][0],
                  habituel[bas][1], bas, habituel[chaine][1], chaine, habituel[haut_v][1], haut_v, ident, a.piste, a.piste))
        sortie = os.path.join(FIGURES, "%s_piste%s_edge_threshold_%s.png" % (ident, a.piste, court))
        article(fig, sortie)
        print("écrit : %s" % sortie)


if __name__ == "__main__":
    main()
