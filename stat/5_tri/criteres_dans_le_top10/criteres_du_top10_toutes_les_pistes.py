"""Rôle   : dit si un critère pèse plus que les autres dans le choix des images : un point par piste, la médiane de
         chaque critère sur les images du top 10 %.
Entrée : les fichiers <vidéo>_scores_simples.csv de photo_id (étape 2 de la chaîne).
Sortie : resume_toutes_les_pistes.png et .pdf, dans stat/<étape>/<mesure>/ du dossier de travail. Rien d'autre n'est écrit.
Usage  : python criteres_du_top10_toutes_les_pistes.py
         Le script est rangé dans stat/<étape>/<mesure>/.
"""
import csv, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg

ICI = os.path.dirname(os.path.abspath(__file__))
import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
from article import article  # noqa: E402
INDONESIA = RACINE
# (colonne de scores_simples.csv, nom du critère, nom exact de la mesure, couleur)
CRITERES = [("z_profondeur", "profondeur", "(ln du rouge moyen\n÷ vert moyen, zone du dos)", "#0072B2"),
            ("z_nettete", "netteté", "(ln de la variance\ndu laplacien, zone du dos)", "#D55E00"),
            ("z_solidite", "solidité", "(aire du corps ÷ aire de\nson enveloppe convexe,\nsans nageoires)", "#009E73"),
            ("z_contraste_de_la_zone", "contraste", "((Q75 − Q25 du gris)\n÷ gris moyen, zone du dos,\ncompté à l'envers)",
             "#999999")]


def lire_les_pistes():
    """Regroupe les images notées par piste, et vérifie que le score est bien la somme des 4 critères.

    Returns:
        dict: {(vidéo, piste): {"n": nombre d'images notées, "top": notes des images du top}}.
    """
    pistes, vues = {}, set()
    chemins = glob.glob(os.path.join(INDONESIA, "photo_id", "*", "*", "*_2_frame_selection", "*_score",
                                     "*_scores_simples.csv"))
    assert chemins, "aucun fichier *_scores_simples.csv"
    for chemin in sorted(chemins):
        with open(chemin, encoding="utf-8-sig", newline="") as f:
            for l in csv.DictReader(f):
                cle = (l["video"], l["piste"])
                assert cle + (l["image"],) not in vues, "image en double : %s" % (cle,)
                vues.add(cle + (l["image"],))
                notes = [float(l[c]) for c, *_ in CRITERES]
                assert abs(sum(notes) - float(l["score"])) < 1e-3, "score différent de la somme : %s" % (cle,)
                piste = pistes.setdefault(cle, {"n": 0, "top": []})
                piste["n"] += 1
                if l["dans_le_top"] == "oui":
                    piste["top"].append(notes)
    return pistes


def medianes_par_piste(pistes):
    """Calcule la médiane de chaque critère sur le top de chaque piste où un choix a lieu.

    Args:
        pistes (dict): le résultat de lire_les_pistes.

    Returns:
        tuple: (matrice pistes x critères, nombres d'images des pistes écartées car gardées en entier).
    """
    medianes = [np.median(p["top"], axis=0) for p in pistes.values() if len(p["top"]) < p["n"]]
    return np.array(medianes), sorted(p["n"] for p in pistes.values() if len(p["top"]) == p["n"])


def main():
    """Dessine une boîte et un point par piste pour chaque critère, et compte où chaque critère est le plus fort.

    Returns:
        None.
    """
    M, courtes = medianes_par_piste(lire_les_pistes())
    n = len(M)
    premiers = np.bincount(M.argmax(axis=1), minlength=len(CRITERES))
    sortie = os.path.join(FIGURES, "resume_toutes_les_pistes.png")

    fig, ax = plt.subplots(figsize=(13, 7.5))
    hasard = np.random.default_rng(0)               # même dispersion des points à chaque lancement
    for j, (_, _, _, couleur) in enumerate(CRITERES):
        boite = ax.boxplot(M[:, j], positions=[j], widths=0.5, showfliers=False, patch_artist=True,
                           medianprops={"color": "#191919", "linewidth": 2})
        boite["boxes"][0].set(facecolor=couleur, alpha=0.25)
        ax.plot(j + hasard.uniform(-0.18, 0.18, n), M[:, j], ".", markersize=7, color=couleur)
        ax.annotate(("%.2f" % np.median(M[:, j])).replace(".", ","), (j + 0.27, np.median(M[:, j])), va="center")
    ax.axhline(0, color="#999999", linestyle="--", linewidth=1)
    # les lignes vides gardent la place du nom exact, ajouté en petit après article()
    noms = ["%s\nle plus fort : %d/%d\n \n \n " % (nom, premiers[j], n)
            for j, (_, nom, _, _) in enumerate(CRITERES)]
    ax.set_xticks(range(len(CRITERES)), noms)
    ax.set_xlim(-0.5, len(CRITERES) - 0.5)
    ax.set_xlabel("critère")
    ax.set_ylabel("médiane de la note, images du top 10 %\n(écarts-types par rapport à la piste)")
    fig._legende = ("Note de chaque critère sur les images retenues, %d pistes" % n,
                    "Un point = une piste. Valeur : la médiane de la note sur les images du top 10 %% de la piste "
                    "(au moins 40 images ; images à 8 %% ou plus de px ≥ 240 sur le dos écartées avant). Note = écart à la moyenne de la piste en écarts-types, limitée à ±3 ; "
                    "plus haut = mieux noté. Le score est la somme des 4 notes : des valeurs au-dessus de 0 sont "
                    "donc attendues.\n« Le plus fort » : le critère de plus haute médiane dans la piste. À parts "
                    "égales, chacun le serait sur environ %s pistes.\nNon comptées : %d pistes trop courtes, dont "
                    "toutes les images sont gardées (%s images)."
                    % (("%g" % (n / len(CRITERES))).replace(".", ","), len(courtes), " et ".join(map(str, courtes))))
    fig._legende_en_haut = True
    article(fig, sortie)
    # article() met tout le texte en 9 pt : les noms exacts, plus petits, s'ajoutent après, puis on réenregistre
    toile = FigureCanvasAgg(fig)
    toile.draw()
    for texte, (_, _, precis, _) in zip(ax.get_xticklabels(), CRITERES):
        place = texte.get_window_extent(toile.get_renderer())
        fig.text((place.x0 + place.x1) / 2 / fig.bbox.width, place.y0 / fig.bbox.height, precis, fontsize=6.5,
                 family="serif", ha="center", va="bottom")
    for extension in (".png", ".pdf"):
        fig.savefig(sortie[:-4] + extension)
    print("écrit : %s ; %d pistes (%d trop courtes) ; médianes %s ; le plus fort %s"
          % (sortie, n, len(courtes), " ".join("%.2f" % v for v in np.median(M, axis=0)), " ".join(map(str, premiers))))


if __name__ == "__main__":
    main()
