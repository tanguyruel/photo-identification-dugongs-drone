"""Rôle   : montre, pour chaque vidéo, le nombre d'objets de SAM 2 écartés et gardés par le critère de taille de l'étape 1.
Entrée : photo_id/<site>/<vidéo>/<vidéo>_1_flair_output/<vidéo>_diagnostic_sam.csv (lecture seule ; une ligne par seconde).
         et <vidéo>_etape1_<date>.log, à côté : la commande lancée donne le réglage de taille.
Sortie : objets_ecartes_par_la_taille.png et .pdf, à côté du programme.
Usage  : python objets_ecartes_par_la_taille.py [dossier photo_id]
"""
import csv
import glob
import os
import re
import statistics
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
BASE = RACINE
sys.path.insert(0, ICI)
from article import article  # noqa: E402

PHOTO_ID = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "photo_id")
SORTIE = os.path.join(FIGURES, "objets_ecartes_par_la_taille.png")
SUFFIXE = "_diagnostic_sam.csv"
REGLAGE = ("60", "700")  # taille min et max (px à 1920) demandées par la ligne du plan de test
VERT, ORANGE = "#009E73", "#D55E00"


def reglage(texte):
    """Lit le réglage de taille dans la commande notée en tête du journal de l'étape 1.

    Args:
        texte (str): contenu du journal.

    Returns:
        tuple | None: (min, max) en texte, ou None si la commande n'y est pas.
    """
    m = re.search(r"--min_mask_length (\d+) --max_mask_length (\d+)", texte)
    return m.groups() if m else None


assert reglage("x --min_mask_length 60 --max_mask_length 700 y") == ("60", "700") and reglage("x") is None


def charger():
    """Additionne, pour chaque vidéo au réglage voulu, les objets vus par SAM 2 et ceux que la taille garde.

    Le réglage vient du journal le plus récent de l'étape 1 : sans lui, la vidéo n'est pas comptée.

    Returns:
        tuple: (liste de (nom, secondes, écartés, gardés), du plus d'écartés au moins ;
        dict nom -> réglage des vidéos non comptées, None s'il est inconnu).
    """
    videos, hors = [], {}
    for chemin in glob.glob(os.path.join(PHOTO_ID, "*", "*", "*_1_flair_output", "*" + SUFFIXE)):
        nom = os.path.basename(chemin)[:-len(SUFFIXE)]
        journaux = sorted(glob.glob(os.path.join(os.path.dirname(chemin), "*_etape1_*.log")))
        lu = None
        if journaux:
            with open(journaux[-1], encoding="utf-8", errors="replace") as f:
                lu = reglage(f.read())
        if lu != REGLAGE:
            hors[nom] = lu
            continue
        with open(chemin, encoding="utf-8", newline="") as f:
            lignes = list(csv.DictReader(f))
        vus = sum(int(l["candidats_sam"]) for l in lignes)
        gardes = sum(int(l["apres_filtre_taille"]) for l in lignes)
        assert 0 <= gardes <= vus, chemin
        videos.append((nom, len(lignes), vus - gardes, gardes))
    assert videos, f"aucune vidéo au réglage {REGLAGE} sous {PHOTO_ID}"
    return sorted(videos, key=lambda v: (-v[2], v[0])), hors


def milliers(n):
    """Écrit un entier à la française, avec une espace entre les milliers.

    Args:
        n (int): le nombre.

    Returns:
        str: par exemple « 12 947 ».
    """
    return f"{n:,}".replace(",", " ")


assert milliers(12947) == "12 947" and milliers(5) == "5"


def dessiner(videos):
    """Dessine deux graphes par vidéo, dans le même ordre : les nombres d'objets, puis le pourcentage écarté.

    Args:
        videos (list[tuple]): (nom, secondes, écartés, gardés).

    Returns:
        Figure: la figure, prête pour article().
    """
    fig, (ax, bas) = plt.subplots(2, 1, sharex=True, figsize=(16 / 2.54, 9), height_ratios=[3, 2])
    x = range(len(videos))
    ecartes, gardes = [v[2] for v in videos], [v[3] for v in videos]
    ax.bar(x, ecartes, color=ORANGE, width=0.8, label="écartés par la taille")
    ax.bar(x, gardes, bottom=ecartes, color=VERT, width=0.8, label="gardés")
    ax.set_xlim(-0.6, len(videos) - 0.4)
    haut = (max(e + g for e, g in zip(ecartes, gardes)) // 1000 + 1) * 1000
    ax.set_ylim(0, haut)
    # positions et noms donnés : article() garde alors ces graduations
    ax.set_yticks(range(0, haut + 1, 500), [milliers(v) for v in range(0, haut + 1, 500)])
    ax.yaxis.set_minor_locator(MultipleLocator(100))
    ax.set_ylabel("nombre d'objets détectés par SAM 2")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=2)
    bas.bar(x, [100 * e / (e + g) for e, g in zip(ecartes, gardes)], color=ORANGE, width=0.8)
    bas.set_ylim(0, 100)
    bas.set_yticks(range(0, 101, 10), [str(v) for v in range(0, 101, 10)])
    bas.yaxis.set_minor_locator(MultipleLocator(1))
    bas.set_ylabel("objets écartés (%)")
    bas.set_xticks(list(x), [v[0] for v in videos], rotation=90, fontsize=6)
    bas.set_xlabel("vidéo")
    for a in (ax, bas):
        a.spines[["top", "right"]].set_visible(False)
    return fig


def main():
    """Charge les données, dessine la figure et l'écrit à côté du programme.

    Returns:
        None.
    """
    videos, hors = charger()
    autres = ", ".join(f"{n} ({r[0]} à {r[1]} px)" for n, r in sorted(hors.items()) if r)
    inconnus = sum(1 for r in hors.values() if not r)
    ecartes, vus = sum(v[2] for v in videos), sum(v[2] + v[3] for v in videos)
    total = f"{milliers(ecartes)} objets écartés sur {milliers(vus)} ({round(100 * ecartes / vus)} %)"
    parts = [100 * v[2] / (v[2] + v[3]) for v in videos]
    etendue = (f"par vidéo, de {round(min(parts))} % à {round(max(parts))} % écartés, "
               f"médiane {round(statistics.median(parts))} %")
    fig = dessiner(videos)
    fig._legende = (
        "Objets écartés par le critère de taille de l'étape 1, par vidéo",
        f"Ce qu'on compte : à chaque seconde de vidéo, SAM 2 détoure des objets. Un objet est gardé si la largeur et la "
        f"hauteur de sa boîte sont toutes deux entre {REGLAGE[0]} et {REGLAGE[1]} pixels (image de 1920 pixels de large) ; sinon il est écarté. "
        "Un même objet est recompté à chaque seconde.\n"
        "Comment lire : en haut, les nombres d'objets ; en bas, la part écartée. Les vidéos sont dans le même ordre.\n"
        f"Résultat : {len(videos)} vidéos ; {total} ; {etendue}.\n"
        f"Non comptées : autre réglage, {autres} ; réglage non retrouvé (pas de journal), {inconnus} vidéos.\n"
        "Limite : les objets écartés ne sont pas enregistrés, on ne peut donc pas vérifier qu'aucun n'est un dugong.")
    fig._legende_en_haut = True
    article(fig, SORTIE)
    print(f"écrit : {SORTIE} ; {len(videos)} vidéos ; {total} ; {etendue} ; non comptées : {hors}")


if __name__ == "__main__":
    main()
