"""Rôle   : histogramme de la confiance CLIP « dugong » de chaque objet détecté, sur toutes les vidéos puis sur quatre d'entre elles.
Entrée : photo_id/<site>/<vidéo>/<vidéo>_1_flair_output/<vidéo>_diagnostic_clip.csv (une ligne par objet, colonne p0)
         et <vidéo>_keep_boxes.txt (objets gardés par la chaîne, pour contrôle), en lecture seule.
Sortie : confiance_clip_des_objets.png et .pdf, à côté du programme.
Usage  : python confiance_clip_des_objets.py [dossier photo_id]
"""
import csv
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, MultipleLocator

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
BASE = RACINE
sys.path.insert(0, ICI)
from article import article  # noqa: E402

PHOTO_ID = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "photo_id")
SORTIE = os.path.join(FIGURES, "confiance_clip_des_objets.png")
SUFFIXE = "_diagnostic_clip.csv"
SEUIL = 0.95  # clip_confidence de segmenter_la_video.py
CLASSES = np.linspace(0, 1, 21)  # classes de 0,05 ; la dernière est au-dessus du seuil
MINIMUM = 200  # une vidéo d'exemple a au moins ce nombre d'objets
VERT, ORANGE = "#009E73", "#D55E00"


def charger():
    """Lit la confiance de chaque objet, vidéo par vidéo, et la compare aux objets gardés par la chaîne.

    Returns:
        tuple: (dict nom -> np.ndarray des confiances, liste des vidéos dont le compte diffère de keep_boxes.txt).
    """
    videos, differentes = {}, []
    for chemin in glob.glob(os.path.join(PHOTO_ID, "*", "*", "*_1_flair_output", "*" + SUFFIXE)):
        nom = os.path.basename(chemin)[:-len(SUFFIXE)]
        with open(chemin, encoding="utf-8", newline="") as f:
            videos[nom] = np.array([float(l["p0"]) for l in csv.DictReader(f)])
        gardees = os.path.join(os.path.dirname(chemin), nom + "_keep_boxes.txt")
        if os.path.exists(gardees):
            with open(gardees, encoding="utf-8") as f:
                if sum(1 for l in f if l.strip()) != int((videos[nom] > SEUIL).sum()):
                    differentes.append(nom)
    assert videos, f"aucun fichier *{SUFFIXE} sous {PHOTO_ID}"
    return videos, sorted(differentes)


def part(p):
    """Donne la part des objets au-dessus du seuil, en pour cent.

    Args:
        p (np.ndarray): les confiances.

    Returns:
        float: entre 0 et 100.
    """
    return 100 * float((p > SEUIL).mean())


assert part(np.array([0.1, 0.95, 0.96, 0.99])) == 50


def exemples(videos):
    """Choisit quatre vidéos régulièrement espacées selon leur part au-dessus du seuil.

    Args:
        videos (dict): nom -> confiances.

    Returns:
        list[str]: la plus faible part, deux intermédiaires (aux tiers du classement), la plus forte.
    """
    ordre = sorted((n for n, p in videos.items() if len(p) >= MINIMUM), key=lambda n: (part(videos[n]), n))
    assert len(ordre) >= 4, "moins de quatre vidéos assez fournies"
    return [ordre[round(i * (len(ordre) - 1) / 3)] for i in range(4)]


def nombre(n):
    """Écrit un nombre à la française (espace entre les milliers).

    Args:
        n (int): le nombre.

    Returns:
        str: par exemple « 12 947 ».
    """
    return f"{n:,}".replace(",", " ")


def histogramme(ax, p, titre):
    """Dessine l'histogramme des confiances sur un axe, les objets gardés en vert.

    Args:
        ax (matplotlib.axes.Axes): l'axe.
        p (np.ndarray): les confiances.
        titre (str): titre du graphe.

    Returns:
        None.
    """
    comptes, _ = np.histogram(p, bins=CLASSES)
    ax.bar(CLASSES[:-1], comptes, width=0.045, align="edge", color=[ORANGE] * 19 + [VERT])
    ax.axvline(SEUIL, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 1)
    ax.set_xticks(np.arange(0, 1.01, 0.1), [f"{v:.1f}".replace(".", ",") for v in np.arange(0, 1.01, 0.1)])
    ax.xaxis.set_minor_locator(MultipleLocator(0.05))
    haut = [int(v) for v in MaxNLocator(6, steps=[1, 2, 5, 10]).tick_values(0, comptes.max())]
    ax.set_ylim(0, haut[-1])
    # positions et noms donnés : article() garde alors ces graduations
    ax.set_yticks(haut, [nombre(v) for v in haut])
    ax.set_title(titre, fontsize=8)
    ax.set_xlabel("confiance CLIP « dugong »")
    ax.set_ylabel("nombre d'objets")
    ax.spines[["top", "right"]].set_visible(False)


def main():
    """Charge les données, dessine la figure et l'écrit à côté du programme.

    Returns:
        None.
    """
    videos, differentes = charger()
    tout = np.concatenate(list(videos.values()))
    choisies = exemples(videos)
    fig = plt.figure(figsize=(16 / 2.54, 8))
    grille = fig.add_gridspec(3, 2, height_ratios=[1.5, 1, 1], hspace=0.8, wspace=0.3)
    haut = fig.add_subplot(grille[0, :])
    histogramme(haut, tout, f"Toutes les vidéos ({len(videos)}) : {nombre(len(tout))} objets, "
                            f"{part(tout):.0f} % au-dessus de 0,95")
    for i, nom in enumerate(choisies):
        ax = fig.add_subplot(grille[1 + i // 2, i % 2])
        p = videos[nom]
        histogramme(ax, p, f"{nom}\n{nombre(len(p))} objets, {part(p):.0f} % au-dessus de 0,95")
    controle = ("Contrôle : sur chaque vidéo, le nombre d'objets au-dessus du seuil est celui des objets gardés par la chaîne."
                if not differentes else f"Contrôle : compte différent des objets gardés pour {', '.join(differentes)}.")
    fig._legende = (
        "Confiance de CLIP dans la classe « dugong », pour chaque objet détecté",
        "Ce qu'on mesure : à chaque seconde, chaque objet passé par le critère de taille est montré à CLIP, qui le compare à "
        "six phrases (dugong, eau, reflets, écume, autre animal, bateau). La confiance est la probabilité de la phrase "
        "« dugong » parmi ces six.\n"
        "Comment lire : classes de 0,05. En vert, au-dessus du seuil de 0,95 (ligne en tirets), l'objet est gardé pour lancer des pistes ; "
        "en orange, il est écarté.\n"
        f"Quatre vidéos d'au moins {MINIMUM} objets, choisies par leur part au-dessus du seuil : la plus faible, deux aux "
        "tiers du classement, la plus forte.\n"
        f"{controle}\n"
        "Limite : la confiance n'est pas vérifiée à l'image ; un objet écarté peut être un dugong.\n"
        "Explication de CLIP : https://github.com/openai/CLIP")
    fig._legende_en_haut = True
    article(fig, SORTIE)
    print(f"écrit : {SORTIE} ; {len(videos)} vidéos ; {len(tout)} objets ; {part(tout):.1f} % au-dessus ; "
          f"exemples : {[(n, round(part(videos[n]))) for n in choisies]} ; écarts avec keep_boxes : {differentes}")


if __name__ == "__main__":
    main()
