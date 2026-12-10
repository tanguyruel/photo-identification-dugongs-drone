"""Rôle   : fabrique le carnet JupyterLab où l'opérateur clique chaque animal.
Entrée : le nom de la vidéo et, au choix, les images à proposer (numéros ou m:ss).
Sortie : <date>_<nom>_annotation.ipynb ; une fois rempli, il écrit <date>_<nom>_points.json.
Usage  : python creer_annotation.py <nom> [images ... | hasard[=graine]] (lancé par l'étape 2 de FLAIR)
"""
import os
import sys
import json

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ICI, "..", "..", "config"))
import chemins  # arborescence par date : config/chemins.py

NOM_VIDEO = sys.argv[1]
DOSSIER = chemins.flair(NOM_VIDEO)                    # 1_flair_output (<date>_<nom>_temps.json)
ENTREE = DOSSIER                                      # images, carnet et points au même endroit
# écrit par l'étape 1 de segmenter_la_video.py : début de l'extrait et images par seconde
FICHIER_TEMPS = chemins.fichier(DOSSIER, "temps.json")
TEMPS = json.load(open(FICHIER_TEMPS)) if os.path.exists(FICHIER_TEMPS) else None


def vers_image(texte):
    """Traduit ce que tape l'opérateur (numéro ou temps) en image de l'extrait.

    Args:
        texte (str): « 1198 » (numéro d'image) ou un temps « 2:06 », « 1:02:03 ».

    Returns:
        int: numéro d'image dans l'extrait (cadence et début lus dans <date>_<nom>_temps.json) ; arrêt si ce fichier manque pour un temps.
    """
    if ":" not in texte:
        return int(texte)
    if TEMPS is None:
        sys.exit(f"{FICHIER_TEMPS} introuvable : donnez des numéros d'image, pas des temps")
    secondes = sum(float(x) * 60 ** i for i, x in enumerate(reversed(texte.split(":"))))
    return round((secondes - TEMPS["debut_s"]) * TEMPS["images_par_seconde"])


def vers_temps(image):
    """Donne le moment d'une image dans la vidéo d'origine.

    Args:
        image (int): numéro d'image dans l'extrait.

    Returns:
        str: temps « m:ss.s », ou "" si le début de l'extrait est inconnu.
    """
    if TEMPS is None:
        return ""
    dixiemes = round((TEMPS["debut_s"] + image / TEMPS["images_par_seconde"]) * 10)
    return "%d:%04.1f" % (dixiemes // 600, dixiemes % 600 / 10)


def images_automatiques():
    """Choisit 3 images à annoter : 10 s après le début de l'extrait, le milieu, 10 s avant la fin.

    Returns:
        list[int]: les 3 numéros d'image.
    """
    nb = len([f for f in os.listdir(chemins.images_1920(NOM_VIDEO)) if f.endswith(".jpg")])
    par_seconde = TEMPS["images_par_seconde"] if TEMPS else 10
    dix_secondes = round(10 * par_seconde)
    if nb < 2 * dix_secondes:
        sys.exit(f"vidéo trop courte ({nb / par_seconde:.1f} s) : il faut au moins 20 s")
    return [dix_secondes, nb // 2, nb - dix_secondes]


def images_au_hasard(texte):
    """Tire 3 images au hasard dans l'extrait.

    Args:
        texte (str): « hasard » ou « hasard=graine » (graine du tirage, défaut 20261120, pour le refaire à l'identique).

    Returns:
        list[int]: les 3 numéros d'image, triés.
    """
    import random
    graine = int(texte.split("=")[1]) if "=" in texte else 20261120
    nb = len([f for f in os.listdir(chemins.images_1920(NOM_VIDEO)) if f.endswith(".jpg")])
    images = sorted(random.Random(graine).sample(range(nb), 3))
    print(f"tirage au hasard : graine {graine}, {nb} images, images {images}")
    return images


ARGS = sys.argv[2:]
IMAGES = images_au_hasard(ARGS[0]) if ARGS and ARGS[0].startswith("hasard") else [vers_image(t) for t in ARGS] or images_automatiques()
for n in IMAGES:
    if not os.path.exists(f"{chemins.images_1920(NOM_VIDEO)}/{n:05d}.jpg"):
        sys.exit(f"pas d'image {n} dans {chemins.images_1920(NOM_VIDEO)} (images 00000.jpg à la dernière extraite)")
# Points déjà posés : on les reprend et on ajoute leurs images, pour compléter une annotation sans la perdre
FICHIER_POINTS = chemins.fichier(ENTREE, "points.json")
POINTS_EXISTANTS = {ind: {int(n): [tuple(p) for p in pts] for n, pts in par_image.items()}
                    for ind, par_image in json.load(open(FICHIER_POINTS))["individus"].items()} if os.path.exists(FICHIER_POINTS) else {'ind_1': {}, 'ind_2': {}}
IMAGES = sorted(set(IMAGES) | {n for par_image in POINTS_EXISTANTS.values() for n in par_image})
TEMPS_IMAGES = {n: vers_temps(n) for n in IMAGES}                         # {numéro d'image: « m:ss.s »}

cellule_1 = '''# 1. ANNOTER : choisissez l'image et l'individu avec les boutons, puis cliquez sur l'animal : chaque clic pose un point.
#    « + individu » ajoute un nouvel animal (ind_3, ind_4...), « - individu » retire le dernier ajouté. « annuler » retire le dernier point.
%matplotlib widget
import os, json
import ipywidgets as widgets
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import sys
sys.path.insert(0, __CONFIG__)                      # dossier config/ (chemin absolu écrit à la création du carnet : __file__ n'existe pas dans un carnet)
import chemins  # arborescence par date : config/chemins.py

NOM_VIDEO = __NOM__
DOSSIER = chemins.flair(NOM_VIDEO)   # 1_flair_output de la vidéo : la cellule 2 y écrit <date>_<nom>_points.json
IMAGES = __IMAGES__                                  # les images à annoter (choisies au lancement du script)
TEMPS = __TEMPS__                                    # le moment de chaque image dans la vidéo d'origine (texte vide si inconnu)
POINTS = __POINTS__                                  # POINTS[individu][numéro d'image] = [(x, y), ...] en pixels de l'image (points déjà posés repris)
COULEURS = ['lime', 'red', 'yellow', 'cyan', 'magenta', 'orange', 'white', 'deepskyblue']

photos = {n: mpimg.imread(f"{chemins.images_1920(NOM_VIDEO)}/{n:05d}.jpg") for n in IMAGES}
image = widgets.ToggleButtons(options=[(f"{n} ({TEMPS[n]})" if TEMPS[n] else str(n), n) for n in IMAGES], description='Image :')
animal = widgets.ToggleButtons(options=list(POINTS), description='Je clique sur :')
plus = widgets.Button(description='+ individu')
moins = widgets.Button(description='- individu')
annuler = widgets.Button(description='annuler')
display(widgets.VBox([image, animal, widgets.HBox([plus, moins, annuler])]))
fig, ax = plt.subplots(figsize=(14, 8))

def dessiner(*_):                                    # redessine l'image choisie avec tous ses points, en gardant le zoom
    zone = (ax.get_xlim(), ax.get_ylim()) if ax.images else None
    ax.clear()
    ax.imshow(photos[image.value])
    ax.set_title(f"image {image.value}" + (f" - temps {TEMPS[image.value]}" if TEMPS[image.value] else "")
                 + "\\n" + ", ".join(f"{nom} = {COULEURS[i % len(COULEURS)]}" for i, nom in enumerate(POINTS)))   # points sans étiquette sur l'image, couleurs rappelées dans le titre
    for i, (nom, par_image) in enumerate(POINTS.items()):
        for x, y in par_image.get(image.value, []):
            ax.scatter(x, y, s=150, c=COULEURS[i % len(COULEURS)], edgecolors='white')
    if zone:
        ax.set_xlim(*zone[0]); ax.set_ylim(*zone[1])
    fig.canvas.draw_idle()

def clic(evenement):                                 # un clic sur l'image = un point pour l'individu choisi
    if evenement.inaxes is not ax or getattr(fig.canvas.toolbar, 'mode', ''):       # ignore les clics hors image et ceux du zoom
        return
    POINTS[animal.value].setdefault(image.value, []).append((round(evenement.xdata), round(evenement.ydata)))
    dessiner()

def ajouter_individu(_):
    nom = f'ind_{len(POINTS) + 1}'
    POINTS[nom] = {}
    animal.options = list(POINTS)
    animal.value = nom

def retirer_individu(_):                             # retire le dernier individu ajouté, avec ses points
    if len(POINTS) > 1:
        POINTS.popitem()
        animal.options = list(POINTS)
        dessiner()

def annuler_point(_):
    points = POINTS[animal.value].get(image.value, [])
    if points:
        points.pop()
        dessiner()

image.observe(dessiner, names='value')
plus.on_click(ajouter_individu)
moins.on_click(retirer_individu)
annuler.on_click(annuler_point)
fig.canvas.mpl_connect('button_press_event', clic)
dessiner()'''

cellule_2 = '''# 2. ENREGISTRER les points dans le fichier lu par FLAIR (à lancer quand vous avez fini de cliquer).
fichier = chemins.fichier(DOSSIER, "points.json")
json.dump({'individus': POINTS}, open(fichier, 'w'))
print({nom: {n: len(pts) for n, pts in par_image.items()} for nom, par_image in POINTS.items()}, '->', fichier)'''

cellules = [cellule_1.replace("__CONFIG__", repr(os.path.normpath(os.path.join(ICI, "..", "..", "config"))))
    .replace("__NOM__", repr(NOM_VIDEO)).replace("__IMAGES__", repr(IMAGES)).replace("__TEMPS__", repr(TEMPS_IMAGES)).replace("__POINTS__", repr(POINTS_EXISTANTS)), cellule_2]

notebook = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c} for c in cellules],
            # le noyau de venv_flair (il a matplotlib et ipympl)
            "metadata": {"kernelspec": {"name": "flair", "display_name": "Python (flair)", "language": "python"}},
            "nbformat": 4, "nbformat_minor": 5}
os.makedirs(ENTREE, exist_ok=True)
sortie = chemins.fichier(ENTREE, "annotation.ipynb")
json.dump(notebook, open(sortie, "w"), indent=1)
print("images à annoter :", {n: TEMPS_IMAGES[n] or "temps inconnu" for n in IMAGES})
print("notebook écrit :", sortie)
