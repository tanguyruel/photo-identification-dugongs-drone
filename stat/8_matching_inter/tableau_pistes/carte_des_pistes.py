"""Rôle   : montre les tableaux piste contre piste en cartes de couleur et liste les paires de pistes les plus ressemblantes.
Entrée : tableau_pistes.xlsx, feuilles « top » et « moyenne » (écrit par etapes/4_matching/tableau_pistes.py).
Sortie : carte_top.png, carte_moyenne.png (et .pdf) et paires_les_plus_fortes.csv.
Usage  : python carte_des_pistes.py tableau_pistes.xlsx [dossier de sortie]   ou   python carte_des_pistes.py --test
"""
import csv
import os
import sys
import tempfile

import matplotlib
import numpy as np
from openpyxl import Workbook, load_workbook

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
from article import article  # noqa: E402

ENTETE = ["piste A", "piste B", "meilleure paire (inliers)", "moyenne des paires (inliers)", "meme jour"]


def lire(classeur):
    """Lit les deux feuilles du classeur.

    Args:
        classeur (str): tableau_pistes.xlsx.

    Returns:
        tuple: les étiquettes des pistes, la matrice du maximum, la matrice de la moyenne (NaN si case vide).
    """
    wb = load_workbook(classeur, read_only=True)
    matrices, noms = [], []
    for feuille in ("top", "moyenne"):
        lignes = list(wb[feuille].iter_rows(values_only=True))
        noms.append([str(x) for x in lignes[0][1:]])
        assert [str(l[0]) for l in lignes[1:]] == noms[-1], "lignes et colonnes différentes dans la feuille " + feuille
        matrices.append(np.array([[np.nan if x is None else x for x in l[1:]] for l in lignes[1:]], float))
    assert noms[0] == noms[1], "les deux feuilles n'ont pas les mêmes pistes"
    return noms[0], matrices[0], matrices[1]


def video_de(etiquette):
    """Rend la vidéo d'une étiquette « vidéo pN · animal ».

    Args:
        etiquette (str): l'étiquette d'une piste.

    Returns:
        str: le nom de la vidéo.
    """
    return etiquette.split(" · ")[0].rsplit(" p", 1)[0]


def paires_les_plus_fortes(noms, top, moyenne, nombre=12):
    """Classe les couples de pistes de deux vidéos différentes, par meilleure paire puis par moyenne.

    Args:
        noms (list[str]): les étiquettes des pistes.
        top (np.ndarray): le maximum d'inliers par couple de pistes.
        moyenne (np.ndarray): la moyenne d'inliers par couple de pistes.
        nombre (int): combien de couples rendre.

    Returns:
        list[list]: des lignes dans l'ordre de ENTETE.
    """
    couples = [(top[i, j], moyenne[i, j], i, j) for i in range(len(noms)) for j in range(i + 1, len(noms))
               if video_de(noms[i]) != video_de(noms[j]) and not np.isnan(top[i, j])]
    couples.sort(key=lambda c: (-c[0], -c[1], c[2], c[3]))
    return [[noms[i], noms[j], int(m), round(float(mo), 2), "oui" if noms[i][:8] == noms[j][:8] else "non"]
            for m, mo, i, j in couples[:nombre]]


def carte(matrice, chemin, barre, vmin, vmax):
    """Dessine une matrice piste contre piste ; la diagonale (piste avec elle-même) est laissée en gris.

    Args:
        matrice (np.ndarray): carrée, une ligne et une colonne par piste.
        chemin (str): le PNG à écrire.
        barre (str): le nom de l'échelle de couleur.
        vmin (float): valeur blanche.
        vmax (float): valeur la plus foncée.

    Returns:
        None.
    """
    vue = np.ma.masked_invalid(matrice.copy())
    vue[np.eye(len(matrice), dtype=bool)] = np.ma.masked
    couleurs = matplotlib.colors.LinearSegmentedColormap.from_list("orange", ["#ffffff", "#e8743b", "#7a2e0b"])
    couleurs.set_bad("#9a9a9a")
    fig, ax = plt.subplots(figsize=(8, 7))
    n = len(matrice)
    image = ax.imshow(vue, cmap=couleurs, vmin=vmin, vmax=vmax, interpolation="nearest",
                      extent=(0.5, n + 0.5, n + 0.5, 0.5))      # les pistes sont numérotées à partir de 1
    ax.set_xlabel("piste (numéro, dans l'ordre des dates)")
    ax.set_ylabel("piste (numéro, dans l'ordre des dates)")
    # échelle dans un encart : une barre ajoutée par colorbar(ax=...) casse la mise en page de article.py
    fig.colorbar(image, cax=ax.inset_axes([1.03, 0.1, 0.04, 0.8])).set_label(barre)
    article(fig, chemin)


def produire(classeur, sortie):
    """Écrit les deux cartes et la liste des couples.

    Args:
        classeur (str): tableau_pistes.xlsx.
        sortie (str): le dossier d'écriture.

    Returns:
        list[list]: les couples écrits dans le CSV.
    """
    os.makedirs(sortie, exist_ok=True)
    noms, top, moyenne = lire(classeur)
    autres = ~np.eye(len(noms), dtype=bool)
    # même échelle que le classeur : top de 4 (bruit) à 20 inliers ; moyenne du minimum au maximum hors diagonale
    carte(top, os.path.join(sortie, "carte_top.png"), "meilleure paire (inliers)", 4, 20)
    carte(moyenne, os.path.join(sortie, "carte_moyenne.png"), "moyenne des paires (inliers)",
          float(np.nanmin(moyenne[autres])), float(np.nanmax(moyenne[autres])))
    paires = paires_les_plus_fortes(noms, top, moyenne)
    with open(os.path.join(sortie, "paires_les_plus_fortes.csv"), "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([ENTETE] + paires)
    return paires


def verifier():
    """Vérifie la lecture, le classement et les fichiers écrits, sur un faux classeur de trois pistes.

    Returns:
        None.
    """
    noms = ["jour0001_A p1 · dugong1", "jour0001_A p2", "jour0002_B p1"]     # 8 premiers caractères = le jour
    with tempfile.TemporaryDirectory() as d:
        wb = Workbook()
        wb.remove(wb.active)
        for titre, m in (("top", [[9, 30, 12], [30, 8, 6], [12, 6, 7]]), ("moyenne", [[1, 2, 0.5], [2, 1, 0.1], [0.5, 0.1, 1]])):
            f = wb.create_sheet(titre)
            f.append([titre] + noms)
            for nom, valeurs in zip(noms, m):
                f.append([nom] + valeurs)
        wb.save(os.path.join(d, "t.xlsx"))
        d = os.path.join(d, "figures")                       # un dossier qui n'existe pas encore
        paires = produire(os.path.join(os.path.dirname(d), "t.xlsx"), d)
        assert [p[:3] for p in paires] == [[noms[0], noms[2], 12], [noms[1], noms[2], 6]], paires   # jamais deux pistes d'une vidéo
        assert paires[0][4] == "non"
        for nom in ("carte_top.png", "carte_moyenne.png", "paires_les_plus_fortes.csv"):
            assert os.path.getsize(os.path.join(d, nom)) > 0, nom
    print("OK carte_des_pistes")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        verifier()
    else:
        produire(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else FIGURES)
