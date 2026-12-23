"""Rôle   : même figure que marge_de_ransac_sift.py, mais c'est le seuil de Lowe qui varie (marge de RANSAC à 5 px).
Entrée : comme marge_de_ransac_sift.py, rangé ici ou dans le dossier voisin marge_ransac/.
Sortie : une image PNG (et PDF) dans stat/<étape>/<mesure>/ du dossier de travail.
Usage  : python seuil_de_lowe_sift.py [--video NOM --piste N]
"""
import os, sys

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
sys.path.append(os.path.join(os.path.dirname(ICI), "marge_ransac"))
import marge_de_ransac_sift as figure

figure.main("lowe", FIGURES)
