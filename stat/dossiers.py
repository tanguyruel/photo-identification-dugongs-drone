"""Rôle   : dit aux scripts de figures où sont le dépôt, le dossier de travail et leur dossier de sortie.
Entrée : config/chemins.py (RACINE = le dossier de travail ; variable d'environnement PHOTOID_RACINE pour un autre).
Sortie : DEPOT, RACINE et dossier_des_figures().
Usage  : importé par chaque script de stat/<étape>/<mesure>/ ; python stat/dossiers.py   (vérifie et affiche)
"""
import os
import sys

DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ce fichier est dans <dépôt>/stat
sys.path.insert(0, os.path.join(DEPOT, "config"))
from chemins import RACINE  # noqa: E402  les données lues : RACINE/resultats_tests, RACINE/photo_id, RACINE/divers


def dossier_des_figures(script):
    """Rend le dossier où un script de figure écrit : le même chemin stat/<étape>/<mesure>, mais sous RACINE.

    Les figures restent ainsi hors du dépôt. Si le dépôt est lui-même RACINE (Mac), c'est le dossier du script.

    Args:
        script (str): le chemin du script (son __file__), dans <dépôt>/stat/<étape>/<mesure>/.

    Returns:
        str: le dossier, créé s'il manque.
    """
    dossier = os.path.join(RACINE, os.path.relpath(os.path.dirname(os.path.abspath(script)), DEPOT))
    os.makedirs(dossier, exist_ok=True)
    return dossier


if __name__ == "__main__":
    exemple = os.path.join(DEPOT, "stat", "6_sift", "taille_des_points", "taille_des_points_sift.py")
    attendu = os.path.join(RACINE, "stat", "6_sift", "taille_des_points")
    assert os.path.relpath(attendu, RACINE) == os.path.join("stat", "6_sift", "taille_des_points")
    print(f"dépôt   : {DEPOT}\nracine  : {RACINE}\nfigures : {attendu} (exemple)")
