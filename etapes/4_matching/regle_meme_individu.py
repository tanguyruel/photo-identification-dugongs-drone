"""Rôle   : la règle « même individu » et la convention des identités, à un seul endroit.
Entrée : la meilleure paire d'images et la moyenne des inliers d'un couple de pistes ; le nom d'un animal.
Sortie : « oui », « non » ou « doute » ; identifié ou non.
Usage  : from regle_meme_individu import OUI, NON, est_identifie, repondre
"""
import re

OUI = (10, 0.75)   # (meilleure paire, moyenne) : les deux à atteindre pour répondre « oui, même individu »
NON = (7, 0.34)    # à ne dépasser ni l'une ni l'autre pour répondre « non » ; tout le reste est « doute »


def repondre(top, moyenne):
    """Applique la règle « même individu » à un couple de pistes.

    Args:
        top (float): inliers de la meilleure paire d'images.
        moyenne (float): inliers moyens sur toutes les paires d'images.

    Returns:
        str: "oui", "non" ou "doute".
    """
    if top >= OUI[0] and moyenne >= OUI[1]:
        return "oui"
    if top <= NON[0] and moyenne <= NON[1]:
        return "non"
    return "doute"


def est_identifie(animal):
    """Dit si un nom désigne un animal reconnu d'une vidéo à l'autre.

    Args:
        animal (str): le nom lu dans le fichier des identités.

    Returns:
        bool: False pour « inconnu » et pour les noms comme « 0972_p1 », qui ne distinguent que les pistes d'une
        même vidéo.
    """
    return animal != "inconnu" and not re.fullmatch(r"\d{4}_p\d+", animal)
