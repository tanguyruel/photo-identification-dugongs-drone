"""Rôle   : pour une piste, trace le score de chaque image au fil de la vidéo, le top 10 %, et montre la mieux notée et la dernière du top.
Entrée : <vidéo>_scores_simples.csv, <vidéo>_tous_les_masques_avec_raison.csv et les recadrages orientés (photo_id/<site>/<vidéo>/<vidéo>_2_frame_selection/).
Sortie : <vidéo>_piste<N>_score_top10.png et .pdf, à côté du programme.
Usage  : python score_et_top10_au_fil_de_la_video.py [--video 20251110_DJI_0495 --piste 1]
"""
import argparse
import csv
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
BASE = RACINE
sys.path.insert(0, ICI)
from article import article  # noqa: E402

BLEU, ORANGE, GRIS = "#0072B2", "#D55E00", "#999999"
# Colonne z_ du CSV -> critère en clair. Définitions : code/masques/score_appris.py (CRITERES) et mesures_zone.py.
CRITERES = {
    "z_profondeur": "profondeur (l'animal est-il près de la surface ?)",
    "z_nettete": "netteté (voit-on bien les marques ?)",
    "z_solidite": "solidité (le masque est plein, sans creux)",
    "z_contraste_de_la_zone": "contraste de la zone du dos (un contraste faible rapporte des points)",
}


def lire(chemin):
    """Lit un fichier CSV.

    Args:
        chemin (str): fichier CSV.

    Returns:
        list[dict]: ses lignes.
    """
    with open(chemin, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fr(x, forme):
    """Écrit un nombre avec une virgule décimale.

    Args:
        x (float): nombre.
        forme (str): format, par exemple "%.2f".

    Returns:
        str: par exemple « 2,11 ».
    """
    return (forme % x).replace(".", ",")


assert fr(2.11, "%.2f") == "2,11" and fr(5.13, "%+.2f") == "+5,13"


def dossier_selection(video, racine):
    """Trouve le dossier de l'étape 2 (sélection des frames) d'une vidéo.

    Args:
        video (str): nom de la vidéo, par exemple « 20251110_DJI_0495 ».
        racine (str): dossier indonesia/.

    Returns:
        str: photo_id/<site>/<vidéo>/<vidéo>_2_frame_selection ; STOP s'il n'y en a pas exactement un.
    """
    trouves = glob.glob(os.path.join(racine, "photo_id", "*", video, video + "_2_frame_selection"))
    assert len(trouves) == 1, f"STOP : {len(trouves)} dossier(s) pour {video}"
    return trouves[0]


def figure(video, piste, scores, masques, recadrages, dossier_images):
    """Dessine la figure d'une piste : score dans le temps, histogramme, masques écartés, mieux notée et dernière du top.

    Args:
        video (str): nom de la vidéo.
        piste (str): numéro de la piste.
        scores (list[dict]): lignes de scores_simples.csv.
        masques (list[dict]): lignes de tous_les_masques_avec_raison.csv.
        recadrages (list[dict]): lignes de recadrages_orientes.csv.
        dossier_images (str): dossier des recadrages.

    Returns:
        tuple: (figure prête pour article(), nombre de masques, nombre notés, taille du top, rang du dernier du top).
    """
    notes = [l for l in scores if l["video"] == video and l["piste"] == piste]
    assert notes, f"STOP : aucun masque noté pour {video} piste {piste}"
    colonnes_z = [c for c in notes[0] if c.startswith("z_")]
    assert sorted(colonnes_z) == sorted(CRITERES), f"STOP : critères inattendus {colonnes_z}"
    vus = {l["image"] for l in notes}
    toutes = [l for l in masques if l["video"] == video and l["piste"] == piste]
    assert toutes, f"STOP : aucun masque de {video} piste {piste} dans le fichier des masques"
    ecartes = [float(l["temps_s"]) for l in toutes if l["image"] not in vus]
    top = [l for l in notes if l["dans_le_top"] == "oui"]
    hors = [l for l in notes if l["dans_le_top"] != "oui"]
    s = lambda lignes: np.array([float(l["score"]) for l in lignes])
    t = lambda lignes: np.array([float(l["temps_s"]) for l in lignes])
    # contrôles : le score est la somme des z, et le top contient les meilleurs scores
    somme = np.array([sum(float(l[c]) for c in colonnes_z) for l in notes])
    assert np.abs(somme - s(notes)).max() < 0.001, "STOP : le score n'est pas la somme des quatre z"
    assert s(top).min() >= s(hors).max(), "STOP : une image hors du top est mieux notée qu'une image du top"
    seuil = s(top).min()

    fig = plt.figure(figsize=(16 / 2.54, 5.9))  # largeur d'article : pas de mise à l'échelle
    # positions fixes (gauche, bas, largeur, hauteur, en part de la figure) : article() ne déplace pas ces graphes
    ax = fig.add_axes([0.10, 0.52, 0.64, 0.38])
    marques = fig.add_axes([0.10, 0.455, 0.64, 0.045], sharex=ax)
    hx = fig.add_axes([0.80, 0.52, 0.18, 0.38], sharey=ax)
    ax.plot(t(hors), s(hors), ".", markersize=4, color=ORANGE, label="image notée hors du top")
    ax.plot(t(top), s(top), ".", markersize=4, color=BLEU, label="image du top 10 %")
    ax.axhline(seuil, color=BLEU, ls="--", lw=1, label="plus petit score du top")
    ax.plot([], [], "|", color=GRIS, label="masque écarté avant le score")
    limites = np.arange(np.floor(s(notes).min()), np.ceil(s(notes).max()) + 0.5, 0.5)
    hx.hist([s(hors), s(top)], bins=limites, stacked=True, color=[ORANGE, BLEU], orientation="horizontal")
    hx.axhline(seuil, color=BLEU, ls="--", lw=1)
    marques.plot(ecartes, [0] * len(ecartes), "|", color=GRIS, markersize=7)
    ax.set_xlim(-2, max(list(t(notes)) + ecartes) + 2)
    ax.set_ylabel("score")
    ax.tick_params(labelbottom=False)
    hx.tick_params(labelleft=False)
    hx.set_xlabel("nombre d'images")
    marques.set_xlabel("temps dans la vidéo (s)")
    marques.set_yticks([])
    marques.set_ylabel("écartés", rotation=0, ha="right", va="center")
    for a in (ax, hx):
        a.spines[["top", "right"]].set_visible(False)
    for a in (marques,):
        a.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, markerscale=2)

    ordre = sorted(top, key=lambda l: int(l["rang"]))
    cases = [fig.add_axes([0.02, 0.09, 0.46, 0.2]), fig.add_axes([0.52, 0.09, 0.46, 0.2])]
    for k, (nom, l) in enumerate((("Mieux notée", ordre[0]), ("Dernière du top", ordre[-1]))):
        lignes = [x for x in recadrages if (x["video"], x["piste"], x["image"]) == (video, piste, l["image"])]
        assert len(lignes) == 1, f"STOP : {video} piste {piste} image {l['image']} : {len(lignes)} recadrage(s)"
        case = cases[k]
        case.set_anchor("N")  # l'image touche son titre
        case.imshow(plt.imread(os.path.join(dossier_images, lignes[0]["fichier_recadrage"])))
        case.axis("off")
        case.set_title(f"{nom} (rang {l['rang']}) · {fr(float(l['temps_s']), '%.1f')} s · score "
                       f"{fr(float(l['score']), '%+.2f')}")
    return fig, len(notes) + len(ecartes), len(notes), len(top), int(ordre[-1]["rang"])


def main():
    """Lit les fichiers de la vidéo, dessine la figure de la piste et l'écrit à côté du programme.

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", default="20251110_DJI_0495")
    ap.add_argument("--piste", default="1")
    ap.add_argument("--racine", default=BASE, help="dossier indonesia/ (essais : dossier fictif)")
    a = ap.parse_args()
    sel = dossier_selection(a.video, a.racine)
    recadrages = os.path.join(sel, a.video + "_recadrages")
    scores = lire(os.path.join(sel, a.video + "_score", a.video + "_scores_simples.csv"))
    masques = lire(os.path.join(sel, a.video + "_seuils", a.video + "_tous_les_masques_avec_raison.csv"))
    recad = lire(os.path.join(recadrages, a.video + "_recadrages_orientes.csv"))
    fig, n, notes, top, dernier = figure(a.video, a.piste, scores, masques, recad, recadrages)
    fig._legende = (
        "Score des images au fil de la vidéo",
        f"{a.video} p{a.piste} : {n} masques, dont {notes} notés et {n - notes} écartés avant le score ; {top} dans le "
        f"top 10 % (au moins 40 images). Chaque point est une image. Le score additionne quatre critères ; chacun compare "
        f"l'image aux autres images de la piste (écart à la moyenne, en écarts-types, plafonné à 3) : "
        + " ; ".join(CRITERES.values()) + ".\n"
        "En bas : l'image la mieux notée et la dernière image du top 10 %.")
    fig._legende_en_haut = True
    sortie = os.path.join(FIGURES, f"{a.video}_piste{a.piste}_score_top10.png")
    article(fig, sortie)
    print(f"écrit : {sortie} ; {n} masques, {notes} notés, {top} dans le top, rang du dernier du top {dernier}")


if __name__ == "__main__":
    main()
