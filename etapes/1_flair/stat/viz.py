#!/usr/bin/env python3
"""Rôle   : dessine la figure d'une piste : score dans le temps, meilleure image, dernière du top.
Entrée : les scores, les recadrages et, en option, les masques avec leur raison.
Sortie : une image par piste.
Usage  : python viz.py --score CSV --recadrages CSV --video <date>_<nom> --sortie DOSSIER [--masques CSV] [--piste N]
"""
import argparse, csv, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLEU, ROUGE, GRIS = "#4b6ef5", "#e1616e", "#d4d4da"      # top, hors top, écarté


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
        forme (str): format, ex. "%.2f".

    Returns:
        str: ex. fr(2.11, "%.2f") -> "2,11".
    """
    return (forme % x).replace(".", ",")


def figure(video, piste, score, masques, recadrages, dossier_images):
    """Dessine la figure de contrôle d'une piste, pour voir où se trouve le top dans le temps.

    Args:
        video (str): nom de la vidéo.
        piste (int): numéro de la piste.
        score (list[dict]): lignes de scores_simples.csv (score, rang, dans_le_top).
        masques (list[dict]): lignes des masques après seuils, pour montrer en gris ceux qui n'ont pas été notés.
        recadrages (list[dict]): lignes de recadrages_orientes.csv (fichiers des images).
        dossier_images (str): dossier des recadrages.

    Returns:
        tuple: (figure matplotlib : score de chaque masque dans le temps, histogramme, masques de rang 1 et du dernier
            du top ; (rang du premier, rang du dernier du top)) ; STOP si la piste n'a aucun masque noté.
    """
    notes = [l for l in score if l["video"] == video and l["piste"] == str(piste)]
    if not notes:
        sys.exit(f"STOP : aucun masque noté pour {video} piste {piste}")
    vus = {l["image"] for l in notes}
    ecartes = [float(l["temps_s"]) for l in masques if l["video"] == video and l["piste"] == str(piste) and l["image"] not in vus]
    top = [l for l in notes if l["dans_le_top"] == "oui"]
    hors = [l for l in notes if l["dans_le_top"] != "oui"]
    s = lambda lignes: [float(l["score"]) for l in lignes]
    t = lambda lignes: [float(l["temps_s"]) for l in lignes]
    bas = min(s(notes)) - 1.5
    seuil = min(s(top))                                   # plus petit score gardé dans la piste

    fig = plt.figure(figsize=(13.33, 7.0), layout="constrained")
    grille = fig.add_gridspec(2, 4, height_ratios=[1.15, 1], width_ratios=[2, 1, 2, 1])
    ax, hx = fig.add_subplot(grille[0, :3]), fig.add_subplot(grille[0, 3])
    ax.plot(ecartes, [bas] * len(ecartes), "|", color=GRIS, markersize=6)
    ax.axhline(bas + 0.75, color="#8a8a94", lw=0.6)       # sous ce trait : masques sans score
    ax.plot(t(hors), s(hors), ".", color=ROUGE, markersize=4)
    ax.plot(t(top), s(top), ".", color=BLEU, markersize=4)
    hx.hist([s(hors), s(top)], bins=30, stacked=True, color=[ROUGE, BLEU], orientation="horizontal")
    for a in (ax, hx):
        a.axhline(seuil, color=BLEU, ls="--", lw=1)
    ax.set_title(f"{video} · piste {piste} : {len(notes) + len(ecartes)} masques ; {len(top)} dans le top sur "
                 f"{len(notes)} notés "
                 f"({100 * len(top) / len(notes):.0f} %)", fontsize=9)
    ax.set_xlim(-2, max(t(notes) + ecartes) + 2)
    ax.set_xlabel("temps dans la vidéo (s) ; sous le trait gris : masques écartés, sans score")
    ax.set_ylabel("score (somme des 4 z)")
    hx.set_ylim(ax.get_ylim())
    hx.set_xlabel("nombre de masques")
    for a in (ax, hx):                                    # pas d'échelle de score sous le trait gris
        a.set_yticks([y for y in a.get_yticks() if bas + 0.75 < y <= a.get_ylim()[1]])
        a.spines["left"].set_bounds(bas + 0.75, a.get_ylim()[1])

    ordre = sorted(top, key=lambda l: int(l["rang"]))
    for bloc, nom, l in ((grille[1, :2], "Top 1", ordre[0]), (grille[1, 2:], "Dernier du top 10 %", ordre[-1])):
        lignes = [x for x in recadrages if (x["video"], x["piste"], x["image"]) == (video, str(piste), l["image"])]
        if len(lignes) != 1:
            sys.exit(f"STOP : {video} piste {piste} image {l['image']} : {len(lignes)} recadrage(s)")
        a = fig.add_subplot(bloc)
        a.imshow(plt.imread(os.path.join(dossier_images, lignes[0]["fichier_recadrage"])))
        a.axis("off")
        a.set_title(f"{nom} (rang {l['rang']}) · {fr(float(l['temps_s']), '%.1f')} s · score "
                    f"{fr(float(l['score']), '%+.2f')}", fontsize=11)

    traits = [plt.Line2D([], [], color=ROUGE, lw=5, label="noté, hors du top"),
              plt.Line2D([], [], color=BLEU, lw=5, label="top (10 % de la piste, au moins 40 images)"),
              plt.Line2D([], [], color=GRIS, lw=5, label="écarté : seuils absolus"),
              plt.Line2D([], [], color=BLEU, lw=1, ls="--",
                         label="pointillés bleus : seuil du top 10 % = plus petit score gardé dans la piste")]
    fig.legend(handles=traits, loc="outside lower center", ncol=3, frameon=False)
    return fig, (int(ordre[0]["rang"]), int(ordre[-1]["rang"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--score", required=True)
    ap.add_argument("--recadrages", required=True)
    ap.add_argument("--masques")
    ap.add_argument("--video", required=True)
    ap.add_argument("--piste")
    ap.add_argument("--sortie", required=True)
    a = ap.parse_args()
    if os.path.exists(a.sortie):
        sys.exit(f"STOP : {a.sortie} existe déjà (rien n'est écrasé).")
    score, recad = lire(a.score), lire(a.recadrages)
    masques = lire(a.masques) if a.masques else []
    pistes = [a.piste] if a.piste else sorted({l["piste"] for l in score if l["video"] == a.video and l["dans_le_top"] == "oui"},
                                              key=int)
    if not pistes:
        sys.exit(f"STOP : aucune piste avec un top pour {a.video}")
    os.makedirs(a.sortie)
    for p in pistes:
        fig, _ = figure(a.video, p, score, masques, recad, os.path.dirname(os.path.abspath(a.recadrages)))
        fig.savefig(os.path.join(a.sortie, f"{a.video}_piste{p}.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("écrit :", os.path.join(a.sortie, f"{a.video}_piste{p}.png"))
