"""Rôle   : montre la réponse de la grille « même individu » pour une piste : sa meilleure paire d'images, et sa place
         face à chacune des autres pistes. Une page par piste « oui », s'il y en a plusieurs.
Entrée : les paires d'images déjà comparées (divers/SIFT_toutes_images), les identités, la table des noms de vidéos ;
         les deux recadrages et leurs masques (photo_id). Tout est lu seulement.
Sortie : decision_<piste>.png et .pdf (puis _oui2, _oui3...), à côté du programme. Rien d'autre n'est écrit.
Usage  : python decision_pour_une_piste.py ["20251110_DJI_0495 p1"]
         python decision_pour_une_piste.py liste   affiche les pistes qui ont plusieurs « oui » ; n'écrit rien.
         python decision_pour_une_piste.py lancement <dossier>   une fiche par piste à vérifier d'un lancement du
         matching (pistes d'autres vidéos seulement) ; écrit <dossier>/fiches/ : les fiches, fiches_oui_doute.pdf,
         decisions.txt. Se lance depuis le dossier de travail photoID.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
sys.path.insert(0, ICI)
from article import LARGEUR_CM, article  # noqa: E402
from criteres_meme_individu import APPARIEMENT, BASE, CORRESPONDANCE, IDENTITES, nom_actuel  # noqa: E402
sys.path.insert(0, os.path.join(DEPOT, "etapes", "4_matching"))
from regle_meme_individu import NON, OUI, repondre  # noqa: E402  (la règle, à un seul endroit)

PISTE = "20251110_DJI_0495 p1"
# points : (sorte, couleur, forme, nom)
SORTES = (("même", "#0072B2", "o", "même individu, connu ou suggéré"), ("différent", "#000000", "D", "piste d'un autre dugong connu"),
          ("inconnu", "#777777", "o", "piste non identifiée"))
# réponse : (couleur de la zone, couleur du texte)
ZONES = {"oui": ("#BFE3C6", "#1B6B2F"), "doute": ("#FFE59A", "#8A6100"), "non": ("#F5C1B8", "#9B1C0C")}


def mesurer(q, piste_de, I, J, inliers):
    """Mesure la piste q contre chacune des autres.

    Args:
        q (str): la piste regardée.
        piste_de (dict): {indice d'image: piste}.
        I, J (np.ndarray): les deux images de chaque paire.
        inliers (np.ndarray): inliers de chaque paire, meilleur des deux sens.

    Returns:
        dict: {autre piste: (meilleure paire, moyenne, image de q, image de l'autre)}.
    """
    noms = sorted(set(piste_de.values()))
    code = np.full(max(piste_de) + 1, -1)
    for image, piste in piste_de.items():
        code[image] = noms.index(piste)
    k = noms.index(q)
    lignes = np.nonzero((code[I] == k) | (code[J] == k))[0]
    autre = np.where(code[I[lignes]] == k, code[J[lignes]], code[I[lignes]])
    mesures = {}
    for n in np.unique(autre[autre != k]):
        l = lignes[autre == n]
        best = l[np.argmax(inliers[l])]
        ici, la = (I[best], J[best]) if code[I[best]] == k else (J[best], I[best])
        mesures[noms[n]] = (int(inliers[best]), float(inliers[l].mean()), int(ici), int(la))
    return mesures


assert mesurer("a", {0: "a", 1: "b", 2: "b", 3: "c"}, np.array([0, 0, 3]), np.array([1, 2, 0]), np.array([3, 9, 5])) == {
    "b": (9, 6.0, 0, 2), "c": (5, 5.0, 0, 3)}


def retenir(mesures):
    """Choisit la piste candidate qui décide de la réponse : d'abord les « oui », puis les « doute », puis les « non ».

    Args:
        mesures (dict): {piste: (meilleure paire, moyenne, ...)}.

    Returns:
        tuple: (piste, réponse).
    """
    rang = {"oui": 2, "doute": 1, "non": 0}
    piste = max(mesures, key=lambda r: (rang[repondre(*mesures[r][:2])], mesures[r][0], mesures[r][1]))
    return piste, repondre(*mesures[piste][:2])


def a_montrer(mesures):
    """Liste les pistes à montrer : toutes les « oui », de la plus forte à la plus faible, sinon la seule qui décide.

    Args:
        mesures (dict): {piste: (meilleure paire, moyenne, ...)}.

    Returns:
        list: les pistes, une par page.
    """
    oui = sorted((r for r in mesures if repondre(*mesures[r][:2]) == "oui"), key=lambda r: mesures[r][:2], reverse=True)
    return oui or [retenir(mesures)[0]]


assert a_montrer({"a": (12, 0.9), "b": (20, 1.5), "c": (30, 0.5)}) == ["b", "a"]
assert a_montrer({"c": (30, 0.5), "d": (3, 0.1)}) == ["c"]


def a_verifier(q, mesures, animal):
    """Comme a_montrer, sans les couples dont les deux pistes sont déjà identifiées : il n'y a rien à y vérifier.

    Args:
        q (str): la piste regardée.
        mesures (dict): {piste: (meilleure paire, moyenne, ...)}.
        animal (dict): {piste: dugong connu}.

    Returns:
        list: les pistes, une par fiche.
    """
    return a_montrer({r: m for r, m in mesures.items() if not (q in animal and r in animal)})


assert a_verifier("a", {"s": (30, 2.0), "r": (9, 0.5)}, {"a": "d1", "s": "d1"}) == ["r"]


def fichiers(piste, image):
    """Trouve le recadrage et le masque d'une image comparée, même si la sélection actuelle ne la retient plus.

    Args:
        piste (str): « <identifiant> p<numéro> ».
        image (int): numéro de l'image dans la vidéo.

    Returns:
        list: [fichier du recadrage, fichier du masque].
    """
    video, numero = piste.rsplit(" p", 1)
    trouves = []
    for sorte, extension in (("recadrages", "png"), ("masques", "npy")):
        motif = os.path.join(BASE, "photo_id", "*", video, video + "_2_frame_selection", video + "_recadrages", video,
                             video + "_" + sorte, "%s_p%s_%05d.%s" % (video, numero, image, extension))
        liste = glob.glob(motif)
        if len(liste) != 1:
            sys.exit("STOP : fichier introuvable ou en double : " + motif)
        trouves.append(liste[0])
    return trouves


def sorte_de(identite_q, identite, reponse):
    """Range une autre piste : bleue si elle désigne ou semble désigner le même individu.

    Args:
        identite_q (str): dugong connu de la piste regardée, ou None.
        identite (str): dugong connu de l'autre piste, ou None.
        reponse (str): réponse de la grille pour l'autre piste.

    Returns:
        str: "même", "différent" (autre dugong connu) ou "inconnu".
    """
    if identite and identite == identite_q or reponse == "oui" and not (identite and identite_q):
        return "même"
    return "différent" if identite else "inconnu"


assert [sorte_de(*cas) for cas in (("d9", "d9", "doute"), (None, None, "oui"), (None, "d9", "oui"), ("d9", None, "oui"),
                                   ("d9", "d5", "oui"), (None, None, "doute"), (None, "d5", "non"))] == [
    "même", "même", "même", "même", "différent", "inconnu", "différent"]


def etager(hauteurs, pas, plafond):
    """Place des étiquettes à côté de leurs points sans qu'elles se touchent ni dépassent le haut du graphe.

    Args:
        hauteurs (list): hauteurs des points, du plus bas au plus haut.
        pas (float): hauteur d'une ligne de texte, dans l'unité de l'axe.
        plafond (float): haut du graphe.

    Returns:
        list: la hauteur de chaque étiquette.
    """
    places = []
    for h in hauteurs:
        places.append(max(h + 0.8 * pas, places[-1] + pas if places else h))
    for i in reversed(range(len(places))):
        places[i] = min(places[i], places[i + 1] - pas if i + 1 < len(places) else plafond)
    return places


assert np.allclose(etager([1, 1, 10], 1, 10), [1.8, 2.8, 10]) and np.allclose(etager([9.5, 10], 1, 10), [9, 10])


def dessiner(q, animal, mesures, vues, traits, numeros, sortie, montree=None, rang=""):
    """Écrit la page : les deux images reliées par leurs inliers, puis le graphe de décision.

    Args:
        q (str): la piste regardée.
        animal (dict): {piste: dugong connu}.
        mesures (dict): sortie de mesurer.
        vues (tuple): les deux recadrages en gris (piste q en haut, piste montrée en bas).
        traits (tuple): (points dans la vue du haut, points dans la vue du bas) des inliers.
        numeros (tuple): numéros des deux images dans leurs vidéos.
        sortie (str): chemin du .png.
        montree (str): la piste montrée sur l'image du bas ; par défaut celle qui décide.
        rang (str): place de la page quand il y en a plusieurs.

    Returns:
        None.
    """
    retenue = montree or retenir(mesures)[0]
    reponse = repondre(*mesures[retenue][:2])
    sortes = {p: sorte_de(animal.get(q), animal.get(p), repondre(*m[:2])) for p, m in mesures.items()}
    # les deux images l'une sous l'autre, chacune sur toute la largeur de la page
    (A, B), (src, dst) = vues, traits
    large, ecart = max(A.shape[1], B.shape[1]), max(8, A.shape[0] // 8)
    marges = [(large - v.shape[1]) // 2 for v in (A, B)]
    a, b = (np.pad(v, ((0, 0), (g, large - v.shape[1] - g)), constant_values=255) for v, g in zip((A, B), marges))
    planche = np.vstack([a, np.full((ecart, large), 255, A.dtype), b])
    images, graphe, vide = 10 * planche.shape[0] / large, 10.6, 3.0     # hauteurs en pouces
    fig = plt.figure(figsize=(13, (images + graphe + vide) / 0.77))
    grille = fig.add_gridspec(2, 1, height_ratios=(images, graphe), hspace=2 * vide / (images + graphe))

    ax = fig.add_subplot(grille[0])
    ax.imshow(planche, cmap="gray", vmin=0, vmax=255)
    for p, r in zip(src, dst):
        ax.plot([p[0] + marges[0], r[0] + marges[1]], [p[1], r[1] + A.shape[0] + ecart], color="#00c853",
                linewidth=0.9, marker="o", markersize=2.5)
    ax.set_axis_off()
    ax.set_title("Top 1 : la meilleure paire d'images entre les deux pistes%s\n"
                 "max : %d inliers sur cette paire ; nombre moyen d'inliers sur toutes les paires : %s\n"
                 "en haut : %s, image %d ; en bas : %s, image %d"
                 % (rang, mesures[retenue][0], ("%.2f" % mesures[retenue][1]).replace(".", ","), q, numeros[0], retenue,
                    numeros[1]))

    ax = fig.add_subplot(grille[1])
    # les axes suivent les données ; la zone « oui » reste visible même si aucune piste n'y arrive
    tops, moyennes = [m[0] for m in mesures.values()], [m[1] for m in mesures.values()]
    xmax = max(max(tops), OUI[0] + 1) + 0.6                              # marge : le point le plus à droite ne touche pas le cadre
    ymax = max(max(moyennes) * 1.05, OUI[1] * 1.15)
    ymin = max(0.0, min(moyennes) - 0.05 * (ymax - min(moyennes)))
    # trois zones de couleur pleine : tout est « doute », sauf les deux rectangles « oui » et « non »
    fonds = {}
    for zone, coin, largeur, hauteur in (("doute", (0, 0), xmax, ymax), ("oui", OUI, xmax - OUI[0], ymax - OUI[1]),
                                         ("non", (0, 0), *NON)):
        fonds[zone] = ax.add_patch(Rectangle(coin, largeur, hauteur, facecolor=ZONES[zone][0], linewidth=0, zorder=0))
    for zone, x, y in (("oui", OUI[0] + 0.9, OUI[1] + 0.25 * (ymax - OUI[1])), ("doute", NON[0] / 2, ymax * 0.9),
                       ("non", 1.2, NON[1] * 0.75)):
        ax.text(x, y, zone.upper(), color=ZONES[zone][1], fontweight="bold", ha="center", va="center")
    for x in (NON[0], OUI[0]):
        ax.axvline(x, color="black", linestyle="--", linewidth=0.8)
    for y in (NON[1], OUI[1]):
        ax.axhline(y, color="black", linestyle="--", linewidth=0.8)

    points = []
    for sorte, couleur, forme, nom in SORTES:
        pistes = [r for r in mesures if sortes[r] == sorte]
        if not pistes:
            continue
        if sorte == "différent" and not animal.get(q):
            nom = "piste d'un dugong connu"
        points += ax.plot([mesures[r][0] for r in pistes], [mesures[r][1] for r in pistes], forme, color=couleur,
                          label=nom, markersize=7, linestyle="none", clip_on=False, alpha=0.5 if sorte == "inconnu" else 1,
                          zorder={"inconnu": 3, "différent": 3.5, "même": 4}[sorte])  # les pistes inconnues, nombreuses, passent dessous et en transparence
    points += ax.plot(*mesures[retenue][:2], "o", markersize=15, markerfacecolor="none", markeredgecolor="black",
                      markeredgewidth=1.5, linestyle="none", label="piste du top 1", zorder=4.5, clip_on=False)
    ax.set_xlim(0, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("max d'inliers : nombre d'inliers de la meilleure paire d'images (top 1) avec cette piste")
    ax.set_ylabel(r"$\bar{M}$ : nombre moyen d'inliers sur toutes les paires d'images")
    # à côté des points qui désignent ou semblent désigner le même individu, et de la piste montrée : leurs deux valeurs
    ligne = 13 / (graphe * LARGEUR_CM / 2.54 / 13 * 72) * (ymax - ymin)    # 13 points de la page finie
    marquees = sorted((r for r in mesures
                       if r == retenue or sortes[r] == "même" or repondre(*mesures[r][:2]) == "oui"),
                      key=lambda r: mesures[r][1])
    # les étiquettes placées à droite partagent une colonne : chaque trait part de son étiquette sans en prolonger un autre
    colonne = max((mesures[r][0] for r in marquees if mesures[r][0] < 0.55 * xmax), default=0) + 0.08 * xmax
    for r, y in zip(marquees, etager([mesures[r][1] for r in marquees], ligne, ymax)):
        top, moyenne = mesures[r][:2]
        sens = 1 if top < 0.55 * xmax else -1
        ax.annotate(r"$\bar{M}$ = %s ; max = %d" % (("%.2f" % moyenne).replace(".", ","), top), (top, moyenne),
                    xytext=(colonne if sens > 0 else top - 0.06 * xmax, y), ha="left" if sens > 0 else "right", va="center", zorder=5,
                    bbox={"boxstyle": "square,pad=0.15", "facecolor": "white", "linewidth": 0},
                    arrowprops={"arrowstyle": "-", "linewidth": 0.5, "shrinkA": 0, "shrinkB": 5,
                                "relpos": (0 if sens > 0 else 1, 0.5)}, annotation_clip=False)
    # les deux légendes sont posées par leur bas au-dessus du graphe : elles ne peuvent pas le recouvrir.
    # Des lignes vides égalisent leur hauteur, pour aligner les deux titres.
    vides = len(points) - 3
    ax.add_artist(ax.legend([fonds[z] for z in ("oui", "doute", "non")] + [Line2D([], [], linestyle="none")] * vides,
                            ["oui", "doute", "non"] + [""] * vides,
                            title="Couleur des zones : même individu ?",
                            loc="lower left", bbox_to_anchor=(0, 1.04), frameon=False))
    ax.legend(handles=points, title="Chaque point : une autre piste (%d pistes)" % len(mesures), loc="lower right",
              bbox_to_anchor=(1, 1.04), frameon=False)
    ax.annotate("Suggestion, même individu : %s" % reponse.upper(), (0.5, 0), xycoords="axes fraction",
                xytext=(0, -42), textcoords="offset points", ha="center", va="top", color=ZONES[reponse][1])

    virgule = lambda v: ("%g" % v).replace(".", ",")
    fig._legende = ("Piste %s : même individu qu'une autre piste ?" % q,
                    "Chaque point est une autre piste, comparée à la piste %s. Abscisse : max d'inliers, le nombre d'inliers de la meilleure paire d'images (top 1). "
                    "Ordonnée : nombre moyen d'inliers sur toutes les paires d'images.\n"
                    "Oui : au moins %d inliers sur la meilleure paire et un nombre moyen d'inliers d'au moins %s.\n"
                    "Non : au plus %d et %s. Doute : le reste.\n"
                    "Limite : les seuils sont réglés sur les données jugées, sans validation indépendante ; peu de dugongs ont "
                    "plusieurs pistes. La page aide, l'observateur décide."
                    % (q, OUI[0], virgule(OUI[1]), NON[0], virgule(NON[1])))
    fig._legende_en_haut = True
    article(fig, sortie)


def lire(chemin):
    """Lit un CSV.

    Args:
        chemin (str): fichier CSV avec en-têtes.

    Returns:
        list: une ligne par dictionnaire.
    """
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    """Lit les mesures de la piste, redessine ses meilleures paires avec le SIFT de la chaîne et écrit les pages.

    Returns:
        None.
    """
    if sys.argv[1:2] == ["lancement"]:
        if len(sys.argv) != 3:
            sys.exit("Usage : python decision_pour_une_piste.py lancement <dossier du lancement>")
        return fiches_du_lancement(sys.argv[2])
    q = sys.argv[1] if len(sys.argv) > 1 else PISTE
    noms = {l["ancien_nom_video"]: l["identifiant"] for l in lire(CORRESPONDANCE)}
    compares = {int(l["indice_global"]): (nom_actuel(l["piste"], noms), int(float(l["image"])))
                for l in lire(os.path.join(APPARIEMENT, "frames_par_piste.csv"))}
    animal = {l["piste_query"]: l["animal_query"] for l in lire(IDENTITES)
              if l["animal_query"] != "inconnu" and not re.fullmatch(r"\d{4}_p\d+", l["animal_query"])}
    z = np.load(os.path.join(APPARIEMENT, "paires_interpistes.npz"))
    piste_de = {g: p for g, (p, _) in compares.items()}
    I, J = z["indice_i"].astype(int), z["indice_j"].astype(int)
    valeurs = np.maximum(z["inliers_i_vers_j"], z["inliers_j_vers_i"]).astype(int)
    if q == "liste":
        for piste in sorted(set(piste_de.values())):
            oui = sorted(r for r, m in mesurer(piste, piste_de, I, J, valeurs).items() if repondre(*m[:2]) == "oui")
            if len(oui) > 1:
                print("%s : %d pistes en « oui » : %s" % (piste, len(oui), " ; ".join(oui)), flush=True)
        return
    import apparier_entre_pistes as AP
    with open(os.path.join(APPARIEMENT, "parametres.json"), encoding="utf-8") as f:
        AP.ST.REGLAGES.update(json.load(f)["reglages_sift"])   # les réglages de la comparaison
    ecrire_les_fiches_d_une_piste(q, mesurer(q, piste_de, I, J, valeurs), compares, animal, fichiers, FIGURES)


def ecrire_les_fiches_d_une_piste(q, mesures, compares, animal, fichiers_de, dossier, montrees=None):
    """Redessine avec le SIFT de la chaîne les meilleures paires d'une piste et écrit ses fiches.

    Args:
        q (str): la piste regardée.
        mesures (dict): sortie de mesurer.
        compares (dict): {indice d'image: (piste, numéro d'image)}.
        animal (dict): {piste: dugong connu}.
        fichiers_de (callable): (piste, numéro d'image) -> recadrage et masque.
        dossier (str): où écrire les fiches.
        montrees (list | None): les pistes à montrer ; par défaut a_montrer(mesures).

    Returns:
        list: les .png écrits, un par piste montrée. Le programme s'arrête si une paire redessinée n'a pas les inliers
        du tableau.
    """
    import apparier_entre_pistes as AP
    ST = AP.ST
    montrees = montrees or a_montrer(mesures)
    apparieur = cv2_apparieur()
    ecrits = []
    for n, montree in enumerate(montrees, 1):
        top, moyenne, ici, la = mesures[montree]
        print("%s : %s avec %s (meilleure paire %d, moyenne %.2f)" % (q, repondre(top, moyenne), montree, top, moyenne),
              flush=True)
        ST.PTS, ST.DES, ST.LONG = [None] * 2, [None] * 2, [None] * 2
        vues, coins = [], []
        for g, image in enumerate((compares[ici], compares[la])):
            im, m = ST.pretraiter(*fichiers_de(*image))
            points, ST.DES[g] = ST.points_sift(im, m)
            ST.PTS[g] = np.float32([k.pt for k in points]).reshape(-1, 2)
            ys, xs = np.nonzero(m)
            ST.LONG[g] = int(max(np.ptp(xs) + 1, np.ptp(ys) + 1))
            x0, y0 = max(0, xs.min() - 12), max(0, ys.min() - 12)
            vues.append(im[y0:ys.max() + 13, x0:xs.max() + 13])
            coins.append(np.float32([x0, y0]))
        aller, retour = ST.sens_detail(0, 1, apparieur), ST.sens_detail(1, 0, apparieur)
        d = aller if aller["inliers"] >= retour["inliers"] else retour
        if d["inliers"] != top:
            sys.exit("STOP : la paire redessinée a %d inliers, le tableau en a %d" % (d["inliers"], top))
        gauche, droite = (d["src"], d["dst"]) if d is aller else (d["dst"], d["src"])
        sortie = os.path.join(dossier, "decision_%s%s.png" % (q.replace(" ", "_"), "_oui%d" % n if n > 1 else ""))
        rang = " (« oui » %d sur %d)" % (n, len(montrees)) if len(montrees) > 1 else ""
        dessiner(q, animal, mesures, tuple(vues), (gauche[d["ok"]] - coins[0], droite[d["ok"]] - coins[1]),
                 (compares[ici][1], compares[la][1]), sortie, montree, rang)
        print("écrit : " + sortie, flush=True)
        ecrits.append(sortie)
    return ecrits


def fiches_du_lancement(lancement):
    """Écrit les fiches des pistes à vérifier d'un lancement du matching, un PDF qui les réunit et decisions.txt.

    Une piste est à vérifier quand la règle répond « oui » ou « doute » avec une piste d'une autre vidéo et que l'une
    des deux n'est pas identifiée (planches_paires.lister_les_couples_a_verifier). Les « oui » viennent d'abord.

    Args:
        lancement (str): le dossier <sortie> donné à lancer_appariement.sh (avec TOUTES_LES_IMAGES=1).

    Returns:
        None. Le programme s'arrête si <lancement>/fiches existe ou s'il n'y a aucune piste à vérifier.
    """
    from PIL import Image
    import apparier_entre_pistes as AP
    import planches_paires as PP
    appariement = os.path.join(lancement, "apparier_entre_pistes")
    dossier = os.path.join(lancement, "fiches")
    if os.path.exists(dossier):
        sys.exit("REFUS : %s existe déjà (jamais écrasé)" % dossier)
    with open(os.path.join(appariement, "parametres.json"), encoding="utf-8") as f:
        par = json.load(f)
    AP.ST.REGLAGES.update(par["reglages_sift"])
    noms, top, moyenne = PP.lire_les_deux_tableaux(appariement)
    animaux = PP.animal_de_chaque_piste(PP.lire_identites(par["identites"]))
    couples = PP.lister_les_couples_a_verifier(noms, top, moyenne, animaux)
    pistes = list(dict.fromkeys(noms[k] for _, a, b in couples for k in (a, b)))
    if not pistes:
        sys.exit("STOP : aucun couple « oui » ou « doute » sans identité : pas de fiche")
    images = []
    for sc, rd in zip(par["scores_csv"], par["recadrages"]):
        images += PP.SA.rassembler_les_images(argparse.Namespace(scores_csv=sc, recadrages_dossier=rd))[0]
    fichiers_de = {(AP.nom_lisible_de_la_piste(im), im["image"]): (im["fichier"], im["masque"]) for im in images}
    compares = {int(l["indice_global"]): (l["piste"], int(float(l["image"])))
                for l in lire(os.path.join(appariement, "frames_par_piste.csv"))}
    piste_de = {g: p for g, (p, _) in compares.items()}
    z = np.load(os.path.join(appariement, "paires_interpistes.npz"))
    I, J = z["indice_i"].astype(int), z["indice_j"].astype(int)
    valeurs = np.maximum(z["inliers_i_vers_j"], z["inliers_j_vers_i"]).astype(int)
    animal = {p: a for p, a in animaux.items() if PP.est_identifie(a)}
    os.makedirs(dossier)
    pngs, decisions = [], []
    for rang, q in enumerate(pistes, 1):
        print("piste %d/%d : %s" % (rang, len(pistes), q), flush=True)
        video = q.rsplit(" p", 1)[0]
        mesures = {r: m for r, m in mesurer(q, piste_de, I, J, valeurs).items() if r.rsplit(" p", 1)[0] != video}
        montrees = a_verifier(q, mesures, animal)
        pngs += ecrire_les_fiches_d_une_piste(q, mesures, compares, animal, lambda *image: fichiers_de[image], dossier,
                                              montrees)
        for r in montrees:
            meilleure, moy = mesures[r][:2]
            decisions.append("%-5s | %s (%s) | avec %s (%s) | %d inliers | moyenne %s" % (
                repondre(meilleure, moy).upper(), q, animal.get(q, "inconnu"), r, animal.get(r, "inconnu"), meilleure,
                ("%.2f" % moy).replace(".", ",")))
    with open(os.path.join(dossier, "decisions.txt"), "w", encoding="utf-8") as f:
        f.write("Suggestion par piste, contre les pistes des autres vidéos. L'observateur décide.\n"
                "OUI : au moins %d inliers sur la meilleure paire et une moyenne d'au moins %s. NON : au plus %d et %s. "
                "DOUTE : le reste.\n\n" % (OUI[0], str(OUI[1]).replace(".", ","), NON[0], str(NON[1]).replace(".", ",")))
        f.write("\n".join(decisions) + "\n")
    pages = [Image.open(p).convert("RGB") for p in pngs]
    pdf = os.path.join(dossier, "fiches_oui_doute.pdf")
    pages[0].save(pdf, "PDF", save_all=True, append_images=pages[1:], resolution=250)
    print("écrit : %s (%d pistes, %d fiches) et decisions.txt" % (pdf, len(pistes), len(pages)), flush=True)


def cv2_apparieur():
    """Rend le comparateur de descripteurs de la chaîne.

    Returns:
        cv2.BFMatcher: distance L2.
    """
    import cv2
    return cv2.BFMatcher(cv2.NORM_L2)


if __name__ == "__main__":
    main()
