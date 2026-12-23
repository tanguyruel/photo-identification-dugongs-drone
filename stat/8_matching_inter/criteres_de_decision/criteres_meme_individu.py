"""Rôle   : cherche sur quels nombres (un top, la moyenne entre pistes, les deux) décider « même individu : oui, non, doute ».
Entrée : les paires entre TOUTES les images du top 10 % de chaque piste (divers/SIFT_toutes_images) et les identités
         (score_par_piste_de_reference.csv) et la table des noms de vidéos (correspondance_noms_v2.csv), lues seulement. Aucun point SIFT n'est recalculé.
Sortie : criteres.csv (un critère par ligne), cas.csv (une valeur par piste), a_verifier.csv, criteres_meme_individu.png/.pdf.
Usage  : python criteres_meme_individu.py

Règle fixée avant la mesure :
- cas « même individu » : piste dont le dugong a une autre piste ; valeur = meilleure valeur avec une piste du même dugong.
- cas « individu différent » (= nouvel individu) : toute piste d'identité connue, ses propres pistes retirées ;
  valeur = meilleure valeur avec un autre dugong connu.
- oui : valeur > toutes les valeurs « différent » et >= la plus petite valeur « même » ; non : valeur < toutes les valeurs
  « même » et <= la plus grande « différent » ; doute : le reste. Aucune erreur sur ces données, par construction.
- règle « top + moyenne » : oui si le top ET la moyenne disent oui, non si les deux disent non, doute sinon.
- la règle de l'observateur est une des trois « top + moyenne » ; les critères seuls servent de comparaison.
- la meilleure règle fait le moins d'erreurs au contrôle, puis tranche le plus de cas, puis a le plus grand écart relatif.
- contrôle : seuils fixés sans un animal, puis appliqués à cet animal (à tour de rôle).
"""
import csv
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))   # stat/ : article.py, dossiers.py
from dossiers import DEPOT, RACINE, dossier_des_figures  # noqa: E402
FIGURES = dossier_des_figures(__file__)                   # où écrire : <RACINE>/stat/<étape>/<mesure>
sys.path.insert(0, ICI)
from article import article, francais  # noqa: E402

BASE = RACINE
APPARIEMENT = os.path.join(BASE, "divers", "SIFT_toutes_images", "apparier_entre_pistes")
IDENTITES = os.path.join(BASE, "resultats_tests", "5_matching", "inliers_par_piste_de_reference",
                         "score_par_piste_de_reference.csv")
CORRESPONDANCE = os.path.join(BASE, "divers", "correspondance_noms_videos", "correspondance_noms_v2.csv")


# seuils « oui » choisis après lecture des résultats, tracés sur la figure ; ils ne changent pas les calculs
SEUILS_RETENUS = {"top 1 (inliers de la meilleure paire)": 10, "moyenne de toutes les paires": 0.75}


def haut(v, k):
    """Rend les k plus grandes valeurs."""
    return np.sort(v)[::-1][:k]


# critères sur les paires d'images entre deux pistes : (nom, calcul sur le vecteur des inliers)
CRITERES = (("top 1 (inliers de la meilleure paire)", lambda v: float(v.max())),
            ("moyenne du top 5", lambda v: float(haut(v, 5).mean())),
            ("médiane du top 5", lambda v: float(np.median(haut(v, 5)))),
            ("moyenne du top 10", lambda v: float(haut(v, 10).mean())),
            ("médiane du top 10", lambda v: float(np.median(haut(v, 10)))),
            ("moyenne de toutes les paires", lambda v: float(v.mean())),
            ("médiane de toutes les paires", lambda v: float(np.median(v))),
            ("% de paires à 5 inliers ou plus", lambda v: float(100 * (v >= 5).mean())),
            ("% de paires à 8 inliers ou plus", lambda v: float(100 * (v >= 8).mean())))
# critères sur les k meilleures paires de la piste, toutes pistes confondues : combien tombent sur le même individu
ACCORDS = (("paires du top 5 de la piste sur cet individu", 5), ("paires du top 10 de la piste sur cet individu", 10))


def parts_du_top(inliers, individus, k):
    """Compte, parmi les k meilleures paires, celles de chaque individu ; les ex æquo à la k-ième place se partagent.

    Args:
        inliers (np.ndarray): inliers de chaque paire.
        individus (np.ndarray): individu de chaque paire.
        k (int): nombre de paires regardées.

    Returns:
        dict: {individu: nombre de paires (fractionnaire en cas d'égalité)}.
    """
    limite = np.sort(inliers)[::-1][min(k, len(inliers)) - 1]
    devant, egales = individus[inliers > limite], individus[inliers == limite]
    places = min(k, len(inliers)) - len(devant)
    return {i: float((devant == i).sum() + places * (egales == i).sum() / len(egales))
            for i in set(individus[inliers >= limite])}


assert parts_du_top(np.array([9, 5, 5, 5, 1]), np.array(["a", "a", "b", "b", "b"]), 3) == {"a": 1 + 2 / 3, "b": 4 / 3}


def decider(valeur, memes, differents):
    """Applique la règle oui / non / doute à une valeur.

    Args:
        valeur (float): valeur du critère pour le candidat.
        memes (list): valeurs « même individu » qui fixent les seuils.
        differents (list): valeurs « individu différent » qui fixent les seuils.

    Returns:
        str: "oui", "non" ou "doute".
    """
    if valeur > max(differents) and valeur >= min(memes):
        return "oui"
    if valeur < min(memes) and valeur <= max(differents):
        return "non"
    return "doute"


assert [decider(x, [11, 19], [4, 8]) for x in (12, 8, 9, 3)] == ["oui", "non", "doute", "non"]
assert [decider(x, [6, 19], [4, 8]) for x in (9, 7, 5)] == ["oui", "doute", "non"]


def nom_actuel(piste, noms):
    """Rend le nom actuel d'une piste comparée avant le renommage des vidéos.

    Args:
        piste (str): « <vidéo> p<numéro> ».
        noms (dict): {ancien nom de vidéo: identifiant actuel}.

    Returns:
        str: « <identifiant> p<numéro> » ; inchangé si la vidéo n'est pas dans la table.
    """
    video, numero = piste.rsplit(" ", 1)
    return "%s %s" % (noms.get(video, video), numero)


assert nom_actuel("DJI_0495 p1", {"DJI_0495": "20251110_DJI_0495"}) == "20251110_DJI_0495 p1"


def mesurer(pistes, animal, vol, paires, meme_vol_retire):
    """Calcule les valeurs de tous les critères pour chaque piste d'identité connue.

    Args:
        pistes (list): noms des pistes.
        animal (dict): {piste: dugong connu, ou None}.
        vol (set): couples (piste, piste) du même vol.
        paires (dict): {(piste, piste): vecteur des inliers des paires d'images}.
        meme_vol_retire (bool): vrai pour ignorer les pistes du même vol.

    Returns:
        tuple: (cas : {critère: [(piste, "même" ou "différent", valeur)]} ; candidats : {critère: [(piste, référence, valeur)]}
        avec les pistes non identifiées).
    """
    noms = [n for n, _ in CRITERES] + [n for n, _ in ACCORDS]
    cas, inconnues = {n: [] for n in noms}, {n: [] for n in noms}
    for q in (p for p in pistes if animal[p]):
        galerie = [r for r in pistes if r != q and (q, r) in paires and not (meme_vol_retire and (q, r) in vol)]
        memes = [r for r in galerie if animal[r] == animal[q]]
        autres = [r for r in galerie if animal[r] and animal[r] != animal[q]]
        for nom, calcul in CRITERES:
            if memes:
                cas[nom].append((q, "même", max(calcul(paires[q, r]) for r in memes)))
            cas[nom].append((q, "différent", max(calcul(paires[q, r]) for r in autres)))
            inconnues[nom] += [(q, r, calcul(paires[q, r])) for r in galerie if not animal[r]]
        for nom, k in ACCORDS:
            for sorte, gardees, cherches in (("même", galerie, {animal[q]}),
                                             ("différent", [r for r in galerie if animal[r] != animal[q]],
                                              {animal[r] for r in autres})):
                if sorte == "même" and not memes:
                    continue
                inliers = np.concatenate([paires[q, r] for r in gardees])
                individus = np.concatenate([np.full(len(paires[q, r]), animal[r] or r) for r in gardees])
                parts = parts_du_top(inliers, individus, k)
                cas[nom].append((q, sorte, max(parts.get(i, 0.0) for i in cherches)))
    return cas, inconnues


# les tops complétés par la moyenne entre pistes
COMBINAISONS = tuple((top, "moyenne de toutes les paires") for top in
                     ("top 1 (inliers de la meilleure paire)", "moyenne du top 5", "moyenne du top 10"))


def combiner(reponses):
    """Réunit les réponses de plusieurs critères : la réponse commune, sinon « doute ».

    Args:
        reponses (list): "oui", "non" ou "doute", une par critère.

    Returns:
        str: "oui", "non" ou "doute".
    """
    return reponses[0] if len(set(reponses)) == 1 else "doute"


assert [combiner(r) for r in (["oui", "oui"], ["non", "non"], ["oui", "non"], ["oui", "doute"])] == ["oui", "non", "doute", "doute"]


def seuils(cas, animal, sans=None):
    """Sépare les valeurs « même » et « différent » d'un critère.

    Args:
        cas (list): (piste, "même" ou "différent", valeur).
        animal (dict): {piste: dugong}.
        sans (str): dugong à écarter, ou None.

    Returns:
        tuple: (valeurs « même », valeurs « différent »).
    """
    return tuple([v for q, s, v in cas if s == sorte and animal[q] != sans] for sorte in ("même", "différent"))


def resumer(series, animal):
    """Seuils, cas tranchés et contrôle « sans cet animal » d'une règle.

    Args:
        series (list): les cas de chaque critère de la règle, dans le même ordre de pistes.
        animal (dict): {piste: dugong}.

    Returns:
        dict: les colonnes de criteres.csv.
    """
    ordre = [(q, s) for q, s, _ in series[0]]
    assert all([(q, s) for q, s, _ in cas] == ordre for cas in series)

    def repondre(i, sans=None):
        return combiner([decider(cas[i][2], *seuils(cas, animal, sans)) for cas in series])

    decisions = [(s, repondre(i)) for i, (_, s) in enumerate(ordre)]
    erreurs = doutes = testes = 0
    for i, (q, s) in enumerate(ordre):
        if all(all(seuils(cas, animal, animal[q])) for cas in series):
            r = repondre(i, animal[q])
            testes += 1
            doutes += r == "doute"
            erreurs += r == ("non" if s == "même" else "oui")
    bornes = [seuils(cas, animal) for cas in series]
    seul = bornes[0] if len(series) == 1 else None
    return {"meme_min": min(seul[0]) if seul else "", "meme_max": max(seul[0]) if seul else "",
            "different_min": min(seul[1]) if seul else "", "different_max": max(seul[1]) if seul else "",
            "oui_juste": decisions.count(("même", "oui")), "cas_meme": len(bornes[0][0]),
            "non_juste": decisions.count(("différent", "non")), "cas_different": len(bornes[0][1]),
            "doute": sum(d == "doute" for _, d in decisions),
            "ecart_relatif": round(min((min(m) - max(d)) / max(max(m), 1) for m, d in bornes), 3),
            "controle_erreurs": erreurs, "controle_doutes": doutes, "controle_cas": testes}


def dessiner(cas, animal):
    """Dessine un graphe par critère : une ligne « même individu », une ligne « individu différent ».

    Args:
        cas (dict): {critère: [(piste, "même" ou "différent", valeur)]}, sortie de mesurer().
        animal (dict): {piste: dugong connu, ou None}.

    Returns:
        Figure: la figure, prête pour article().
    """
    fig, axes = plt.subplots(len(cas), 1, figsize=(13, 2.6 * len(cas)), gridspec_kw={"hspace": 1.2})
    hasard = np.random.default_rng(1)
    for ax, nom in zip(axes, cas):
        effectifs = {}
        for y, sorte, couleur in ((1, "même", "#0072B2"), (0, "différent", "#D55E00")):
            v = np.array([x for _, s, x in cas[nom] if s == sorte])
            effectifs[sorte] = len(v)
            ax.plot(v, y + hasard.uniform(-0.22, 0.22, len(v)), "o", color=couleur, alpha=0.75)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["différent (n = %d)" % effectifs["différent"], "même (n = %d)" % effectifs["même"]])
        ax.set_ylim(-0.6, 1.6)
        seuil = SEUILS_RETENUS.get(nom)
        haut = max([x for _, _, x in cas[nom]] + [seuil or 0]) * 1.08 + 0.2
        ax.set_xlim(0, haut)
        if haut < 3:  # échelle courte (moyenne, %) : article() graduerait en 0,1 ou 0,01 et les nombres se toucheraient
            pas = next(p for p in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5) if haut / p <= 10)
            decimales = max(0, math.ceil(-math.log10(pas) - 1e-9))
            positions = np.arange(0, haut, pas)
            ax.set_xticks(positions, [francais(f"{p:.{decimales}f}") for p in positions])
        if seuil:
            ax.axvline(seuil, color="black", linestyle="--", linewidth=1)
            # dans le graphe, à gauche du trait : au-dessus, l'étiquette collait au nom d'axe du graphe précédent
            ax.text(seuil, 0.97, "seuil « oui » : " + ("%g" % seuil).replace(".", ",") + " ",
                    transform=ax.get_xaxis_transform(), ha="right", va="top")
        ax.set_ylabel("cas")
        ax.set_xlabel(nom)
    dugongs = len({animal[q] for q, s, _ in cas[next(iter(cas))] if s == "même"})
    fig._legende = (
        "Quel critère sépare le même individu d'un individu différent",
        "Chaque point est une piste d'identité connue (toutes les vidéos) ; n = nombre de pistes par ligne. Bleu : sa meilleure "
        "valeur avec une autre piste du même dugong. Orange : sa meilleure valeur avec un autre dugong connu, comme si elle "
        "était un nouvel individu. La hauteur dans la ligne est tirée au hasard pour voir les points superposés.\n"
        "Un critère est utile quand les points bleus sont tous à droite des points orange.\n"
        "Traits en tirets : seuils retenus pour répondre « oui », même individu. Il faut les deux : 10 inliers ou plus sur la "
        "meilleure paire et une moyenne de 0,75 ou plus.\n"
        "Limite : seulement %d dugongs ont plusieurs pistes ; les seuils ont été choisis après lecture de ces résultats, "
        "sans données indépendantes." % dugongs)
    fig._legende_en_haut = True
    return fig


def main():
    """Lit, mesure avec et sans les pistes du même vol, écrit les tableaux et la figure.

    Returns:
        None.
    """
    with open(os.path.join(APPARIEMENT, "frames_par_piste.csv"), encoding="utf-8-sig", newline="") as f:
        piste_de = {int(l["indice_global"]): l["piste"] for l in csv.DictReader(f)}
    with open(CORRESPONDANCE, encoding="utf-8-sig", newline="") as f:
        table = list(csv.DictReader(f))
    noms = {l["ancien_nom_video"]: l["identifiant"] for l in table}
    renommage = {p: nom_actuel(p, noms) for p in set(piste_de.values())}
    if len(noms) != len(table) or len(set(renommage.values())) != len(renommage):
        sys.exit("STOP : la table des noms confondrait deux vidéos ou deux pistes")
    piste_de = {image: renommage[piste] for image, piste in piste_de.items()}
    pistes = sorted(set(piste_de.values()))
    animal, vol = {p: None for p in pistes}, set()
    with open(IDENTITES, encoding="utf-8-sig", newline="") as f:
        for l in csv.DictReader(f):
            # « 0972_p1 » : distinct des autres pistes de la même vidéo seulement, donc non identifié ici
            if l["animal_query"] != "inconnu" and not re.fullmatch(r"\d{4}_p\d+", l["animal_query"]):
                if l["piste_query"] not in animal:
                    sys.exit("STOP : la piste %s a une identité mais pas d'images comparées" % l["piste_query"])
                animal[l["piste_query"]] = l["animal_query"]
            if l["meme_vol"] == "1":
                vol.add((l["piste_query"], l["piste_de_reference"]))
    connues = [p for p in pistes if animal[p]]

    z = np.load(os.path.join(APPARIEMENT, "paires_interpistes.npz"))
    inliers = np.maximum(z["inliers_i_vers_j"], z["inliers_j_vers_i"]).astype(int)
    code = np.full(max(piste_de) + 1, -1)
    for image, piste in piste_de.items():
        code[image] = pistes.index(piste)
    a, b = code[z["indice_i"]], code[z["indice_j"]]
    paires = {}
    # seules les paires des pistes d'identité connue sont rangées : ce sont les seules jugées
    for q in connues:
        k = pistes.index(q)
        autre = np.where(a == k, b, np.where(b == k, a, -1))
        garde = (autre >= 0) & (autre != k)
        ordre = np.argsort(autre[garde], kind="stable")
        autres, debuts = np.unique(autre[garde][ordre], return_index=True)
        for r, valeurs in zip(autres, np.split(inliers[garde][ordre], debuts[1:])):
            paires[q, pistes[r]] = valeurs
    print("%d pistes, %d d'identité connue (%d dugongs), %d images, %d paires d'images" %
          (len(pistes), len(connues), len({animal[p] for p in connues}), len(piste_de), len(inliers)), flush=True)

    lignes, tous_les_cas, mesures = [], [], {}
    for condition, retire in (("toutes les vidéos", False), ("sans le même vol", True)):
        cas, inconnues = mesurer(pistes, animal, vol, paires, retire)
        mesures[condition] = (cas, inconnues)
        for regle in [(n,) for n in cas] + list(COMBINAISONS):
            lignes.append({"condition": condition, "critere": " + ".join(regle), **resumer([cas[n] for n in regle], animal)})
        for nom in cas:
            tous_les_cas += [(condition, nom, q, animal[q], s, round(v, 2)) for q, s, v in cas[nom]]

    def rang(l):
        return (-l["controle_erreurs"], l["oui_juste"] + l["non_juste"], l["ecart_relatif"])

    meilleur = max((l for l in lignes if l["condition"] == "toutes les vidéos" and " + " in l["critere"]), key=rang)["critere"]
    # pistes non identifiées que la meilleure règle dit « même individu » : à regarder à l'œil
    cas, inconnues = mesures["toutes les vidéos"]
    regle = meilleur.split(" + ")
    a_verifier = []
    for candidat in zip(*(inconnues[n] for n in regle)):
        if combiner([decider(v, *seuils(cas[n], animal)) for n, (_, _, v) in zip(regle, candidat)]) == "oui":
            q, r, _ = candidat[0]
            a_verifier.append((q, animal[q], r) + tuple(round(v, 2) for _, _, v in candidat))
    for nom_fichier, entete, valeurs in (
            ("criteres.csv", list(lignes[0]), [list(l.values()) for l in lignes]),
            ("cas.csv", ["condition", "critere", "piste", "dugong", "cas", "valeur"], tous_les_cas),
            ("a_verifier.csv", ["piste", "dugong", "piste_non_identifiee"] + regle, a_verifier)):
        with open(os.path.join(FIGURES, nom_fichier), "w", encoding="utf-8-sig", newline="") as f:
            ecrire = csv.writer(f)
            ecrire.writerow(entete)
            ecrire.writerows(valeurs)
    for l in lignes:
        bornes = "même %g à %g | différent %g à %g" % (l["meme_min"], l["meme_max"], l["different_min"],
                                                      l["different_max"]) if l["meme_min"] != "" else "les deux doivent dire pareil"
        print("%-17s | %-70s | %s | oui %d/%d, non %d/%d, doute %d | contrôle : %d erreurs, %d doutes sur %d"
              % (l["condition"], l["critere"], bornes, l["oui_juste"], l["cas_meme"], l["non_juste"], l["cas_different"],
                 l["doute"], l["controle_erreurs"], l["controle_doutes"], l["controle_cas"]))
    print("meilleure règle (choix fixé avant) : " + meilleur)

    article(dessiner(mesures["toutes les vidéos"][0], animal), os.path.join(FIGURES, "criteres_meme_individu.png"))
    print("écrit : criteres.csv, cas.csv, a_verifier.csv (%d lignes), criteres_meme_individu.png" % len(a_verifier))


if __name__ == "__main__":
    main()
