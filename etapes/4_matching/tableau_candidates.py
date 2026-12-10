"""Rôle   : met en tableau les meilleures candidates de chaque piste, classées par inliers.
Entrée : le top 20 de chaque piste et les identités.
Sortie : top5_interpistes_par_piste.csv, tableau_top5.txt et, avec --ranger, un tableau par vidéo.
Usage  : python tableau_candidates.py --top20 CSV --identites CSV --sortie D [--ranger D ...] | --test
"""
import argparse, csv, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "3_sift"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "config"))
import chemins
from fonctions_sift import lire_csv as lire, lire_identites   # lecteurs communs à SIFT et matching

# codes calculés par fonctions_sift.categorie, écrits en clair dans le tableau que lit l'opérateur
EN_CLAIR = {"B1": "même animal, même vol", "B2": "même animal, autre vol", "C": "autre animal, même vidéo",
            "D": "autre animal, autre vidéo", "inconnue": "animal non identifié"}


def garder_meilleures(lignes, n=3):
    """Garde les meilleures paires de chaque piste (une même piste partenaire peut revenir).

    Args:
        lignes (list[dict]): lignes du top par piste (piste, rang...).
        n (int): rang maximal gardé (défaut 3).

    Returns:
        dict: {piste: lignes de rang <= n, triées par rang}.
    """
    par = {}
    for l in lignes:
        if int(l["rang"]) <= n:
            par.setdefault(l["piste"], []).append(l)
    for k in par:
        par[k].sort(key=lambda l: int(l["rang"]))
    return par


def animaux(ids):
    """Associe chaque piste à son animal.

    Args:
        ids (list[dict]): lignes du fichier d'identités (video, piste, animal).

    Returns:
        dict: {« <vidéo> p<piste> »: animal}.
    """
    return {"%s p%s" % (l["video"], int(float(l["piste"]))): l["animal"] for l in ids}


def meme_animal(piste, lignes, an):
    """Compte combien de partenaires proposés sont bien le même animal.

    Args:
        piste (str): nom de la piste.
        lignes (list[dict]): ses partenaires.
        an (dict): sortie de animaux.

    Returns:
        str: « k/n (i inconnu) » ; "" si l'animal de la piste est inconnu.
    """
    a = an.get(piste, "inconnu")
    if a == "inconnu":
        return ""
    autres = [an.get(l["autre_piste"], "inconnu") for l in lignes]
    return "%d/%d (%d inconnu)" % (sum(x == a for x in autres), len(autres), sum(x == "inconnu" for x in autres))


COLONNES = ["piste", "rang", "autre_piste", "inliers", "categorie", "animal_piste", "animal_autre", "image", "autre_image"]


def construire(par, an):
    """Met le top de chaque piste en forme pour l'opérateur.

    Args:
        par (dict): sortie de garder_meilleures.
        an (dict): sortie de animaux.

    Returns:
        tuple: (lignes du CSV, lignes du fichier texte, une par piste).
    """
    csv_lignes, texte = [], []
    for piste in sorted(par):
        ls = par[piste]
        for l in ls:
            csv_lignes.append(dict(piste=piste, rang=l["rang"], autre_piste=l["autre_piste"], inliers=l["inliers"],
                                   categorie=EN_CLAIR.get(l["categorie"], l["categorie"]), animal_piste=an.get(piste, "inconnu"),
                                   animal_autre=an.get(l["autre_piste"], "inconnu"), image=l["image"],
                                   autre_image=l["autre_image"]))
        cases = " | ".join("%s (%s inl, %s)" % (l["autre_piste"], l["inliers"], EN_CLAIR.get(l["categorie"], l["categorie"])) for l in ls)
        texte.append("%s [%s] : %s | meme animal : %s" % (piste, an.get(piste, "inconnu"), cases,
                                                          meme_animal(piste, ls, an) or "-"))
    return csv_lignes, texte


def autotest():
    """Vérifie le tableau sur de fausses données.

    Returns:
        None ; arrêt si un contrôle échoue.
    """
    lignes = [dict(piste="A p1", rang=str(r), image="1", autre_piste=p, autre_image="2", inliers=str(i), categorie="B1") for r,
              (p, i) in enumerate([("B p1", 9), ("B p1", 8), ("C p1", 7), ("D p1", 6)], 1)]
    par = garder_meilleures(lignes)
    # meme partenaire repete, 4e paire exclue
    assert len(par["A p1"]) == 3 and [l["autre_piste"] for l in par["A p1"]] == ["B p1", "B p1", "C p1"]
    an = {"A p1": "x", "B p1": "x", "C p1": "inconnu"}
    assert meme_animal("A p1", par["A p1"], an) == "2/3 (1 inconnu)" and meme_animal("C p1", par["A p1"], an) == ""
    cl, tx = construire(par, an)
    assert len(cl) == 3 and "B p1 (9 inl, même animal, même vol)" in tx[0] and cl[0]["categorie"] == "même animal, même vol"
    print("autotest OK")


def principal(argv=None):
    """Fait le tableau du top par piste dans un dossier neuf (ou l'autotest avec --test).

    Args:
        argv (list[str] | None): options (voir --help) ; None = ligne de commande.

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--top20")
    ap.add_argument("--identites")
    ap.add_argument("--sortie")
    ap.add_argument("--k", type=int, default=5, help="nombre de paires affichées par piste ; les fichiers s'appellent top<k>_...")
    ap.add_argument("--ranger", nargs="*", default=[], metavar="DOSSIER",
                    help="dossiers <date>_<vidéo>/<date>_<vidéo>_4_matching_output : chacun reçoit les lignes des pistes de sa vidéo")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args(argv)
    if a.test:
        return autotest()
    if not (a.top20 and a.identites and a.sortie):
        sys.exit("STOP : --top20, --identites et --sortie sont requis")
    if os.path.exists(a.sortie):
        sys.exit("STOP : %s existe deja (jamais ecrase)" % a.sortie)
    par = garder_meilleures(lire(a.top20), a.k)
    cl, tx = construire(par, animaux(lire_identites(a.identites)))
    os.makedirs(a.sortie)
    with open(os.path.join(a.sortie, "top%d_interpistes_par_piste.csv" % a.k), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLONNES)
        w.writeheader()
        w.writerows(cl)
    lancement = os.path.basename(os.path.dirname(os.path.abspath(a.sortie)))
    for d in a.ranger:
        video = os.path.basename(os.path.dirname(os.path.abspath(d)))      # dossier <date>_<vidéo> = la clé de la vidéo
        os.makedirs(d, exist_ok=True)
        # un fichier par lancement du matching : les précédents restent ("x" refuse d'écraser)
        with open(chemins.fichier(d, "top%d_%s.csv" % (a.k, lancement)), "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, COLONNES)
            w.writeheader()
            w.writerows(l for l in cl if l["piste"].startswith(video + " p"))
    with open(os.path.join(a.sortie, "tableau_top%d.txt" % a.k), "w", encoding="utf-8") as f:
        f.write("\n".join(tx) + "\n")
    print("\n".join(tx))


if __name__ == "__main__":
    principal()
