"""Rôle   : fait les tableaux « piste contre piste » : la meilleure paire d'images (top) et la moyenne des inliers.
         La diagonale compare une piste avec elle-même (images à 5 s ou plus) : maximum dans « top », moyenne dans « moyenne ».
Entrée : le dossier apparier_entre_pistes/ d'un lancement, les paires internes de l'étape 3 qu'il cite et les identités.
Sortie : un classeur à deux feuilles, « top » et « moyenne ».
Usage  : python tableau_pistes.py --matching D --identites CSV --sortie FICHIER.xlsx | --test
"""
import argparse, json, os, sys, tempfile

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from tableau_candidates import animal_de_chaque_piste, lire_csv, lire_identites   # règle aussi les chemins d'import
import chemins
from regle_meme_individu import NON, OUI, est_identifie, repondre

VERT, JAUNE = "BFE3C6", "FFE59A"


def lire_les_paires_internes(dossier, noms):
    """Relit, pour chaque piste, les inliers de ses paires d'images assez éloignées dans le temps.

    Args:
        dossier (str): le dossier apparier_entre_pistes/ ; son parametres.json donne les dossiers de l'étape 3
            (dossiers_sift) et l'écart de temps minimal (ecart_s).
        noms (list[str]): les pistes des tableaux.

    Returns:
        dict: {piste: (maximum, moyenne) des inliers, le meilleur des deux sens pour chaque paire}.
    """
    with open(os.path.join(dossier, "parametres.json"), encoding="utf-8") as f:
        parametres = json.load(f)
    if not parametres.get("toutes_les_images"):
        sys.exit("STOP : ce lancement n'a comparé qu'une partie des images ; le relancer avec TOUTES_LES_IMAGES=1")
    internes = {}
    for d in parametres["dossiers_sift"]:
        piste = np.array(["%s p%d" % (l["video"], int(float(l["piste"])))
                          for l in lire_csv(chemins.fichier(d, "images.csv"))])
        z = np.load(chemins.fichier(d, "paires.npz"))
        i, j, loin = z["i"], z["j"], z["dt"] >= parametres["ecart_s"]
        inliers = np.maximum(z["inliers_i_vers_j"], z["inliers_j_vers_i"])
        for nom in set(piste) & set(noms):
            gardes = inliers[loin & (piste[i] == nom) & (piste[j] == nom)]
            internes[nom] = (int(gardes.max()), float(gardes.mean()))
    return internes


def lire_les_deux_tableaux(dossier):
    """Calcule la meilleure paire de chaque couple de pistes et relit les moyennes.

    Args:
        dossier (str): le dossier apparier_entre_pistes/ (paires_interpistes.npz, frames_par_piste.csv,
            matrice_inliers_moyen.csv, selection_par_piste.csv, parametres.json).

    Returns:
        tuple: les noms des pistes, le tableau du maximum et le tableau des moyennes (np.ndarray, vide = nan).
        Sur la diagonale : le maximum (top) et la moyenne (moyenne) des paires internes à l'écart demandé.
        Le programme s'arrête si les moyennes entre pistes diffèrent de celles du fichier, ou si un maximum interne
        diffère de la colonne inliers_1re_paire de selection_par_piste.csv.
    """
    lignes = lire_csv(os.path.join(dossier, "matrice_inliers_moyen.csv"))
    noms = [l["piste"] for l in lignes]
    moyenne = np.array([[float(l[n]) if l[n] else np.nan for n in noms] for l in lignes])
    piste_de = {int(l["indice_global"]): noms.index(l["piste"])
                for l in lire_csv(os.path.join(dossier, "frames_par_piste.csv"))}
    z = np.load(os.path.join(dossier, "paires_interpistes.npz"))
    # table image -> piste : des dizaines de millions de paires ne passent pas par une boucle Python
    table = np.full(max(piste_de) + 1, -1, np.int16)
    table[list(piste_de)] = list(piste_de.values())
    u, v = table[z["indice_i"]], table[z["indice_j"]]
    if (u < 0).any() or (v < 0).any():
        sys.exit("STOP : une image comparée n'a pas de piste dans frames_par_piste.csv")
    inliers = np.maximum(z["inliers_i_vers_j"], z["inliers_j_vers_i"])   # le meilleur des deux sens
    top = np.full(moyenne.shape, np.nan)
    total, nombre = np.zeros(moyenne.shape), np.zeros(moyenne.shape)
    for a, b in ((u, v), (v, u)):
        np.fmax.at(top, (a, b), inliers)
        np.add.at(total, (a, b), inliers)
        np.add.at(nombre, (a, b), 1)
    recalculee = np.where(nombre > 0, total / np.maximum(nombre, 1), np.nan)
    if not np.allclose(recalculee, moyenne, atol=1e-3, equal_nan=True):
        sys.exit("STOP : les moyennes recalculées diffèrent de matrice_inliers_moyen.csv")
    internes = lire_les_paires_internes(dossier, noms)
    premiere = {l["piste"]: int(l["inliers_1re_paire"]) for l in lire_csv(os.path.join(dossier, "selection_par_piste.csv"))}
    if any(internes[n][0] != premiere[n] for n in noms):
        sys.exit("STOP : un maximum interne diffère de selection_par_piste.csv")
    np.fill_diagonal(top, [internes[n][0] for n in noms])
    np.fill_diagonal(moyenne, [internes[n][1] for n in noms])
    return noms, top, moyenne


def ecrire_le_classeur(chemin, noms, top, moyenne, animaux):
    """Écrit les deux tableaux dans un classeur ; les cases au-dessus des seuils sont colorées.

    Args:
        chemin (str): le classeur à écrire.
        noms (list[str]): les pistes, dans l'ordre des lignes et des colonnes.
        top (np.ndarray): le plus grand nombre d'inliers d'une paire d'images, par couple de pistes.
        moyenne (np.ndarray): la moyenne des inliers des paires d'images, par couple de pistes.
        animaux (dict): {piste: animal} ; « inconnu » n'est pas écrit.

    Returns:
        None.
    """
    etiquettes = [n if animaux.get(n, "inconnu") == "inconnu" else "%s · %s" % (n, animaux[n]) for n in noms]
    classeur = Workbook()
    classeur.remove(classeur.active)
    # couleur d'une case : vert si la valeur atteint le seuil du « oui », jaune si elle dépasse celui du « non »
    # la diagonale (une piste avec elle-même) est en gris
    for k_seuil, (titre, tableau, format_, mesure) in enumerate((
            ("top", top, "0", "Plus grand nombre d'inliers d'une paire d'images entre les deux pistes."),
            ("moyenne", moyenne, "0.00", "Nombre moyen d'inliers des paires d'images entre les deux pistes."))):
        oui, non = OUI[k_seuil], NON[k_seuil]
        coin = ("%s Vert : %s ou plus (seuil du « oui »). Jaune : plus de %s (au-dessus du seuil du « non »). "
                "Case grise : la piste avec elle-même, %s des images à 5 s ou plus."
                % (mesure, str(oui).replace(".", ","), str(non).replace(".", ","), ("maximum", "moyenne")[k_seuil]))
        feuille = classeur.create_sheet(titre)
        feuille.append([coin] + etiquettes)
        for etiquette, valeurs in zip(etiquettes, tableau):
            feuille.append([etiquette] + [None if np.isnan(x) else float(x) for x in valeurs])
        fin = get_column_letter(len(noms) + 1)
        for i, ligne in enumerate(feuille["B2:%s%d" % (fin, len(noms) + 1)]):
            for j, case in enumerate(ligne):
                case.number_format = format_
                x = tableau[i, j]
                if i == j:
                    case.fill, case.font = PatternFill("solid", fgColor="BFBFBF"), Font(bold=True)
                elif x >= oui or x > non:                       # une case vide (nan) reste blanche
                    case.fill = PatternFill("solid", fgColor=VERT if x >= oui else JAUNE)
        for case in feuille[1][1:]:
            case.alignment = Alignment(text_rotation=90, vertical="bottom")
            feuille.column_dimensions[case.column_letter].width = 4.5
        feuille["A1"].alignment = Alignment(wrap_text=True, vertical="bottom")
        feuille["A1"].font = Font(bold=True)
        feuille.column_dimensions["A"].width = 46
        feuille.row_dimensions[1].height = 260
        feuille.freeze_panes = "B2"
    classeur.save(chemin)


def verifier_sur_de_fausses_donnees():
    """Vérifie le maximum, la moyenne et le classeur sur trois pistes inventées.

    Returns:
        None. Le programme s'arrête sur la première valeur fausse.
    """
    from apparier_entre_pistes import ecrire_matrices
    with tempfile.TemporaryDirectory() as d:
        noms = ["a p1", "b p1", "c p1"]
        piste = [0, 0, 1, 2]                                   # deux images pour « a », une pour « b » et « c »
        i, j = np.array([0, 1, 0, 1, 2]), np.array([2, 2, 3, 3, 3])
        aller, retour = np.array([5, 9, 1, 2, 4]), np.array([7, 3, 3, 0, 4])
        np.savez(os.path.join(d, "paires_interpistes.npz"), indice_i=i, indice_j=j,
                 inliers_i_vers_j=aller, inliers_j_vers_i=retour)
        with open(os.path.join(d, "frames_par_piste.csv"), "w", encoding="utf-8") as f:
            f.write("piste,indice_global\n" + "".join("%s,%d\n" % (noms[p], k) for k, p in enumerate(piste)))
        with open(os.path.join(d, "selection_par_piste.csv"), "w", encoding="utf-8") as f:
            f.write("piste,inliers_1re_paire\n" + "".join("%s,%d\n" % x for x in zip(noms, (31, 6, 12))))
        os.mkdir(os.path.join(d, "s"))
        with open(os.path.join(d, "s", "images.csv"), "w", encoding="utf-8") as f:
            f.write("video,piste,image\n" + "".join("%s,1.0,%d\n" % (v, k) for k, v in enumerate("aaabbcc")))
        np.savez(os.path.join(d, "s", "paires.npz"), i=[0, 0, 1, 3, 5], j=[1, 2, 2, 4, 6], dt=[6.0, 10, 1, 5, 7],
                 inliers_i_vers_j=[31, 3, 50, 6, 12], inliers_j_vers_i=[4, 9, 50, 2, 11])
        with open(os.path.join(d, "parametres.json"), "w", encoding="utf-8") as f:
            json.dump(dict(dossiers_sift=[os.path.join(d, "s")], ecart_s=5.0, toutes_les_images=True), f)
        ecrire_matrices(d, noms, np.array(piste)[i], np.array(piste)[j], np.maximum(aller, retour))
        lus, top, moyenne = lire_les_deux_tableaux(d)
        assert lus == noms and top[0, 1] == top[1, 0] == 9 and top[0, 2] == 3 and top[1, 2] == 4
        assert moyenne[0, 1] == 8 and list(np.diag(top)) == [31, 6, 12] and list(np.diag(moyenne)) == [20, 6, 12]
        sortie = os.path.join(d, "t.xlsx")
        ecrire_le_classeur(sortie, lus, top, moyenne, {"a p1": "dugong9"})
        feuille = load_workbook(sortie)["top"]
        assert feuille["A2"].value == "a p1 · dugong9" and feuille["C2"].value == 9 and feuille["B2"].value == 31
        couleur = lambda case: load_workbook(sortie)["top"][case].fill.fgColor.rgb[2:]
        assert [couleur(c) for c in ("B2", "C2", "D2")] == ["BFBFBF", JAUNE, "000000"]     # diagonale, 9, 3
        assert [repondre(t, m) for t, m in ((12, 0.94), (10, 0.75), (7, 0.34), (9, 0.9), (12, 0.5), (6, 0.5))] == [
            "oui", "oui", "non", "doute", "doute", "doute"]
        assert [est_identifie(a) for a in ("dugong9", "inconnu", "0972_p5")] == [True, False, False]
    print("tableau_pistes : test OK")


def main(argv=None):
    """Lit un lancement de matching et écrit son classeur.

    Args:
        argv (list[str] | None): les options ; None = la ligne de commande.

    Returns:
        None.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matching", help="dossier apparier_entre_pistes/ d'un lancement")
    p.add_argument("--identites", help="CSV des identités (video, piste, animal)")
    p.add_argument("--sortie", help="classeur .xlsx à écrire (il ne doit pas exister)")
    p.add_argument("--test", action="store_true")
    a = p.parse_args(argv)
    if a.test:
        return verifier_sur_de_fausses_donnees()
    if not (a.matching and a.identites and a.sortie):
        p.error("il faut --matching, --identites et --sortie")
    if os.path.exists(a.sortie):
        sys.exit("STOP : %s existe déjà" % a.sortie)
    noms, top, moyenne = lire_les_deux_tableaux(a.matching)
    ecrire_le_classeur(a.sortie, noms, top, moyenne, animal_de_chaque_piste(lire_identites(a.identites)))
    print("écrit : %s (%d pistes)" % (a.sortie, len(noms)))


if __name__ == "__main__":
    main()
