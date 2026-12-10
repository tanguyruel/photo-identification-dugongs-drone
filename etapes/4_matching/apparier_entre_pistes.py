"""Rôle   : compare par SIFT les images de pistes différentes.
Entrée : le résultat de l'étape 3, les listes du top, les recadrages et les identités.
Sortie : les images qui représentent chaque piste, les matrices, le top 20 de chaque piste.
Usage  : python apparier_entre_pistes.py --dossiers-sift D --scores-csv CSV --recadrages-dossier D --identites CSV --sortie D
"""
import argparse, csv, datetime, hashlib, json, multiprocessing, os, sys, time
import numpy as np
import cv2

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
sys.path.insert(0, os.path.join(ICI, "..", "3_sift"))   # fonctions_sift.py et points_cles_dans_la_piste.py sont dans 3_sift/
import fonctions_sift as ST
import points_cles_dans_la_piste as SA
sys.path.insert(0, os.path.join(ICI, "..", "..", "config"))
import chemins


def nom_piste(im):
    """Donne le nom lisible d'une piste.

    Args:
        im (dict): image (video, piste).

    Returns:
        str: « <vidéo> p<piste> ».
    """
    return "%s p%s" % (im["video"], im["piste"])


def selection(images, p, k, ecart):
    """Choisit les images de chaque piste qui serviront à la comparer aux autres pistes : celles de ses meilleures paires internes.

    Args:
        images (list[dict]): images du SIFT fait dans les pistes.
        p (dict): contenu de <date>_<nom>_paires.npz (i, j, dt, inliers et appariements de Lowe dans chaque sens).
        k (int): nombre de paires gardées par piste.
        ecart (float): écart de temps minimal entre les deux images d'une paire (s).

    Returns:
        dict: {piste: dict(paires [(i, j, inliers)], frames, coupure (inliers de la dernière paire gardée),
            egalites_a_la_coupure)} ;
        une piste sans paire assez espacée est sautée, avec un message.
    """
    I, J, dt = p["i"], p["j"], p["dt"]
    a, b = p["inliers_i_vers_j"].astype(np.int64), p["inliers_j_vers_i"].astype(np.int64)
    # pour chaque paire : le meilleur des deux sens, et la somme pour départager
    inl, both = np.maximum(a, b), a + b
    low = np.where(a >= b, p["lowe_i_vers_j"], p["lowe_j_vers_i"]).astype(np.int64)
    piste = np.array([nom_piste(im) for im in images])
    sortie = {}
    for nom in sorted(set(piste)):
        # les paires de cette piste, assez éloignées dans le temps
        m = np.nonzero((piste[I] == nom) & (dt >= ecart))[0]
        # piste trop courte (aucune paire à l'écart demandé) -> sautée et signalée, au lieu d'une IndexError
        if not len(m):
            print("ATTENTION : %s n'a aucune paire à %.0f s ou plus d'écart : piste sautée" % (nom, ecart), flush=True)
            continue
        # les meilleures d'abord ; leurs images représenteront la piste
        ordre = m[np.lexsort((J[m], I[m], -low[m], -both[m], -inl[m]))][:k]
        coupure = int(inl[ordre[-1]])
        sortie[nom] = dict(paires=[(int(I[o]), int(J[o]), int(inl[o])) for o in ordre],
                           frames=sorted({int(f) for o in ordre for f in (I[o], J[o])}),
                           coupure=coupure, egalites_a_la_coupure=int((inl[m] == coupure).sum()))
    return sortie


def ecrire(chemin, entete, lignes):
    """Écrit un CSV.

    Args:
        chemin (str): fichier à écrire.
        entete (list[str]): noms des colonnes.
        lignes (list[list]): lignes.

    Returns:
        None.
    """
    with open(chemin, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(entete)
        w.writerows(lignes)


def lire_options(argv):
    """Lit les options de la ligne de commande.

    Args:
        argv (list[str] | None): options (voir --help) ; None = ligne de commande.

    Returns:
        argparse.Namespace: les réglages du lancement.
    """
    ap = argparse.ArgumentParser()
    # un dossier de SIFT par vidéo (--dossiers-sift), avec son --scores-csv et son --recadrages-dossier, dans le même ordre
    ap.add_argument("--dossiers-sift", required=True, nargs="+")
    ap.add_argument("--scores-csv", required=True, nargs="+")
    ap.add_argument("--recadrages-dossier", required=True, nargs="+")
    ap.add_argument("--identites", required=True)
    ap.add_argument("--sortie", required=True)
    ap.add_argument("--paires", type=int, default=20,
                    help="meilleures paires intra-piste gardées par piste (défaut 20)")
    ap.add_argument("--ecart", type=float, default=5.0,
                    help="écart de temps minimal (s) des paires intra-piste (défaut 5)")
    ap.add_argument("--toutes-les-images", action="store_true",
                    help="compare toutes les images retenues de chaque piste, et pas seulement celles de ses meilleures paires")
    ap.add_argument("--top-inter", type=int, default=20,
                    help="meilleures paires inter-pistes listées par piste (défaut 20)")
    ap.add_argument("--points", type=int, default=ST.POINTS)
    ap.add_argument("--taille-max", type=float, default=None,
                    help="taille maximale (px) des points-clés ; défaut : fonctions_sift.REGLAGES")
    ap.add_argument("--processus", type=int, default=4)
    ap.add_argument("--estimer", action="store_true", help="n'écrit rien : compte les images et les paires")
    return ap.parse_args(argv)


def verifier_reglages(dossier, points):
    """Refuse de mélanger des calculs faits avec des réglages différents.

    Args:
        dossier (str): résultat de l'étape 3 d'une vidéo.
        points (int): nombre de points-clés de ce lancement.

    Returns:
        dict: contenu de son <date>_<nom>_parametres.json ; arrêt si un réglage diffère.
    """
    parametres = json.load(open(chemins.fichier(dossier, "parametres.json"), encoding="utf-8"))
    anciens = parametres.get("reglages_sift", {})
    if parametres["points"] != points:
        sys.exit("STOP : %s a été calculé avec %d points, pas %d" % (dossier, parametres["points"], points))
    # sans cette clé, le calcul date d'avant le réglage et utilisait 10 px
    if anciens.get("taille_max_px", 10.0) != ST.REGLAGES["taille_max_px"]:
        sys.exit("STOP : %s a été calculé avec une taille max de %s px, pas %s"
                 % (dossier, anciens.get("taille_max_px", 10.0), ST.REGLAGES["taille_max_px"]))
    # les autres réglages sont comparés seulement s'ils ont été notés
    for k in ("contraste", "arete", "ransac_px", "lowe"):
        if anciens.get(k) is not None and anciens[k] != ST.REGLAGES[k]:
            sys.exit("STOP : %s a été calculé avec %s=%s, pas %s" % (dossier, k, anciens[k], ST.REGLAGES[k]))
    return parametres


def charger_videos(a):
    """Relit l'étape 3 de chaque vidéo et choisit les images de ses pistes.

    Args:
        a (argparse.Namespace): réglages du lancement.

    Returns:
        tuple: (images de toutes les vidéos, sélection par piste, empreintes des programmes de l'étape 3,
            {dossier: décalage de ses indices}).
    """
    images, sel, empreintes, decalages = [], {}, [], {}
    for dossier, scores, recadrages in zip(a.dossiers_sift, a.scores_csv, a.recadrages_dossier):
        parametres = verifier_reglages(dossier, a.points)
        les_siennes, _ = SA.construire(argparse.Namespace(scores_csv=scores, recadrages_dossier=recadrages))
        # les images doivent être celles que l'étape 3 a comparées, dans le même ordre
        lignes = ST.lire_csv(chemins.fichier(dossier, "images.csv"))
        attendues = [(im["video"], im["piste"], im["image"]) for im in les_siennes]
        ecrites = [(l["video"], str(int(float(l["piste"]))), int(float(l["image"]))) for l in lignes]
        if ecrites != attendues:
            sys.exit("STOP : le images.csv de %s ne correspond pas aux images reconstruites depuis %s et %s"
                     % (dossier, scores, recadrages))
        choix = selection(les_siennes, np.load(chemins.fichier(dossier, "paires.npz")), a.paires, a.ecart)
        # les paires internes restent listées ; seules les images comparées entre pistes changent
        if a.toutes_les_images:
            for nom, s in choix.items():
                s["frames"] = [g for g, im in enumerate(les_siennes) if nom_piste(im) == nom]
        if set(choix) & set(sel):
            sys.exit("STOP : piste(s) %s présente(s) dans deux dossiers de SIFT (--dossiers-sift)" % sorted(set(choix) & set(sel)))
        # les indices de ce dossier sont décalés à la suite des précédents
        d = len(images)
        for nom, s in choix.items():
            sel[nom] = dict(s, paires=[(i + d, j + d, n) for i, j, n in s["paires"]], frames=[f + d for f in s["frames"]])
        images += les_siennes
        empreintes.append(parametres.get("empreinte_programme"))
        # indice dans le paires.npz de ce dossier = indice global (indice_global, indice_i/j) - décalage
        decalages[dossier] = d
    return images, sel, empreintes, decalages


def comparer(images, garde, X, Y, a):
    """Extrait les points-clés puis compare chaque paire d'images dans les deux sens.

    Args:
        images (list[dict]): toutes les images.
        garde (list[int]): indices des images comparées.
        X (np.ndarray): première image de chaque paire (position dans garde).
        Y (np.ndarray): seconde image de chaque paire.
        a (argparse.Namespace): réglages du lancement.

    Returns:
        np.ndarray: par paire, inliers et appariements de Lowe de X vers Y, puis de Y vers X.
    """
    with multiprocessing.get_context("fork").Pool(a.processus) as pool:
        ext = pool.map(ST._extraire_tuple, [(images[g]["fichier"], images[g]["masque"]) for g in garde], chunksize=4)
    ST.PTS, ST.DES, ST.LONG = [e[0] for e in ext], [e[1] for e in ext], [e[2] for e in ext]
    assert max(len(q) for q in ST.PTS) <= a.points, "STOP : une image a plus de %d points" % a.points
    # un second groupe de processus, qui hérite des points-clés ; paquets de 2 000 paires
    with multiprocessing.get_context("fork").Pool(a.processus) as pool:
        blocs = list(pool.imap(SA._paquet, [list(zip(X[k:k + 2000], Y[k:k + 2000])) for k in range(0, len(X), 2000)]))
    return np.concatenate(blocs) if blocs else np.zeros((0, 4), np.int32)


def ecrire_selection(sortie, images, sel):
    """Écrit les images qui représentent chaque piste et les paires internes d'où elles viennent.

    Args:
        sortie (str): dossier du résultat.
        images (list[dict]): toutes les images.
        sel (dict): sélection par piste.

    Returns:
        None.
    """
    noms = sorted(sel)
    ecrire(os.path.join(sortie, "selection_par_piste.csv"),
           ["piste", "paires", "frames_distinctes", "inliers_1re_paire", "inliers_20e_paire", "egalites_a_la_coupure"],
           [[n, len(sel[n]["paires"]), len(sel[n]["frames"]), sel[n]["paires"][0][2], sel[n]["coupure"],
             sel[n]["egalites_a_la_coupure"]] for n in noms])
    ecrire(os.path.join(sortie, "selection_paires_intra.csv"),
           ["piste", "rang", "image_i", "temps_i_s", "image_j", "temps_j_s", "inliers", "indice_i", "indice_j"],
           [[n, r, images[i]["image"], images[i]["temps_s"], images[j]["image"], images[j]["temps_s"], v, i, j]
            for n in noms for r, (i, j, v) in enumerate(sel[n]["paires"], 1)])
    ecrire(os.path.join(sortie, "frames_par_piste.csv"),
           ["piste", "image", "temps_s", "indice_global", "paires_ou_elle_figure"],
           [[n, images[f]["image"], images[f]["temps_s"], f, sum(f in (i, j) for i, j, _ in sel[n]["paires"])]
            for n in noms for f in sel[n]["frames"]])


def ecrire_matrices(sortie, noms, piste_x, piste_y, inl):
    """Écrit les tableaux piste contre piste.

    Args:
        sortie (str): dossier du résultat.
        noms (list[str]): pistes, dans l'ordre des tableaux.
        piste_x (np.ndarray): piste de la première image de chaque paire.
        piste_y (np.ndarray): piste de la seconde.
        inl (np.ndarray): inliers de chaque paire.

    Returns:
        np.ndarray: total des inliers pour chaque couple de pistes.
    """
    tot, nb, sup = (np.zeros((len(noms), len(noms))) for _ in range(3))
    for u, v, s in zip(piste_x, piste_y, inl):
        for r, c in ((u, v), (v, u)):
            tot[r, c] += s
            nb[r, c] += 1
            sup[r, c] += s > ST.SEUIL
    moy, part = tot / np.maximum(nb, 1), 100 * sup / np.maximum(nb, 1)
    for fichier, matrice, arrondi in (("matrice_inliers_total.csv", tot, 0), ("matrice_paires.csv", nb, 0),
                                      ("matrice_inliers_moyen.csv", moy, 4), ("matrice_part_sup3.csv", part, 2)):
        ecrire(os.path.join(sortie, fichier), ["piste"] + noms,
               [[noms[r]] + [("" if r == c else round(float(matrice[r, c]), arrondi)) for c in range(len(noms))]
                for r in range(len(noms))])
    return tot


def fiche(image, identites):
    """Rassemble ce qu'on sait d'une image pour juger une paire.

    Args:
        image (dict): image (video, piste, temps_s).
        identites (dict): {(video, piste): ligne du fichier des identités}.

    Returns:
        dict: video, piste, animal, vol, temps_s.
    """
    connu = identites[ST.cle(image["video"], image["piste"])]
    return dict(video=image["video"], piste=image["piste"], animal=connu["animal"], vol=connu["vol"],
                temps_s=image["temps_s"])


def meilleures_paires(images, identites, noms, garde, X, Y, res, piste_x, piste_y, nombre):
    """Classe, pour chaque piste, ses meilleures paires avec les autres pistes.

    Args:
        images (list[dict]): toutes les images.
        identites (dict): {(video, piste): ligne du fichier des identités}.
        noms (list[str]): pistes.
        garde (list[int]): indices des images comparées.
        X (np.ndarray): première image de chaque paire (position dans garde).
        Y (np.ndarray): seconde image.
        res (np.ndarray): sortie de comparer().
        piste_x (np.ndarray): piste de la première image de chaque paire.
        piste_y (np.ndarray): piste de la seconde.
        nombre (int): paires gardées par piste.

    Returns:
        list[list]: lignes de top20_interpistes_par_piste.csv.
    """
    inl, both = np.maximum(res[:, 0], res[:, 2]).astype(np.int64), (res[:, 0] + res[:, 2]).astype(np.int64)
    low = np.where(res[:, 0] >= res[:, 2], res[:, 1], res[:, 3]).astype(np.int64)
    top = []
    for n, nom in enumerate(noms):
        m = np.nonzero((piste_x == n) | (piste_y == n))[0]
        # d'abord les inliers, puis la somme des deux sens, puis les appariements de Lowe
        for rang, o in enumerate(m[np.lexsort((Y[m], X[m], -low[m], -both[m], -inl[m]))][:nombre], 1):
            # on met toujours l'image de la piste en premier
            en_x = piste_x[o] == n
            ici, autre = (garde[X[o]], garde[Y[o]]) if en_x else (garde[Y[o]], garde[X[o]])
            aller, retour = (res[o, 0], res[o, 2]) if en_x else (res[o, 2], res[o, 0])
            categorie = ST.categorie(fiche(images[ici], identites), fiche(images[autre], identites))
            top.append([nom, rang, images[ici]["image"], images[ici]["temps_s"], nom_piste(images[autre]),
                        images[autre]["image"], images[autre]["temps_s"], int(inl[o]), int(aller), int(retour),
                        int(low[o]), categorie or "inconnue"])
    return top


def resumer(noms, sel, top, tot, points):
    """Compose le tableau de lecture rapide, une ligne par piste.

    Args:
        noms (list[str]): pistes.
        sel (dict): sélection par piste.
        top (list[list]): sortie de meilleures_paires().
        tot (np.ndarray): total des inliers pour chaque couple de pistes.
        points (int): nombre de points-clés.

    Returns:
        list[str]: lignes de resume.md.
    """
    md = ["| piste | paires | images distinctes | inliers 1re paire | inliers 20e paire | égalités à la coupure | "
          "meilleure piste partenaire (total d'inliers) | meilleure paire inter-pistes (inliers, catégorie) |",
          "|---|---|---|---|---|---|---|---|"]
    for n, nom in enumerate(noms):
        s, ligne = sel[nom], [t for t in top if t[0] == nom]
        partenaire = int(np.argmax(np.where(np.arange(len(noms)) == n, -1, tot[n])))
        autre, inliers, categorie = (ligne[0][4], ligne[0][7], ligne[0][11]) if ligne else ("-", 0, "-")
        md.append("| %s | %d | %d | %d | %d | %d | %s (%d) | %s (%d, %s) |"
                  % (nom, len(s["paires"]), len(s["frames"]), s["paires"][0][2], s["coupure"], s["egalites_a_la_coupure"],
                     noms[partenaire], tot[n, partenaire], autre, inliers, categorie))
    return md + ["",
                 "Totaux = somme des inliers (maximum des deux sens) de toutes les paires entre les images sélectionnées de "
                 "deux pistes : ils dépendent du nombre d'images (voir matrice_inliers_moyen.csv et matrice_paires.csv).",
                 "Seuil de 3 inliers (matrice_part_sup3.csv) : descriptif seulement, non recalibré à %d points." % points]


def empreinte(chemin):
    """Identifie la version d'un programme.

    Args:
        chemin (str): fichier du programme.

    Returns:
        str: les 16 premiers caractères de son sha256.
    """
    return hashlib.sha256(open(chemin, "rb").read()).hexdigest()[:16]


def main(argv=None):
    """Lance SIFT entre pistes sur les images choisies et écrit les paires et le top de chaque piste.

    Args:
        argv (list[str] | None): options (voir --help) ; None = ligne de commande.

    Returns:
        None.
    """
    a = lire_options(argv)
    # on n'écrase jamais un résultat
    if os.path.exists(a.sortie) and not a.estimer:
        sys.exit("REFUS : %s existe déjà (jamais écrasé)" % a.sortie)
    ST.REGLAGES["points"] = a.points
    if a.taille_max is not None:
        ST.REGLAGES["taille_max_px"] = a.taille_max
    if not len(a.dossiers_sift) == len(a.scores_csv) == len(a.recadrages_dossier):
        sys.exit("STOP : il faut autant de --scores-csv et de --recadrages-dossier que de --dossiers-sift")

    # 1. pour chaque vidéo : relire son étape 3 et choisir les images de ses pistes
    images, sel, empreintes_sift, decalages = charger_videos(a)

    # 2. chaque piste doit être dans le fichier des identités, même comme « inconnu »
    identites = {ST.cle(l["video"], l["piste"]): l for l in ST.lire_identites(a.identites)}
    for im in images:
        if ST.cle(im["video"], im["piste"]) not in identites:
            sys.exit("STOP : piste %s sans identité dans %s" % (nom_piste(im), a.identites))

    # 3. toutes les paires d'images prises dans deux pistes différentes
    garde = sorted({f for s in sel.values() for f in s["frames"]})
    if not garde:
        sys.exit("STOP : aucune piste n'a deux images à %g s d'écart ou plus : rien à comparer" % a.ecart)
    pistes = np.array([nom_piste(images[g]) for g in garde])
    x, y = np.triu_indices(len(garde), 1)
    numero = np.unique(pistes, return_inverse=True)[1]
    autres = numero[x] != numero[y]
    X, Y = x[autres], y[autres]
    print("%d pistes ; images gardées par piste : %s ; %d images au total, %d paires inter-pistes à comparer dans les "
          "deux sens" % (len(sel), {str(k): len(v["frames"]) for k, v in sel.items()}, len(garde), len(X)), flush=True)
    if a.estimer:
        minutes = len(X) / 6.195e6 * 10.5 * 16 / a.processus + 0.2
        print("estimation (6,2 M de paires en 10 min sur 16 cœurs) : environ %.1f min avec %d processus" % (minutes, a.processus))
        return

    # 4. SIFT sur chaque paire ; on garde le résultat brut
    os.makedirs(a.sortie)
    t0 = time.time()
    res = comparer(images, garde, X, Y, a)
    np.savez_compressed(os.path.join(a.sortie, "paires_interpistes.npz"), local_i=X, local_j=Y,
                        indice_i=np.array(garde)[X], indice_j=np.array(garde)[Y], inliers_i_vers_j=res[:, 0],
                        lowe_i_vers_j=res[:, 1], inliers_j_vers_i=res[:, 2], lowe_j_vers_i=res[:, 3])

    # 5. les tableaux : sélection, piste contre piste, meilleures paires, résumé
    noms = sorted(sel)
    numero_de = np.array([noms.index(q) for q in pistes])
    piste_x, piste_y = numero_de[X], numero_de[Y]
    ecrire_selection(a.sortie, images, sel)
    tot = ecrire_matrices(a.sortie, noms, piste_x, piste_y, np.maximum(res[:, 0], res[:, 2]).astype(np.int64))
    top = meilleures_paires(images, identites, noms, garde, X, Y, res, piste_x, piste_y, a.top_inter)
    ecrire(os.path.join(a.sortie, "top20_interpistes_par_piste.csv"),
           ["piste", "rang", "image", "temps_s", "autre_piste", "autre_image", "autre_temps_s", "inliers",
            "inliers_sens_piste_vers_autre", "inliers_sens_autre_vers_piste", "appariements_lowe", "categorie"], top)
    md = resumer(noms, sel, top, tot, a.points)
    open(os.path.join(a.sortie, "resume.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")

    # 6. tout ce qu'il faut pour refaire le calcul à l'identique
    json.dump(dict(reglages_sift=ST.REGLAGES, points=a.points, paires_intra=a.paires, ecart_s=a.ecart,
                   toutes_les_images=a.toutes_les_images, top_inter=a.top_inter,
                   departage=["inliers max des deux sens", "somme des deux sens",
                              "appariements de Lowe du meilleur sens", "indices croissants"],
                   frames=len(garde), paires_interpistes=int(len(X)), dossiers_sift=a.dossiers_sift,
                   dossiers_sift_empreinte_programme=empreintes_sift, decalages_indices=decalages, scores_csv=a.scores_csv,
                   recadrages=a.recadrages_dossier, identites=a.identites, opencv=cv2.__version__, numpy=np.__version__,
                   processus=a.processus, duree_s=round(time.time() - t0),
                   date=datetime.datetime.now().isoformat(timespec="seconds"),
                   empreinte_programme=empreinte(os.path.abspath(__file__)), empreinte_fonctions_sift=empreinte(ST.__file__),
                   empreinte_points_cles=empreinte(SA.__file__)),
              open(os.path.join(a.sortie, "parametres.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n".join(md))
    print("écrit :", a.sortie)


if __name__ == "__main__":
    main()
