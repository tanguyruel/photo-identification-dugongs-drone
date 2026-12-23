"""Rôle   : indicateurs de qualité du lot 1 (priorité forte du plan de test, à partir des fichiers existants).
Entrée : photo_id/recap_videos.csv, les classeurs des vols (annotation manuelle), les bilans des seuils et les mesures de la zone. Rien n'y est modifié.
Sortie : un dossier neuf : une figure et un tableau par indicateur, infos_videos.csv, resume.md.
Usage  : python mesures_videos_masques.py --sortie DOSSIER [--code code]

Définitions fixées avant le calcul :
- quality_check : « yes » ou « yes (...) » = exploitable ; « no » ou « no (...) » = non exploitable ;
  tout le reste (vide, « no? », « maybe », « cannot read »...) = non tranché, compté à part et hors du taux.
- reflets (Glare) : casse ignorée ; vide = « non noté ».
- lien entre deux nombres : coefficient de rang de Spearman, donné avec n ; aucun seuil de décision.
- durée : durée de l'extrait donné à FLAIR (bornes lues dans le journal de l'étape 1 ; sinon fin à 10 min).
- filtres : chaque masque est compté sur le PREMIER filtre qu'il rate, dans l'ordre de la chaîne ;
  ensuite, comme score_simple.py : « non mesurable » (un des 4 critères ou les reflets manque), puis reflets
  de la zone du dos >= 8 %.
"""
import argparse, collections, csv, glob, os, re, statistics, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

SEUIL_REFLETS = 8.0     # %, le seuil de la chaîne (score_simple.py --reflets-max 8)
# colonne du bilan des seuils -> nom lisible, dans l'ordre de la chaîne
FILTRES = [("ecartes_plusieurs_morceaux", "plusieurs morceaux"), ("ecartes_recouverts", "recouvert"),
           ("ecartes_sens_non_fiable", "sens non fiable"), ("ecartes_coupes_par_le_bord", "coupé par le bord"),
           ("ecartes_iou_sous_le_seuil", "IoU sous le seuil"), ("ecartes_premiere_image_de_la_piste", "1re image de la piste"),
           ("ecartes_piste_jeune", "petit avec sa mère")]
NON_MESURABLE = "non mesurable"
REFLETS = "reflets >= 8 %"
CRITERES = ["ln_rouge_sur_vert", "ln_v_laplacien", "solidite", "contraste_zone"]   # ceux de score_simple.py
# colonne de la feuille infos_videos du plan de test -> colonne de recap_videos.csv
INFOS_VIDEOS = [("site", "site"), ("Id_mission", "mission"), ("Id_video", "nom_traitement"), ("date", "date_vol"),
                ("drone", "drone"), ("glare", "laura_reflets"), ("duration", "duree_video_s"), ("resolution", None),
                ("fps", "images_par_seconde_video"), ("quality_check_manual", "laura_quality_check"),
                ("n_indiv_manual", "laura_nb_individus"), ("same_indiv_in_flight_manual", "laura_meme_individu_tout_le_vol"),
                ("same_indiv_other_flight_manual", "laura_meme_individu_autre_vol"), ("Id_dugong_manual", "laura_id_dugong"),
                ("flair_step1_time", "temps_etape1_min"), ("n_tracks_step1", "pistes_proposees"),
                ("flair_step2_time", "temps_etape2_min"), ("manual_points", "besoin_annoter"),
                ("n_final_tracks", "pistes_gardees"), ("mother_calf", "mere_avec_petit"), ("remark", "remarque")]


def avis(texte):
    """Range un quality_check écrit à la main.

    Args:
        texte (str): la case du classeur.

    Returns:
        str: « yes », « no » ou « non tranché ».
    """
    m = re.fullmatch(r"(yes|no)(\s*\(.*\))?", (texte or "").strip().lower())
    return m.group(1) if m else "non tranché"


def nombre(texte):
    """Convertit une case en nombre.

    Args:
        texte (str): la case.

    Returns:
        float | None: None si la case n'est pas un nombre.
    """
    try:
        v = float(texte)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def ecrire_csv(chemin, lignes, colonnes):
    """Écrit un tableau.

    Args:
        chemin (str): fichier à créer.
        lignes (list[dict]): les lignes.
        colonnes (list[str]): l'ordre des colonnes.

    Returns:
        None.
    """
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, colonnes, extrasaction="ignore")
        w.writeheader()
        w.writerows(lignes)


def videos_des_classeurs(classeurs, lignes_feuille):
    """Liste toutes les vidéos des classeurs, avec le drone et les reflets de leur vol.

    Args:
        classeurs (dict): {site: chemin du .xlsx}.
        lignes_feuille (callable): lecteur d'une feuille (celui de recap_videos.py).

    Returns:
        list[dict]: une ligne par vidéo ; arrêt si un classeur manque.
    """
    from openpyxl import load_workbook
    videos = []
    for site, chemin in classeurs.items():
        if not os.path.isfile(chemin):
            sys.exit("STOP : classeur introuvable : %s" % chemin)
        wb = load_workbook(chemin, read_only=True, data_only=True)
        prefixe = {"sangihe": "Sangihe", "um": "Um"}[site]
        vols = {l["Flight_id"]: l for l in lignes_feuille(wb, prefixe + "_MAN_flights") if l.get("Flight_id")}
        for l in lignes_feuille(wb, prefixe + "_videos_with_dugongs"):
            if not l.get("Video_id"):
                continue
            vol = vols.get(l.get("Flight_id"), {})
            videos.append({"site": site, "mission": l.get("Flight_id", ""), "video": l["Video_id"],
                           "drone": vol.get("Drone_type") or "inconnu",
                           "reflets": (vol.get("Glare") or "").strip().lower() or "non noté",
                           "avis": avis(l.get("quality_check"))})
    return videos


def taux_non(videos, cle):
    """Compte les vidéos non exploitables par groupe.

    Args:
        videos (list[dict]): les vidéos des classeurs.
        cle (callable): vidéo -> nom du groupe.

    Returns:
        list[dict]: par groupe, les effectifs et le taux de « no » parmi les vidéos tranchées.
    """
    groupes = collections.defaultdict(collections.Counter)
    for v in videos:
        groupes[cle(v)][v["avis"]] += 1
    lignes = []
    for g, c in sorted(groupes.items()):
        n = c["yes"] + c["no"]
        lignes.append({"groupe": g, "n_videos": sum(c.values()), "n_yes": c["yes"], "n_no": c["no"],
                       "n_non_tranche": c["non tranché"], "taux_no_pct": round(100 * c["no"] / n, 1) if n else ""})
    return lignes


def barres(ax, noms, valeurs, effectifs, titre):
    """Trace des barres en %, avec l'effectif au-dessus de chacune.

    Args:
        ax (matplotlib.axes.Axes): où dessiner.
        noms (list[str]): les groupes.
        valeurs (list[float]): les taux en %.
        effectifs (list[int]): le n de chaque groupe.
        titre (str): titre du cadre.

    Returns:
        None.
    """
    ax.bar(range(len(noms)), valeurs, color="#4477aa")
    for i, (v, n) in enumerate(zip(valeurs, effectifs)):
        ax.text(i, v + 1, "n=%d" % n, ha="center", fontsize=8)
    ax.set_xticks(range(len(noms)))
    ax.set_xticklabels(noms, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("%")
    ax.set_title(titre, fontsize=10)


def nuage(ax, lignes, x, y, nom_x, nom_y):
    """Trace un nuage de points et donne le lien de rang.

    Args:
        ax (matplotlib.axes.Axes): où dessiner.
        lignes (list[dict]): les vidéos.
        x (str): colonne en abscisse.
        y (str): colonne en ordonnée.
        nom_x (str): légende en abscisse.
        nom_y (str): légende en ordonnée.

    Returns:
        str: « rho de Spearman = ..., n = ... » (rho absent si moins de 3 vidéos ou valeurs constantes).
    """
    couples = [(nombre(l[x]), nombre(l[y])) for l in lignes]
    couples = [(a, b) for a, b in couples if a is not None and b is not None]
    comptes = collections.Counter(couples)
    if comptes:
        # une bulle plus grosse quand plusieurs vidéos tombent au même endroit
        ax.scatter([a for a, _ in comptes], [b for _, b in comptes], s=[30 * n for n in comptes.values()],
                   alpha=0.6, color="#4477aa")
        for (a, b), n in comptes.items():
            if n > 1:
                ax.annotate(str(n), (a, b), ha="center", va="center", fontsize=7)
    ax.set_xlabel(nom_x)
    ax.set_ylabel(nom_y)
    xs, ys = [a for a, _ in couples], [b for _, b in couples]
    if len(couples) >= 3 and len(set(xs)) > 1 and len(set(ys)) > 1:
        texte = "rho de Spearman = %.2f, n = %d" % (spearmanr(xs, ys)[0], len(couples))
    else:
        texte = "rho non calculable, n = %d" % len(couples)
    ax.set_title(texte, fontsize=9)
    return texte


def enregistrer(fig, dossier, nom, titre):
    """Écrit une figure.

    Args:
        fig (matplotlib.figure.Figure): la figure.
        dossier (str): dossier de sortie.
        nom (str): nom du fichier sans extension.
        titre (str): titre général.

    Returns:
        None.
    """
    fig.suptitle(titre, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(dossier, nom + ".png"), dpi=150)
    plt.close(fig)


def mediane(lignes, colonne):
    """Donne la médiane d'une colonne.

    Args:
        lignes (list[dict]): les vidéos.
        colonne (str): la colonne.

    Returns:
        float | str: la médiane, ou « - » sans aucune valeur.
    """
    valeurs = [v for v in (nombre(l[colonne]) for l in lignes) if v is not None]
    return round(statistics.median(valeurs), 2) if valeurs else "-"


def secondes(hms):
    """Convertit « 00:10:00 » en secondes.

    Args:
        hms (str): heures, minutes et secondes séparées par des deux-points.

    Returns:
        float: la durée en secondes.
    """
    return sum(float(x) * 60 ** i for i, x in enumerate(reversed(hms.split(":"))))


def duree_traitee(ligne, resultats):
    """Donne la durée de l'extrait que FLAIR a traité.

    Args:
        ligne (dict): la vidéo dans recap_videos.csv.
        resultats (str): dossier photo_id.

    Returns:
        tuple: (secondes ou "", « journal » ou « réglage par défaut » ou "").
    """
    duree = nombre(ligne.get("duree_video_s"))
    if duree is None:
        return "", ""
    debut, fin, source = nombre(ligne.get("debut_extrait_s")) or 0.0, 600.0, "réglage par défaut"
    ident = ligne["nom_traitement"]
    journaux = sorted(glob.glob(os.path.join(resultats, ligne["site"], ident, ident + "_1_flair_output",
                                             ident + "_etape1_*.log")))
    if journaux:
        with open(journaux[-1], encoding="utf-8", errors="replace") as f:
            m = re.search(r"extrait ([0-9:.]+) -> ([0-9:.]+)", f.read())
        if m:
            debut, fin, source = secondes(m.group(1)), secondes(m.group(2)), "journal"
    return round(max(0.0, min(duree, fin) - debut), 1), source


def filtres_par_piste(resultats, lire_csv):
    """Compte, pour chaque piste, les masques retirés par chaque filtre.

    Args:
        resultats (str): dossier photo_id.
        lire_csv (callable): lecteur de CSV.

    Returns:
        tuple: (une ligne par piste, liste des écarts entre le bilan des seuils et les mesures).
    """
    pistes, ecarts = [], []
    for dossier in sorted(glob.glob(os.path.join(resultats, "*", "*"))):
        ident = os.path.basename(dossier)
        selection = os.path.join(dossier, ident + "_2_frame_selection")
        bilan = lire_csv(os.path.join(selection, ident + "_seuils", ident + "_bilan_par_piste.csv"))
        mesures = lire_csv(os.path.join(selection, ident + "_mesures", ident + "_mesures_zone.csv"))
        for b in bilan:
            depart, passent = int(b["depart"]), int(b["passent"])
            siennes = [m for m in mesures if m["piste"] == b["piste"]]
            if len(siennes) > passent or (passent and not mesures):
                ecarts.append("%s piste %s : %d masques passent les seuils, %d lignes de mesures"
                              % (ident, b["piste"], passent, len(siennes)))
                continue
            ligne = {"video": ident, "piste": b["piste"], "n_masques": depart}
            ligne.update({nom: int(b[col]) for col, nom in FILTRES})
            reflets = [nombre(m.get("reflets_zone_pct")) for m in siennes
                       if all(nombre(m.get(c)) is not None for c in CRITERES)]
            reflets = [r for r in reflets if r is not None]
            ligne[NON_MESURABLE] = passent - len(reflets)
            # score_simple garde les images strictement sous le seuil
            ligne[REFLETS] = sum(r >= SEUIL_REFLETS for r in reflets)
            ligne["restants"] = len(reflets) - ligne[REFLETS]
            if sum(ligne[nom] for _, nom in FILTRES) + passent != depart:
                ecarts.append("%s piste %s : le bilan des seuils ne tombe pas juste" % (ident, b["piste"]))
                continue
            pistes.append(ligne)
    return pistes, ecarts


def principal(argv=None):
    """Calcule les sept indicateurs et écrit le dossier de sortie.

    Args:
        argv (list[str] | None): options ; None = ligne de commande.

    Returns:
        None ; arrêt si le dossier de sortie existe ou si le récapitulatif est vide.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sortie", required=True, help="dossier à créer (jamais écrasé)")
    ap.add_argument("--code", default="code", help="dossier du dépôt (défaut : code)")
    a = ap.parse_args(argv)
    for sous_dossier in ("config", os.path.join("etapes", "1_flair", "stat")):
        sys.path.insert(0, os.path.join(os.path.abspath(a.code), sous_dossier))
    import chemins
    from recap_videos import lignes_feuille, lire_csv
    if os.path.exists(a.sortie):
        sys.exit("REFUS : %s existe déjà (jamais écrasé)" % a.sortie)
    recap = lire_csv(chemins.RECAP)
    if not recap:
        sys.exit("STOP : récapitulatif vide ou introuvable : %s" % chemins.RECAP)
    videos = videos_des_classeurs(chemins.CLASSEURS, lignes_feuille)
    for l in recap:
        l["duree_traitee_s"], l["source_duree"] = duree_traitee(l, chemins.RESULTATS)
    pistes, ecarts = filtres_par_piste(chemins.RESULTATS, lire_csv)
    os.makedirs(a.sortie)
    resume = ["# Indicateurs de qualité, lot 1", ""]

    def sortie(nom):
        return os.path.join(a.sortie, nom)

    # infos_videos : la feuille du plan de test
    infos = []
    for l in recap:
        ligne = {col: l.get(source, "") for col, source in INFOS_VIDEOS if source}
        ligne["resolution"] = "%sx%s" % (l["largeur_px"], l["hauteur_px"]) if l.get("largeur_px") else ""
        infos.append(ligne)
    ecrire_csv(sortie("infos_videos.csv"), infos, [c for c, _ in INFOS_VIDEOS])

    # 1. part des vidéos non exploitables, sur TOUT le classeur
    colonnes = ["groupe", "n_videos", "n_yes", "n_no", "n_non_tranche", "taux_no_pct"]
    tables = {"drone": taux_non(videos, lambda v: v["drone"]), "reflets": taux_non(videos, lambda v: v["reflets"]),
              "drone_et_reflets": taux_non(videos, lambda v: v["drone"] + " | " + v["reflets"]),
              "site": taux_non(videos, lambda v: v["site"])}
    for nom, table in tables.items():
        ecrire_csv(sortie("1_videos_non_exploitables_par_%s.csv" % nom), table, colonnes)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, nom, titre in zip(axes, ("drone", "reflets"), ("par drone", "par reflets (annotés par vol)")):
        t = [l for l in tables[nom] if l["taux_no_pct"] != ""]
        barres(ax, [l["groupe"] for l in t], [l["taux_no_pct"] for l in t], [l["n_yes"] + l["n_no"] for l in t], titre)
    enregistrer(fig, a.sortie, "1_videos_non_exploitables", "Part des vidéos « quality_check = no »")
    c = collections.Counter(v["avis"] for v in videos)
    resume += ["## 1. Vidéos non exploitables (tout le classeur)",
               "- %d vidéos : %d yes, %d no, %d non tranchées." % (len(videos), c["yes"], c["no"], c["non tranché"]),
               "- Taux de no parmi les tranchées : %.1f %%." % (100 * c["no"] / max(1, c["yes"] + c["no"])), ""]

    oui = [l for l in recap if avis(l["laura_quality_check"]) == "yes"]
    non = [l for l in recap if avis(l["laura_quality_check"]) == "no"]

    # 2. pistes proposées sur les vidéos jugées non exploitables
    avec = sorted((l for l in non if nombre(l["pistes_proposees"]) is not None), key=lambda l: -nombre(l["pistes_proposees"]))
    ecrire_csv(sortie("2_pistes_proposees_videos_no.csv"), avec, ["nom_traitement", "pistes_proposees", "laura_reflets", "drone"])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(range(len(avec)), [nombre(l["pistes_proposees"]) for l in avec], color="#4477aa")
    ax.set_xticks(range(len(avec)))
    ax.set_xticklabels([l["nom_traitement"] for l in avec], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("pistes proposées (PDF)")
    enregistrer(fig, a.sortie, "2_pistes_proposees_videos_no", "Vidéos « no » : pistes proposées par FLAIR")
    resume += ["## 2. Pistes proposées sur les vidéos « no » (attendu : aucune ou peu)",
               "- n = %d ; sans aucune piste : %d ; médiane : %s." % (
                   len(avec), sum(nombre(l["pistes_proposees"]) == 0 for l in avec), mediane(avec, "pistes_proposees")),
               "- Pour comparer, médiane des vidéos « yes » : %s (n = %d)." % (mediane(oui, "pistes_proposees"), sum(nombre(l["pistes_proposees"]) is not None for l in oui)), ""]

    # 3. pistes proposées et nombre d'individus, vidéos « yes »
    ecrire_csv(sortie("3_pistes_proposees_et_individus.csv"), oui, ["nom_traitement", "laura_nb_individus", "pistes_proposees"])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    t = nuage(ax, oui, "laura_nb_individus", "pistes_proposees", "individus annotés", "pistes proposées")
    enregistrer(fig, a.sortie, "3_pistes_proposees_et_individus", "Vidéos « yes » (attendu : corrélation)")
    resume += ["## 3. Pistes proposées selon le nombre d'individus (vidéos « yes »)", "- %s." % t, ""]

    # 4 et 5. temps de calcul
    for numero, etape, second, nom_second in (("4", "1", "laura_nb_individus", "individus annotés"),
                                              ("5", "2", "pistes_gardees", "pistes obtenues")):
        colonne = "temps_etape%s_min" % etape
        nom = "%s_temps_flair_etape%s" % (numero, etape)
        ecrire_csv(sortie(nom + ".csv"), recap, ["nom_traitement", "duree_traitee_s", "source_duree", second, colonne])
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        t1 = nuage(axes[0], recap, "duree_traitee_s", colonne, "durée de l'extrait traité (s)", "minutes de calcul")
        t2 = nuage(axes[1], recap, second, colonne, nom_second, "minutes de calcul")
        enregistrer(fig, a.sortie, nom, "FLAIR étape %s : temps de calcul" % etape)
        resume += ["## %s. Temps de FLAIR étape %s" % (numero, etape), "- Médiane : %s min." % mediane(recap, colonne),
                   "- Selon la durée de l'extrait : %s." % t1, "- Selon les %s : %s." % (nom_second, t2), ""]

    sources = collections.Counter(l["source_duree"] for l in recap if l["source_duree"])
    resume += ["Bornes de l'extrait : %d lues dans le journal, %d au réglage par défaut." % (
        sources["journal"], sources["réglage par défaut"]), ""]

    # 6. vidéos ayant demandé une annotation, selon le nombre d'individus
    groupes = collections.defaultdict(list)
    for l in recap:
        if l["besoin_annoter"] in ("oui", "non") and nombre(l["laura_nb_individus"]) is not None:
            groupes[int(nombre(l["laura_nb_individus"]))].append(l["besoin_annoter"] == "oui")
    table = [{"n_individus": k, "n_videos": len(v), "n_annotation": sum(v), "taux_pct": round(100 * sum(v) / len(v), 1)}
             for k, v in sorted(groupes.items())]
    ecrire_csv(sortie("6_annotation_necessaire.csv"), table, ["n_individus", "n_videos", "n_annotation", "taux_pct"])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    barres(ax, [str(l["n_individus"]) for l in table], [l["taux_pct"] for l in table], [l["n_videos"] for l in table],
           "par nombre d'individus annotés")
    enregistrer(fig, a.sortie, "6_annotation_necessaire", "Vidéos ayant demandé au moins une annotation")
    total, faits = sum(l["n_videos"] for l in table), sum(l["n_annotation"] for l in table)
    resume += ["## 6. Annotation nécessaire dans FLAIR", "- %d vidéos sur %d." % (faits, total)]
    resume += ["- %d individu(s) : %d sur %d." % (l["n_individus"], l["n_annotation"], l["n_videos"]) for l in table] + [""]

    # 7. masques retirés par chaque filtre, par piste
    noms = [n for _, n in FILTRES] + [NON_MESURABLE, REFLETS]
    ecrire_csv(sortie("7_filtres_par_piste.csv"), pistes, ["video", "piste", "n_masques"] + noms + ["restants"])
    masques = sum(p["n_masques"] for p in pistes)
    resume += ["## 7. Masques retirés par chaque filtre (premier filtre raté, dans l'ordre)",
               "- %d pistes, %d masques, %d restants." % (len(pistes), masques, sum(p["restants"] for p in pistes))]
    if pistes and masques:
        parts = [[100 * p[n] / p["n_masques"] for p in pistes if p["n_masques"]] for n in noms]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].bar(range(len(noms)), [100 * sum(p[n] for p in pistes) / masques for n in noms], color="#4477aa")
        axes[0].set_title("sur tous les masques", fontsize=10)
        axes[1].boxplot(parts)
        axes[1].set_title("piste par piste", fontsize=10)
        for ax, positions in zip(axes, (range(len(noms)), range(1, len(noms) + 1))):
            ax.set_xticks(list(positions))
            ax.set_xticklabels(noms, rotation=35, ha="right", fontsize=8)
            ax.set_ylabel("% des masques retirés")
        enregistrer(fig, a.sortie, "7_filtres_par_piste", "Masques retirés par filtre")
        resume += ["- %s : %.1f %% de tous les masques ; médiane par piste %.1f %%." % (
            n, 100 * sum(p[n] for p in pistes) / masques, statistics.median(v)) for n, v in zip(noms, parts)]
    if ecarts:
        resume += ["", "## Pistes écartées de l'indicateur 7 (fichiers incohérents)"] + ["- " + e for e in ecarts]
    with open(sortie("resume.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(resume) + "\n")
    print("\n".join(resume))
    print("\nÉcrit dans %s" % a.sortie)


if __name__ == "__main__":
    principal()
