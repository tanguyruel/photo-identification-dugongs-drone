"""Rôle   : vérifie les entrées de SIFT : recadrages du top, identités, vol des vidéos.
Entrée : des données fictives, créées par le test.
Sortie : des lignes « OK » ; arrêt au premier contrôle raté.
Usage  : python tests/test_preparer_entrees_points_cles.py
"""
# Ce qui est testé, et pourquoi (16 contrôles, numérotés dans les messages) :
#   1-3. seules les frames du top sont prises, le dernier dossier de recadrages l'emporte, les chemins restent absolus :
#   SIFT lit ainsi les bons fichiers ;
#   4, 9. identités = base + pistes nouvelles « inconnu », ou aucune sans base : une piste mal identifiée changerait les
#   catégories du matching ;
#   5, 7, 8, 11, 12. arrêt sans rien écrire si une frame n'a pas de recadrage, si les colonnes diffèrent, si le vol est
#         introuvable ou ambigu :
#         les numéros DJI se répètent d'un vol à l'autre, et sans le vol deux vidéos différentes seraient mélangées ;
#   6. dossier existant jamais écrasé : relancer n'efface pas un résultat déjà écrit ;
#   10. vol lu dans le nom de la mission (dernier _M<n>_) quand le nom de la vidéo n'en a pas : ces vidéos ont quand
#   même un vol.
#   13. nom périmé des identités (sans vol, absent du top, peut désigner une vidéo du top ; vol noté différent -> pas
#   d'arrêt) -> STOP : une piste déjà identifiée deviendrait « inconnu » sans message ;
#   14. fichier d'identités réduit à son en-tête (aucun animal connu) : toutes les pistes sont écrites « inconnu », sans
#   quoi le matching s'arrêtait après tout le SIFT ;
#   15. case animal vide ou « Inconnu » = « inconnu » : sinon deux cases vides passaient pour le même animal.
#   16. colonne animal absente ou mal écrite -> STOP : sinon toutes les pistes deviendraient « inconnu » sans message.
import csv, json, os, sys, tempfile
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "etapes", "3_sift")))
import preparer_entrees_points_cles as P
from fonctions_sift import lire_identites

def ecrire(chemin, lignes):
    """Écrit lignes (dicts) dans le CSV chemin."""
    with open(chemin, "w", newline="") as f:
        w = csv.DictWriter(f, list(lignes[0])); w.writeheader(); w.writerows(lignes)

with tempfile.TemporaryDirectory() as t:
    r1, r2 = os.path.join(t, "c1", "recadrages"), os.path.join(t, "c2", "recadrages")
    for d, img in ((r1, (1, 2, 3)), (r2, (2,))):
        os.makedirs(d)
        ecrire(os.path.join(d, "recadrages_orientes.csv"),
               [dict(video="DJI_0001_M5", piste="1", image=i, temps_s=i / 10, fichier_recadrage="DJI_0001_M5/r_%d.png" % i, fichier_masque="DJI_0001_M5/m_%d.npy" % i) for i in img])
    top = os.path.join(t, "top.csv")
    ecrire(top, [dict(video="DJI_0001_M5", piste="1", image=i, temps_s=i / 10) for i in (1, 2)])
    base = os.path.join(t, "base.csv")
    ecrire(base, [dict(video="0003_V", piste="5", animal="dugong9", vol="M57", source="x")])
    s = os.path.join(t, "s")
    P.main(["--top-csv", top, "--recadrages", r1, r2, "--identites-base", base, "--sortie", s])
    rec = {int(l["image"]): l for l in P.lire(os.path.join(s, "recadrages_orientes.csv"))}
    assert sorted(rec) == [1, 2], "1. seules les frames du top"
    assert rec[2]["fichier_recadrage"] == os.path.join(os.path.abspath(r2), "DJI_0001_M5/r_2.png"), "2. le dernier dossier l'emporte"
    assert os.path.isabs(rec[1]["fichier_masque"]) and os.path.join("/ailleurs", rec[1]["fichier_masque"]) == rec[1]["fichier_masque"], "3. chemins absolus, gardés par os.path.join"
    idt = P.lire(os.path.join(s, "identites_pistes.csv"))
    assert [(l["video"], l["piste"], l["animal"], l["vol"]) for l in idt] == [("0003_V", "5", "dugong9", "M57"), ("DJI_0001_M5", "1", "inconnu", "M5")], "4. identités : base + nouvelle piste"
    ecrire(top, [dict(video="DJI_0001_M5", piste="1", image=9, temps_s=0.9)])
    try:
        P.main(["--top-csv", top, "--recadrages", r1, "--identites-base", base, "--sortie", os.path.join(t, "s2")]); arret = False
    except SystemExit:
        arret = True
    assert arret and not os.path.exists(os.path.join(t, "s2")), "5. frame sans recadrage -> STOP, rien écrit"
    try:
        P.main(["--top-csv", top, "--recadrages", r1, "--identites-base", base, "--sortie", s]); arret = False
    except SystemExit:
        arret = True
    assert arret, "6. dossier existant jamais écrasé"
    ancien = os.path.join(t, "c0", "recadrages"); os.makedirs(ancien)
    ecrire(os.path.join(ancien, "recadrages_orientes.csv"),
           [dict(video="DJI_0001_M5", piste="1", image=9, temps_s=0.9, indice_image_video=27, statut_orientation="ok", sens_fiable="oui", fichier_recadrage="a.png", fichier_masque="a.npy")])
    P.main(["--top-csv", top, "--recadrages", r1, ancien, "--identites-base", base, "--sortie", os.path.join(t, "s_melange")])
    assert os.path.exists(os.path.join(t, "s_melange", "recadrages_orientes.csv")), "6 bis. ancienne et nouvelle chaîne mélangées"
    r3 = os.path.join(t, "c3", "recadrages"); os.makedirs(r3)
    ecrire(os.path.join(r3, "recadrages_orientes.csv"),
           [dict(video="DJI_0001_M5", piste="1", image=9, temps_s=0.9, fichier_recadrage="a.png",
                 fichier_masque="a.npy", colonne_en_plus="x")])
    try:
        P.main(["--top-csv", top, "--recadrages", r1, r3, "--identites-base", base, "--sortie", os.path.join(t, "s3")]); arret = False
    except SystemExit:
        arret = True
    assert arret and not os.path.exists(os.path.join(t, "s3")), "7. colonnes différentes entre dossiers -> STOP avant d'écrire"
    ecrire(top, [dict(video="DJI_0001", piste="1", image=1, temps_s=0.1)])
    ecrire(os.path.join(r1, "recadrages_orientes.csv"),
           [dict(video="DJI_0001", piste="1", image=1, temps_s=0.1, fichier_recadrage="a.png", fichier_masque="a.npy")])
    try:
        P.main(["--top-csv", top, "--recadrages", r1, "--identites-base", base, "--sortie", os.path.join(t, "s4")]); arret = False
    except SystemExit:
        arret = True
    assert arret and not os.path.exists(os.path.join(t, "s4")), "8. vidéo sans numéro de vol -> STOP"
    # 9. sans --identites-base (planches des 26 vidéos) : aucune identité écrite, pas d'exigence de numéro de vol
    s9 = os.path.join(t, "s9")
    P.main(["--top-csv", top, "--recadrages", r1, "--sortie", s9])
    assert os.path.exists(os.path.join(s9, "recadrages_orientes.csv")) and not os.path.exists(os.path.join(s9, "identites_pistes.csv")), "9. sans identités"
    # 10-12. vol lu dans le nom du vol de Laura (chemin d'origine noté dans <racine>/<site>/<date>_<vidéo>/<date>_<vidéo>_1_flair_output/
    # <date>_<vidéo>_temps.json) quand le nom de la vidéo n'a pas de _M<n> ; le DERNIER _M<n>_ du nom du vol (piège : MAN_M4_..._M63_)
    def dossier_video(racine, date, video, vol):
        """Fabrique le dossier d'une vidéo avec son <date>_<vidéo>_temps.json, dont le chemin d'origine porte le nom du vol."""
        ident = date + "_" + video
        d = os.path.join(racine, "sangihe", ident, ident + "_1_flair_output")
        os.makedirs(d)
        with open(os.path.join(d, ident + "_temps.json"), "w") as f:
            json.dump({"video": "/laura/Scientific/%s/Bukide/%s/%s.MP4" % (date, vol, video)}, f)

    def stop(sortie, *plus):
        """Lance le programme vers sortie (options en plus : plus) ; rend le message d'arrêt, ou "" s'il ne s'arrête pas."""
        try:
            P.main(["--top-csv", top, "--recadrages", r1, "--identites-base", base, "--sortie", sortie, *plus])
        except SystemExit as e:
            return str(e.code)
        return ""
    miss = os.path.join(t, "man")
    dossier_video(miss, "20251105", "DJI_0001", "MAN_M4_BUKIDE5_M63_F1_2025_P")
    s10 = os.path.join(t, "s10")
    P.main(["--top-csv", top, "--recadrages", r1, "--identites-base", base, "--sortie", s10, "--resultats-racine", miss])
    assert [(l["video"], l["vol"]) for l in P.lire(os.path.join(s10, "identites_pistes.csv"))][-1] == ("DJI_0001", "M63"), "10. vol lu dans la mission (dernier _M<n>_)"
    assert stop(os.path.join(t, "s11"), "--resultats-racine", os.path.join(t, "vide")).startswith("STOP") and not os.path.exists(os.path.join(t, "s11")), "11. vidéo introuvable dans les missions -> STOP, rien écrit"
    dossier_video(miss, "20251110", "DJI_0001", "MAN_MIN3_BUKIDE1_M60_F1_2025_F")
    m12 = stop(os.path.join(t, "s12"), "--resultats-racine", miss)
    assert "plusieurs dossiers" in m12 and not os.path.exists(os.path.join(t, "s12")), "12. même nom à deux dates -> STOP (numéros DJI répétés d'un vol à l'autre), rien écrit : " + m12
    # 13. nom périmé : l'identité porte l'ancien nom coupé 0003_V, le top le nom entier -> STOP, rien écrit
    #     Pourquoi : sans arrêt, la piste déjà identifiée (dugong9) deviendrait « inconnu » sans aucun message.
    entier = "DJI_20251110105329_0003_V"
    r13 = os.path.join(t, "c13", "recadrages"); os.makedirs(r13)
    ecrire(os.path.join(r13, "recadrages_orientes.csv"),
           [dict(video=entier, piste="5", image=1, temps_s=0.1, fichier_recadrage="a.png", fichier_masque="a.npy")])
    top13 = os.path.join(t, "top13.csv")
    ecrire(top13, [dict(video=entier, piste="5", image=1, temps_s=0.1)])
    try:
        P.main(["--top-csv", top13, "--recadrages", r13, "--identites-base", base, "--sortie", os.path.join(t, "s13")]); m13 = ""
    except SystemExit as e:
        m13 = str(e)
    assert "nom périmé" in m13 and entier in m13 and not os.path.exists(os.path.join(t, "s13")), "13. nom périmé -> STOP : " + m13
    D = P.noms_en_double
    assert D({"DJI_0507": "M60"}, {"DJI_0507_M60"}) == [("DJI_0507", "DJI_0507_M60")], "13. nom sans vol contre le même avec son vol : périmé"
    assert D({"0003_V": ""}, {"DJI_20251110105329_0003_V_M49"}) == [("0003_V", "DJI_20251110105329_0003_V_M49")], "13. vol inconnu : périmé"
    assert D({"0003_V": "M57"}, {"DJI_20251110105329_0003_V_M49"}) == [], "13. même numéro, autre vol (M57 noté, M49 dans le nom) : pas d'arrêt"
    assert D({}, {"DJI_0972", "DJI_0972_M164", "0003_V", "DJI_20251111074616_0003_V_M63"}) == [], "13. noms du TOP entre eux (dossiers FLAIR réels) : jamais d'arrêt"
    assert D({"DJI_0972": "M67"}, {"DJI_0972", "DJI_0972_M164"}) == [], "13. nom des identités présent dans le top : pas d'arrêt"
    assert D({"DJI_0042_M171": "M171"}, {"20260508_DJI_0042"}) == [("DJI_0042_M171", "20260508_DJI_0042")], "13. ancien nom avec _M<n> contre <date>_<nom> : périmé"
    assert D({"20260214_DJI_0972": "M67"}, {"20260509_DJI_0972"}) == [], "13. même nom à deux dates : pas d'arrêt"
    # 14. en-tête seul : aucun animal connu
    miss14 = os.path.join(t, "man14")
    dossier_video(miss14, "20251105", entier, "MAN_M4_X_M49_F1")
    seul = os.path.join(t, "entete_seul.csv")
    with open(seul, "w") as f:
        f.write("video,piste,animal,vol,source\n")
    s14 = os.path.join(t, "s14")
    P.main(["--top-csv", top13, "--recadrages", r13, "--identites-base", seul, "--sortie", s14, "--resultats-racine", miss14])
    assert [(l["video"], l["piste"], l["animal"], l["vol"]) for l in P.lire(os.path.join(s14, "identites_pistes.csv"))] == [(entier, "5", "inconnu", "M49")], "14. en-tête seul"
    # 15. cases vides, majuscule, espaces
    sale = os.path.join(t, "sale.csv")
    ecrire(sale, [dict(video="A", piste=str(i), animal=a, vol="M1", source="") for i, a in enumerate(["", "Inconnu", " inconnu ", " dugong9 "])])
    attendu = ["inconnu", "inconnu", "inconnu", "dugong9"]
    assert [l["animal"] for l in lire_identites(sale)] == attendu, "15. noms normalisés"
    ecrire(sale, [dict(video="0003_V", piste="5", animal="", vol="M57", source="x")])
    s15 = os.path.join(t, "s15")
    ecrire(top, [dict(video="DJI_0001", piste="1", image=1, temps_s=0.1)])
    dossier_video(os.path.join(t, "man15"), "20251105", "DJI_0001", "MAN_M4_X_M63_F1")
    P.main(["--top-csv", top, "--recadrages", r1, "--identites-base", sale, "--sortie", s15, "--resultats-racine", os.path.join(t, "man15")])
    assert [l["animal"] for l in P.lire(os.path.join(s15, "identites_pistes.csv"))] == ["inconnu", "inconnu"], "15. fichier écrit pour le matching"
    ecrire(sale, [dict(video="A", piste="1", Animal="dugong9", vol="M1", source="")])
    try:
        lire_identites(sale); m16 = ""
    except SystemExit as e:
        m16 = str(e.code)
    assert "colonne animal absente" in m16, "16. colonne animal mal écrite -> STOP"
print("OK (16 contrôles)")
