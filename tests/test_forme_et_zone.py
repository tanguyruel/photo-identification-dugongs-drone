#!/usr/bin/env python3
"""Rôle   : vérifie le retrait des nageoires, la zone du dos et le contact avec le bord.
Entrée : des données fictives, créées par le test.
Sortie : des lignes « OK » ; arrêt au premier contrôle raté.
Usage  : python tests/test_forme_et_zone.py
"""
import os, sys
import numpy as np
import cv2

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "etapes", "2_frame_selection")))
import forme_masques as S


def verifier(condition, message):
    """Affiche OK ou STOP pour message ; arrête le test si condition est fausse."""
    print(("OK   " if condition else "STOP ") + message)
    if not condition:
        sys.exit(1)


def corps700(nageoires=False, morsure=False):
    """Rend le masque fictif d'un corps vu du dessus à 700 px (ellipse 300 x 100), avec ou sans nageoires et morsure."""
    m = np.zeros((340, 700), np.uint8)
    cv2.ellipse(m, (350, 170), (300, 100), 0, 0, 360, 1, -1)
    if nageoires:
        for sg in (1, -1):
            cv2.fillPoly(m, [np.array([(300, 170 + sg * 92), (340, 170 + sg * 98), (262, 170 + sg * 175)], np.int32)],
                         1)
    if morsure:
        m[70:125, 380:480] = 0
    return m


# 1. FORME sans nageoires : les nageoires ne baissent plus la solidité ; un vrai creux la baisse toujours
#    Pourquoi : des nageoires visibles ne baissent pas la solidité ; un vrai creux dans le masque la baisse.
s_plain_brut = S.forme_sans_nageoires(corps700(), part=0)
s_fins_brut = S.forme_sans_nageoires(corps700(nageoires=True), part=0)
s_plain = S.forme_sans_nageoires(corps700())
s_fins = S.forme_sans_nageoires(corps700(nageoires=True))
s_bite = S.forme_sans_nageoires(corps700(morsure=True))
verifier(s_fins_brut < s_plain_brut - 0.03,
         "sans ouverture, les nageoires baissent la solidité (%.3f contre %.3f) : le défaut de la version 1" % (s_fins_brut, s_plain_brut))
verifier(abs(s_fins - s_plain) < 0.015, "avec l'ouverture, solidité %.3f avec nageoires, contre %.3f sans" % (s_fins, s_plain))
verifier(s_bite < s_plain - 0.02, "un vrai creux reste pénalisé après l'ouverture (solidité %.3f contre %.3f)" % (s_bite, s_plain))

# 2. Masque ramené à une largeur commune
#    Pourquoi : la forme se mesure de la même façon quelle que soit la taille du masque.
grand, petit = S.masque_commun(corps700()), S.masque_commun(cv2.resize(corps700(), (350, 170),
                                                                       interpolation=cv2.INTER_NEAREST))
verifier(abs(np.ptp(np.nonzero(grand.any(axis=0))[0]) + 1 - S.FORME_LARGEUR_PX) <= 1 and abs(np.ptp(np.nonzero(petit.any(axis=0))[0]) + 1 - S.FORME_LARGEUR_PX) <= 1,
         "masque ramené à %d px de large, qu'il fasse 600 ou 300 px au départ" % S.FORME_LARGEUR_PX)
verifier(abs(S.forme_sans_nageoires(grand) - S.forme_sans_nageoires(petit)) < 0.01,
         "même solidité à 600 et à 300 px de large (%.3f ; %.3f)" % (S.forme_sans_nageoires(grand),
                                                                     S.forme_sans_nageoires(petit)))

# 3. Filtre « animal coupé par le bord de l'image » (seuil de 2 % écrit AVANT de voir les chiffres)
#    Pourquoi : un animal coupé par le bord est écarté par seuils_absolus_masques.py.
m_n = corps700()
ys, xs = np.nonzero(m_n)
grande = (1920, 1080)
# le bas du masque touche le bas de l'image : l'animal est coupé par le bord
au_bord = (100, grande[1] - 1 - ys.max())
coupe = S.contact_bord_pct(m_n, au_bord, grande)
verifier(S.contact_bord_pct(m_n, (500, 500), grande) == 0.0, "bord : animal au milieu de l'image -> contact 0 %")
verifier(coupe > S.CONTACT_BORD_MAX_PCT,
         "bord : masque contre le bas de l'image -> %.1f %% du contour au contact (seuil %.0f %%)" % (coupe, S.CONTACT_BORD_MAX_PCT))
verifier(S.contact_bord_pct(m_n, (100, au_bord[1] - S.DISTANCE_BORD), grande) == 0.0,
         "bord : à plus de %d px du bord (près, mais pas coupé) -> 0 %%" % S.DISTANCE_BORD)
verifier(S.contact_bord_pct(m_n, (-xs.min() - 20, 500), grande) > S.CONTACT_BORD_MAX_PCT, "bord : coupé à gauche aussi")
# 4. Masque vide
#    Pourquoi : un masque vide donne « non calculable » (nan), jamais une fausse valeur 0.
vide = np.zeros((50, 50), bool)
verifier(np.isnan(S.contact_bord_pct(vide, (0, 0), (1920, 1080))) and np.isnan(S.forme_sans_nageoires(vide)),
         "masque vide : non calculable (nan), pas 0")
# 5. ZONE DU DOS sur une ellipse 600 x 200 : de 10 à 90 % de la longueur depuis la tête, 80 % de la largeur locale
#    Pourquoi : c'est là que sont mesurés les 4 critères et les reflets.
def ellipse(demi_longueur, demi_largeur, forme=(600, 1400)):
    """Rend une ellipse booléenne de demi-axes demi_longueur, demi_largeur au centre d'une image de taille forme."""
    m = np.zeros(forme, np.uint8)
    cv2.ellipse(m, (forme[1] // 2, forme[0] // 2), (demi_longueur, demi_largeur), 0, 0, 360, 1, -1)
    return m > 0


mesure = S.ZONES["mesure"]
m = ellipse(300, 100)
zc = S.zone_de_mesure(m, **mesure)
cols = np.nonzero(zc.any(axis=0))[0]
corps_x = np.nonzero(m.any(axis=0))[0]
x1, L = corps_x.max() + 1, corps_x.max() + 1 - corps_x.min()
centre_col = (cols.min() + cols.max()) // 2
verifier(not (zc & ~m).any(), "zone dans le masque")
verifier(abs((x1 - cols.max()) - 0.10 * L) <= 3 and abs((x1 - cols.min()) - 0.90 * L) <= 3, "zone de 10 à 90 % depuis la tête (à 3 px près)")
verifier(abs(int(zc[:, centre_col].sum()) - 160) <= 4, "largeur au centre = 80 %% de la largeur locale (%d px pour 160)" % zc[:, centre_col].sum())
large = S.zone_de_mesure(m, fenetre=mesure["fenetre"], largeur=0.0)
verifier(int(large[:, centre_col].sum()) > 185, "sensibilité : sans la règle de largeur la zone s'élargit, le contrôle ci-dessus le verrait")

# 6. Même part du corps à une autre échelle, zone retournée avec le corps
#    Pourquoi : le zoom et le sens de l'animal ne changent pas la partie mesurée.
m2 = ellipse(150, 50, forme=(300, 700))
verifier(abs(zc.sum() / m.sum() - S.zone_de_mesure(m2, **mesure).sum() / m2.sum()) < 0.02, "même part de surface à deux échelles")
verifier(int((S.zone_de_mesure(m[:, ::-1].copy(), **mesure) != zc[:, ::-1]).sum()) < 0.01 * zc.sum(), "retournement : la zone se retourne")

# 7. Nageoires : deux barres qui dépassent du corps restent hors de la zone et la changent peu
#    Pourquoi : une nageoire n'est pas le dos.
barres = np.zeros_like(m)
barres[60:100, 650:700] = True
barres[500:540, 650:700] = True
zn = S.zone_de_mesure(m | barres, **mesure)
verifier(not (zn & barres & ~m).any(), "nageoires : aucune dans la zone")
verifier(abs(int(zn.sum()) - int(zc.sum())) < 0.05 * zc.sum(), "nageoires : surface de la zone presque inchangée (écart < 5 %)")

# 8. Masque vide ou minuscule
#    Pourquoi : il ne fait pas planter la chaîne.
verifier(not S.zone_de_mesure(np.zeros((100, 100), bool), **mesure).any(), "masque vide : zone vide")
verifier(S.zone_de_mesure(np.pad(np.ones((3, 5), bool), 20), **mesure).shape == (43, 45), "masque minuscule : pas d'erreur")
print("TOUT EST OK")
