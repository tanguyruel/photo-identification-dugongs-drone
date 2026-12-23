"""Rôle   : met une figure déjà dessinée au style article (Times, légende au-dessus, nombres à la française), puis l'enregistre.
Entrée : une figure matplotlib déjà dessinée.
Sortie : le PNG (et le PDF) au chemin donné.
Usage  : from article import article ; article(fig, "chemin.png") à la place de fig.savefig.
La légende sous le graphe reprend le titre et les textes de la figure (ou fig._legende = (titre, notes)).
Fichiers voisins nécessaires : style_article.py. Test : python article.py
"""
import math
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import FixedFormatter, FuncFormatter, MultipleLocator, ScalarFormatter

import style_article

style_article.POLICE[3:3] = ["STIXGeneral"]  # police type Times livrée avec matplotlib (serveur Linux)
plt.close(style_article.figure()[0])         # applique les réglages du style article
LARGEUR_CM = 16
MAXI_INTERVALLES = 25  # au-delà, on passe à la puissance de 10 suivante
ECART_PETITS = 0.06    # pouces : écart minimal entre deux petites graduations


def francais(texte):
    """Virgule décimale et signe moins typographique, sans toucher aux noms de fichiers."""
    return re.sub(r"(?<![\w])-(?=\d)", "−", re.sub(r"(?<=\d)\.(?=\d)", ",", texte))


def _decimales(x):
    """Nombre de décimales nécessaires pour écrire x (6 au plus)."""
    for d in range(7):
        if abs(round(x, d) - x) < 1e-9 * max(1.0, abs(x)):
            return d
    return 6


def _formateur(axe):
    """Graduations d'un axe : même nombre de décimales partout (0,0 ; 0,5 ; 1,0), espace fine entre les milliers."""
    def formater(v, _):
        d = max((_decimales(t) for t in axe.get_majorticklocs()), default=0)
        v = round(v, d) + 0.0  # « + 0.0 » évite « −0,0 »
        return francais(f"{v:,.{d}f}".replace(",", "\u202f"))
    return FuncFormatter(formater)


def _mord(fig, grille):
    """Dit si une rangée de graphes recouvre la rangée du dessous."""
    fig.canvas.draw()
    rendu = fig.canvas.get_renderer()
    rangees = {}
    for ax in fig.axes:
        case = ax.get_subplotspec()
        if case is not None and case.get_gridspec() is grille:
            rangees.setdefault(case.rowspan.start, []).append(ax.get_tightbbox(rendu))
    ordre = [rangees[i] for i in sorted(rangees)]
    return any(min(b.y0 for b in haut) < max(b.y1 for b in bas) + 0.03 * fig.dpi for haut, bas in zip(ordre, ordre[1:]))


def _ecarter(fig):
    """Écarte les rangées, et grandit la figure, jusqu'à ce que les textes ne se touchent plus."""
    grilles = {ax.get_subplotspec().get_gridspec() for ax in fig.axes if ax.get_subplotspec() is not None}
    for grille in grilles:
        espace = grille.hspace if grille.hspace is not None else 0.2
        for _ in range(20):
            if grille.nrows < 2 or not _mord(fig, grille):
                break
            espace += 0.08
            grille.update(hspace=espace)
            fig.set_size_inches(fig.get_figwidth(), fig.get_figheight() * 1.04)
    fig.canvas.draw()


def _se_touchent(fig, axe, rang):
    """Dit si deux nombres voisins d'un axe (rang 0 : horizontal) se chevauchent."""
    fig.canvas.draw()
    bas, haut = sorted(axe.get_view_interval())
    marge = (haut - bas) * 1e-6
    boites = [t.label1.get_window_extent() for t in axe.get_major_ticks()
              if bas - marge <= t.get_loc() <= haut + marge and t.label1.get_visible() and t.label1.get_text()]
    ecart = 0.02 * fig.dpi if rang == 0 else 0
    boites.sort(key=lambda b: (b.x0, b.y0)[rang])
    return any((b.x0, b.y0)[rang] - (a.x1, a.y1)[rang] < ecart for a, b in zip(boites, boites[1:]))


def _faire_de_la_place(fig, axe, rang):
    """Évite de ne garder qu'un ou deux nombres : figure plus haute, ou nombres en 8 pt à l'horizontale.

    Returns:
        bool: les nombres ne se touchent plus. Sinon la figure reste comme avant.
    """
    largeur, hauteur = fig.get_size_inches()
    for essai in (1.15, 1.32):
        if rang == 0:
            axe.set_tick_params(labelsize=8)
        else:
            fig.set_size_inches(largeur, hauteur * essai)
        if not _se_touchent(fig, axe, rang):
            return True
    fig.set_size_inches(largeur, hauteur)
    axe.set_tick_params(labelsize=9)
    return False


def _graduer(fig, ax, axe, rang):
    """Graduations de 1 en 1 ou de 10 en 10 (ou 0,1, 100…), avec de petites graduations.

    Les axes à noms (catégories) et les échelles logarithmiques ne changent pas.
    """
    formateur = axe.get_major_formatter()
    # set_yticks(positions, noms) range les noms dans un FuncFormatter : on le reconnaît à sa méthode
    choisis = getattr(getattr(getattr(formateur, "func", None), "func", None), "__name__", "") == "_format_with_dict"
    noms = choisis or isinstance(formateur, FixedFormatter) or type(formateur).__name__ == "StrCategoryFormatter"
    if axe.get_scale() != "linear" or noms:
        return
    if len(axe.get_majorticklocs()) == 0:  # axe sans graduation (petit côté d'une barre de couleurs)
        return
    bas, haut = sorted(axe.get_view_interval())
    if haut <= bas:
        return
    pas = 10.0 ** math.ceil(math.log10((haut - bas) / MAXI_INTERVALLES) - 1e-9)
    axe.set_major_locator(MultipleLocator(pas))
    while pas * 10 < haut - bas and _se_touchent(fig, axe, rang):
        peu = math.floor(haut / (pas * 10)) - math.ceil(bas / (pas * 10)) + 1 < 3
        if peu and _faire_de_la_place(fig, axe, rang):
            break
        pas *= 10
        axe.set_major_locator(MultipleLocator(pas))
    cadre = ax.get_position()
    longueur = (cadre.width * fig.get_figwidth(), cadre.height * fig.get_figheight())[rang]
    for parts in (10, 5, 2):
        if longueur * pas / (haut - bas) / parts >= ECART_PETITS:
            axe.set_minor_locator(MultipleLocator(pas / parts))
            break


def _axes_sans_nom(fig):
    """Liste les axes qui montrent des nombres ou des noms sans avoir de titre d'axe."""
    fig.canvas.draw()
    fautes = []
    for numero, ax in enumerate(fig.axes):
        if not (ax.get_visible() and ax.axison):
            continue
        for lettre in "xy":
            axe = getattr(ax, lettre + "axis")
            if not (axe.get_visible() and any(t.get_visible() and t.get_text() for t in axe.get_ticklabels())):
                continue
            partages = getattr(ax, f"get_shared_{lettre}_axes")().get_siblings(ax)
            commun = getattr(fig, f"_sup{lettre}label", None)
            if commun is None and not any(getattr(a, f"get_{lettre}label")().strip() for a in partages):
                fautes.append(f"graphe {numero + 1} « {ax.get_title()} », axe {lettre}")
    return fautes


def article(fig, chemin):
    """Redimensionne à 16 cm, unifie le texte, place titre et notes au-dessus du graphe (sous le graphe si fig._legende_en_haut = False), écrit PNG et PDF.

    Args:
        fig: figure matplotlib terminée.
        chemin: fichier de sortie .png.
    """
    titre, notes = getattr(fig, "_legende", ("", ""))
    if fig._suptitle is not None:
        titre = titre or fig._suptitle.get_text()
        fig._suptitle.remove()
        fig._suptitle = None
    for texte in list(fig.texts):
        notes += " " + texte.get_text()
        texte.remove()

    echelle = LARGEUR_CM / 2.54 / fig.get_figwidth()
    fig.set_size_inches(fig.get_figwidth() * echelle, fig.get_figheight() * echelle)
    for ax in fig.axes:
        ax.grid(False)
        for ligne in ax.lines:
            ligne.set_linewidth(ligne.get_linewidth() * 0.7)
            ligne.set_markersize(ligne.get_markersize() * 0.7)
        for nuage in ax.collections:
            if hasattr(nuage, "get_sizes") and len(nuage.get_sizes()):
                nuage.set_sizes(nuage.get_sizes() * echelle)
        for axe in (ax.xaxis, ax.yaxis):
            if type(axe.get_major_formatter()) is ScalarFormatter:
                axe.set_major_formatter(_formateur(axe))
    for t in fig.findobj(Text):
        t.set_fontfamily("serif")
        t.set_fontsize(9)
        t.set_fontweight("normal")
        t.set_text(francais(t.get_text()))
    for ax in fig.axes:
        for rang, axe in enumerate((ax.xaxis, ax.yaxis)):
            _graduer(fig, ax, axe, rang)

    _ecarter(fig)
    fautes = _axes_sans_nom(fig)
    if fautes:
        raise ValueError("axe sans nom : " + " ; ".join(fautes))
    cadre = fig.get_tightbbox(fig.canvas.get_renderer())  # en pouces
    largeur = int(cadre.width * 17)                       # caractères de 8 pt par ligne
    # un « \n » dans les notes commence une nouvelle ligne seulement si la légende est en haut
    en_haut = getattr(fig, "_legende_en_haut", True)      # par défaut au-dessus ; False pour la mettre sous le graphe
    if en_haut:
        largeur = int(cadre.width * 21)                   # toute la largeur du graphe
    titre = titre.rstrip(" .:")
    titre += "" if titre.endswith("?") else "."  # un titre en question garde son « ? » ; sinon un point final
    lignes = ["\n".join(textwrap.fill(francais(" ".join(l.split())), largeur) for l in (p.split("\n") if en_haut else [p]))
              for p in (titre, notes) if p.strip(" .")]
    x = cadre.x0 / fig.get_figwidth()
    if en_haut:  # on empile de bas en haut : les notes au ras du graphe, le titre au-dessus
        y = cadre.y1 + 0.1
        for texte, taille, graisse in zip(lignes[::-1], (8, 9)[-len(lignes):], ("normal", "bold")[-len(lignes):]):
            t = fig.text(x, y / fig.get_figheight(), texte, fontsize=taille, fontweight=graisse, va="bottom", linespacing=1.3)
            y = t.get_window_extent(fig.canvas.get_renderer()).y1 / fig.dpi + 0.05
    else:
        haut = fig.text(x, (cadre.y0 - 0.1) / fig.get_figheight(), lignes[0], fontsize=9, fontweight="bold", va="top",
                        linespacing=1.3)
        if len(lignes) > 1:
            bas = haut.get_window_extent(fig.canvas.get_renderer()).y0 / fig.dpi
            fig.text(x, (bas - 0.05) / fig.get_figheight(), lignes[1], fontsize=8, va="top", linespacing=1.3)
    base = str(chemin)[:-4]
    for extension in (".png", ".pdf"):
        fig.savefig(base + extension)
    plt.close(fig)


if __name__ == "__main__":
    import os
    import tempfile

    fig, (haut, bas) = plt.subplots(2, figsize=(13, 3))
    haut.set_xlabel("axe")
    bas.set_title("titre du dessous")
    _ecarter(fig)
    assert not _mord(fig, haut.get_subplotspec().get_gridspec())
    plt.close(fig)
    assert francais("-8.67 ; 0001_V ; 2025-11-05") == "−8,67 ; 0001_V ; 2025-11-05"
    for positions, attendu in (([0, 0.5, 1], ["0,0", "0,5", "1,0"]), ([-0.2, 0, 0.1], ["−0,2", "0,0", "0,1"]),
                               ([0, 1000, 2000], ["0", "1\u202f000", "2\u202f000"]), ([0, 0.01, 0.1], ["0,00", "0,01", "0,10"])):
        fig, ax = plt.subplots()
        ax.set_xticks(positions)
        formateur = _formateur(ax.xaxis)
        assert [formateur(v, 0) for v in positions] == attendu, (positions, [formateur(v, 0) for v in positions])
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(13, 6.8))
    ax.plot([0, 1.5, 3], [0.1, -0.4, 0.3], "o-", label="exemple")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1))
    ax.set_xlabel("temps (s)")
    assert _axes_sans_nom(fig) == ["graphe 1 «  », axe y"], _axes_sans_nom(fig)
    ax.set_ylabel("valeur")
    fig.suptitle("Titre fictif", fontweight="bold")
    fig.text(0.1, 0.02, "Notes fictives. " * 20)
    sortie = os.path.join(tempfile.gettempdir(), "essai_article.png")
    article(fig, sortie)
    assert os.path.getsize(sortie) > 5000
    for titre, attendu in (("Une question ?", "Une question ?"), ("Un constat", "Un constat."), ("Un constat : ", "Un constat.")):
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.plot([0, 1])
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig._legende = (titre, "")
        article(fig, sortie)
        assert attendu in [t.get_text() for t in fig.texts], (titre, [t.get_text() for t in fig.texts])
    for etendue, attendu in ((20, {1, 10}), (60, {10}), (1385, {100, 1000}), (0.4, {0.1})):
        fig, ax = plt.subplots(figsize=(3, 2))
        ax.set_xlim(0, etendue)
        _graduer(fig, ax, ax.xaxis, 0)
        assert round(ax.xaxis.get_major_locator()._edge.step, 6) in attendu, etendue
        assert not _se_touchent(fig, ax.xaxis, 0)
        plt.close(fig)
    fig, barre = plt.subplots(figsize=(5, 0.5))
    fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 1)), cax=barre, orientation="horizontal")
    _graduer(fig, barre, barre.yaxis, 1)
    assert len(barre.get_yticks()) == 0
    plt.close(fig)
    for figsize, lettre, bornes in (((5, 2.1), "y", (-9, 4)), ((4.2, 2), "x", (0.2, 20.8))):
        fig, ax = plt.subplots(figsize=figsize)
        getattr(ax, f"set_{lettre}lim")(*bornes)
        axe = getattr(ax, f"{lettre}axis")
        _graduer(fig, ax, axe, "xy".index(lettre))
        nombres = [v for v in axe.get_majorticklocs() if bornes[0] <= v <= bornes[1]]
        assert len(nombres) >= 3, (lettre, nombres)
        plt.close(fig)
    fig, ax = plt.subplots()
    ax.barh(["a", "b"], [1, 2])
    _graduer(fig, ax, ax.yaxis, 1)
    assert list(ax.get_yticks(minor=True)) == []
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.set_ylim(-1, 30)
    ax.set_yticks(range(30), ["piste %d" % i for i in range(30)])
    _graduer(fig, ax, ax.yaxis, 1)
    fig.canvas.draw()
    assert [t.get_text() for t in ax.get_yticklabels()] == ["piste %d" % i for i in range(30)]
    plt.close(fig)
    print("TEST OK :", sortie)
