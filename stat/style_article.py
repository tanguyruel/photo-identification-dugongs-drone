"""Rôle   : style « article » commun aux graphes matplotlib (et aux tableaux Word) : police, couleurs, nombres.
Entrée : des figures ou des tableaux construits par les scripts de stat/.
Sortie : les fichiers PNG, PDF ou DOCX demandés.
Usage  : importé par article.py ; test : python3 style_article.py [dossier] [--pdf]   (données fictives)
Graphes : matplotlib seul. Tableaux : python-docx. PDF d'un tableau : Microsoft Word sur Mac.
"""
import subprocess
import textwrap
from pathlib import Path

POLICE = ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"]  # repli pour un serveur Linux
NOIR = "#000000"
OUI, NON = "#0072B2", "#E69F00"  # oui bleu, non orange (paire validée pour le daltonisme)
DEGRADE = "viridis"              # mesure continue : dégradé, jamais de classes


def nombre(x, decimales=1, signe=False):
    """Nombre à la française : virgule décimale, signe moins typographique."""
    texte = f"{x:+.{decimales}f}" if signe else f"{x:.{decimales}f}"
    return texte.replace(".", ",").replace("-", "−")


def figure(largeur_cm=16, hauteur_cm=9):
    """Applique le style et rend (fig, ax) à la taille voulue dans la page."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": POLICE, "mathtext.fontset": "stix",
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 9,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.linewidth": 0.8, "axes.edgecolor": NOIR, "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 1.2,
        "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })
    return plt.subplots(figsize=(largeur_cm / 2.54, hauteur_cm / 2.54))


def virgules(ax, x=True, y=True):
    """Virgule décimale sur les graduations. Ne pas l'appliquer à un axe de catégories."""
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    if x:
        ax.xaxis.set_major_formatter(f)
    if y:
        ax.yaxis.set_major_formatter(f)


def barres(ax, categories, effectifs, couleurs):
    """Barres verticales en effectifs, contour noir, effectif écrit au-dessus."""
    b = ax.bar(categories, effectifs, color=couleurs, edgecolor=NOIR, linewidth=0.8, width=0.6)
    ax.bar_label(b, labels=[nombre(v, 0) for v in effectifs], padding=2)
    return b


def enregistrer(fig, chemin, numero=None, legende=""):
    """Écrit chemin.png et chemin.pdf. Avec un numéro, ajoute « Figure N. légende » sous le graphe."""
    import matplotlib.pyplot as plt
    chemin = Path(chemin)
    if numero is not None:
        debut = f"Figure {numero}."
        texte = textwrap.fill(f"{debut} {legende}", width=int(fig.get_figwidth() * 16))
        gras = rf"$\mathbf{{Figure\ {numero}.}}$"
        fig.text(0, -0.02, texte.replace(debut, gras, 1), ha="left", va="top")
    chemin.parent.mkdir(parents=True, exist_ok=True)
    for extension in (".png", ".pdf"):
        fig.savefig(chemin.with_suffix(extension))
    plt.close(fig)


def tableau(chemin, titre, colonnes, lignes, groupes=(), notes=(), numero=1, largeur_libelle=6.0):
    """Écrit un tableau Word à trois filets (et le même en .tsv).

    Args:
        chemin: fichier .docx de sortie.
        titre: phrase après « Tableau N. ».
        colonnes: en-têtes, la colonne des libellés comprise.
        lignes: liste de (libellé, cellules) ; cellules = None pour un titre de partie ;
            une cellule est un texte, ou (texte, True) pour le mettre en gras.
        groupes: liste de (première colonne, dernière colonne, titre), à partir de 1.
        notes: phrases sous le tableau.
    """
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    cellule_en_paire = lambda c: c if isinstance(c, tuple) else (c, False)
    for libelle, cellules in lignes:
        assert cellules is None or len(cellules) == len(colonnes) - 1, f"{libelle} : nombre de cellules faux"

    chemin = Path(chemin)
    doc = Document()
    page = doc.sections[0]
    paysage = len(colonnes) > 4
    large, haut = (29.7, 21.0) if paysage else (21.0, 29.7)
    if paysage:
        page.orientation = WD_ORIENT.LANDSCAPE
    page.page_width, page.page_height = Cm(large), Cm(haut)
    page.left_margin = page.right_margin = Cm(1.5)
    page.top_margin = page.bottom_margin = Cm(1.2)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = POLICE[0], Pt(9)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.line_spacing = 1.0

    p = doc.add_paragraph()
    p.add_run(f"Tableau {numero}. ").bold = True
    p.add_run(titre)
    p.paragraph_format.space_after = Pt(6)

    entetes = 2 if groupes else 1
    t = doc.add_table(rows=entetes, cols=len(colonnes))
    t.autofit = False

    def ecrire(cellule, texte, gras=False, italique=False, centre=False, retrait=0.0):
        cellule.text = ""
        para = cellule.paragraphs[0]
        run = para.add_run(texte)
        run.bold, run.italic = gras, italique
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER if centre else WD_ALIGN_PARAGRAPH.LEFT
        para.paragraph_format.left_indent = Cm(retrait)

    def filet(cellules, cote, epaisseur):  # épaisseur en huitièmes de point
        for c in cellules:
            proprietes = c._tc.get_or_add_tcPr()
            bords = proprietes.find(qn("w:tcBorders"))
            if bords is None:
                bords = proprietes.makeelement(qn("w:tcBorders"), {})
                proprietes.append(bords)
            trait = bords.makeelement(qn(f"w:{cote}"), {qn("w:val"): "single", qn("w:sz"): str(epaisseur),
                                                         qn("w:color"): "000000"})
            bords.insert(0 if cote == "top" else len(bords), trait)  # Word attend top avant bottom

    for i, (cellule, texte) in enumerate(zip(t.rows[entetes - 1].cells, colonnes)):
        ecrire(cellule, texte, centre=i > 0)
    for premiere, derniere, texte in groupes:
        groupe = t.rows[0].cells[premiere].merge(t.rows[0].cells[derniere])
        ecrire(groupe, texte, centre=True)
        filet([groupe], "bottom", 4)

    sous_partie = False
    for libelle, cellules in lignes:
        r = t.add_row().cells
        if cellules is None:
            entier = r[0].merge(r[-1])
            ecrire(entier, libelle, italique=True)
            entier.paragraphs[0].paragraph_format.space_before = Pt(4)
            sous_partie = True
            continue
        ecrire(r[0], libelle, retrait=0.3 if sous_partie else 0.0)
        for cellule, valeur in zip(r[1:], cellules):
            texte, gras = cellule_en_paire(valeur)
            ecrire(cellule, texte, gras, centre=True)

    filet(t.rows[0].cells, "top", 12)
    filet(t.rows[entetes - 1].cells, "bottom", 6)
    filet(t.rows[-1].cells, "bottom", 12)
    utile = large - 3.0
    autres = (utile - largeur_libelle) / (len(colonnes) - 1)
    for r in t.rows:
        for i, cellule in enumerate(r.cells):
            cellule.width = Cm(largeur_libelle if i == 0 else autres)

    for i, colonne in enumerate(t.columns):  # grille du tableau, lue par les autres logiciels que Word
        colonne.width = Cm(largeur_libelle if i == 0 else autres)

    for i, note in enumerate(notes):
        para = doc.add_paragraph()
        para.add_run(note).font.size = Pt(8)
        para.paragraph_format.space_before = Pt(5 if i == 0 else 1)

    chemin.parent.mkdir(parents=True, exist_ok=True)
    doc.save(chemin)
    enTSV = [colonnes] + [[libelle] + ([cellule_en_paire(c)[0] for c in cellules] if cellules else [])
                          for libelle, cellules in lignes]
    chemin.with_suffix(".tsv").write_text(
        "".join("\t".join(x.replace("\n", " ") for x in ligne) + "\n" for ligne in enTSV), encoding="utf-8")
    return chemin


_EXPORT = '''on run argv
  set nom to item 3 of argv
  with timeout of 90 seconds
    tell application "Microsoft Word"
      repeat with i from (count of documents) to 1 by -1
        if name of document i is nom then
          if not (saved of document i) then error "document ouvert et modifié : l'enregistrer ou le fermer d'abord"
          close document i saving no
        end if
      end repeat
      open POSIX file (item 1 of argv)
      delay 4
      save as document nom file name (item 2 of argv) file format format PDF
      delay 2
      if name of document 1 is nom then close document 1 saving no
    end tell
  end timeout
end run'''


def exporter_pdf(docx):
    """PDF par Word (Mac). Ne ferme que le document exporté, jamais un document modifié."""
    docx = Path(docx).resolve()
    pdf = docx.with_suffix(".pdf")
    pdf.unlink(missing_ok=True)  # Word échoue à écraser un PDF existant
    subprocess.run(["osascript", "-e", _EXPORT, str(docx), str(pdf), docx.name], check=True)
    assert pdf.exists(), "Word n'a pas écrit le PDF"
    return pdf


if __name__ == "__main__":
    import sys
    import tempfile

    args = [a for a in sys.argv[1:] if a != "--pdf"]
    d = Path(args[0]) if args else Path(tempfile.mkdtemp())
    assert nombre(-1.27) == "−1,3" and nombre(2, signe=True) == "+2,0"

    fig, ax = figure(9, 6.5)
    barres(ax, ["Oui", "Non"], [12, 7], [OUI, NON])
    ax.set_ylabel("Nombre d'images")
    enregistrer(fig, d / "exemple_figure", 1, "Exemple fictif : images dans lesquelles l'animal est visible en entier.")

    docx = tableau(
        d / "exemple_tableau.docx", "Exemple fictif : trois mesures par vidéo.",
        ["Mesure", "Vidéo A", "Vidéo B"],
        [("Netteté", None), ("Score moyen", [(nombre(0.81, 2), True), nombre(0.42, 2)]), ("Images", ["12", "7"])],
        notes=["Gras : critère atteint. Données inventées pour le test."])
    assert (d / "exemple_figure.png").stat().st_size > 5000 and "0,81" in docx.with_suffix(".tsv").read_text("utf-8")
    if "--pdf" in sys.argv:
        exporter_pdf(docx)
    print("TEST OK :", d)
