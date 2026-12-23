"""Rôle   : vérifie les scripts de figures de stat/ : en-tête, import sans données, et dossier où ils écrivent.
Entrée : les scripts de stat/ et un faux dossier de travail, créé par le test.
Sortie : « OK » ; arrêt au premier contrôle raté.
Usage  : python tests/test_stat.py
"""
import glob, os, re, subprocess, sys, tempfile

DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
t = tempfile.TemporaryDirectory()
os.environ["PHOTOID_RACINE"] = t.name          # faux dossier de travail : les figures doivent y aller, pas dans le dépôt
os.environ["MPLBACKEND"] = "Agg"

scripts = sorted(glob.glob(os.path.join(DEPOT, "stat", "**", "*.py"), recursive=True))
assert len(scripts) >= 47, f"{len(scripts)} scripts seulement dans stat/"

# 1. En-tête de 4 lignes (Rôle, Entrée, Sortie, Usage). Pourquoi : c'est la règle du dépôt, elle dit comment lancer chaque script.
for s in scripts:
    with open(s, encoding="utf-8") as f:
        tete = f.read(3000)
    manque = [m for m in ("Rôle", "Entrée", "Sortie", "Usage") if not re.search(rf"^(\"\"\")?{m}\s*:", tete, re.M)]
    assert not manque, f"{os.path.relpath(s, DEPOT)} : en-tête sans {manque}"
    # 2. Plus aucun chemin « trois dossiers au-dessus du script » : il valait le dossier de travail hors du dépôt seulement.
    assert '"..", "..", ".."' not in open(s, encoding="utf-8").read(), s

# 3. Chaque script s'importe seul, comme lancé à la main : un processus par script, lancé hors du dépôt, sans
#    PYTHONPATH ; seul son propre dossier est sur le chemin. Il doit écrire dans <RACINE>/stat/<étape>/<mesure>, hors du dépôt.
#    Les scripts sans « if __name__ » (contraste, profondeur, solidité, Lowe) tracent dès l'import : seulement compilés.
IMPORTER = ("import importlib.util, sys; s = sys.argv[1]; sys.path.insert(0, sys.argv[2]); "
            "spec = importlib.util.spec_from_file_location('essai', s); m = importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(m); print(getattr(m, 'FIGURES', ''))")
env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
for s in scripts:
    texte = open(s, encoding="utf-8").read()
    if "if __name__" not in texte:
        compile(texte, s, "exec")
        continue
    dossier = os.path.dirname(s)
    r = subprocess.run([sys.executable, "-c", IMPORTER, s, dossier], cwd=t.name, env=env, capture_output=True, text=True)
    assert r.returncode == 0, f"{os.path.relpath(s, DEPOT)} ne s'importe pas seul :\n{r.stderr[-800:]}"
    figures = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    if figures:
        attendu = os.path.join(t.name, os.path.relpath(dossier, DEPOT))
        assert os.path.realpath(figures) == os.path.realpath(attendu), f"{s} : écrit dans {figures}, attendu {attendu}"
print("OK", len(scripts), "scripts de stat/")
