#!/usr/bin/env bash
# Rôle   : lance tous les tests du dépôt et dit lesquels échouent.
# Entrée : les fichiers test_*.py suivis par git, sur données fictives ; rien n'est envoyé au serveur.
# Sortie : une ligne OK ou ÉCHEC par test, puis le nombre d'échecs.
# Usage  : bash tests/tester_tout.sh [python]
PY="${1:-python3}"
cd "$(dirname "$0")/.."                 # la racine du dépôt
echecs=0
lancer() {   # lance un test ; $1 = fichier, $2 = option éventuelle (--test pour les autotests)
    if "$PY" -B "$@" > /dev/null 2>&1; then echo "OK    $*"; else echo "ÉCHEC $*   (relancer : $PY $*)"; echecs=$((echecs + 1)); fi
}
for t in $(git ls-files 'test_*.py' '*/test_*.py'); do lancer "$t"; done
lancer config/chemins.py --test                              # autotests intégrés aux programmes
lancer etapes/4_matching/tableau_candidates.py --test
# les programmes FLAIR demandent un GPU et aucun test ne les importe : au moins, tout .py doit se compiler
if "$PY" -B -c 'import subprocess
for f in subprocess.check_output(["git", "ls-files", "*.py"], text=True).split():
    compile(open(f, encoding="utf-8").read(), f, "exec")'; then echo "OK    compilation de tous les .py"
else echo "ÉCHEC compilation"; echecs=$((echecs + 1)); fi
echo "$echecs échec(s)"
exit $((echecs > 0))
