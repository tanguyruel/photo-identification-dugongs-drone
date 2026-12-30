#!/usr/bin/env bash
# Rôle   : lance tous les tests du dépôt et dit lesquels échouent.
# Entrée : les fichiers test_*.py du dépôt, sur données fictives ; rien n'est envoyé au serveur. Marche avec ou sans .git.
# Sortie : une ligne OK ou ÉCHEC par test, puis le nombre d'échecs.
# Usage  : bash tests/tester_tout.sh [python]
PY="${1:-python3}"
cd "$(dirname "$0")/.."                 # la racine du dépôt
echecs=0
lancer() {   # lance un test ; $1 = fichier, $2 = option éventuelle (--test pour les autotests)
    if "$PY" -B "$@" > /dev/null 2>&1; then echo "OK    $*"; else echo "ÉCHEC $*   (relancer : $PY $*)"; echecs=$((echecs + 1)); fi
}
for t in $(find . -name 'test_*.py' -not -path './venv*' -not -path './.git/*' | sed 's|^\./||' | sort); do lancer "$t"; done
lancer config/chemins.py --test                              # autotests intégrés aux programmes
lancer etapes/4_matching/tableau_candidates.py --test
lancer etapes/4_matching/tableau_pistes.py --test
lancer stat/8_matching_inter/tableau_pistes/carte_des_pistes.py --test
lancer etapes/3_sift/boite_cicatrice_sift.py --autotest
lancer etapes/3_sift/sift_avec_boites.py --autotest        # étapes 3 et 4 avec une boîte, sur images inventées
# les programmes FLAIR demandent un GPU et aucun test ne les importe : au moins, tout .py doit se compiler
if "$PY" -B -c 'import os
for d, sous, fichiers in os.walk("."):
    sous[:] = [x for x in sous if not x.startswith((".git", "venv", "resultats", "checkpoints", "divers"))]
    for f in fichiers:
        if f.endswith(".py"):
            p = os.path.join(d, f)
            compile(open(p, encoding="utf-8").read(), p, "exec")'; then echo "OK    compilation de tous les .py"
else echo "ÉCHEC compilation"; echecs=$((echecs + 1)); fi
echo "$echecs échec(s)"
exit $((echecs > 0))
