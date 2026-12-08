#!/bin/bash
# Rôle   : choisit les meilleures images de chaque piste, vidéo par vidéo.
# Entrée : les masques de FLAIR et la vidéo d'origine.
# Sortie : <vidéo>/2_frame_selection/ : seuils/, recadrages/, mesures/, score/, chaine.log.
# Usage  : bash lancer_selection.sh <nom> [<nom> ...]
set -e
[ $# -gt 0 ] || { echo "Usage : bash lancer_selection.sh <nom> [<nom> ...]" >&2; exit 2; }
CODE=$(cd "$(dirname "$0")" && pwd)          # code/etapes/2_frame_selection
PY=${PY:-$CODE/../../../../venv_sift/bin/python}   # truel/venv_sift (requirements.txt)
dossier() { "$PY" "$CODE/../../config/chemins.py" "$1" "$2"; }   # dossier d'une étape pour une vidéo
# une sélection finie et plus récente que les masques est gardée telle quelle
a_jour() { grep -q "=== FIN NORMALE" "$1/chaine.log" 2>/dev/null && ! [ "$(dossier flair "$2")/infos_masques/infos_masques.csv" -nt "$1/chaine.log" ]; }
for nom in "$@"; do      # tout est vérifié avant le premier calcul
    S=$(dossier selection "$nom")
    if a_jour "$S" "$nom"; then echo "STOP : $S existe déjà (rien n'est écrasé) : le renommer à la main pour refaire." >&2; exit 3; fi
done
for nom in "$@"; do
    S=$(dossier selection "$nom")
    if [ -e "$S" ]; then
        cote="${S}_ancien_$(date +%Y-%m-%d_%Hh%M%S)"
        mv "$S" "$cote"                  # sélection interrompue ou plus ancienne que les masques : rien n'est supprimé
        echo "ancienne sélection mise de côté : $cote"
    fi
    mkdir -p "$S"
    LOG="$S/chaine.log"
    echo "=== chaîne score : $nom ($(date '+%Y-%m-%d %H:%M:%S')) ; empreintes : $(cd "$CODE" && sha256sum seuils_absolus_masques.py orienter_masques.py forme_masques.py recadrages_orientes.py mesures_zone.py score_simple.py | cut -c1-16 | tr '\n' ' ')" | tee "$LOG"
    echo "--- 1. seuils absolus sur les masques en 1920 ($(date +%H:%M:%S))" | tee -a "$LOG"
    "$PY" -u "$CODE/seuils_absolus_masques.py" "$nom" --sortie "$S/seuils" < /dev/null >> "$LOG" 2>&1
    if [ "$(wc -l < "$S/seuils/masques_apres_seuils_absolus.csv")" -le 1 ]; then
        echo "=== FIN NORMALE : aucune image ne passe les seuils absolus" | tee -a "$LOG"
        continue
    fi
    echo "--- 2. recadrages 4K orientés ($(date +%H:%M:%S))" | tee -a "$LOG"
    "$PY" -u "$CODE/recadrages_orientes.py" --masques-csv "$S/seuils/masques_apres_seuils_absolus.csv" --sortie "$S/recadrages" < /dev/null >> "$LOG" 2>&1
    echo "--- 3. mesures des critères ($(date +%H:%M:%S))" | tee -a "$LOG"
    "$PY" -u "$CODE/mesures_zone.py" --recadrages-dossier "$S/recadrages" --sortie "$S/mesures" --threads 8 < /dev/null >> "$LOG" 2>&1
    echo "--- 4. score à poids égaux + top 10 % par piste ($(date +%H:%M:%S))" | tee -a "$LOG"
    if ! "$PY" -u "$CODE/score_simple.py" --mesures-dossier "$S/mesures" --sortie "$S/score" --reflets-max 8 < /dev/null >> "$LOG" 2>&1; then
        grep -q "aucune image notée" "$LOG" || exit 1      # toute autre erreur arrête la chaîne
        echo "aucune image avec moins de 8 % de reflets" | tee -a "$LOG"
    fi
    echo "=== FIN NORMALE ($(date '+%H:%M:%S'))" | tee -a "$LOG"
done
