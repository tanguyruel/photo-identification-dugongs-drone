#!/bin/bash
# Rôle   : choisit les meilleures images de chaque piste, vidéo par vidéo.
# Entrée : les masques de FLAIR et la vidéo d'origine.
# Sortie : <date>_<vidéo>_2_frame_selection/ : <date>_<vidéo>_seuils/, _recadrages/, _mesures/, _score/, _chaine.log (tous les noms commencent par <date>_<vidéo>).
# Usage  : bash lancer_selection.sh <nom> [<nom> ...]
set -e
[ $# -gt 0 ] || { echo "Usage : bash lancer_selection.sh <nom> [<nom> ...]" >&2; exit 2; }
CODE=$(cd "$(dirname "$0")" && pwd)          # code/etapes/2_frame_selection
PY=${PY:-$CODE/../../../../venv_sift/bin/python}   # truel/venv_sift (requirements.txt)
dossier() { "$PY" "$CODE/../../config/chemins.py" "$1" "$2"; }   # dossier d'une étape pour une vidéo
# une sélection finie et plus récente que les masques est gardée telle quelle
ident() { "$PY" "$CODE/../../config/chemins.py" id "$1"; }       # <date>_<nom> : devant tous les noms
a_jour() { local id; id=$(ident "$2"); grep -q "=== FIN NORMALE" "$1/${id}_chaine.log" 2>/dev/null && ! [ "$(dossier flair "$2")/${id}_infos_masques/${id}_infos_masques.csv" -nt "$1/${id}_chaine.log" ]; }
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
    ID=$(ident "$nom")
    LOG="$S/${ID}_chaine.log"
    echo "=== chaîne score : $nom ($(date '+%Y-%m-%d %H:%M:%S')) ; empreintes : $(cd "$CODE" && sha256sum seuils_absolus_masques.py orienter_masques.py forme_masques.py recadrages_orientes.py mesures_zone.py score_simple.py | cut -c1-16 | tr '\n' ' ')" | tee "$LOG"
    echo "--- 1. seuils absolus sur les masques en 1920 ($(date +%H:%M:%S))" | tee -a "$LOG"
    "$PY" -u "$CODE/seuils_absolus_masques.py" "$nom" --sortie "$S/${ID}_seuils" < /dev/null >> "$LOG" 2>&1
    if [ "$(wc -l < "$S/${ID}_seuils/${ID}_masques_apres_seuils_absolus.csv")" -le 1 ]; then
        echo "=== FIN NORMALE : aucune image ne passe les seuils absolus" | tee -a "$LOG"
        continue
    fi
    echo "--- 2. recadrages 4K orientés ($(date +%H:%M:%S))" | tee -a "$LOG"
    "$PY" -u "$CODE/recadrages_orientes.py" --masques-csv "$S/${ID}_seuils/${ID}_masques_apres_seuils_absolus.csv" --sortie "$S/${ID}_recadrages" < /dev/null >> "$LOG" 2>&1
    echo "--- 3. mesures des critères ($(date +%H:%M:%S))" | tee -a "$LOG"
    "$PY" -u "$CODE/mesures_zone.py" --recadrages-dossier "$S/${ID}_recadrages" --sortie "$S/${ID}_mesures" --threads 8 < /dev/null >> "$LOG" 2>&1
    echo "--- 4. score à poids égaux + top 10 % par piste ($(date +%H:%M:%S))" | tee -a "$LOG"
    if ! "$PY" -u "$CODE/score_simple.py" --mesures-dossier "$S/${ID}_mesures" --sortie "$S/${ID}_score" --reflets-max 8 < /dev/null >> "$LOG" 2>&1; then
        grep -q "aucune image notée" "$LOG" || exit 1      # toute autre erreur arrête la chaîne
        echo "aucune image avec moins de 8 % de reflets" | tee -a "$LOG"
    fi
    echo "=== FIN NORMALE ($(date '+%H:%M:%S'))" | tee -a "$LOG"
done
