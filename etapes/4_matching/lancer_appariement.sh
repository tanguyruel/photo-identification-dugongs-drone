#!/bin/bash
# Rôle   : SIFT dans chaque piste, puis entre toutes les pistes, et top 5 par piste.
# Entrée : les sélections des vidéos et le fichier des identités connues.
# Sortie : <date>_<vidéo>/<date>_<vidéo>_3_sift_output/ et _4_matching_output/ (tous les noms commencent par <date>_<vidéo>) ;
#          le tableau complet et les planches dans <sortie>.
# Usage  : bash lancer_appariement.sh <sortie neuve> <identites.csv> <nom> [<nom> ...]
#          TOUTES_LES_IMAGES=1 devant la commande : compare toutes les images retenues entre les pistes (plus long)
set -e
[ $# -ge 3 ] || { echo "Usage : bash lancer_appariement.sh <sortie> <identites.csv> <nom> [<nom> ...]" >&2; exit 2; }
SORTIE=$1; IDENT=$2; shift 2
CODE=$(cd "$(dirname "$0")/.." && pwd)                # code/etapes
PY=${PY:-$CODE/../../../venv_sift/bin/python}   # truel/venv_sift (requirements.txt) ; OpenCV 5.0 de venv_flair fait échouer SIFT
chemin() { "$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); import chemins; print(getattr(chemins, sys.argv[2]))' "$CODE/../config" "$1"; }   # chemins lus dans config/chemins.py
dossier() { "$PY" "$CODE/../config/chemins.py" "$1" "$2"; }   # dossier d'une étape pour une vidéo
ROOT=$(chemin RACINE); RESULTATS=$(chemin RESULTATS)      # truel/indonesia ; truel/indonesia/photo_id
cd "$ROOT"
[ -e "$SORTIE" ] && { echo "STOP : $SORTIE existe déjà (rien n'est écrasé)." >&2; exit 3; }
[ -f "$IDENT" ] || { echo "STOP : fichier introuvable : $IDENT" >&2; exit 4; }
TOPS=(); RECS=(); SIFTS=(); RANGER=(); IDS=(); POINTS=(); ENTREES_V=()
for nom in "$@"; do      # tout est vérifié avant le premier calcul
    ID=$(dossier id "$nom")                          # <date>_<nom> : devant tous les noms de la vidéo
    SEL=$(dossier selection "$nom"); S=$(dossier sift "$nom")
    for f in "$SEL/${ID}_score/${ID}_top10_par_piste.csv" "$SEL/${ID}_recadrages/${ID}_recadrages_orientes.csv"; do
        [ -f "$f" ] || { echo "STOP : fichier introuvable : $f" >&2; exit 4; }
    done
    TOPS+=("$SEL/${ID}_score/${ID}_top10_par_piste.csv"); RECS+=("$SEL/${ID}_recadrages"); SIFTS+=("$S"); RANGER+=("$(dossier matching "$nom")")
    IDS+=("$ID"); POINTS+=("$S/${ID}_points"); ENTREES_V+=("$S/${ID}_entrees")
done
for t in "${TOPS[@]}"; do [ "$(head -1 "$t")" = "$(head -1 "${TOPS[0]}")" ] || { echo "STOP : en-têtes différents entre ${TOPS[0]} et $t" >&2; exit 2; }; done
mkdir -p "$SORTIE"
LOG=$SORTIE/sift.log
MERGED=$SORTIE/top10_fusion.csv
ENTREES=$SORTIE/entrees; I=$SORTIE/apparier_entre_pistes; T5=$SORTIE/top5_interpistes
echo "=== SIFT : $SORTIE ($(date '+%Y-%m-%d %H:%M:%S')) ; empreintes : $(cd "$CODE" && sha256sum 3_sift/preparer_entrees_points_cles.py 3_sift/points_cles_dans_la_piste.py 4_matching/apparier_entre_pistes.py 4_matching/tableau_candidates.py 4_matching/planches_paires.py | cut -c1-16 | tr '\n' ' ')" | tee "$LOG"
{ head -1 "${TOPS[0]}"; for t in "${TOPS[@]}"; do tail -n +2 "$t"; done; } > "$MERGED"
echo "--- 1. fusion : $(( $(wc -l < "$MERGED") - 1 )) images de $# vidéo(s)" | tee -a "$LOG"
echo "--- 2. entrées et identités de toutes les pistes ($(date +%H:%M:%S))" | tee -a "$LOG"
"$PY" -u "$CODE/3_sift/preparer_entrees_points_cles.py" --top-csv "$MERGED" --recadrages "${RECS[@]}" --identites-base "$IDENT" --resultats-racine "$RESULTATS" --sortie "$ENTREES" < /dev/null >> "$LOG" 2>&1
echo "--- 3. SIFT dans chaque piste, vidéo par vidéo ($(date +%H:%M:%S))" | tee -a "$LOG"
for i in "${!SIFTS[@]}"; do
    S=${SIFTS[$i]}; ID=${IDS[$i]}
    # réutilisé seulement s'il est fini et plus récent que la sélection
    if grep -q "=== FIN NORMALE" "$S/${ID}_sift.log" 2>/dev/null && ! [ "${TOPS[$i]}" -nt "$S/${ID}_sift.log" ]; then echo "déjà fait : $S" | tee -a "$LOG"; continue; fi
    [ -e "$S" ] && mv "$S" "${S}_ancien_$(date +%Y-%m-%d_%Hh%M%S)"      # interrompu ou périmé : rien n'est supprimé
    mkdir -p "$S"
    echo "$S" | tee -a "$LOG"
    "$PY" -u "$CODE/3_sift/preparer_entrees_points_cles.py" --top-csv "${TOPS[$i]}" --recadrages "${RECS[$i]}" --sortie "${ENTREES_V[$i]}" < /dev/null >> "$S/${ID}_sift.log" 2>&1
    "$PY" -u "$CODE/3_sift/points_cles_dans_la_piste.py" --scores-csv "${TOPS[$i]}" --recadrages-dossier "${ENTREES_V[$i]}" --sortie "${POINTS[$i]}" --processus 16 < /dev/null >> "$S/${ID}_sift.log" 2>&1
    echo "=== FIN NORMALE ($(date '+%H:%M:%S'))" >> "$S/${ID}_sift.log"
done
OPTIONS=(); [ "${TOUTES_LES_IMAGES:-}" = 1 ] && OPTIONS=(--toutes-les-images)
echo "--- 4. SIFT inter-pistes ($(date +%H:%M:%S))" | tee -a "$LOG"
"$PY" -u "$CODE/4_matching/apparier_entre_pistes.py" --dossiers-sift "${POINTS[@]}" --scores-csv "${TOPS[@]}" --recadrages-dossier "${ENTREES_V[@]}" --identites "$ENTREES/identites_pistes.csv" --sortie "$I" --processus 16 "${OPTIONS[@]}" < /dev/null >> "$LOG" 2>&1
echo "--- 5. top 5 par piste ($(date +%H:%M:%S))" | tee -a "$LOG"
"$PY" -u "$CODE/4_matching/tableau_candidates.py" --top20 "$I/top20_interpistes_par_piste.csv" --identites "$ENTREES/identites_pistes.csv" --k 5 --sortie "$T5" --ranger "${RANGER[@]}" < /dev/null >> "$LOG" 2>&1
echo "--- 6. planches des paires ($(date +%H:%M:%S))" | tee -a "$LOG"
"$PY" -u "$CODE/4_matching/planches_paires.py" "$SORTIE" < /dev/null >> "$LOG" 2>&1
echo "=== FIN NORMALE ($(date '+%H:%M:%S'))" | tee -a "$LOG"
