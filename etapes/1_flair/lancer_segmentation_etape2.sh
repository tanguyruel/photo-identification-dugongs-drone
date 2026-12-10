#!/bin/bash
# Rôle   : FLAIR étape 2 sur une vidéo, selon le choix de l'opérateur.
# Entrée : le nom de la vidéo, puis les pistes à garder ou les points cliqués.
# Sortie : vidéo de tracking, infos des masques, ligne du récapitulatif ; ou le carnet d'annotation.
# Usage  : bash lancer_segmentation_etape2.sh <nom> garder <n,n> | aucun | annoter <images> | points <fichier> | valider
set -e
nom=$1; mode=$2; valeur=${3:-}   # pour le mode annoter, valeur = première image, les suivantes sont les arguments restants
[ -n "$nom" ] && { [ "$mode" = "aucun" ] || [ "$mode" = "valider" ] || [ -n "$valeur" ]; } || { echo "Usage : bash lancer_segmentation_etape2.sh <nom> garder <n,n> | aucun | annoter <images> | points <fichier> | valider" >&2; exit 2; }
CODE=$(cd "$(dirname "$0")" && pwd)          # code/etapes/1_flair
PY=$HOME/venv_flair/bin/python
D=$("$PY" "$CODE/../../config/chemins.py" flair "$nom")          # <date>_<nom>_1_flair_output de la vidéo (déjà créé par l'étape 1)
ID=$("$PY" "$CODE/../../config/chemins.py" id "$nom")            # <date>_<nom> : devant tous les noms
IMAGES=$("$PY" "$CODE/../../config/chemins.py" images "$nom")    # <date>_<nom>_images_1920
case "$(readlink -f "$D")" in "$HOME"/*|"$HOME") echo "STOP : $D est dans le HOME." >&2; exit 4;; esac
journal="$D/${ID}_etape2_$(date +%Y%m%d_%H%M%S).log"
echo "=== FLAIR étape 2 : $nom, mode $mode $valeur ($(date '+%Y-%m-%d %H:%M:%S')) ; segmenter_la_video.py sha256 $(sha256sum "$CODE/segmenter_la_video.py" | cut -c1-16)" > "$journal"
debut_s=$(date +%s)
case "$mode" in
    aucun)  "$PY" -u "$CODE/segmenter_la_video.py" --etape 2 --nom "$nom" --garder aucun < /dev/null >> "$journal" 2>&1; echo "=== FIN (carnet prêt) ($(date '+%H:%M:%S'))" >> "$journal"; exit 0;;
    annoter) shift 2; nb="$D/${ID}_annotation.ipynb"; [ -e "$nb" ] && mv "$nb" "${nb%.ipynb}_avant_$(date +%H%M%S).ipynb"
             "$PY" -u "$CODE/creer_annotation.py" "$nom" "$@" < /dev/null >> "$journal" 2>&1; echo "=== FIN (carnet refait) ($(date '+%H:%M:%S'))" >> "$journal"; exit 0;;
    garder) "$PY" -u "$CODE/segmenter_la_video.py" --etape 2 --nom "$nom" --garder "$valeur" < /dev/null >> "$journal" 2>&1;;
    points) "$PY" -u "$CODE/segmenter_la_video.py" --etape 2 --nom "$nom" --points "$valeur" < /dev/null >> "$journal" 2>&1;;
    valider) # validation finale par l'opérateur : on efface les images 1920, seulement si les résultats finaux existent
             if [ -s "$D/${ID}_infos_masques/${ID}_infos_masques.csv" ] && [ -s "$D/${ID}_tracked.mp4" ] && [ -s "$D/${ID}_recap.csv" ] && [ -d "$D/${ID}_masques_gardes" ]; then
                 echo "VALIDÉ par l'opérateur ; images 1920 effacées : $IMAGES ($(ls "$IMAGES" 2>/dev/null | wc -l) images) ; masques proposés non gardés effacés : ${ID}_masques_proposes, ${ID}_masques_points" >> "$journal"
                 rm -rf "$IMAGES" "$D/${ID}_masques_proposes" "$D/${ID}_masques_points"
             else echo "STOP : résultats finaux incomplets, rien n'est effacé" | tee -a "$journal" >&2; exit 3; fi
             echo "=== FIN (validé) ($(date '+%H:%M:%S'))" >> "$journal"; exit 0;;
    *) echo "mode inconnu" >&2; exit 2;;
esac
"$CODE/../../../../venv_sift/bin/python" -u "$CODE/stat/infos_masques.py" "$nom" < /dev/null >> "$journal" 2>&1
echo "etape2 $(( $(date +%s) - debut_s ))" >> "$D/${ID}_temps_traitement.txt"   # FLAIR étape 2 + infos_masques
"$CODE/../../../../venv_sift/bin/python" -u "$CODE/stat/recap_videos.py" "$nom" < /dev/null >> "$journal" 2>&1 || echo "=== recap_videos.py en échec (voir ci-dessus)" >> "$journal"
# Images temporaires de la vidéo de tracking : effacées seulement si les résultats finaux existent
if [ "${GARDER_IMAGES:-0}" != 1 ] && [ -s "$D/${ID}_tracked.mp4" ]; then
    echo "images de la vidéo de tracking effacées : $D/${ID}_tracked ; images 1920 GARDÉES jusqu'à « valider » : $IMAGES" >> "$journal"
    rm -rf "$D/${ID}_tracked"
else
    echo "images temporaires GARDÉES (vidéo de tracking absente ou GARDER_IMAGES=1) : $D" >> "$journal"
fi
echo "=== FIN NORMALE ($(date '+%H:%M:%S'))" >> "$journal"
