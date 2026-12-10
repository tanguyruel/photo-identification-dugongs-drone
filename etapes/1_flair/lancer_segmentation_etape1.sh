#!/bin/bash
# Rôle   : FLAIR étape 1 sur une vidéo (images, masques SAM 2, CLIP, tracking), avec journal.
# Entrée : la vidéo, l'extrait à analyser et les tailles de masque acceptées.
# Sortie : <date>_<nom>_1_flair_output/ : images extraites, masques, PDF des pistes, journal (tous les noms commencent par <date>_<nom>).
# Usage  : bash lancer_segmentation_etape1.sh <nom> <vidéo> <début> <fin> <taille min> <taille max>
set -e
if [ "$#" -lt 6 ]; then
    echo "Usage : bash lancer_segmentation_etape1.sh <nom> <chemin de la vidéo> <début> <fin> <taille min> <taille max> [options de segmenter_la_video.py, ex. --garder_non_confirmees]" >&2
    exit 2
fi
nom=$1; video=$2; debut=$3; fin=$4; tmin=$5; tmax=$6; shift 6   # "$@" = options en plus, passées telles quelles à segmenter_la_video.py
CODE=$(cd "$(dirname "$0")" && pwd)          # code/etapes/1_flair
PY=$HOME/venv_flair/bin/python
[ -r "$video" ] || { echo "STOP : vidéo illisible : $video" >&2; exit 5; }
D=$("$PY" "$CODE/../../config/chemins.py" flair "$nom" "$video")   # photo_id/<site>/<date>_<nom>/<date>_<nom>_1_flair_output, date = Scientific/AAAAMMJJ du chemin de la vidéo
ID=$("$PY" "$CODE/../../config/chemins.py" id "$nom" "$video")     # <date>_<nom> : devant tous les noms
case "$(readlink -f "$(dirname "$D")" 2>/dev/null || dirname "$D")" in
    "$HOME"/*|"$HOME") echo "STOP : $D est réellement dans le HOME." >&2; exit 4;;
esac
if [ -e "$D" ]; then
    if [ -e "$D/${ID}_all_masks.pdf" ]; then echo "STOP : $D a déjà un PDF de contrôle : le renommer à la main avant de refaire." >&2; exit 3; fi
    cote="${D}_incomplet_$(date +%Y-%m-%d_%Hh%M)"
    mv "$D" "$cote"                         # déplacement, rien n'est supprimé
    echo "$nom était incomplet : mis de côté sous $cote"
fi
mkdir -p "$D"
journal="$D/${ID}_etape1_$(date +%Y%m%d_%H%M%S).log"
{
    echo "=== FLAIR étape 1 : $nom ($(date '+%Y-%m-%d %H:%M:%S'))"
    echo "dossier : $D"
    echo "code segmenter_la_video.py : sha256 $(sha256sum "$CODE/segmenter_la_video.py" | cut -c1-16)"
    echo "vidéo : $video ($(stat -c %s "$video") octets) ; extrait $debut -> $fin ; tailles de masque $tmin à $tmax px (à 1920)"
    echo "mémoire de la session : ${SLURM_MEM_PER_NODE:-inconnue} Mo ; CPU : ${SLURM_CPUS_ON_NODE:-inconnu} ; GPU : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo aucun)"
    echo "python : $("$HOME/venv_flair/bin/python" --version 2>&1)"
    echo "commande : segmenter_la_video.py --etape 1 --nom $nom --video <vidéo> --debut $debut --fin $fin --min_mask_length $tmin --max_mask_length $tmax $*"
} > "$journal"
debut_s=$(date +%s)
"$PY" -u "$CODE/segmenter_la_video.py" --etape 1 --nom "$nom" --video "$video" --debut "$debut" --fin "$fin" --min_mask_length "$tmin" --max_mask_length "$tmax" "$@" < /dev/null >> "$journal" 2>&1 \
    && echo "=== FIN NORMALE ($(date '+%H:%M:%S'))" >> "$journal" || echo "=== ÉCHEC code $? ($(date '+%H:%M:%S'))" >> "$journal"
[ -d "$D" ] && echo "etape1 $(( $(date +%s) - debut_s ))" >> "$D/${ID}_temps_traitement.txt"   # lu par stat/recap_videos.py
