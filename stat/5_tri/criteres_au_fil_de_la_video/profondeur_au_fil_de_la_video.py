"""Rôle   : pour une piste, trace la profondeur estimée (rouge sur vert du dos) au fil de la vidéo, avec quatre images.
Entrée : comme nettete_au_fil_de_la_video.py, qui doit être dans le même dossier.
Sortie : une image PNG dans stat/<étape>/<mesure>/ du dossier de travail.
Usage  : python profondeur_au_fil_de_la_video.py                (la piste d'exemple)
         python profondeur_au_fil_de_la_video.py --video NOM --piste N
"""
import nettete_au_fil_de_la_video as figure

figure.MESURE, figure.NOM = "ln_rouge_sur_vert", "profondeur"
# l'eau absorbe d'abord le rouge : plus de rouge = animal supposé plus près de la surface (hypothèse, non vérifiée)
figure.TITRE, figure.AXE = "Profondeur de l'animal au fil de la vidéo", "rouge sur vert\n(plus haut = plus près de la surface)"
figure.ORDRE = "De 1 (la plus profonde) à 4 (la plus proche de la surface)"
figure.PRECIS = "(ln du rouge moyen ÷ vert moyen, zone du dos)"
figure.NOTE += "\nLien entre rouge sur vert et profondeur : hypothèse non vérifiée (l'eau absorbe d'abord le rouge)."
figure.main()
