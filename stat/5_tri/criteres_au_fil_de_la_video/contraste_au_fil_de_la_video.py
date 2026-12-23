"""Rôle   : pour une piste, trace le contraste du dos au fil de la vidéo, avec quatre images du moins au plus contrasté.
Entrée : comme nettete_au_fil_de_la_video.py, qui doit être dans le même dossier.
Sortie : une image PNG dans stat/<étape>/<mesure>/ du dossier de travail.
Usage  : python contraste_au_fil_de_la_video.py                (la piste d'exemple)
         python contraste_au_fil_de_la_video.py --video NOM --piste N
"""
import nettete_au_fil_de_la_video as figure

figure.MESURE, figure.NOM = "contraste_zone", "contraste"
# score_simple.py compte ce critère à l'envers : un contraste faible est mieux noté
figure.TITRE, figure.AXE = "Contraste du dos au fil de la vidéo", "contraste (plus bas = mieux noté)"
figure.ORDRE = "De 1 (le moins contrasté) à 4 (le plus contrasté)"
figure.PRECIS = "((Q75 − Q25 du gris) ÷ gris moyen, zone du dos)"
figure.main()
