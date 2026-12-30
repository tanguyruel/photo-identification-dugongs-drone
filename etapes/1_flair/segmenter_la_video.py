"""Rôle   : le notebook FLAIR (Lalgudi et al. 2025, MIT) converti en script.
Entrée : étape 1 : la vidéo ; étape 2 : les pistes gardées ou les points cliqués.
Sortie : étape 1 : masques et PDF de contrôle ; étape 2 : masques gardés et vidéo de tracking.
Usage  : lancé par les deux lanceurs, sur GPU ; python segmenter_la_video.py --etape 1|2 --nom <nom> ...

Plan du fichier (chaque titre est entre deux lignes « ===== », on peut le chercher) :
  PARAMÈTRES        les réglages, à lire en premier
  LIGNE DE COMMANDE les options qui les remplacent
  FONCTIONS         trier les masques, charger SAM 2 et CLIP, suivre (run_propagation), faire le PDF, partir des clics
  ÉTAPE 1           images, masques SAM 2, taille, CLIP, tracking, PDF des pistes
  ÉTAPE 2           pistes gardées ou clics, superposition, vidéo de tracking
"""
import os
import re
import gc
import time
import shutil
import random
import sys
import json
import argparse
import subprocess
from collections import defaultdict

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # pas d'écran sur le serveur : les figures sont enregistrées au lieu d'être affichées
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from tqdm import tqdm
import torch
from sam2.build_sam import build_sam2_video_predictor, build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
import urllib.request
from transformers import CLIPProcessor, CLIPModel
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "config"))
import chemins  # arborescence par date : config/chemins.py


# =====================================================================================================
# PARAMÈTRES (à regarder en premier). Entre parenthèses : la valeur du notebook quand elle change.
# =====================================================================================================

# --- Vidéo à traiter (remplace les cellules 7 et 11) ---
# --nom, obligatoire : remplace « example_video » (notebook : 18 occurrences) ; sert aussi de nom au dossier de la vidéo
NOM = None
# --video, obligatoire à l'étape 1 : chemin de la vidéo, qui reste sur marbec-data (notebook : copie dans ~)
VIDEO = None
DEBUT = "00:00:00"  # cellule 11 : -ss
FIN = "00:01:00"  # cellule 11 : -to (notebook : 00:00:08)
IMAGES_PAR_SECONDE = 10  # fps=10 dans ffmpeg (notebook : toutes les images, soit 25 à 30 par seconde)
# scale=1920:-2 dans ffmpeg, même facteur en hauteur donc aucune déformation (notebook : taille d'origine)
LARGEUR = 1920

# --- Cellule 16 : SAM 2 ---
model_cfg = "sam2_hiera_l.yaml"
# notebook : "checkpoints/sam2_hiera_large.pt" ; chemin complet car on travaille dans un sous-dossier
checkpoint = os.path.join(chemins.CHECKPOINTS, "sam2_hiera_large.pt")
device_pref = "auto"
vos_optimized = False # Can change this to True if on an appropriate GPU

# Mask Generator Parameters (cellule 16, inchangés)
points_per_side = 32
points_per_batch = 32
pred_iou_thresh = 0.7
stability_score_thresh = 0.92
stability_score_offset = 0.7
crop_n_layers = 1
box_nms_thresh = 0.3
crop_nms_thresh = 0.3
crop_n_points_downscale_factor = 2
min_mask_region_area = 0
use_m2m = False

# General Parameters (cellule 16)
run_every_n_frames = 10 # Run SAM2 Automatic Mask Generation every __ frames (notebook : 30) ; = IMAGES_PAR_SECONDE

# --- Cellule 21 ---
min_mask_length = 60 # Minimum mask size (notebook : 75), en pixels à 1920 de large
max_mask_length = 700 # Maximum mask size (notebook : 300), en pixels à 1920 de large
bbox_buffer = 25 # Padding around bounding box

# --- Cellule 27 : CLIP (la cible est la phrase 0 ; notebook : la cible était la phrase 1, un requin nourrice) ---
clip_confidence = 0.95 # Confidence threshold for CLIP filtering

# CLIP Prompts
clip_prompts = [
    "an aerial drone photo of a dugong swimming near the sea surface, seen from above",
    "an aerial drone photo of open sea water with small waves and no animal",
    "an aerial drone photo of bright sun glitter on rippled water",
    "an aerial drone photo of white foam on the sea surface",
    "an aerial drone photo of a sea turtle, a dolphin or a fish",
    "an aerial drone photo of a boat or a floating object",
]

clip_correct = [0] # Indices of the correct prompts from clip_prompts (notebook : [1])

# True (--somme_cibles) = on additionne les probabilités des phrases cibles avant le seuil ; défaut inchangé
somme_cibles = False

# Jeu de phrases pour les fonds sombres (récif, herbier, roche) : choisi avec --jeu_phrases fond_sombre.
# La cible reste la phrase 0. Pièges : 1 eau, 2 reflets, 3 écume, 4 autres animaux, 5 bateau, 6 herbier,
# 7 récif et roche, 8 ombres et algues.
clip_prompts_fond_sombre = [
    "an aerial drone photo of a dark brown dugong with an elongated smooth body and a horizontal tail fluke, swimming just below the sea surface, seen from directly above",
    "an aerial drone photo of open sea water with small waves",
    "an aerial drone photo of bright sun glitter on rippled water",
    "an aerial drone photo of white foam on the sea surface",
    "an aerial drone photo of a sea turtle, a dolphin or a fish",
    "an aerial drone photo of a boat or a floating object",
    "an aerial drone photo of seagrass beds on the seabed seen through shallow turquoise water",
    "an aerial drone photo of coral reef and dark rocks on the seabed seen through shallow water",
    "an aerial drone photo of dark shadows and patches of dark algae on the seabed",
]

# --- Cellule 32 ---
window_length = 3 # Window length for propagation

# Parameters for visualization of masks before pruning
n_per_mask = 9 # Plotting 3x3 images every mask
resize_factor = 0.3 # Resizing images to fit page

# --- Cellule 51 ---
framerate = IMAGES_PAR_SECONDE  # ffmpeg -framerate (notebook : 30) : même cadence que l'extraction


# =====================================================================================================
# LIGNE DE COMMANDE : quelques paramètres peuvent être écrasés sans modifier le fichier
# =====================================================================================================
parser = argparse.ArgumentParser(description="FLAIR v1 : le notebook FLAIR.ipynb en script")
parser.add_argument("--etape", type=int, choices=[1, 2], default=1,
                    help="1 = jusqu'au PDF de contrôle ; 2 = élagage et vidéo finale")
parser.add_argument("--nom", help="nom de la vidéo (dossiers et fichiers de sortie)")
parser.add_argument("--video", help="chemin de la vidéo")
parser.add_argument("--debut", help="début de l'extrait, hh:mm:ss")
parser.add_argument("--fin", help="fin de l'extrait, hh:mm:ss")
parser.add_argument("--min_mask_length", type=int)
parser.add_argument("--max_mask_length", type=int)
parser.add_argument("--garder",
                    help="étape 2 : numéros des masques à garder, séparés par des virgules (ex. 2,5) ; « aucun » = "
                    "aucun masque n'est bon : prépare l'annotation de 3 images au lieu de continuer")
parser.add_argument("--points",
                    help="étape 2 : fichier de points écrit par le notebook d'annotation ; remplace --garder")
parser.add_argument("--methode", choices=["samannot", "tous"], default="samannot",
                    help="avec --points : samannot = un segment de tracking par image-clé (code de SAMannot) ; tous = "
                    "tous les points donnés d'un coup (notre première méthode)")
parser.add_argument("--jeu_phrases", choices=["standard", "fond_sombre"], default="standard",
                    help="phrases de CLIP : standard (6, fonds clairs) ou fond_sombre (9)")
parser.add_argument("--clip_confidence", type=float, help="seuil de CLIP pour garder une boîte (défaut 0.95)")
parser.add_argument("--clip_correct", help="numéros des phrases cibles, séparés par des virgules (défaut 0 ; ex. 0,4)")
parser.add_argument("--somme_cibles", action="store_true",
                    help="additionne les probabilités des phrases cibles avant le seuil de CLIP")
parser.add_argument("--box_nms_thresh", type=float,
                    help="SAM 2 : seuil de suppression des boîtes qui se recouvrent (défaut 0.3 ; plus haut = garde "
                    "plus de candidats)")
parser.add_argument("--superposition", type=float, default=0.5,
                    help="étape 2 : part de la plus petite surface au-delà de laquelle deux masques sont « le même "
                    "animal » ; on garde la piste au plus petit numéro (défaut 0.5 ; 1 = pas de filtre)")
parser.add_argument("--instants",
                    help="étape 2 avec --garder aucun : images à annoter choisies par l'opérateur, séparées par des "
                    "virgules (numéros ou temps, ex. 0:05,0:12) ; sinon 3 images : 10 s après le début, au milieu, 10 s avant la fin")
parser.add_argument("--garder_non_confirmees", action="store_true",
                    help="étape 1 : garde aussi les pistes qu'aucune 2e détection n'a confirmées (sinon supprimées à "
                    "la fin du suivi, sauf si aucune piste n'est confirmée)")
parser.add_argument("--pred_iou_thresh", type=float,
                    help="SAM 2 : seuil de qualité prédite des masques (défaut 0.7 ; plus bas = garde plus de "
                    "candidats)")
args = parser.parse_args()
if not args.nom or (args.etape == 1 and not args.video):
    parser.error("--nom est obligatoire, et --video aussi à l'étape 1")
if args.nom: NOM = args.nom
# absolu : le programme change de dossier (os.chdir) avant ffmpeg
if args.video: VIDEO = os.path.abspath(os.path.expanduser(args.video))
if args.debut: DEBUT = args.debut
if args.fin: FIN = args.fin
if args.min_mask_length is not None: min_mask_length = args.min_mask_length
if args.max_mask_length is not None: max_mask_length = args.max_mask_length
if args.jeu_phrases == "fond_sombre": clip_prompts = clip_prompts_fond_sombre
if args.clip_confidence is not None: clip_confidence = args.clip_confidence
if args.clip_correct: clip_correct = [int(k) for k in args.clip_correct.split(",")]
if args.somme_cibles: somme_cibles = True
if args.pred_iou_thresh is not None: pred_iou_thresh = args.pred_iou_thresh
if args.box_nms_thresh is not None: box_nms_thresh = args.box_nms_thresh

# résolu AVANT le chdir, et vérifié avant que l'étape 2 efface l'ancien élagage
if args.points:
    args.points = os.path.abspath(os.path.expanduser(args.points))
    if not os.path.isfile(args.points):
        sys.exit(f"STOP : fichier de points introuvable : {args.points}")

# Noms de fichiers : ceux du notebook, avec « example_video » remplacé par NOM
# 1_flair_output/images_1920 (notebook : example_video)
ID = chemins.identifiant(NOM, VIDEO if args.etape == 1 else None)   # <date>_<nom> : devant TOUS les noms de dossiers et de fichiers
video_dir = chemins.images_1920(NOM, VIDEO if args.etape == 1 else None)
output_txt = f"{ID}_keep_boxes.txt"
output_dir_prefix = f"{ID}_masques_proposes"
output_pdf_path = f"{ID}_all_masks.pdf"
pruned_output_dir = f"{ID}_masques_gardes"
# images temporaires de la vidéo de tracking (dossier), effacées à la fin
output_overlaid_frames_dir = os.path.join(os.path.dirname(video_dir), f"{ID}_tracked")
output_video = f"{ID}_tracked.mp4"
grille_png = f"{ID}_grille.png"  # remplace le plt.show() de la cellule 20
box_dir = f"{ID}_box"  # une image par boîte gardée ; remplace le plt.show() de la cellule 28

# Dossier de travail (remplace les cellules 1 et 2, qui montaient Google Drive) : un sous-dossier par vidéo
RUN = chemins.flair(NOM, VIDEO if args.etape == 1 else None)  # <date>_<nom>/1_flair_output
os.makedirs(RUN, exist_ok=True)
os.chdir(RUN)
print("dossier de travail :", os.getcwd())


# =====================================================================================================
# FONCTIONS (cellules 13, 14, 34, 35, 36)
# =====================================================================================================

# ----- Cellule 13 : utilitaires -----

# Keeps masks based on length filtering
def keep_masks(all_frames_masks, min_len, max_len):
    """Écarte les masques trop petits ou trop grands pour être un dugong.

    Args:
        all_frames_masks (list[dict]): masques de SAM 2 pour une image (clé "bbox" = [x, y, largeur, hauteur]).
        min_len, max_len (int): largeur et hauteur de la boîte doivent être strictement entre ces deux valeurs (px).

    Returns:
        list[dict]: les masques gardés.
    """
    keep = [
        i for i, m in enumerate(all_frames_masks)
        if min_len < m['bbox'][2] < max_len and min_len < m['bbox'][3] < max_len
    ]
    return [all_frames_masks[j] for j in keep]

# Convert xywh to xyxy bounding boxes
def xywh_to_xyxy(bbox):
    """Convertit une boîte « coin + taille » en « deux coins ».

    Args:
        bbox (sequence): [x, y, largeur, hauteur].

    Returns:
        list[int]: [x1, y1, x2, y2].
    """
    return [int(bbox[0]), int(bbox[1]), int(bbox[0] + bbox[2]), int(bbox[1] + bbox[3])]

# Get bounding box from the masks, adding buffer around the mask
def bboxes_from_masks(masks, image_shape, buffer):
    """Donne la boîte de chaque masque.

    Args:
        masks (list[dict]): masques de SAM 2 (clé "bbox" = [x, y, largeur, hauteur]).
        image_shape (tuple): forme de l'image (hauteur, largeur, ...), pour limiter les boîtes au cadre.
        buffer (int): marge ajoutée de chaque côté (px).

    Returns:
        list[list[int]]: une boîte [x1, y1, x2, y2] par masque.
    """
    bounding_boxes = []
    for m in masks:
        x_min, y_min, x_max, y_max = xywh_to_xyxy(m['bbox'])
        bounding_boxes.append([
            max(0, x_min - buffer),
            max(0, y_min - buffer),
            min(x_max + buffer, image_shape[1]),
            min(y_max + buffer, image_shape[0])
        ])
    return bounding_boxes

# Get bounding box from mask (cellule 36 : cette définition remplace celle de la
# cellule 13 avant tout appel ; elle est donc la seule gardée ici)
def get_bounding_box(mask):
    """Donne la boîte qui contient les pixels vrais d'un masque.

    Args:
        mask (np.ndarray): masque booléen.

    Returns:
        tuple | None: (x_min, y_min, x_max, y_max), ou None si le masque est vide.
    """
    mask = np.squeeze(mask)
    y_indices, x_indices = np.where(mask)
    if len(x_indices) == 0 or len(y_indices) == 0:
        return None
    return (np.min(x_indices), np.min(y_indices), np.max(x_indices), np.max(y_indices))

# Calculate iou between two bounding boxes
def calculate_iou(b1, b2):
    """Mesure le recouvrement de deux boîtes.

    Args:
        b1, b2 (sequence): boîtes [x1, y1, x2, y2].

    Returns:
        float: surface commune / surface réunie (0 à 1).
    """
    xA, yA, xB, yB = max(b1[0], b2[0]), max(b1[1], b2[1]), min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    union = (b1[2]-b1[0])*(b1[3]-b1[1]) + (b2[2]-b2[0])*(b2[3]-b2[1]) - inter
    return inter / union if union > 0 else 0


# ----- Cellule 14 : chargement de SAM 2 -----

# Download SAM2 checkpoint (SAM2 Large)
def download_checkpoint_if_missing(checkpoint_path):
    """Télécharge les poids de SAM 2 Large s'ils manquent.

    Args:
        checkpoint_path (str): fichier des poids attendu.

    Returns:
        None.
    """
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    if not os.path.exists(checkpoint_path):
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        print(f"Downloading SAM2 checkpoint to {checkpoint_path}...")
        url = "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt"
        urllib.request.urlretrieve(url, checkpoint_path)
        print("Download complete.")

# Setup and load device (runs faster on GPU - cuda)
def setup_device(preference='auto'):
    """Choisit le matériel de calcul.

    Args:
        preference (str): "auto" = cuda, sinon mps, sinon cpu ; toute autre valeur donne cpu.

    Returns:
        torch.device: le matériel choisi.
    """
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    if preference == 'auto':
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")

# Building SAM2 Video Predictor
def load_sam_predictor(device):
    """Construit le modèle SAM 2 qui fait le tracking (configuration model_cfg, poids checkpoint).

    Args:
        device (torch.device): matériel de calcul.

    Returns:
        le prédicteur vidéo de SAM 2.
    """
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    checkpoint_path = checkpoint
    download_checkpoint_if_missing(checkpoint_path)
    predictor = build_sam2_video_predictor(
        model_cfg,
        checkpoint,
        device=device,
        vos_optimized=vos_optimized
    )
    return predictor

# Building SAM2 Automatic Mask Generator from specific parameters
def load_mask_generator(device):
    """Construit le générateur automatique de masques de SAM 2, avec les réglages globaux (points_per_side, seuils...).

    Args:
        device (torch.device): matériel de calcul.

    Returns:
        SAM2AutomaticMaskGenerator: le générateur.
    """
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    sam = build_sam2(
        model_cfg,
        checkpoint,
        device=device,
        apply_postprocessing=False
    )
    return SAM2AutomaticMaskGenerator(model=sam,
                                        points_per_side = points_per_side,
                                        points_per_batch = points_per_batch,
                                        pred_iou_thresh = pred_iou_thresh,
                                        stability_score_thresh = stability_score_thresh,
                                        stability_score_offset = stability_score_offset,
                                        crop_n_layers = crop_n_layers,
                                        box_nms_thresh = box_nms_thresh,
                                        crop_nms_thresh = crop_nms_thresh,
                                        crop_n_points_downscale_factor = crop_n_points_downscale_factor,
                                        min_mask_region_area = min_mask_region_area,
                                        use_m2m = False
                                      )


# ----- Cellule 25 : chargement de CLIP -----

def load_clip_model():
    """Charge CLIP (openai/clip-vit-base-patch32), qui dit si une boîte contient un dugong.

    Returns:
        tuple: (processor, model) de transformers.
    """
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", use_fast=False)
    return processor, model


# ----- Cellule 34 : polygones <-> masques -----

def mask_to_polygons(mask):
    """Convertit un masque en polygones (format des masques de FLAIR).

    Args:
        mask (np.ndarray): masque booléen.

    Returns:
        list[list]: contours extérieurs d'au moins 3 points, chacun une liste de [x, y].
    """
    mask = np.squeeze(mask.astype(np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if len(contour) >= 3:
            polygon = contour.reshape(-1, 2).tolist()
            polygons.append(polygon)
    return polygons

def polygons_to_mask(polygons, image_shape):
    """Redessine des polygones en masque (inverse de mask_to_polygons).

    Args:
        polygons (list): polygones, listes de [x, y].
        image_shape (tuple): forme de l'image (hauteur, largeur, ...).

    Returns:
        np.ndarray: masque booléen (hauteur, largeur).
    """
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    for polygon in polygons:
        if len(polygon) >= 3:
            pts = np.array(polygon, dtype=np.int32)
            cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


# ----- Cellule 35 : tracking vidéo -----

def run_propagation(
    predictor,
    inference_state,
    frame_keep_boxes,
    frame_names,
    video_dir,
    image_shape,
    frame_gap,
    window_length,
    output_dir,
    bbox_buffer
):
    """Suit dans la vidéo les animaux retenus par CLIP (cellule 35 de FLAIR).

    Args:
        predictor: prédicteur vidéo de SAM 2.
        inference_state: état de SAM 2 avec les images de la vidéo chargées.
        frame_keep_boxes (list): pour chaque seconde, les boîtes gardées, sous forme (i, j, [x1, y1, x2, y2]).
        frame_names (list[str]): noms des images, dans l'ordre.
        video_dir (str): dossier des images.
        image_shape (tuple): forme d'une image (hauteur, largeur, canaux).
        frame_gap (int): nombre d'images entre deux secondes analysées.
        window_length (int): longueur de la fenêtre de tracking, en secondes (défaut global 3).
        output_dir (str): dossier des frame_<n>.npy (créé au besoin).
        bbox_buffer (int): marge (px) ajoutée autour des boîtes des masques suivis (défaut global 25).

    Returns:
        None ; écrit un frame_<n>.npy par image ({piste: polygones}).
    """
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    os.makedirs(output_dir, exist_ok=True)
    start_time = time.time()
    curr_id = 0
    correct = []
    frames = []
    repropagate = []

    for a in range(len(frame_keep_boxes)):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"\nSecond: {a}")

        if curr_id == 0:
            predictor.reset_state(inference_state)
            for b in range(len(frame_keep_boxes[a])):
                curr_id += 1
                i, j, bbox = frame_keep_boxes[a][b]
                _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=i * frame_gap,
                    obj_id=curr_id,
                    box=bbox,
                )
                correct.append(False)
                frames.append(i)
                repropagate.append(i + window_length)
            if curr_id != 0:
                _propagate(
                    predictor,
                    inference_state,
                    output_dir,
                    start=max(0, frame_gap * (a - window_length)),
                    max_frame=(frame_gap * window_length) + (frame_gap * a - max(0, frame_gap * (a - window_length))),
                    image_shape=image_shape,
                )

        else:
            prev_curr_id = curr_id
            predictor.reset_state(inference_state)

            for b in range(len(frame_keep_boxes[a])):
                i, j, bbox = frame_keep_boxes[a][b]
                filename = os.path.join(output_dir, f'{ID}_frame_{i * frame_gap}.npy')
                mask_add = True

                if os.path.exists(filename):
                    frame_segments_poly = np.load(filename, allow_pickle=True).item()
                    frame_segments = {k: polygons_to_mask(v, image_shape) for k, v in frame_segments_poly.items()}
                    for key in sorted(frame_segments.keys(), key=int):
                        bounding_box = get_bounding_box(frame_segments[key])
                        if bounding_box is not None:
                            bounding_box = [
                                max(0, bounding_box[0] - bbox_buffer),
                                max(0, bounding_box[1] - bbox_buffer),
                                min(bounding_box[2] + bbox_buffer, image_shape[1]),
                                min(bounding_box[3] + bbox_buffer, image_shape[0])
                            ]
                            iou = calculate_iou(bbox, bounding_box)
                            if iou > 0.7:
                                print("Duplicate mask!")
                                mask_add = False
                                if i != frames[int(key) - 1]:
                                    correct[int(key) - 1] = True
                                break
                    del frame_segments

                if mask_add:
                    curr_id += 1
                    _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
                        inference_state=inference_state,
                        frame_idx=i * frame_gap,
                        obj_id=curr_id,
                        box=bbox,
                    )
                    correct.append(False)
                    frames.append(i)
                    repropagate.append(i + window_length)

            if prev_curr_id != curr_id:
                _propagate(
                    predictor,
                    inference_state,
                    output_dir,
                    start=max(0, frame_gap * (a - window_length)),
                    max_frame=(frame_gap * window_length) + (frame_gap * a - max(0, frame_gap * (a - window_length))),
                    image_shape=image_shape,
                )

        # Repropagate if necessary
        indices = [i for i, x in enumerate(repropagate) if x == a]
        should_reprop = False
        predictor.reset_state(inference_state)

        for index in indices:
            if correct[index]:
                filename = os.path.join(output_dir, f'{ID}_frame_{(frame_gap * a) - 1}.npy')
                frame_segments_old_poly = np.load(filename, allow_pickle=True).item()
                frame_segments_old = {k: polygons_to_mask(v, image_shape) for k, v in frame_segments_old_poly.items()}
                bounding_box = get_bounding_box(frame_segments_old.get(index + 1))
                del frame_segments_old

                if bounding_box is not None:
                    should_reprop = True
                    print("Re-propagating index", index, "at second", a)
                    bounding_box = [
                        max(0, bounding_box[0] - bbox_buffer),
                        max(0, bounding_box[1] - bbox_buffer),
                        min(bounding_box[2] + bbox_buffer, image_shape[1]),
                        min(bounding_box[3] + bbox_buffer, image_shape[0])
                    ]

                    _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
                        inference_state=inference_state,
                        frame_idx=(frame_gap * a),
                        obj_id=index + 1,
                        box=bounding_box,
                    )
                    repropagate[index] += window_length

        if should_reprop:
            _propagate(
                predictor,
                inference_state,
                output_dir,
                start=frame_gap * a,
                max_frame=frame_gap * window_length,
                image_shape=image_shape,
            )

    # Filter final masks
    # --garder_non_confirmees, ou aucune piste confirmée : on garde aussi les pistes vues une seule fois
    # (sinon la vidéo finit sans masque ni planche) ; l'opérateur trie ensuite sur le PDF
    if args.garder_non_confirmees or not any(correct):
        print(f"Window {window_length} took {time.time() - start_time:.2f} seconds (pistes non confirmées gardées)")
        return
    correct_indices = [i + 1 for i, is_correct in enumerate(correct) if is_correct]

    # Wrap the loop with tqdm for progress bar
    for i, fname in enumerate(tqdm(os.listdir(output_dir), desc="Filtering files")):
        fpath = os.path.join(output_dir, fname)
        data = np.load(fpath, allow_pickle=True).item()
        filtered = {k: v for k, v in data.items() if int(k) in correct_indices}
        np.save(fpath, filtered)

    print(f"Window {window_length} took {time.time() - start_time:.2f} seconds")


def _propagate(predictor, inference_state, output_dir, start, max_frame, image_shape):
    """Fait le tracking par SAM 2 sur une suite d'images et ajoute le résultat aux masques déjà écrits.

    Args:
        predictor: prédicteur vidéo de SAM 2.
        inference_state: état de SAM 2 (images et objets à suivre).
        output_dir (str): dossier des frame_<n>.npy.
        start (int): première image.
        max_frame (int): nombre d'images à suivre.
        image_shape (tuple): forme d'une image.

    Returns:
        None ; complète les frame_<n>.npy.
    """
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    all_results = defaultdict(dict)
    with torch.autocast("cuda", torch.bfloat16):
        with torch.inference_mode():
            iterator = predictor.propagate_in_video(
                inference_state,
                start_frame_idx=start,
                max_frame_num_to_track=max_frame
            )
            for out_frame_idx, out_obj_ids, out_mask_logits in iterator:
                frame_segments = {
                    out_obj_id: mask_to_polygons((out_mask_logits[i] > 0.0).cpu().numpy())
                    for i, out_obj_id in enumerate(out_obj_ids)
                }
                all_results[out_frame_idx].update(frame_segments)
                del frame_segments, out_obj_ids, out_mask_logits

    for out_frame_idx, new_segments in all_results.items():
        file_path = os.path.join(output_dir, f'{ID}_frame_{out_frame_idx}.npy')
        try:
            old_segments = np.load(file_path, allow_pickle=True).item()
            old_segments.update(new_segments)
            np.save(file_path, old_segments)
            del old_segments
        except FileNotFoundError:
            np.save(file_path, new_segments)
        del new_segments


# ----- Cellule 36 : grille de contrôle des masques (enregistrée en PDF au lieu d'être affichée) -----

def display_mask_grid(n_per_mask, resize_factor, mask_dir, video_dir, image_shape):
    """Fait le PDF de contrôle, où l'opérateur choisit les pistes à garder.

    Args:
        n_per_mask (int): nombre d'images montrées par piste.
        resize_factor (float): réduction des images pour tenir sur la page (défaut global 0,3).
        mask_dir (str): dossier des frame_<n>.npy.
        video_dir (str): dossier des images.
        image_shape (tuple): forme d'une image.

    Returns:
        None ; écrit le PDF output_pdf_path : pour chaque piste vue sur au moins n_per_mask images, n_per_mask images au
        hasard, boîte en rouge.
    """
    frame_names = [
        p for p in os.listdir(video_dir)
        if os.path.splitext(p)[-1].lower() in [".jpg", ".jpeg"]
    ]
    frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))

    all_samples = defaultdict(list)
    for fname in tqdm(os.listdir(mask_dir), desc="Indexing masks"):
        if not fname.endswith(".npy"):
            continue
        frame_index = int(re.search(r"frame_(\d+)\.npy$", fname).group(1))   # <date>_<nom>_frame_<n>.npy
        fpath = os.path.join(mask_dir, fname)
        data = np.load(fpath, allow_pickle=True).item()
        for mask_num, mask_polygons in data.items():
            # Convert polygon back to numpy mask for get_bounding_box
            mask = polygons_to_mask(mask_polygons, (image_shape[0], image_shape[1]))  # You'll need to pass image_shape
            bbox = get_bounding_box(mask)
            if bbox is not None:
                all_samples[mask_num].append((frame_index, mask, bbox))
        del data
        gc.collect()

    with PdfPages(output_pdf_path) as pdf:  # le notebook affichait chaque figure avec plt.show()
        for mask_num, samples in all_samples.items():
            if len(samples) < n_per_mask:
                continue
            selected = random.sample(samples, n_per_mask)
            frame_indices = [f for f, _, _ in samples]

            fig, axes = plt.subplots(3, 3, figsize=(12, 9))
            axes = axes.flatten()
            for ax, (frame_index, mask, bbox) in zip(axes, selected):
                img_path = os.path.join(video_dir, frame_names[frame_index])
                image = Image.open(img_path).convert("RGB")
                if resize_factor != 1.0:
                    image = image.resize(
                        (int(image.width * resize_factor), int(image.height * resize_factor))
                    )
                    scale = resize_factor
                else:
                    scale = 1.0
                img_np = np.array(image)
                bbox_scaled = tuple(int(c * scale) for c in bbox)

                pad = 5
                x_min = max(bbox_scaled[0] - pad, 0)
                y_min = max(bbox_scaled[1] - pad, 0)
                x_max = min(bbox_scaled[2] + pad, img_np.shape[1])
                y_max = min(bbox_scaled[3] + pad, img_np.shape[0])

                ax.imshow(img_np)
                rect = Rectangle(
                    (x_min, y_min),
                    x_max - x_min,
                    y_max - y_min,
                    linewidth=1,
                    edgecolor='red',
                    facecolor='none'
                )
                ax.add_patch(rect)
                ax.set_title(f"Frame {frame_index}")
                ax.axis("off")
                del image, img_np

            earliest = min(frame_indices)
            latest = max(frame_indices)
            # nom de la vidéo dans le titre de chaque page
            fig.suptitle(f"{ID} | Mask #{mask_num} | Frames {earliest}–{latest}", fontsize=14)
            plt.tight_layout()
            pdf.savefig(fig)  # notebook : plt.show()
            plt.close(fig)
            gc.collect()


# ----- Cellule 47 : superposition d'un masque sur une image -----

colors = [
    (0, 0, 255),     # Red
    (0, 255, 0),     # Green
    (255, 0, 255),   # Magenta
    (255, 0, 0),     # Blue
    (0, 255, 255),   # Yellow
    (255, 165, 0),   # Orange
    (128, 0, 128)    # Purple
]

def save_frame_with_masks_cv2(frame_path, masks, output_path):
    """Dessine les masques d'une image, une couleur par piste, pour la vidéo de tracking.

    Args:
        frame_path (str): image d'origine.
        masks (dict): {piste: masque booléen}.
        output_path (str): image à écrire.

    Returns:
        None.
    """
    image = cv2.imread(frame_path)

    for i in masks.keys():
        mask = masks[i]
        color = mask_colors[i]
        red_overlay = np.zeros_like(image, dtype=np.uint8)

        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask[0]
        elif mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask[..., 0]

        mask = mask.astype(bool)
        red_overlay[mask] = color
        image = cv2.addWeighted(image, 1.0, red_overlay, 0.4, 0)

    cv2.imwrite(output_path, image)


# Suit chaque individu annoté dans toute la vidéo : SAM 2 reçoit ses points (« ici
# ») et ceux des autres individus sur la même image (« pas ici »)
def suivre_avec_points(fichier_points, dossier_images, dossier_sortie, device):
    """Fait le tracking de chaque individu cliqué : ses points « ici », les points des autres « pas ici ».

    Args:
        fichier_points (str): fichier JSON écrit par le carnet d'annotation.
        dossier_images (str): dossier des images de la vidéo.
        dossier_sortie (str): dossier des frame_<n>.npy à écrire.
        device (torch.device): matériel de calcul.

    Returns:
        int: nombre d'individus suivis.
    """
    # {"ind_1": {"1320": [[x, y], ...], "1800": [...]}, "ind_2": {...}}
    individus = json.load(open(os.path.expanduser(fichier_points)))["individus"]
    os.makedirs(dossier_sortie, exist_ok=True)
    images = sorted({int(n) for par_image in individus.values() for n in par_image})   # les images annotées
    predictor = load_sam_predictor(device)
    with torch.inference_mode():
        etat = predictor.init_state(video_path=dossier_images, async_loading_frames=True)
        # piste 1 = ind_1, piste 2 = ind_2...
        for piste, (nom, par_image) in enumerate(individus.items(), start=1):
            for n, points in par_image.items():
                # points des autres sur la même image
                autres = [p for nom2, par2 in individus.items() if nom2 != nom for p in par2.get(n, [])]
                predictor.add_new_points_or_box(etat, frame_idx=int(n), obj_id=piste,
                                                points=np.array(points + autres, np.float32),
                                                labels=np.array([1] * len(points) + [0] * len(autres), np.int32))
        masques = {}
        # d'abord vers l'avant, puis vers l'arrière
        for sens_inverse in (False, True):
            for image, ids, logits in predictor.propagate_in_video(etat, start_frame_idx=images[0],
                                                                   reverse=sens_inverse):
                masques[image] = {int(i): mask_to_polygons((logits[k] > 0).cpu().numpy().squeeze()) for k,
                                  i in enumerate(ids)}
    for image, d in masques.items():
        np.save(os.path.join(dossier_sortie, f"{ID}_frame_{image}.npy"), d)
    # le nombre d'individus, pour garder les pistes 1 à N
    return len(individus)


# Méthode SAMannot (https://github.com/gergelydinya/SAMannot, licence MIT) : un segment de
# tracking par image-clé. Le code est dans sam_annotator.py et label.py.
def suivre_avec_samannot(fichier_points, dossier_images, dossier_sortie, device):
    """Même but que suivre_avec_points, avec la méthode SAMannot (tracking depuis chaque image annotée).

    Args:
        fichier_points (str): fichier JSON écrit par le carnet d'annotation.
        dossier_images (str): dossier des images de la vidéo.
        dossier_sortie (str): dossier des frame_<n>.npy à écrire.
        device (torch.device): matériel de calcul.

    Returns:
        int: nombre d'individus suivis.
    """
    # importé ici : ce fichier n'est utile que dans ce mode
    from sam_annotator import SAM_Annotator, charger_points, ecrire_masques
    # on réutilise le chargement de SAM 2 de FLAIR
    annotateur = SAM_Annotator(predictor=load_sam_predictor(device))
    etiquettes = charger_points(annotateur, fichier_points, dossier_images)        # nos points -> un Label par individu
    annotateur.init_inference_state(dossier_images)
    # masques au format habituel de FLAIR
    ecrire_masques(annotateur.propagate_to_all_keyframes(), etiquettes, dossier_sortie, prefixe=f"{ID}_")
    return len(etiquettes)


# =====================================================================================================
# ÉTAPE 1 : images -> masques SAM 2 -> taille -> CLIP -> tracking vidéo -> PDF de contrôle
# =====================================================================================================
if args.etape == 1:
    print(f"Vidéo : {VIDEO} de {DEBUT} à {FIN}, {IMAGES_PAR_SECONDE} images/s, largeur {LARGEUR}, nom {NOM}")
    print(f"Phrases : jeu {args.jeu_phrases} ({len(clip_prompts)} phrases), seuil CLIP {clip_confidence}")
    print(f"Cibles : phrases {clip_correct}, somme des probabilités : {somme_cibles}")
    print(f"SAM 2 : box_nms_thresh {box_nms_thresh}, pred_iou_thresh {pred_iou_thresh}")

    # ----- Cellule 6 : versions -----
    print("PyTorch version:", torch.__version__)
    print("CUDA is available:", torch.cuda.is_available())

    # ----- Cellule 11 : images de la vidéo (ffmpeg) -----
    shutil.rmtree(video_dir, ignore_errors = True)
    os.makedirs(video_dir)  # notebook : %mkdir example_video
    subprocess.run(["ffmpeg", "-ss", DEBUT, "-to", FIN, "-i", VIDEO,
                    "-vf", f"fps={IMAGES_PAR_SECONDE},scale={LARGEUR}:-2",
                    "-q:v", "2", "-start_number", "0", f"{video_dir}/%05d.jpg"], check=True)

    # Correspondance image <-> temps : l'image n est à DEBUT + n / IMAGES_PAR_SECONDE secondes dans la vidéo d'origine
    # (lu par infos_masques.py et creer_annotation.py)
    # « hh:mm:ss », « mm:ss » ou « ss » -> secondes
    debut_s = sum(float(x) * 60 ** i for i, x in enumerate(reversed(DEBUT.split(":"))))
    json.dump({"video": VIDEO, "debut_s": debut_s, "images_par_seconde": IMAGES_PAR_SECONDE},
              open(f"{ID}_temps.json", "w"))

    # ----- Cellule 17 : chargement des modèles -----
    print("Torch is cuda available:", torch.cuda.is_available())
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()

    device = setup_device(device_pref)
    print("Using device:", device)

    # Load SAM2
    predictor = load_sam_predictor(device)
    mask_generator = load_mask_generator(device)

    # ----- Cellule 18 : une image sur frame_gap -----
    frame_gap = run_every_n_frames
    frame_names = sorted([
        p for p in os.listdir(video_dir)
        if os.path.splitext(p)[-1].lower() in [".jpg", ".jpeg"]
    ], key=lambda p: int(os.path.splitext(p)[0]))

    images = [
        np.array(Image.open(os.path.join(video_dir, frame_names[i])).convert("RGB"))
        for i in range(0, len(frame_names), frame_gap)
    ]

    # ----- Cellule 20 : image avec grille tous les 100 pixels, pour estimer min_mask_length et max_mask_length -----
    second = 1
    plt.figure(figsize=(9, 6))
    plt.title(f"Second {second}")
    plt.imshow(images[second])

    # Get image dimensions
    height, width = images[0].shape[:2]

    # Add vertical grid lines
    for x in range(0, width, 100):
        plt.axvline(x=x, color='white', linewidth=0.8, alpha=0.5)

    # Add horizontal grid lines
    for y in range(0, height, 100):
        plt.axhline(y=y, color='white', linewidth=0.8, alpha=0.5)

    plt.savefig(grille_png, dpi=100)  # notebook : plt.show()
    plt.close()
    gc.collect()

    # ----- Cellule 23 : masques SAM 2 + boîtes -----
    all_frames_bboxes = []
    diag_sam = []  # diagnostic : nombre de candidats de SAM 2 par image
    for i, img in enumerate(tqdm(images)):
        masks = mask_generator.generate(img)
        n_sam = len(masks)  # diagnostic
        masks = keep_masks(masks, min_mask_length, max_mask_length)
        diag_sam.append((i, n_sam, len(masks)))  # diagnostic : avant et après le filtre de taille
        boxes = bboxes_from_masks(masks, img.shape, bbox_buffer)
        all_frames_bboxes.append(boxes)
        torch.cuda.empty_cache()

    # ----- Cellule 25 : CLIP -----
    clip_processor, clip_model = load_clip_model()

    # ----- Cellule 28 : filtre CLIP -----
    keep_boxes = []
    diag_clip = []  # diagnostic : probabilités de CLIP pour chaque boîte
    prompts = clip_prompts
    os.makedirs(box_dir, exist_ok=True)

    for i, (img, bboxes) in enumerate(zip(images, all_frames_bboxes)):
        crops = [img[y1:y2+1, x1:x2+1] for x1, y1, x2, y2 in bboxes]
        if not crops: continue

        inputs = clip_processor(text=prompts, images=crops, return_tensors="pt", padding=True)
        outputs = clip_model(**inputs)
        probs = outputs["logits_per_image"].softmax(dim=1).detach().numpy()
        for j, p in enumerate(probs):  # diagnostic : toutes les probabilités, boîtes gardées ou non
            diag_clip.append((i, j, *bboxes[j], *[round(float(x), 4) for x in p]))

        # « shark_probs » : nom gardé de FLAIR ; ici, les probabilités des phrases cibles (dugong)
        shark_probs = [p[clip_correct] for p in probs]
        if somme_cibles:  # une seule valeur par boîte, la somme des probabilités des phrases cibles
            shark_probs = [[sum(p)] for p in shark_probs]
        for j, probs in enumerate(shark_probs):
            for prob in probs:
              if prob > clip_confidence:
                  keep_boxes.append((i, j, bboxes[j]))

                  # Save the cropped image (notebook : displayed with plt.show())
                  print("Second", i)
                  plt.imsave(os.path.join(box_dir, f"{ID}_{i:03d}_{j}.png"), crops[j])
                  gc.collect()

    # diagnostic : deux petits fichiers pour comprendre où l'animal est perdu
    with open(f"{ID}_diagnostic_sam.csv", "w") as f:
        f.write("seconde,candidats_sam,apres_filtre_taille\n")
        for ligne in diag_sam:
            f.write(",".join(map(str, ligne)) + "\n")
    with open(f"{ID}_diagnostic_clip.csv", "w") as f:
        f.write("seconde,boite,x1,y1,x2,y2," + ",".join(f"p{k}" for k in range(len(prompts))) + "\n")
        for ligne in diag_clip:
            f.write(",".join(map(str, ligne)) + "\n")

    # === Save to .txt ===
    txt_out = output_txt
    with open(txt_out, "w") as f:
        for i, j, bbox in keep_boxes:
            f.write(f"{i},{j},{','.join(map(str, bbox))}\n")

    print(f"Saved {len(keep_boxes)} boxes to {txt_out}")

    # === Reorganize to frame_keep_boxes ===
    frame_keep_boxes = [[] for _ in range(len(images))]
    for i, j, bbox in keep_boxes:
        frame_keep_boxes[i].append((i, j, bbox))

    # ----- Cellule 30 : état d'inférence du tracking vidéo -----
    print("Setting inference state...")
    image = np.array(Image.open(os.path.join(video_dir, frame_names[0])).convert("RGB"))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        inference_state = predictor.init_state(video_path=video_dir, async_loading_frames=True)

    # ----- Cellule 32 : dossier de sortie du tracking -----
    shutil.rmtree(output_dir_prefix, ignore_errors=True)

    # ----- Cellule 38 : tracking vidéo -----
    run_propagation(
        predictor=predictor,
        inference_state=inference_state,
        frame_keep_boxes=frame_keep_boxes,
        frame_names=frame_names,
        video_dir=video_dir,
        image_shape=image.shape,
        frame_gap=frame_gap,
        window_length=window_length,
        output_dir=output_dir_prefix,
        bbox_buffer=bbox_buffer
    )

    # ----- Cellule 39 : grille de contrôle (PDF) -----
    display_mask_grid(
        n_per_mask=n_per_mask,
        resize_factor=resize_factor,
        mask_dir=output_dir_prefix,
        video_dir=video_dir,
        image_shape=image.shape
    )

    print(f"Étape 1 terminée. À regarder : {grille_png}, {box_dir}/ et {output_pdf_path}.")
    print("Puis, selon ce que vous voyez dans le PDF :")
    print(f"  - au moins un masque est bon : python -u segmenter_la_video.py --etape 2 --nom {ID} --garder <numéros "
          f"des masques à garder>")
    print(f"  - aucun masque n'est bon     : python -u segmenter_la_video.py --etape 2 --nom {ID} --garder aucun   "
          f"(prépare l'annotation de 3 images)")


# =====================================================================================================
# ÉTAPE 2 : élagage manuel -> superposition -> vidéo finale
# =====================================================================================================
else:
    if not args.garder and not args.points:
        parser.error("l'étape 2 demande --garder (numéros des masques vus dans le PDF, ex. 2,5 ; ou « aucun ») ou "
                     "--points (fichier de points)")

    # aucun masque n'est bon : on prépare l'annotation de 3 images, sans toucher aux résultats
    if args.garder == "aucun" and not args.points:
        resultat = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "creer_annotation.py"), NOM] + (args.instants.split(",") if args.instants else []))
        # creer_annotation.py a déjà écrit la raison (images absentes, vidéo trop courte...)
        if resultat.returncode != 0:
            sys.exit(resultat.returncode)
        print(f"Aucun masque gardé. Ouvrez {chemins.fichier(chemins.flair(NOM), 'annotation.ipynb')} dans "
              f"JupyterLab, annotez, exécutez ses deux cellules, puis :")
        print(f"python -u segmenter_la_video.py --etape 2 --nom {ID} --points "
              f"{chemins.fichier(chemins.flair(NOM), 'points.json')}")
        sys.exit(0)

    # On retrouve ce que l'étape 1 gardait en mémoire dans le notebook (cellules 18 et 30)
    frame_names = sorted([
        p for p in os.listdir(video_dir)
        if os.path.splitext(p)[-1].lower() in [".jpg", ".jpeg"]
    ], key=lambda p: int(os.path.splitext(p)[0]))
    image = np.array(Image.open(os.path.join(video_dir, frame_names[0])).convert("RGB"))

    # ----- Cellule 42 -----
    shutil.rmtree(pruned_output_dir, ignore_errors=True)

    # individus séparés par vos points : piste 1 = ind_1, piste 2 = ind_2...
    if args.points:
        masques_source = f"{ID}_masques_points"
        suivre = suivre_avec_samannot if args.methode == "samannot" else suivre_avec_points
        nb_individus = suivre(args.points, video_dir, masques_source, setup_device(device_pref))
        keep_keys = list(range(1, nb_individus + 1))
    else:                                            # comportement habituel : on garde les pistes choisies dans le PDF
        masques_source = output_dir_prefix
        # Only list the mask numbers that correspond to true positives from the display grid (notebook : [2])
        keep_keys = [int(k) for k in args.garder.split(",")]

    # ----- Cellule 43 : on ne garde que les masques choisis -----
    keep_keys = set(keep_keys)  # use a set for faster lookup

    os.makedirs(pruned_output_dir, exist_ok=True)
    SEUIL_SUPERPOSITION = args.superposition
    nb_superposes = 0

    for fname in tqdm(os.listdir(masques_source), desc="Filtering mask files"):
        if not fname.endswith(".npy"):
            continue

        fpath = os.path.join(masques_source, fname)
        data = np.load(fpath, allow_pickle=True).item()

        filtered = {k: v for k, v in data.items() if k in keep_keys}

        # Superposition : deux pistes sur le même animal = zones blanches dans la vidéo ; si
        # un masque recouvre un masque déjà gardé sur plus de SEUIL_SUPERPOSITION de la plus
        # petite surface, on garde la piste au plus petit numéro
        if SEUIL_SUPERPOSITION < 1 and len(filtered) > 1:
            gardes = {}
            for k in sorted(filtered):
                m = polygons_to_mask(filtered[k], image.shape[:2]) > 0
                if any((m & g).sum() > SEUIL_SUPERPOSITION * min(m.sum(), g.sum()) for g in gardes.values() if min(m.sum(), g.sum()) > 0):
                    nb_superposes += 1
                    continue
                gardes[k] = m
            filtered = {k: filtered[k] for k in gardes}

        outpath = os.path.join(pruned_output_dir, fname)
        np.save(outpath, filtered)

        del data, filtered

    print(f"Superposition : {nb_superposes} masques retirés (recouvrement > {SEUIL_SUPERPOSITION:.0%} de la plus "
          f"petite surface)")
    gc.collect()

    # ----- Cellule 46 -----
    shutil.rmtree(output_overlaid_frames_dir, ignore_errors=True)

    # ----- Cellule 47 -----
    os.makedirs(output_overlaid_frames_dir, exist_ok=True)

    # Define min and max frames (update as needed)
    min_frame = 0
    max_frame = len(frame_names) - 1

    # au-delà de 7 pistes les couleurs reprennent (avant : KeyError) ; ordre trié = couleur stable par numéro
    mask_colors = {k: colors[i % len(colors)] for i, k in enumerate(sorted(keep_keys))}

    # ----- Cellule 48 : image par image -----
    for frame_idx in tqdm(range(min_frame, max_frame + 1), desc="Processing frames"):
        mask_path = os.path.join(pruned_output_dir, f'{ID}_frame_{frame_idx}.npy')
        masks = {}

        if os.path.exists(mask_path):
          mask_polygons = np.load(mask_path, allow_pickle=True).item()
          masks = {k: polygons_to_mask(v, image.shape[:2]) for k, v in mask_polygons.items()}


        frame_path = os.path.join(video_dir, frame_names[frame_idx])
        output_path = os.path.join(output_overlaid_frames_dir, f'{frame_idx:05d}.jpg')

        save_frame_with_masks_cv2(frame_path, masks, output_path)

        if frame_idx % 100 == 0:
            gc.collect()

    # ----- Cellule 51 : images -> vidéo mp4 -----
    subprocess.run(["ffmpeg", "-y", "-framerate", str(framerate), "-pattern_type", "glob",
                    "-i", f"{output_overlaid_frames_dir}/*.jpg",
                    "-vf", "scale=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", output_video],
                   check=True)

    print(f"Vidéo finale : {output_video}")

    # Le tableau des mesures de chaque masque (infos_masques.py) est fait ensuite par lancer_segmentation_etape2.sh,
    # avec venv_sift.
