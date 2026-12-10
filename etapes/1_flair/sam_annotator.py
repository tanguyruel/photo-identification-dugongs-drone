# Adapté de SAMannot : https://github.com/gergelydinya/SAMannot (commit 5abbadc)
# Licence MIT, Copyright (c) 2025 Gergely Dinya and Anna Gelencsér-Horváth : voir LICENSE-SAMannot.txt
# Nos changements portent le commentaire « modifié par nous », nos ajouts « ajouté par nous » ; le reste est copié tel quel.
"""sam_annotator.py : le moteur d'annotation de SAMannot, adapté pour suivre sur un serveur sans écran les individus cliqués par l'opérateur."""
import cv2  
import torch 
import time
import numpy as np
import os
from label import Label
from sam2.build_sam import build_sam2_video_predictor
import shutil
import json  # ajouté par nous
class SAM_Annotator:
    """Moteur d'annotation de SAMannot, sans interface : charge SAM 2, garde les points de chaque individu (Label) et en tire les masques, image par image ou propagés dans la vidéo."""
    def __init__(self, model_type="vit_b", model_cfg_path = None, ckpt_path=None, predictor=None):  # modifié par nous : predictor déjà chargé par FLAIR
        """Prépare l'annotateur (modifié par nous : on lui passe le prédicteur SAM 2 déjà chargé par FLAIR).

        Args:
            model_type (str): type de modèle de l'original ; inutilisé chez nous.
            model_cfg_path (str | None): configuration de SAM 2 ; inutilisée chez nous.
            ckpt_path (str | None): poids de SAM 2 ; inutilisés chez nous.
            predictor: prédicteur vidéo SAM 2 déjà chargé, ou None.

        Returns:
            None.
        """
        self.model_loaded = False
        self.model_loading = False
        self.model_type = model_type
        self.ckpt_path = ckpt_path
        self.model_cfg_path = model_cfg_path
        self.labels = []
        self.object_id_to_label_name = {}
        self.blocking_frames = []
        self.current_block = 0
        self.media_files = []
        self.propagation_blocks = {}
        self.loading_stages = [
            "Loading model weights",
            "Setup complete"
        ]
        self.current_stage = 0
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            torch.autocast(device_type="cuda", dtype=torch.float16).__enter__()
            if torch.cuda.get_device_properties(0).major >= 8: # 8 ~ Ampere
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
        else:
            self.device = torch.device('cpu')
            print('Warning: only cpu available, SAM2 will not work properly')
        self.curr_img_idx = -1
        self.inference_state = None
        self.tracking_init = False
        self.object_ids = {}
        self.frame_names = None
        self.predictor = predictor  # ajouté par nous
        if predictor is not None:  # ajouté par nous : on réutilise le modèle que FLAIR a déjà chargé
            self.model_loaded = True
    def load_model(self, status_callback):
        """Charge SAM 2 depuis model_cfg_path et ckpt_path (chemin de l'original, inutilisé chez nous).

        Args:
            status_callback (callable | None): fonction qui reçoit les messages de chargement.

        Returns:
            bool: True si le modèle est chargé, False en cas d'erreur.
        """
        if self.model_loaded or self.model_loading:
            return True
        self.model_loading = True
        try:
            start_time = time.time()
            self._update_loading_stage(status_callback)
            self.predictor = build_sam2_video_predictor(self.model_cfg_path, self.ckpt_path).to(device=self.device)
            self._update_loading_stage(status_callback)
            self.model_loaded = True
            self.model_loading = False
            load_time = time.time() - start_time
            if status_callback:
                status_callback(f"SAM2 loaded successfully in {load_time:.1f}s (using {self.device})")
            return True
        except Exception as e:
            if status_callback:
                status_callback(f"Error loading SAM2: {str(e)}")
            self.model_loading = False
            return False
    def _update_loading_stage(self, status_callback):
        """Envoie le message de l'étape de chargement suivante.

        Args:
            status_callback (callable | None): fonction qui reçoit le message.

        Returns:
            None.
        """
        if self.current_stage < len(self.loading_stages):
            stage_text = self.loading_stages[self.current_stage]
            if status_callback:
                progress = f"[{self.current_stage+1}/{len(self.loading_stages)}]"
                status_callback(f"Loading SAM2 model {progress} {stage_text}")
            self.current_stage += 1
    def is_model_loaded(self):
        """Dit si SAM 2 est chargé.

        Returns:
            bool: True si le modèle est chargé.
        """
        return self.model_loaded
    def _find_most_recent_prompt(self,label,idx):
        """Cherche la dernière image annotée par des points pour un individu.

        Args:
            label (Label): individu.
            idx (int): numéro de l'image ; on cherche à cette image ou avant, dans le bloc courant.

        Returns:
            int: numéro de l'image trouvée, ou -1.
        """
        most_recent_prompt = -1
        for pt in label.pts[self.current_block]:
            if pt.idx <= idx:
                most_recent_prompt = np.amax([most_recent_prompt,pt.idx])
        return most_recent_prompt
    def _find_most_recent_prompt_box(self,label,idx):
        """Cherche la dernière image annotée par une boîte pour un individu.

        Args:
            label (Label): individu.
            idx (int): numéro de l'image ; on cherche à cette image ou avant, dans le bloc courant.

        Returns:
            int: numéro de l'image trouvée, ou -1.
        """
        most_recent_prompt = -1
        for box in label.boxes[self.current_block]:
            if box.idx <= idx:
                most_recent_prompt = np.amax([most_recent_prompt,box.idx])
        return most_recent_prompt
    def _preprocess_label(self,label,idx,flag=0):
        """Rassemble les points et la boîte d'un individu, prêts pour SAM 2.

        Args:
            label (Label): individu.
            idx (int): numéro de l'image.
            flag (int): 0 = points de l'image courante ; 1 = points de la dernière image annotée à idx ou avant.

        Returns:
            tuple: (coordonnées des points (np.ndarray n x 2), types des points (np.ndarray), boîtes (np.ndarray, une au plus),
            image des points utilisés, image de la boîte utilisée ; -1 si aucune).
        """
        pt_coords = []
        pt_labels = []
        boxes = []
        most_recent_prompt = -1
        most_recent_prompt_box = -1
        if flag == 1:
            most_recent_prompt = self._find_most_recent_prompt(label,idx)
        for pt in label.pts[self.current_block]:
            if flag == 0 and pt.idx == self.curr_img_idx:
                pt_coords.append([pt.x, pt.y])
                pt_labels.append(pt.pt_type)
            if flag == 1 and pt.idx == most_recent_prompt:
                pt_coords.append([pt.x, pt.y])
                pt_labels.append(pt.pt_type)
        if flag == 1:
            most_recent_prompt_box = self._find_most_recent_prompt_box(label,idx)
        for box in label.boxes[self.current_block]:
            if flag == 0 and box.idx == self.curr_img_idx:
                boxes.append([box.fx,box.fy,box.x,box.y])
            if flag == 1 and box.idx== most_recent_prompt_box:
                boxes.append([box.fx,box.fy,box.x,box.y])
            if len(boxes) > 0:
                boxes = [boxes[0]]
        pt_coords = np.array(pt_coords)
        pt_labels = np.array(pt_labels)
        boxes = np.array(boxes)
        return pt_coords, pt_labels, boxes, most_recent_prompt, most_recent_prompt_box
    def _get_object_id_for_label(self, label_name):
        """Donne le numéro d'objet SAM 2 d'un individu dans le bloc courant (créé au premier appel).

        Args:
            label_name (str): nom de l'individu.

        Returns:
            int: numéro d'objet SAM 2.
        """
        if (label_name + str(self.current_block)) not in self.object_ids:
            self.object_ids[(label_name + str(self.current_block))] = len(self.object_ids) + 1
            self.object_id_to_label_name[self.object_ids[(label_name + str(self.current_block))]] = label_name
        return self.object_ids[(label_name + str(self.current_block))]
    def init_inference_state(self, path, status_callback=None):
        """Charge les images d'un dossier dans SAM 2 pour le tracking.

        Args:
            path (str): dossier des images JPEG de la vidéo.
            status_callback (callable | None): fonction qui reçoit les messages.

        Returns:
            bool: True si c'est prêt, False sinon (modèle absent ou erreur).
        """
        if not self.model_loaded:
            return False
        try:
            self.inference_state = self.predictor.init_state(video_path=path, async_loading_frames=True)  # modifié par nous : images chargées au fur et à mesure (mémoire du GPU)
            self.tracking_init = True
            if status_callback:
                status_callback(f"SAM2 tracking initialized successfully!")
            return True
        except Exception as e:
            if status_callback:
                status_callback(f"Error initializing SAM2 tracking: {str(e)}")
            return False
    def generate_mask_for_frame(self,idx,flag=0):
        """Calcule le masque de chaque individu sur une seule image (inutilisé chez nous).

        Args:
            idx (int): numéro de l'image.
            flag (int): comme pour _preprocess_label.

        Returns:
            dict: {idx: {nom de l'individu: masque booléen}}, ou {} en cas d'erreur.
        """
        if not self.model_loaded:
            return {}
        try:
            print(f"### {self.media_files}")
            current_path = self.media_files[idx]
            img_dir = os.path.dirname(current_path)
            os.makedirs("./singular_temp_dir/",exist_ok=True)
            shutil.copy(current_path,os.path.join("./singular_temp_dir/",os.path.basename(current_path)))
            if not self.tracking_init or self.inference_state is None:
                temp_inference_state = self.predictor.init_state(video_path=img_dir)
            else:
                temp_inference_state = self.inference_state
            results = {}
            for label in self.labels:
                pt_coords, pt_labels, boxes, _, _ = self._preprocess_label(label,idx,flag)
                if pt_coords.shape[0] != 0:
                    with torch.autocast('cuda' if torch.cuda.is_available() else 'cpu', dtype=torch.float16):
                        _, obj_ids, mask_logits = self.predictor.add_new_points_or_box(
                            inference_state=temp_inference_state,
                            frame_idx=self.curr_img_idx,
                            obj_id=self._get_object_id_for_label(label.name),
                            points=pt_coords,
                            labels=pt_labels
                        )
                if boxes.shape[0] != 0:
                    with torch.autocast('cuda' if torch.cuda.is_available() else 'cpu', dtype=torch.float16):
                        _, obj_ids, mask_logits = self.predictor.add_new_points_or_box(
                            inference_state=temp_inference_state,
                            frame_idx=self.curr_img_idx,
                            obj_id=self._get_object_id_for_label(label.name),
                            box = boxes
                        )
            mask = (mask_logits > 0.0).cpu().numpy()
            frame_results = {}
            for j, obj_id in enumerate(obj_ids):
                frame_results[self.object_id_to_label_name[obj_id]] = mask[j]
            results[idx] = frame_results
            if not self.tracking_init or self.inference_state is None:
                self.predictor.reset_state(temp_inference_state)
            return results
        except Exception as e:
            print(f"Error generating mask: {str(e)}")
            return {}
    def propagate(self, direction, start_frame_idx, end_frame_idx = None, progress_callback = None, flag = 1):
        """Fait le tracking de tous les individus dans un seul sens.

        Args:
            direction (int): 1 = vers l'avant, -1 = vers l'arrière.
            start_frame_idx (int): image de départ.
            end_frame_idx (int | None): dernière image (None = jusqu'au bout).
            progress_callback (callable | None): fonction qui reçoit l'avancement.
            flag (int): comme pour _preprocess_label (défaut 1 : dernière image annotée).

        Returns:
            dict: {numéro d'image: {nom de l'individu: masque booléen}}, ou {} si le tracking n'est pas prêt ou échoue.
        """
        if not self.tracking_init:
            print("Tracking not initialized!")
            return {}
        try:
            self.predictor.reset_state(self.inference_state)
            for label in self.labels:
                pt_coords, pt_labels, boxes, most_recent_prompt, most_recent_prompt_box = self._preprocess_label(label,start_frame_idx,flag)
                if pt_coords.shape[0] != 0:
                    with torch.autocast('cuda' if torch.cuda.is_available() else 'cpu', dtype=torch.float16):
                        self.predictor.add_new_points_or_box(
                            inference_state=self.inference_state,
                            frame_idx=most_recent_prompt,
                            obj_id=self._get_object_id_for_label(label.name),
                            points=pt_coords,
                            labels=pt_labels
                        )
                if boxes.shape[0] != 0:
                    with torch.autocast('cuda' if torch.cuda.is_available() else 'cpu', dtype=torch.float16):
                        self.predictor.add_new_points_or_box(
                            inference_state=self.inference_state,
                            frame_idx=most_recent_prompt_box,
                            obj_id=self._get_object_id_for_label(label.name),
                            box = boxes
                        )
            results = {}
            prop_extra_frame = True
            if direction == 1:
                if end_frame_idx is None:
                    end_frame_idx = len(self.media_files)
                max_efi = 1000000
                for k,v in self.propagation_blocks[self.current_block].items():
                    if k > start_frame_idx and k < max_efi:
                        max_efi = k
                        prop_extra_frame = False
                end_frame_idx = np.amin([end_frame_idx,max_efi])
                if prop_extra_frame:
                    end_frame_idx += 1
                total_prop_frames = end_frame_idx - start_frame_idx - 1
            else:
                if end_frame_idx is None:
                    end_frame_idx = 0
                max_efi = -1000000
                for k,v in self.propagation_blocks[self.current_block].items():
                    if k < start_frame_idx and k > max_efi:
                        max_efi = k
                end_frame_idx = np.amax([end_frame_idx,max_efi+1])
                if end_frame_idx is not None:
                    total_prop_frames = start_frame_idx - end_frame_idx
                else:
                    total_prop_frames = start_frame_idx
            with torch.autocast('cuda' if torch.cuda.is_available() else 'cpu', dtype=torch.float16):
                for i, (out_frame_idx, out_obj_ids, out_mask_logits) in enumerate(
                        self.predictor.propagate_in_video(self.inference_state,start_frame_idx=start_frame_idx,max_frame_num_to_track=total_prop_frames,reverse=(direction != 1))):
                    masks = (out_mask_logits > 0.0).cpu().numpy()
                    frame_results = {}
                    for j, obj_id in enumerate(out_obj_ids):
                        frame_results[self.object_id_to_label_name[obj_id]] = masks[j]
                    results[out_frame_idx] = frame_results
                    if progress_callback:
                        progress = (i / total_prop_frames) * 100
                        progress_callback(f"Processing data...", progress)
            torch.cuda.empty_cache()
            self.predictor.reset_state(self.inference_state)
            return results
        except Exception as e:
            print(f"Error propagating masks: {str(e)}")
            if progress_callback:
                progress_callback(f"Error propagating masks: {str(e)}", 0)
            return {}
    def propagate_to_all(self, current_frame_idx, start_frame_idx = None, end_frame_idx = None, progress_callback = None, flag = 1):
        """Fait le tracking vers l'avant puis vers l'arrière depuis une image.

        Args:
            current_frame_idx (int): image de départ.
            start_frame_idx, end_frame_idx (int | None): bornes du tracking.
            progress_callback (callable | None): fonction qui reçoit l'avancement.
            flag (int): comme pour _preprocess_label.

        Returns:
            dict: fusion des deux résultats, {numéro d'image: {nom de l'individu: masque}}.
        """
        forward_prop_results = self.propagate(1,current_frame_idx,end_frame_idx,progress_callback,flag)
        backward_prop_results = self.propagate(-1,current_frame_idx,start_frame_idx,progress_callback,flag)
        return forward_prop_results | backward_prop_results

    def propagate_to_all_keyframes(self, progress_callback = None):  # ajouté par nous : leur propagate_to_all part d'UNE image, nous partons de toutes les images-clés
        """Fait le tracking depuis chaque image annotée jusqu'aux images annotées voisines.

        Args:
            progress_callback (callable | None): fonction qui reçoit l'avancement.

        Returns:
            dict: {numéro d'image: {nom de l'individu: masque}} ; sur chaque image, le résultat de l'image annotée la plus proche l'emporte.
        """
        retenu = {}                                                                   # (image, individu) -> (distance à l'image-clé, masque)
        for cle in sorted(self.propagation_blocks[self.current_block]):
            for direction in (1, -1):
                for image, masques in self.propagate(direction, cle, progress_callback=progress_callback).items():
                    for nom, masque in masques.items():
                        distance = abs(image - cle)
                        if (image, nom) not in retenu or distance < retenu[(image, nom)][0]:
                            retenu[(image, nom)] = (distance, masque)
        resultats = {}                                                                # image -> {individu: masque}
        for (image, nom), (distance, masque) in retenu.items():
            resultats.setdefault(image, {})[nom] = masque
        return resultats

# ----------------------------------------------------------------------------------------------------------
# Ajouté par nous : le lien entre notre fichier de points (écrit par le notebook d'annotation) et SAMannot.
# ----------------------------------------------------------------------------------------------------------
def charger_points(annotateur, fichier_points, dossier_images):  # ajouté par nous
    """Remplit l'annotateur avec notre fichier de points (ajouté par nous).

    Args:
        annotateur (SAM_Annotator): annotateur à remplir.
        fichier_points (str): fichier JSON écrit par le carnet d'annotation ({"individus": {nom: {image: [[x, y], ...]}}}).
        dossier_images (str): dossier des images JPEG de la vidéo.

    Returns:
        list[Label]: les individus ; les points d'un individu servent de points « pas ici » aux autres.
    """
    individus = json.load(open(os.path.expanduser(fichier_points)))["individus"]
    annotateur.media_files = sorted(os.path.join(dossier_images, f) for f in os.listdir(dossier_images) if f.lower().endswith((".jpg", ".jpeg")))
    annotateur.labels = []
    images_cles = set()
    for nom, par_image in individus.items():
        label = Label(nom)
        label.pts[0], label.boxes[0] = [], []                                         # bloc 0 = toute la vidéo
        for image, points in par_image.items():
            if not points:
                continue
            images_cles.add(int(image))
            for x, y in points:
                label.add_pt(x, y, 1, int(image), 0)                                  # point « ici »
            for nom2, par_image2 in individus.items():
                if nom2 != nom:
                    for x, y in par_image2.get(image, []):
                        label.add_pt(x, y, 0, int(image), 0)                          # point d'un autre individu : « pas ici »
        annotateur.labels.append(label)
    annotateur.current_block = 0
    annotateur.propagation_blocks = {0: {image: True for image in sorted(images_cles)}}  # leurs « blocs » : ici, les images-clés de la vidéo entière
    return annotateur.labels


def ecrire_masques(resultats, labels, dossier_sortie, prefixe=""):  # ajouté par nous
    """Écrit les masques du tracking au format de FLAIR (ajouté par nous).

    Args:
        resultats (dict): {numéro d'image: {nom de l'individu: masque}}, sortie du tracking.
        labels (list[Label]): individus, dans l'ordre des pistes (piste 1 = premier individu).
        dossier_sortie (str): dossier créé au besoin.
        prefixe (str): début du nom de chaque fichier, ex. 20260327_DJI_0356_ (l'identifiant de la vidéo).

    Returns:
        None ; écrit un <prefixe>frame_<n>.npy par image ({piste: polygones}).
    """
    os.makedirs(dossier_sortie, exist_ok=True)
    piste = {label.name: i for i, label in enumerate(labels, start=1)}
    for image, par_label in resultats.items():
        d = {}
        for nom, masque in par_label.items():
            contours, _ = cv2.findContours(np.squeeze(masque).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            d[piste[nom]] = [c.reshape(-1, 2).tolist() for c in contours if len(c) >= 3]
        np.save(os.path.join(dossier_sortie, f"{prefixe}frame_{image}.npy"), d)
