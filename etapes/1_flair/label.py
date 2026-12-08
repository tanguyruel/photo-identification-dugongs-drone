# Repris sans modification de SAMannot : https://github.com/gergelydinya/SAMannot (commit 5abbadc)
# Licence MIT, Copyright (c) 2025 Gergely Dinya and Anna Gelencsér-Horváth : voir LICENSE-SAMannot.txt
"""label.py : les objets point, boîte et individu du moteur d'annotation SAMannot (copie, seules ces descriptions sont ajoutées)."""
import numpy as np
class PPoint:
    """Un clic sur une image : « ici » ou « pas ici »."""
    def __init__(self,x,y,pt_type,idx):
        """Crée un point cliqué sur une image.

        Args:
            x, y (float): coordonnées du point dans l'image (pixels).
            pt_type (int): 1 = « l'animal est ici », 0 = « pas ici ».
            idx (int): numéro de l'image.

        Returns:
            None.
        """
        self.x = x
        self.y = y
        self.pt_type = pt_type
        self.idx = idx
class PBox:
    """Une boîte tracée sur une image (nous n'en utilisons pas)."""
    def __init__(self,fx,fy,x,y,pt_type,idx):
        """Crée une boîte tracée sur une image.

        Args:
            fx, fy (float): premier coin de la boîte (pixels).
            x, y (float): coin opposé (pixels).
            pt_type (int): type de la boîte (comme pour un point).
            idx (int): numéro de l'image.

        Returns:
            None.
        """
        self.fx = fx
        self.fy = fy
        self.x = x
        self.y = y
        self.pt_type = pt_type
        self.idx = idx
class Label:
    """Un individu annoté, avec ses points et ses boîtes."""
    def __init__(self, name, col=None):
        """Crée un individu sans point ni boîte.

        Args:
            name (str): nom de l'individu (chez nous : numéro de piste en texte).
            col (str | None): couleur d'affichage « #rrggbb », ou None.

        Returns:
            None.
        """
        self.name = name
        self.col = col
        self.pts = {}
        self.boxes = {}
        self.features = []
        self.prop_frames = {}
    def find_most_recent_feature(self,idx, img_idx):
        """Cherche la dernière valeur donnée à une caractéristique de l'individu, à une image ou avant.

        Args:
            idx (int): numéro de la caractéristique.
            img_idx (int): numéro de l'image.

        Returns:
            la valeur fixée la plus récente, ou « » (une espace) s'il n'y en a pas.
        """
        most_recent_idx = -1
        feature_id = -1
        for i, modification in enumerate(self.features[idx]):
            if modification[1] <= img_idx:
                most_recent_idx = np.amax([most_recent_idx,modification[1]])
                feature_id = i
        if most_recent_idx != -1:
            return self.features[idx][feature_id][0]
        return " "
    def modify_feature(self, feature_idx, feature_value, frame_idx):
        """Donne une valeur à une caractéristique de l'individu, à partir d'une image.

        Args:
            feature_idx (int): numéro de la caractéristique.
            feature_value: nouvelle valeur.
            frame_idx (int): image à partir de laquelle la valeur vaut.

        Returns:
            None.
        """
        self.features[feature_idx].append((feature_value, frame_idx))
    def add_pt(self, x,y, pt_type,idx,block_idx):
        """Ajoute un point à l'individu.

        Args:
            x, y (float): coordonnées du point (pixels).
            pt_type (int): 1 = « ici », 0 = « pas ici ».
            idx (int): numéro de l'image.
            block_idx (int): bloc de vidéo (chez nous : 0 = toute la vidéo).

        Returns:
            int: len(self.pts) - 1 (nombre de blocs moins un, comme dans l'original ; pas l'indice du point).
        """
        if block_idx not in self.pts:
            self.pts[block_idx] = []
        self.pts[block_idx].append(PPoint(x,y,pt_type,idx))
        return len(self.pts)-1
    def add_box(self,fx, fy, x, y, pt_type,idx,block_idx):
        """Ajoute une boîte à l'individu.

        Args:
            fx, fy, x, y (float): deux coins opposés de la boîte (pixels).
            pt_type (int): type de la boîte.
            idx (int): numéro de l'image.
            block_idx (int): bloc de vidéo.

        Returns:
            int: len(self.pts) - 1, comme dans l'original.
        """
        if block_idx not in self.boxes:
            self.boxes[block_idx] = []
        self.boxes[block_idx].append(PBox(fx,fy,x,y,pt_type,idx))
        return len(self.pts)-1
    def remove_pt(self, idx, block_idx):
        """Retire un point de l'individu (rien si l'indice n'existe pas).

        Args:
            idx (int): indice du point dans le bloc.
            block_idx (int): bloc de vidéo.

        Returns:
            None.
        """
        if 0 <= idx < len(self.pts[block_idx]):
            del self.pts[block_idx][idx]
    def remove_box(self, idx, block_idx):
        """Retire une boîte de l'individu (rien si l'indice n'existe pas).

        Args:
            idx (int): indice de la boîte dans le bloc.
            block_idx (int): bloc de vidéo.

        Returns:
            None.
        """
        if 0 <= idx < len(self.boxes[block_idx]):
            del self.boxes[block_idx][idx]
    def clear_pts(self,block_idx):
        """Retire tous les points de l'individu dans un bloc.

        Args:
            block_idx (int): bloc de vidéo.

        Returns:
            None.
        """
        self.pts[block_idx] = []
    def to_dict(self):
        """Rend l'individu sous forme de dictionnaire.

        Returns:
            dict: {name, color, pts, features}.
        """
        return { 'name': self.name, 'color': self.col,'pts': self.pts,'features': self.features,}
class Label_Handler:
    """Crée les individus et leur donne une couleur."""
    def __init__(self):
        """Crée le gestionnaire d'individus et sa palette de couleurs.

        Returns:
            None.
        """
        self.colour_map = self.generate_color_map()
        self.current_label_idx = 0
    def generate_color_map(self,N=256): # PASCAL VOC
        """Fabrique la palette de couleurs PASCAL VOC.

        Args:
            N (int): taille de la palette avant retrait du noir (défaut 256).

        Returns:
            np.ndarray: N - 1 couleurs (uint8, ordre B, V, R), sans la première (noir).
        """
        def bitget(byteval, idx):
            """Lit un bit d'un entier.

            Args:
                byteval (int): entier.
                idx (int): position du bit (0 = bit de poids faible).

            Returns:
                bool: True si ce bit vaut 1.
            """
            return ((byteval & (1 << idx)) != 0)
        cmap = np.zeros((N, 3), dtype=np.uint8)
        for i in range(N):
            r = g = b = 0
            c = i
            for j in range(8):
                r = r | (bitget(c, 0) << 7-j)
                g = g | (bitget(c, 1) << 7-j)
                b = b | (bitget(c, 2) << 7-j)
                c = c >> 3
            cmap[i] = np.array([b, g, r])
        return cmap[1:]
    def convert_to_hexadecimal(self,colour):
        """Écrit une couleur en texte hexadécimal.

        Args:
            colour (sequence de 3 int): couleur en ordre B, V, R.

        Returns:
            str: « #rrggbb ».
        """
        return f'#{colour[2]:02x}{colour[1]:02x}{colour[0]:02x}'
    def create_new_label(self,name):
        """Crée un nouvel individu avec la couleur suivante de la palette.

        Args:
            name (str): nom de l'individu.

        Returns:
            Label: le nouvel individu.
        """
        label_colour = self.convert_to_hexadecimal(self.colour_map[self.current_label_idx%len(self.colour_map)])
        self.current_label_idx += 1
        return Label(name,label_colour)