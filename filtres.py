"""Modules (filtres) appliqués sur le flux vidéo.

Chaque module est une fonction `f(frame, faces) -> frame` :
  - frame : image BGR (uint8) de la webcam
  - faces : liste de rectangles (x, y, w, h) des visages détectés
Elle retourne une image BGR de même taille.
"""

import cv2
import numpy as np

# Table de couleurs (LUT) calculée une seule fois : dégradé "thermique".
_LUT_THERMIQUE = cv2.applyColorMap(
    np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_INFERNO
).reshape(256, 3)

_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def filtre_infrarouge(frame, faces=None):
    """Filtre infrarouge (2.a) façon image thermique / télescope spatial.

    1. niveaux de gris : on ne garde que l'intensité lumineuse ;
    2. CLAHE : renforce le contraste local pour faire ressortir les détails ;
    3. fausses couleurs INFERNO : noir/violet (froid) -> jaune/blanc (chaud).
    """
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gris = _CLAHE.apply(gris)
    return cv2.applyColorMap(gris, cv2.COLORMAP_INFERNO)
