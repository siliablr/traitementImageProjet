"""Incrustations d'images sur le visage et les yeux (2.b).

`f(frame, faces) -> frame`.
`faces` contient des tuples (x, y, w, h, id) ; `id` est stable d'une image à l'autre pour un même visage (voir `Lisseur` dans main.py).

Les yeux sont placés à partir du visage détecté, jamais à partir du casque : les galaxies restent donc sur les yeux, que le casque soit activé ou non.
"""

import os
import cv2
import numpy as np

DOSSIER_IMAGES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'images')

# Position "théorique" des yeux dans le rectangle du visage (en fraction).
OEIL_G = (0.30, 0.38)  # (x, y) de l'œil à gauche de l'image
OEIL_D = (0.70, 0.38)
TAILLE_GALAXIE = 0.42  # largeur d'une galaxie / largeur du visage
LARGEUR_CASQUE = 1.75  # largeur du casque / largeur du visage
VITESSE_ROTATION = 4.0  # degrés par image


def _charger(nom):
    img = cv2.imread(os.path.join(DOSSIER_IMAGES, nom), cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim < 3 or img.shape[2] != 4:
        raise RuntimeError(f'Image PNG avec transparence introuvable : {nom}')
    return img


def _recadrer(img):
    """Supprime les marges totalement transparentes."""
    ys, xs = np.where(img[:, :, 3] > 10)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _premultiplier(img):
    """BGRA uint8 -> BGRA float32 avec couleurs multipliées par alpha."""
    out = img.astype(np.float32) / 255.0
    out[:, :, :3] *= out[:, :, 3:4]
    return out


def _carre(img, cote):
    """Place l'image au centre d'un carré transparent (pour pouvoir la tourner)."""
    h, w = img.shape[:2]
    s = cote / max(h, w)
    img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                     interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    carre = np.zeros((cote, cote, 4), np.uint8)
    y0, x0 = (cote - h) // 2, (cote - w) // 2
    carre[y0:y0 + h, x0:x0 + w] = img
    return carre


# --- Ressources chargées une seule fois -------------------------------------
_CASQUE = _premultiplier(_recadrer(_charger('casqueAstronaute.png')))
_GALAXIE = _premultiplier(_carre(_recadrer(_charger('galaxie.png')), 256))
_CASCADE_YEUX = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
if _CASCADE_YEUX.empty():
    raise RuntimeError('Cascade haarcascade_eye.xml introuvable')

_yeux_lisses = {}  # id visage -> [(x, y), (x, y)] positions lissées des 2 yeux
_angle = 0.0


def incruster(frame, img_pm, cx, cy, largeur):
    """Colle `img_pm` (BGRA premultiplié float32) centrée en (cx, cy).

    L'image est redimensionnée à `largeur` pixels et découpée si elle dépasse
    de la fenêtre.
    """
    h0, w0 = img_pm.shape[:2]
    w = max(2, int(largeur))
    h = max(2, int(w * h0 / w0))
    img = cv2.resize(img_pm, (w, h), interpolation=cv2.INTER_AREA)

    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    fx0, fy0 = max(x0, 0), max(y0, 0)
    fx1, fy1 = min(x0 + w, frame.shape[1]), min(y0 + h, frame.shape[0])
    if fx0 >= fx1 or fy0 >= fy1:
        return
    src = img[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
    roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    # out = couleur_premultipliée + fond * (1 - alpha)
    roi = src[:, :, :3] * 255.0 + roi * (1.0 - src[:, :, 3:4])
    frame[fy0:fy1, fx0:fx1] = np.clip(roi, 0, 255).astype(np.uint8)


def casque_astronaute(frame, faces):
    """Casque d'astronaute sur la tête (2.b - image 1)."""
    for (x, y, w, h, _) in faces:
        largeur = w * LARGEUR_CASQUE
        # Centré sur le visage, un peu remonté pour couvrir le front.
        incruster(frame, _CASQUE, x + w / 2, y + h / 2 - 0.04 * h, largeur)
    return frame


def _positions_yeux(gris, visage):
    """Position des 2 yeux : cascade des yeux si possible, sinon proportions."""
    x, y, w, h, ident = visage
    theorique = [(x + OEIL_G[0] * w, y + OEIL_G[1] * h),
                 (x + OEIL_D[0] * w, y + OEIL_D[1] * h)]

    # Recherche dans la moitié haute du visage uniquement (évite narines/bouche).
    zone = gris[y:y + int(0.6 * h), x:x + w]
    trouves = _CASCADE_YEUX.detectMultiScale(
        zone, scaleFactor=1.1, minNeighbors=6,
        minSize=(max(8, w // 10), max(8, w // 10)))
    mesures = list(theorique)
    for i, (ex, ey, ew, eh) in enumerate(
            sorted(trouves, key=lambda e: e[0])):
        centre = (x + ex + ew / 2, y + ey + eh / 2)
        # On associe chaque détection à l'œil théorique le plus proche, si elle est assez proche (< 18 % de la largeur du visage).
        k = 0 if abs(centre[0] - theorique[0][0]) < abs(centre[0] - theorique[1][0]) else 1
        if np.hypot(centre[0] - theorique[k][0], centre[1] - theorique[k][1]) < 0.18 * w:
            mesures[k] = centre

    # Lissage exponentiel pour éviter que les galaxies tremblent.
    prec = _yeux_lisses.get(ident)
    if prec is None:
        lisses = mesures
    else:
        a = 0.35
        lisses = [(a * m[0] + (1 - a) * p[0], a * m[1] + (1 - a) * p[1])
                  for m, p in zip(mesures, prec)]
    _yeux_lisses[ident] = lisses
    return lisses


def preparer(frame_brute, faces):
    """À appeler à chaque image, avant les modules, avec l'image brute.

    Détecte les yeux sur la webcam non modifiée (le casque noir ou un filtre
    gêneraient la détection) et met à jour les positions lissées.
    """
    gris = cv2.cvtColor(frame_brute, cv2.COLOR_BGR2GRAY)
    ids = {f[4] for f in faces}
    for ident in list(_yeux_lisses):
        if ident not in ids:
            del _yeux_lisses[ident]
    for visage in faces:
        _positions_yeux(gris, visage)


def galaxies_yeux(frame, faces):
    """Une galaxie par œil, qui tourne lentement (2.b - image 2)."""
    global _angle
    _angle = (_angle + VITESSE_ROTATION) % 360
    for visage in faces:
        yeux = _yeux_lisses.get(visage[4])
        if yeux is None:
            continue
        largeur = visage[2] * TAILLE_GALAXIE
        for sens, (ex, ey) in zip((1, -1), yeux):
            m = cv2.getRotationMatrix2D((128, 128), sens * _angle, 1.0)
            tournee = cv2.warpAffine(_GALAXIE, m, (256, 256),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            incruster(frame, tournee, ex, ey, largeur)
    return frame
