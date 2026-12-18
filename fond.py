"""Objets mobiles dans l'arrière-plan (partie 3 du sujet).

- 3.a : des astéroïdes traversent l'écran du haut vers le bas ET de la gauche
        vers la droite, et passent DERRIÈRE l'utilisateur ;
- 3.b : un astéroïde devient rouge quand il touche l'utilisateur
        (tête, corps ou main) ;
- 3.c : chaque fois que l'utilisateur lève la main, un nouvel astéroïde apparaît.

Silhouette de l'utilisateur
---------------------------
Segmentation de personne MediaPipe (modèle `selfie_segmenter`, téléchargé au premier lancement dans le dossier `models/`) : 
elle donne, image par image, la silhouette complète (corps, bras, mains) sans fond de référence. 
Si MediaPipe ou le modèle est indisponible, le programme continue avec une silhouette estimée (tête + épaules depuis le visage, plus les mains repérées par la couleur de peau).
Main levée : zones de couleur peau (calibrée sur le visage) à côté ou au-dessus de la tête.
"""

import math
import os
import random
import time
import urllib.request

import cv2
import numpy as np

from incrustations import (_carre, _charger, _premultiplier, _recadrer,
                           incruster)

# --- Réglages ----------------------------------------------------------------
NB_INITIAL = 1  # astéroïdes au démarrage
NB_MAX = 15  # limite (pour garder une bonne fluidité)
VITESSE = (110, 220)  # px/s pour une image de 640 px de large
TAILLE = (0.09, 0.17)  # largeur de l'astéroïde / largeur de l'image
ROTATION = (40, 120)  # degrés/s (signe aléatoire)
SEUIL_CONTACT = 20  # pixels de recouvrement avec l'utilisateur pour "toucher"
TOLERANCE_PEAU = 16  # tolérance autour de la couleur de peau du visage (Cr, Cb)
SURFACE_MAIN = (0.12, 1.2)  # surface mini/maxi d'une main / surface du visage
IMAGES_POUR_LEVER = 3  # images consécutives "main levée" avant de réagir
IMAGES_POUR_BAISSER = 6  # images consécutives "main baissée" pour ré-armer
ECHELLE = 0.5  # la segmentation est calculée sur une image réduite (plus rapide)
LISSAGE_MASQUE = 0.5  # 0 = pas de lissage temporel, 1 = très lissé
SEUIL_PERSONNE = 0.5  # probabilité "personne" au-dessus de laquelle un pixel est gardé
URL_MODELE = ('https://storage.googleapis.com/mediapipe-models/image_segmenter/'
              'selfie_segmenter/float16/latest/selfie_segmenter.tflite')
CHEMIN_MODELE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'models', 'selfie_segmenter.tflite')
URL_MODELE_MAIN = ('https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
                   'hand_landmarker/float16/latest/hand_landmarker.task')
CHEMIN_MODELE_MAIN = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  'models', 'hand_landmarker.task')
NIVEAU_MAIN_LEVEE = 0.9  # main levée = paume au-dessus de (haut du visage + 0.9 x hauteur)

# --- Images (chargées une seule fois) ---------------------------------------
_brut = _carre(_recadrer(_charger('asteroid.png')), 256)
_chaud = _brut.copy()
# Version "touchée" : gris -> rouge/orange vif (multiplication par une couleur).
_gris = _brut[:, :, :3].astype(np.float32).mean(axis=2, keepdims=True)
_chaud[:, :, :3] = np.clip(_gris * np.array([0.25, 0.55, 1.9]), 0, 255).astype(np.uint8)
_BASE = _premultiplier(_brut)
_BASE_TOUCHE = _premultiplier(_chaud)

# --- État du module ------------------------------------------------------------
_asteroides = []
_masque = None  # silhouette de l'utilisateur (uint8 0/255) de l'image courante
_masque_lisse = None  # moyenne temporelle de la probabilité "personne" (float32)
_mp = None  # module mediapipe
_segmenteur = None  # ImageSegmenter MediaPipe
_segmentation_ok = None  # None = pas encore essayé, True / False ensuite
_classe_personne = None  # (indice du masque, inverser) une fois identifié
_detecteur_mains = None  # HandLandmarker MediaPipe
_mains_ok = None  # None = pas encore essayé, True / False ensuite
_toutes_mains = []  # [(x, y, w, h, levee)] mains vues à l'image courante
_main_levee = False
_t_prec = None
_frames_levee = 0
_frames_baissee = IMAGES_POUR_BAISSER
mains_detectees = []  # [(x, y, w, h)] pour l'affichage de debug


class Asteroide:
    def __init__(self, largeur_img, hauteur_img, initial=False):
        self.l, self.h = largeur_img, hauteur_img
        self.reinit(initial)
        self.touche = False
        self.boite = None  # (x0, y0, x1, y1) de l'astéroïde (pixels visibles)
        self.recouvrement = None  # (x, y, masque) zone en commun avec l'utilisateur

    def reinit(self, initial=False):
        """(Re)lance l'astéroïde depuis le bord haut ou le bord gauche."""
        self.taille = random.uniform(*TAILLE) * self.l
        v = random.uniform(*VITESSE) * self.l / 640
        theta = math.radians(random.uniform(20, 70))  # direction vers le bas-droite
        self.vx, self.vy = v * math.cos(theta), v * math.sin(theta)
        self.angle = random.uniform(0, 360)
        self.vrot = random.uniform(*ROTATION) * random.choice((-1, 1))
        if initial:  # au démarrage : un peu partout dans la moitié haut-gauche
            self.x = random.uniform(0, 0.5 * self.l)
            self.y = random.uniform(0, 0.4 * self.h)
        elif random.random() < self.l / (self.l + self.h):  # bord haut
            self.x, self.y = random.uniform(-self.taille, self.l), -self.taille / 2
        else:  # bord gauche
            self.x, self.y = -self.taille / 2, random.uniform(0, self.h)

    def avancer(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.angle = (self.angle + self.vrot * dt) % 360
        if self.x - self.taille / 2 > self.l or self.y - self.taille / 2 > self.h:
            self.reinit()


# --- Segmentation de la personne (MediaPipe) -----------------------------------
def _obtenir_modele(url=URL_MODELE, chemin=CHEMIN_MODELE):
    """Retourne le chemin du modèle, en le téléchargeant s'il manque."""
    if not os.path.exists(chemin):
        os.makedirs(os.path.dirname(chemin), exist_ok=True)
        print(f'Téléchargement du modèle {os.path.basename(chemin)} (une seule fois)...')
        partiel = chemin + '.part'
        urllib.request.urlretrieve(url, partiel)
        os.replace(partiel, chemin)
    return chemin


def _creer_segmenteur():
    global _mp
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    _mp = mp
    options = vision.ImageSegmenterOptions(
        base_options=mp_python.BaseOptions(model_asset_path=_obtenir_modele()),
        running_mode=vision.RunningMode.VIDEO,
        output_confidence_masks=True, output_category_mask=False)
    return vision.ImageSegmenter.create_from_options(options)


def _creer_detecteur_mains():
    global _mp
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    _mp = mp
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=_obtenir_modele(URL_MODELE_MAIN, CHEMIN_MODELE_MAIN)),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.4,
        min_tracking_confidence=0.4)
    return vision.HandLandmarker.create_from_options(options)


def initialiser():
    """Charge MediaPipe (à appeler avant la boucle vidéo : peut télécharger).

    Silhouette et mains sont indépendantes : si l'une échoue, l'autre marche et la fonction qui échoue passe sur une méthode de secours.
    """
    global _segmenteur, _segmentation_ok, _detecteur_mains, _mains_ok
    if _segmentation_ok is None:
        try:
            _segmenteur = _creer_segmenteur()
            _segmentation_ok = True
        except Exception as e:  # pas de mediapipe, pas de réseau, modèle absent...
            _segmentation_ok = False
            print(f'[fond] Segmentation MediaPipe indisponible ({type(e).__name__}: {e}).\n'
                  f'       Silhouette estimée à la place. Pour l\'activer : pip install mediapipe,\n'
                  f'       puis placer le modèle {URL_MODELE}\n'
                  f'       dans {CHEMIN_MODELE}')
    if _mains_ok is None:
        try:
            _detecteur_mains = _creer_detecteur_mains()
            _mains_ok = True
        except Exception as e:
            _mains_ok = False
            print(f'[fond] Détection de main MediaPipe indisponible ({type(e).__name__}: {e}).\n'
                  f'       Repli : détection par couleur de peau (moins fiable). Modèle :\n'
                  f'       {URL_MODELE_MAIN}\n'
                  f'       à placer dans {CHEMIN_MODELE_MAIN}')


def mains_mediapipe_active():
    return bool(_mains_ok)


def etat_main():
    """Texte pour le HUD : 'levee', 'baissee' ou 'aucune'."""
    if _main_levee:
        return 'levee'
    return 'baissee' if _toutes_mains else 'aucune'


def segmentation_active():
    return bool(_segmentation_ok)


def _proba_personne(petit_bgr, faces):
    """Probabilité "personne" (float32, 0..1) de chaque pixel de l'image réduite."""
    global _classe_personne
    rgb = np.ascontiguousarray(cv2.cvtColor(petit_bgr, cv2.COLOR_BGR2RGB))
    image = _mp.Image(image_format=_mp.ImageFormat.SRGB, data=rgb)
    resultat = _segmenteur.segment_for_video(image, int(time.monotonic() * 1000))
    masques = [np.squeeze(np.array(m.numpy_view(), dtype=np.float32))
               for m in resultat.confidence_masks]

    # Quel masque est "personne" ? Selon le modèle il y a 1 masque ou 2 (fond, personne). 
    # On le vérifie une fois sur le visage détecté : son centre doit être "personne". Décision mémorisée seulement si elle est nette ;
    # en attendant, hypothèse par défaut : le dernier masque est "personne".
    if _classe_personne is None and faces:
        x, y, w, h, _ = max(faces, key=lambda f: f[2] * f[3])
        e = ECHELLE
        zone = (slice(max(int((y + 0.3 * h) * e), 0), int((y + 0.7 * h) * e) + 1),
                slice(max(int((x + 0.3 * w) * e), 0), int((x + 0.7 * w) * e) + 1))
        moyennes = [float(m[zone].mean()) if m[zone].size else 0.5 for m in masques]
        meilleur = int(np.argmax(moyennes))
        if moyennes[meilleur] > 0.7:
            _classe_personne = (meilleur, False)
        elif len(masques) == 1 and moyennes[0] < 0.3:
            _classe_personne = (0, True)  # le masque unique est en fait le fond
    indice, inverser = _classe_personne or (len(masques) - 1, False)
    proba = masques[min(indice, len(masques) - 1)]
    return 1.0 - proba if inverser else proba


def _silhouette(frame_brute, faces):
    """Silhouette de l'utilisateur (uint8 0/255, pleine résolution)."""
    global _masque_lisse
    H, W = frame_brute.shape[:2]
    petit = cv2.resize(frame_brute, None, fx=ECHELLE, fy=ECHELLE, interpolation=cv2.INTER_AREA)
    proba = _proba_personne(petit, faces)
    if _masque_lisse is None or _masque_lisse.shape != proba.shape:
        _masque_lisse = proba
    else:  # moyenne temporelle : supprime le scintillement des bords
        _masque_lisse = LISSAGE_MASQUE * _masque_lisse + (1 - LISSAGE_MASQUE) * proba
    grand = cv2.resize(_masque_lisse, (W, H), interpolation=cv2.INTER_LINEAR)
    masque = (grand > SEUIL_PERSONNE).astype(np.uint8) * 255
    return cv2.morphologyEx(masque, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def _silhouette_approx(masque, faces, epaules=True):
    """Tête (ellipse) + épaules (polygone, si `epaules`) construites depuis le visage."""
    H, W = masque.shape
    for (x, y, w, h, _) in faces:
        cx, cy = x + w / 2, y + h / 2
        cv2.ellipse(masque, (int(cx), int(cy)), (int(w * 0.55), int(h * 0.65)),
                    0, 0, 360, 255, -1)
        if not epaules:
            continue
        poly = np.array([(cx - 0.4 * w, y + 0.95 * h), (cx + 0.4 * w, y + 0.95 * h),
                         (cx + 1.5 * w, y + 1.7 * h), (cx + 1.5 * w, H),
                         (cx - 1.5 * w, H), (cx - 1.5 * w, y + 1.7 * h)], np.int32)
        cv2.fillPoly(masque, [poly], 255)


# --- Mains (MediaPipe) -----------------------------------------------------------
def _mains_mediapipe(frame_brute, faces):
    """Mains vues par MediaPipe : [(x, y, w, h, levee)] en pixels.

    Une main est "levée" quand sa paume est plus haute que le menton (en
    pratique : au niveau du visage ou au-dessus). Sans visage détecté, on
    prend la moitié haute de l'image.
    """
    H, W = frame_brute.shape[:2]
    rgb = np.ascontiguousarray(cv2.cvtColor(frame_brute, cv2.COLOR_BGR2RGB))
    image = _mp.Image(image_format=_mp.ImageFormat.SRGB, data=rgb)
    resultat = _detecteur_mains.detect_for_video(image, int(time.monotonic() * 1000))
    if faces:
        _, fy, _, fh, _ = max(faces, key=lambda f: f[2] * f[3])
        limite = fy + NIVEAU_MAIN_LEVEE * fh
    else:
        limite = 0.5 * H
    mains = []
    for points in resultat.hand_landmarks:
        xs = [p.x * W for p in points]
        ys = [p.y * H for p in points]
        paume_y = float(np.mean([ys[i] for i in (0, 5, 9, 13, 17)]))  # poignet + base des doigts
        x0, y0 = int(min(xs)), int(min(ys))
        mains.append((x0, y0, int(max(xs)) - x0, int(max(ys)) - y0, paume_y < limite))
    return mains


# --- Main levée (secours : couleur de peau) ----------------------------------
def _detecter_mains(frame_brute, faces, masque, ajouter_au_masque, premier_plan=None):
    """Zones de peau hors du visage : retourne celles qui sont LEVÉES.

    La couleur de peau est mesurée sur la joue/le nez du visage le plus grand (s'adapte à l'éclairage et à la carnation). 
    Les zones doivent avoir une taille de main (pas un mur beige) et, si la segmentation est active (`premier_plan`), appartenir à la silhouette. 
    Sans segmentation (`ajouter_au_masque`), toutes les mains trouvées, levées ou non, sont ajoutées à la silhouette estimée : une main devant le torse fait aussi changer la couleur de l'astéroïde.
    """
    if not faces:
        return []
    x, y, w, h, _ = max(faces, key=lambda f: f[2] * f[3])
    ycc = cv2.cvtColor(frame_brute, cv2.COLOR_BGR2YCrCb)
    joue = ycc[max(y + int(0.4 * h), 0):y + int(0.75 * h), max(x + int(0.3 * w), 0):x + int(0.7 * w)]
    if joue.size == 0:
        return []
    cr, cb = np.median(joue[:, :, 1]), np.median(joue[:, :, 2])
    t = TOLERANCE_PEAU
    peau = cv2.inRange(ycc, (40, int(cr - t), int(cb - t)), (255, int(cr + t), int(cb + t)))
    # On efface le visage (+ oreilles, cou) : il ne reste que les mains/bras.
    cv2.rectangle(peau, (int(x - 0.2 * w), int(y - 0.4 * h)),
                  (int(x + 1.2 * w), int(y + 1.05 * h)), 0, -1)
    peau = cv2.morphologyEx(peau, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    peau = cv2.morphologyEx(peau, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    levees = []
    contours, _ = cv2.findContours(peau, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        surface = cv2.contourArea(c)
        if not SURFACE_MAIN[0] * w * h <= surface <= SURFACE_MAIN[1] * w * h:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw > 1.3 * w or bh > 2.2 * h:  # trop grand : mur, bras entier...
            continue
        if premier_plan is not None:
            zone = np.zeros_like(peau)
            cv2.drawContours(zone, [c], -1, 255, -1)
            if np.count_nonzero(zone & premier_plan) < 0.6 * np.count_nonzero(zone):
                continue  # de la peau mais pas sur la personne : mur, objet...
        if ajouter_au_masque:
            cv2.drawContours(masque, [cv2.convexHull(c)], -1, 255, -1)
        if by < y + 0.6 * h:  # le haut de la main dépasse le niveau des yeux/nez
            levees.append((bx, by, bw, bh))
    return levees


def preparer(frame_brute, faces):
    """À appeler à chaque image AVANT les modules, avec l'image brute.

    Calcule la silhouette de l'utilisateur, détecte la main levée et ajoute un
    astéroïde au moment où la main se lève (une fois par geste).
    """
    global _masque, _frames_levee, _frames_baissee, mains_detectees, _segmentation_ok
    global _mains_ok, _toutes_mains, _main_levee
    H, W = frame_brute.shape[:2]
    initialiser()

    masque = None
    if _segmentation_ok:
        try:
            masque = _silhouette(frame_brute, faces)
        except Exception as e:  # on ne plante pas la vidéo pour ça
            _segmentation_ok = False
            print(f'[fond] Erreur de segmentation ({type(e).__name__}: {e}) : silhouette estimée.')
    if masque is None:  # secours : tête + épaules estimées depuis le visage
        masque = np.zeros((H, W), np.uint8)
        _silhouette_approx(masque, faces, epaules=True)
    avec_seg = bool(_segmentation_ok)
    _masque = masque

    levee = None
    if _mains_ok:  # méthode principale : points de la main (MediaPipe)
        try:
            _toutes_mains = _mains_mediapipe(frame_brute, faces)
            levee = any(m[4] for m in _toutes_mains)
        except Exception as e:
            _mains_ok = False
            print(f'[fond] Erreur de détection de main ({type(e).__name__}: {e}) : couleur de peau.')
    if levee is None:  # secours : zones de couleur peau à côté / au-dessus de la tête
        zones = _detecter_mains(frame_brute, faces, masque,
                                ajouter_au_masque=not avec_seg,
                                premier_plan=masque if avec_seg else None)
        _toutes_mains = [(x, y, w, h, True) for (x, y, w, h) in zones]
        levee = bool(zones)
    mains_detectees = [m[:4] for m in _toutes_mains]
    _main_levee = levee

    if levee:
        _frames_levee += 1
        _frames_baissee = 0
        if _frames_levee == IMAGES_POUR_LEVER and len(_asteroides) < NB_MAX:
            _asteroides.append(Asteroide(W, H))
    else:
        _frames_baissee += 1
        if _frames_baissee >= IMAGES_POUR_BAISSER:
            _frames_levee = 0


# --- Module ------------------------------------------------------------------
def _contact(sprite, a, masque):
    """Teste le recouvrement astéroïde / silhouette et mémorise les boîtes."""
    w = max(2, int(a.taille))
    alpha = cv2.resize(sprite[:, :, 3], (w, w), interpolation=cv2.INTER_AREA)
    x0, y0 = int(a.x - w / 2), int(a.y - w / 2)
    fx0, fy0 = max(x0, 0), max(y0, 0)
    fx1, fy1 = min(x0 + w, masque.shape[1]), min(y0 + w, masque.shape[0])
    a.boite, a.recouvrement = None, None
    if fx0 >= fx1 or fy0 >= fy1:
        return False
    visible = (alpha[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0] > 0.5).astype(np.uint8)
    if not visible.any():
        return False
    bx, by, bw, bh = cv2.boundingRect(visible)
    a.boite = (fx0 + bx, fy0 + by, fx0 + bx + bw, fy0 + by + bh)
    commun = visible & (masque[fy0:fy1, fx0:fx1] > 0).astype(np.uint8)
    if np.count_nonzero(commun) < SEUIL_CONTACT:
        return False
    a.recouvrement = (fx0, fy0, commun)
    return True


def asteroides(frame, faces):
    """Dessine les astéroïdes derrière l'utilisateur (3.a, 3.b)."""
    global _t_prec
    H, W = frame.shape[:2]
    if not _asteroides:
        _asteroides.extend(Asteroide(W, H, initial=True) for _ in range(NB_INITIAL))
    maintenant = time.time()
    dt = min(maintenant - _t_prec, 0.1) if _t_prec else 0.0
    _t_prec = maintenant

    masque = _masque if _masque is not None and _masque.shape == frame.shape[:2] else None
    avant = frame.copy() if masque is not None else None
    for a in _asteroides:
        a.avancer(dt)
        m = cv2.getRotationMatrix2D((128, 128), a.angle, 1.0)
        sprite = cv2.warpAffine(_BASE, m, (256, 256), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        a.touche = masque is not None and _contact(sprite, a, masque)
        if a.touche:
            sprite = cv2.warpAffine(_BASE_TOUCHE, m, (256, 256), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        incruster(frame, sprite, a.x, a.y, a.taille)

    if masque is not None:  # l'utilisateur repasse devant les astéroïdes
        devant = masque > 0
        frame[devant] = avant[devant]
    return frame


def nb_asteroides():
    return len(_asteroides)


# --- Affichage de contrôle ---------------------------------------------------------
def dessiner_debug(image):
    """Montre ce que voit le programme : silhouette, boîtes et zones de contact.

    - contour cyan + rectangle cyan : silhouette / boîte englobante du corps
    - boîte blanche : astéroïde libre ; boîte rouge : astéroïde en contact
    - zone jaune : pixels où l'astéroïde recouvre l'utilisateur
    - rectangle orange : main levée ; gris : main détectée mais baissée
    """
    if _masque is None or _masque.shape != image.shape[:2]:
        return
    cyan, jaune, rouge, blanc = (255, 255, 0), (0, 255, 255), (0, 0, 255), (255, 255, 255)
    contours, _ = cv2.findContours(_masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, cyan, 2)
    pts = cv2.findNonZero(_masque)
    if pts is not None:
        x, y, w, h = cv2.boundingRect(pts)
        cv2.rectangle(image, (x, y), (x + w, y + h), cyan, 1)
        cv2.putText(image, 'corps', (x + 4, y + h - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, cyan, 1, cv2.LINE_AA)
    orange, gris = (0, 165, 255), (190, 190, 190)
    for (x, y, w, h, levee) in _toutes_mains:
        couleur = orange if levee else gris
        cv2.rectangle(image, (x, y), (x + w, y + h), couleur, 2)
        cv2.putText(image, 'main levee' if levee else 'main', (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, couleur, 1, cv2.LINE_AA)
    for a in _asteroides:
        if a.boite is None:
            continue
        x0, y0, x1, y1 = a.boite
        if a.touche and a.recouvrement is not None:
            fx, fy, commun = a.recouvrement
            zone = image[fy:fy + commun.shape[0], fx:fx + commun.shape[1]]
            zone[commun > 0] = (0.4 * zone[commun > 0] + 0.6 * np.array(jaune)).astype(np.uint8)
            cv2.putText(image, 'CONTACT', (x0, max(y0 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, rouge, 2, cv2.LINE_AA)
        cv2.rectangle(image, (x0, y0), (x1, y1), rouge if a.touche else blanc, 2)
