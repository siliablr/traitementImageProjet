"""TD7 - Projet : masques sur le flux webcam (thème : l'espace).

Touches :
  i : filtre infrarouge      
  c : casque d'astronaute    
  g : galaxies sur les yeux
  o : astéroïdes en arrière-plan (lève la main pour en ajouter)
  d : afficher/masquer le debug (silhouette, boîtes, contacts)
  f : afficher/masquer les rectangles de visages
  r : démarrer/arrêter l'enregistrement (output.mp4)
  q ou a : quitter
"""

import time
import cv2
import fond
import incrustations
from filtres import filtre_infrarouge
from fond import asteroides
from incrustations import casque_astronaute, galaxies_yeux

FORMAT = 'mp4v'  # Codec de la vidéo de sortie.
OUTPUT_FILE = 'output.mp4'  # Nom du fichier de sortie.
FPS = 30.0  # FPS de la vidéo enregistrée.

# Modules disponibles : touche -> [nom, fonction, activé].
# Pour ajouter un filtre / une incrustation : écrire f(frame, faces) -> frame et ajouter une ligne ici.
# L'ordre compte (appliqués de haut en bas) : le filtre d'abord, puis les astéroïdes
# (derrière l'utilisateur), puis le casque, puis les galaxies par-dessus le casque.
MODULES = { 
    ord('i'): ['Infrarouge', filtre_infrarouge, False],
    ord('o'): ['Asteroides', asteroides, False],
    ord('c'): ['Casque', casque_astronaute, False],
    ord('g'): ['Galaxies yeux', galaxies_yeux, False],
}


def charger_detecteur():
    """Charge la cascade de Haar pour les visages (fournie avec OpenCV)."""
    chemin = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    detecteur = cv2.CascadeClassifier(chemin)
    if detecteur.empty():
        raise RuntimeError(f'Cascade introuvable : {chemin}')
    return detecteur


def detecter_visages(detecteur, frame, echelle=0.5):
    """Retourne les visages [(x, y, w, h)] dans les coordonnées de `frame`.

    La détection se fait sur une image réduite pour rester fluide.
    """
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gris = cv2.resize(gris, None, fx=echelle, fy=echelle)
    gris = cv2.equalizeHist(gris)
    visages = detecteur.detectMultiScale(
        gris, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    return [(int(x / echelle), int(y / echelle), int(w / echelle), int(h / echelle))
            for (x, y, w, h) in visages]


class Lisseur:
    """Suit les visages d'une image à l'autre : stabilise et donne un id.

    - lisse la position/taille (la détection de Haar tremble) ;
    - garde un visage `PATIENCE` images après sa disparition (évite le
      clignotement quand la détection rate une image).
    Retourne des tuples (x, y, w, h, id).
    """
    PATIENCE = 8
    ALPHA = 0.4

    def __init__(self):
        self.pistes = {}  # id -> [x, y, w, h, images_manquées]
        self.prochain_id = 0

    def maj(self, detectes):
        libres = set(self.pistes)
        for (x, y, w, h) in detectes:
            cx, cy = x + w / 2, y + h / 2
            meilleur, dist = None, 0.75 * w  # distance max d'association
            for i in libres:
                px, py, pw, ph, _ = self.pistes[i]
                d = ((px + pw / 2 - cx) ** 2 + (py + ph / 2 - cy) ** 2) ** 0.5
                if d < dist:
                    meilleur, dist = i, d
            if meilleur is None:
                self.pistes[self.prochain_id] = [x, y, w, h, 0]
                self.prochain_id += 1
            else:
                libres.discard(meilleur)
                p = self.pistes[meilleur]
                for k, v in enumerate((x, y, w, h)):
                    p[k] += self.ALPHA * (v - p[k])
                p[4] = 0
        for i in libres:
            self.pistes[i][4] += 1
            if self.pistes[i][4] > self.PATIENCE:
                del self.pistes[i]
        return [(int(p[0]), int(p[1]), int(p[2]), int(p[3]), i)
                for i, p in self.pistes.items()]


def dessiner_hud(image, visages, afficher_rect, enregistre, fps, afficher_debug=True):
    """Rectangles de visages + état des modules, dessinés par-dessus."""
    if afficher_rect:
        for (x, y, w, h, _) in visages:
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    lignes = [f'{fps:.0f} FPS | visages : {len(visages)} | asteroides : {fond.nb_asteroides()}']
    for touche, (nom, _, actif) in MODULES.items():
        lignes.append(f"[{chr(touche)}] {nom} : {'ON' if actif else 'off'}")
    lignes.append(f"main : {fond.etat_main()} ({'MediaPipe' if fond.mains_mediapipe_active() else 'couleur de peau'})")
    lignes.append('silhouette : ' + ('MediaPipe' if fond.segmentation_active() else 'estimee (sans MediaPipe)'))
    lignes.append(f"[d] debug : {'ON' if afficher_debug else 'off'}")
    lignes.append('[f] rectangles  [r] REC  [q] quitter')
    for i, texte in enumerate(lignes):
        cv2.putText(image, texte, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 1, cv2.LINE_AA)
    if enregistre:
        cv2.circle(image, (image.shape[1] - 20, 20), 8, (0, 0, 255), -1)


def main():
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise RuntimeError('Impossible d\'ouvrir la webcam.')
    largeur = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    hauteur = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detecteur = charger_detecteur()
    lisseur = Lisseur()
    out = None
    afficher_rect = True
    afficher_debug = True
    fond.initialiser()  # charge MediaPipe (télécharge le modèle au 1er lancement)
    fps, t_prec = 0.0, time.time()

    while True:
        ret, frame = cam.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)  # effet miroir

        # 1. Détection des visages sur l'image brute.
        visages = lisseur.maj(detecter_visages(detecteur, frame))
        # Les yeux aussi sont détectés sur l'image brute (avant tout module).
        incrustations.preparer(frame, visages)
        # Silhouette de l'utilisateur + détection de la main levée (astéroïdes).
        fond.preparer(frame, visages)

        # 2. Application des modules activés, dans l'ordre du dictionnaire.
        for nom, fonction, actif in MODULES.values():
            if actif:
                frame = fonction(frame, visages)

        # 3. Enregistrement (sans le HUD), puis affichage avec le HUD.
        if out is not None:
            out.write(frame)
        affichage = frame.copy()
        maintenant = time.time()
        fps = 0.9 * fps + 0.1 / max(maintenant - t_prec, 1e-6)
        t_prec = maintenant
        dessiner_hud(affichage, visages, afficher_rect, out is not None, fps, afficher_debug)
        if afficher_debug:
            fond.dessiner_debug(affichage)
        cv2.imshow('Camera', affichage)

        touche = cv2.waitKey(1) & 0xFF
        if touche in (ord('q'), ord('a')):
            break
        elif touche == ord('f'):
            afficher_rect = not afficher_rect
        elif touche == ord('d'):
            afficher_debug = not afficher_debug
        elif touche == ord('r'):
            if out is None:
                out = cv2.VideoWriter(OUTPUT_FILE, cv2.VideoWriter_fourcc(*FORMAT),
                                      FPS, (largeur, hauteur))
            else:
                out.release()
                out = None
        elif touche in MODULES:
            MODULES[touche][2] = not MODULES[touche][2]

    cam.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
