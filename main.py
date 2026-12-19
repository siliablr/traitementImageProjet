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
import numpy as np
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


# Tableau de bord du vaisseau 
PANNEAU = 310
BARRE_HAUT = 64
BARRE_BAS = 56
FOND = (19, 13, 9)
PANNEAU_FOND = (31, 23, 16)
CYAN = (240, 218, 91)
BLEU = (150, 100, 54)
BLANC = (245, 237, 222)
GRIS = (160, 148, 129)
VERT = (160, 220, 100)


def rectangle_arrondi(image, x1, y1, x2, y2, rayon, couleur):
    """Dessine un bouton aux coins arrondis."""
    cv2.rectangle(image, (x1 + rayon, y1), (x2 - rayon, y2), couleur, -1)
    cv2.rectangle(image, (x1, y1 + rayon), (x2, y2 - rayon), couleur, -1)
    for cx, cy in ((x1 + rayon, y1 + rayon), (x2 - rayon, y1 + rayon),
                   (x1 + rayon, y2 - rayon), (x2 - rayon, y2 - rayon)):
        cv2.circle(image, (cx, cy), rayon, couleur, -1, cv2.LINE_AA)


def texte(image, contenu, x, y, taille=0.5, couleur=BLANC, epaisseur=1):
    cv2.putText(image, contenu, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                taille, couleur, epaisseur, cv2.LINE_AA)


def tout_activer():
    """Active tous les modules, ou les coupe s'ils sont deja actifs."""
    activer = not all(module[2] for module in MODULES.values())
    for module in MODULES.values():
        module[2] = activer


def dessiner_tableau(frame, visages, fps, enregistre, menu):
    """Construit l'interface du vaisseau autour du flux camera."""
    import numpy as np
    h, w = frame.shape[:2]
    image = np.full((h + BARRE_HAUT + BARRE_BAS, w + PANNEAU, 3), FOND, np.uint8)
    image[BARRE_HAUT:BARRE_HAUT + h, :w] = frame
    image[:, w:] = PANNEAU_FOND

    # Bandeau superieur 
    texte(image, 'ORBITAL  /  COMMAND DECK', 22, 27, 0.62, BLANC, 2)
    texte(image, 'LIVE CAMERA FEED', 23, 47, 0.35, CYAN)
    cv2.circle(image, (w - 142, 30), 5, VERT, -1, cv2.LINE_AA)
    texte(image, 'SYSTEM ONLINE', w - 130, 35, 0.38, VERT)
    cv2.line(image, (0, BARRE_HAUT - 1), (w + PANNEAU, BARRE_HAUT - 1), BLEU, 1)

    # Viseur 
    cx, cy = w // 2, BARRE_HAUT + h // 2
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        xx, yy = cx + dx * min(w // 3, 210), cy + dy * min(h // 3, 140)
        cv2.line(image, (xx, yy), (xx - dx * 22, yy), CYAN, 1, cv2.LINE_AA)
        cv2.line(image, (xx, yy), (xx, yy - dy * 22), CYAN, 1, cv2.LINE_AA)

    # Bandeau en bas.
    ybas = BARRE_HAUT + h
    texte(image, f'FPS  {fps:04.1f}', 22, ybas + 24, 0.48, CYAN, 2)
    texte(image, f'VISAGES  {len(visages)}', 145, ybas + 24, 0.46)
    texte(image, f'ASTEROIDES  {fond.nb_asteroides()}', 290, ybas + 24, 0.46)
    texte(image, f'MAIN  {fond.etat_main().upper()}', 22, ybas + 44, 0.35, GRIS)
    if enregistre:
        cv2.circle(image, (w - 25, ybas + 25), 7, (55, 55, 235), -1)
        texte(image, 'REC', w - 78, ybas + 30, 0.42, (70, 90, 255), 2)

    # Le panneau peut etre masque sans supprimer le cadre du cockpit.
    x = w + 19
    texte(image, 'MISSION CONTROL', x, 35, 0.62, CYAN, 2)
    texte(image, 'SYSTEMES DU VAISSEAU', x, 54, 0.35, GRIS)
    cv2.line(image, (x, 69), (w + PANNEAU - 18, 69), BLEU, 1)
    if not menu['afficher_menu']:
        texte(image, 'MENU MASQUE', x + 24, 150, 0.56, GRIS)
        texte(image, 'Appuyer sur M', x + 24, 177, 0.43, CYAN)
        return image

    texte(image, 'MODULES ACTIFS', x, 105, 0.43, BLANC, 1)
    texte(image, f'{sum(m[2] for m in MODULES.values())} / {len(MODULES)}',
          w + PANNEAU - 72, 105, 0.44, CYAN, 2)
    menu['zones'] = []
    for i, (touche, (nom, _, actif)) in enumerate(MODULES.items()):
        yy = 122 + i * 58
        rectangle_arrondi(image, x, yy, w + PANNEAU - 18, yy + 48, 9,
                          (58, 46, 28) if actif else (44, 35, 27))
        rectangle_arrondi(image, x + 9, yy + 10, x + 37, yy + 38, 6,
                          (113, 79, 37))
        texte(image, chr(touche).upper(), x + 17, yy + 30, 0.49, BLANC, 2)
        texte(image, nom.upper(), x + 48, yy + 29, 0.43, BLANC)
        sx = w + PANNEAU - 49
        rectangle_arrondi(image, sx - 20, yy + 15, sx + 20, yy + 34, 9,
                          (125, 133, 40) if actif else (79, 74, 67))
        cv2.circle(image, (sx + 10 if actif else sx - 10, yy + 24),
                   7, BLANC, -1, cv2.LINE_AA)
        menu['zones'].append((x, yy, w + PANNEAU - 18, yy + 48, touche))

    yy = 122 + len(MODULES) * 58 + 14
    tous = all(m[2] for m in MODULES.values())
    rectangle_arrondi(image, x, yy, w + PANNEAU - 18, yy + 46, 9, (141, 103, 44))
    texte(image, 'DESACTIVER TOUT' if tous else 'ACTIVER TOUS LES SYSTEMES',
          x + (53 if tous else 17), yy + 29, 0.44, (14, 17, 24), 2)
    menu['zone_tout'] = (x, yy, w + PANNEAU - 18, yy + 46)
    return image


def clic_menu(event, x, y, flags, menu):
    """Gere les clics sur les commandes du tableau de bord."""
    if event != cv2.EVENT_LBUTTONDOWN or not menu['afficher_menu']:
        return
    for x1, y1, x2, y2, touche in menu.get('zones', []):
        if x1 <= x <= x2 and y1 <= y <= y2:
            MODULES[touche][2] = not MODULES[touche][2]
            return
    if 'zone_tout' in menu:
        x1, y1, x2, y2 = menu['zone_tout']
        if x1 <= x <= x2 and y1 <= y <= y2:
            tout_activer()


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


def main():
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise RuntimeError('Impossible d\'ouvrir la webcam.')
    largeur = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    hauteur = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detecteur = charger_detecteur()
    lisseur = Lisseur()
    out = None
    afficher_rect = False
    afficher_debug = False
    menu = {'afficher_menu': True}
    cv2.namedWindow('Camera')
    cv2.setMouseCallback('Camera', clic_menu, menu)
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
        if afficher_rect:
            for x, y, w, h, _ in visages:
                cv2.rectangle(affichage, (x, y), (x + w, y + h), CYAN, 2)
        if afficher_debug:
            fond.dessiner_debug(affichage)

        # 4. Affichage du tableau de bord existant.
        affichage = dessiner_tableau(
            affichage, visages, fps, out is not None, menu
        )

        # On agrandit la fenetre en ajoutant une console en dessous.
        hauteur_tableau = 170
        tableau = np.full(
            (hauteur_tableau, affichage.shape[1], 3), FOND, dtype=np.uint8
        )
        cv2.line(tableau, (0, 0), (tableau.shape[1], 0), CYAN, 2)
        texte(tableau, 'MISSION CONTROL  /  CONSOLE INFERIEURE',
              25, 38, 0.62, CYAN, 2)
        texte(tableau, f'FPS : {fps:.1f}', 25, 84, 0.55)
        texte(tableau, f'VISAGES : {len(visages)}', 200, 84, 0.55)
        texte(tableau, f'ASTEROIDES : {fond.nb_asteroides()}', 410, 84, 0.55)
        texte(tableau, f'MAIN : {fond.etat_main().upper()}', 25, 122, 0.48, GRIS)
        texte(tableau, ' [M] MENU  [D] DEBUG  [F] VISAGES  [R] REC  [Q] QUITTER ',
              25, 151, 0.40, CYAN)
        

        fenetre = np.vstack((affichage, tableau))
        cv2.imshow('Camera', fenetre)

        touche = cv2.waitKey(1) & 0xFF
        if touche in (ord('q'), ord('a')):
            break
        elif touche == ord('t'):
            tout_activer()
        elif touche == ord('m'):
            menu['afficher_menu'] = not menu['afficher_menu']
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
