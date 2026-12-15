import cv2

FORMAT = 'mp4v'  # Format de sortie vidéo.
OUTPUT_FILE = 'output.mp4'  # Nom du fichier de sortie.
FPS = 60.0  # Images par seconde pour la vidéo de sortie.

# Ouvre la vidéo par défaut.
cam = cv2.VideoCapture(0)

# Taille de la caméra par défaut.
frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Défini le codec et crée un objet VideoWriter pour enregistrer la vidéo.
fourcc = cv2.VideoWriter_fourcc(*FORMAT)
out = cv2.VideoWriter(OUTPUT_FILE, fourcc, FPS, (frame_width, frame_height))

while True:
    ret, frame = cam.read()

    # Écrit le flux vidéo dans le fichier de sortie.
    out.write(frame)

    # Affiche le flux vidéo dans une fenêtre.
    cv2.imshow('Camera', frame)

    # Quitte la boucle si l'utilisateur appuie sur la touche 'a'.
    if cv2.waitKey(1) & 0xFF == ord('a'):
        break

# Libère la caméra et ferme les fenêtres.
cam.release()
out.release()
cv2.destroyAllWindows()

def filtre_infrarouge():
    # Convertit l'image en niveaux de gris.
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Applique un filtre de seuil pour simuler un effet infrarouge.
    _, infrared_frame = cv2.threshold(gray_frame, 127, 255, cv2.THRESH_BINARY)

    # Affiche le flux vidéo avec le filtre infrarouge.
    cv2.imshow('Filtre Infrarouge', infrared_frame)