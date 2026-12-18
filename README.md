# traitementImageProjet

Master 1 Informatique Traitement d’images – 2026 TD7 – Projet

## Librairies

```
pip install opencv-contrib-python mediapipe
```

## Installation

```
git clone https://github.com/siliablr/traitementImageProjet
```

## Segmentation de la personne (MediaPipe)

La silhouette de l'utilisateur (astéroïdes derrière lui, contacts avec le corps) vient du modèle `selfie_segmenter` de MediaPipe. 
Il est téléchargé automatiquement dans le dossier `models/` au premier lancement (connexion internet nécessaire une fois). 
Sans MediaPipe ou sans le modèle, le programme fonctionne quand même avec une silhouette estimée, moins précise.

La détection de la main levée utilise aussi MediaPipe (modèle `hand_landmarker`, également téléchargé dans `models/`). 
Sans lui, un repli par couleur de peau est utilisé, moins fiable.

Modèles à télécharger à la main si besoin :
https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite

https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

## Lancement

```
python main.py
```
