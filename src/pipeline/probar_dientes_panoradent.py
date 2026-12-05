import os
import cv2
from ultralytics import YOLO

modelo = YOLO("models/teeth_n_v1_best.pt")
carpeta = "data/processed/panoradent_det/images/val"
nombres = sorted(os.listdir(carpeta))[:10]

for nombre in nombres:
    img = cv2.imread(os.path.join(carpeta, nombre))
    alto, ancho = img.shape[:2]
    img = cv2.resize(img, (512, 512))
    resultado = modelo.predict(img, device="cpu", imgsz=640, verbose=False)
    print(nombre, ancho, alto, len(resultado[0].boxes))