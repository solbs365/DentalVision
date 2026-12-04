import cv2
from ultralytics import YOLO

modelo = YOLO("models/teeth_n_v1_best.pt")
img = cv2.imread("data/processed/panoradent_det/images/val/OPG_0017.jpg")
img = cv2.resize(img, (512, 512))
resultado = modelo.predict(img, device="cpu", imgsz=640, save=True)

for caja in resultado[0].boxes:
    print(modelo.names[int(caja.cls)], round(float(caja.conf), 2))