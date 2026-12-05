import random
from pathlib import Path
from statistics import median

import cv2
from ultralytics import YOLO

from dientes import limpiar_dientes

MODELO = "models/teeth_n_v1_best.pt"
CARPETA = Path("data/processed/oralxrays9_det/images/val")
SALIDA = Path("results/check_dientes_oralxrays")
N = 30
GUARDAR = 6

if __name__ == "__main__":
    modelo = YOLO(MODELO)
    SALIDA.mkdir(parents=True, exist_ok=True)
    archivos = sorted(CARPETA.glob("*.jpg"))
    elegidos = random.Random(42).sample(archivos, min(N, len(archivos)))

    brutas = []
    unicos = []
    for i, ruta in enumerate(elegidos):
        img = cv2.imread(str(ruta))
        alto, ancho = img.shape[:2]
        img = cv2.resize(img, (512, 512))
        resultado = modelo.predict(img, imgsz=640, device=0, verbose=False)[0]

        detecciones = [(modelo.names[int(c.cls)], float(c.conf)) for c in resultado.boxes]
        dientes = limpiar_dientes(detecciones)
        revisar = sum(1 for d in dientes if d["revisar"])
        brutas.append(len(detecciones))
        unicos.append(len(dientes))
        print(f"{ruta.name}  {ancho}x{alto}  detecciones {len(detecciones):>3}  dientes {len(dientes):>3}  revisar {revisar:>3}")

        if i < GUARDAR or len(dientes) < 15 or revisar >= 8:
            cv2.imwrite(str(SALIDA / ruta.name), resultado.plot())

    print("\nimagenes probadas:", len(unicos))
    print("mediana de dientes distintos:", median(unicos))
    print("imagenes con 28 o mas dientes:", sum(1 for u in unicos if u >= 28))
    print("imagenes con menos de 15 dientes:", sum(1 for u in unicos if u < 15))
    print("imagenes con repetidos (detecciones > dientes):", sum(1 for b, u in zip(brutas, unicos) if b > u))
    print("dibujos en", SALIDA)