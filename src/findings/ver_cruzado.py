import random
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

MODELO = "models/findings_oral_n_1280_v1_best.pt"
CARPETA = Path("data/processed/panoradent_val_oralmap")
SALIDA = Path("results/check_cruzado")
N = 6
COMPARTIDAS = {0, 1, 3, 5}


def leer_etiquetas(ruta, ancho, alto):
    cajas = []
    for linea in ruta.read_text().splitlines():
        partes = linea.split()
        if len(partes) < 5:
            continue
        clase = int(partes[0])
        cx, cy, w, h = (float(v) for v in partes[1:5])
        x1 = int((cx - w / 2) * ancho)
        y1 = int((cy - h / 2) * alto)
        x2 = int((cx + w / 2) * ancho)
        y2 = int((cy + h / 2) * alto)
        cajas.append((clase, x1, y1, x2, y2))
    return cajas


def dibujar(img, x1, y1, x2, y2, texto, color, grosor):
    cv2.rectangle(img, (x1, y1), (x2, y2), color, grosor)
    cv2.putText(img, texto, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


if __name__ == "__main__":
    modelo = YOLO(MODELO)
    SALIDA.mkdir(parents=True, exist_ok=True)

    candidatas = []
    for etiqueta in sorted((CARPETA / "labels" / "val").glob("*.txt")):
        if etiqueta.read_text().strip():
            candidatas.append(etiqueta.stem)
    elegidas = random.Random(42).sample(candidatas, min(N, len(candidatas)))

    for nombre in elegidas:
        img = cv2.imread(str(CARPETA / "images" / "val" / (nombre + ".jpg")))
        alto, ancho = img.shape[:2]
        reales = leer_etiquetas(CARPETA / "labels" / "val" / (nombre + ".txt"), ancho, alto)
        resultado = modelo.predict(img, imgsz=1280, conf=0.25, device=0, verbose=False)[0]

        conteo_real = Counter(modelo.names[c[0]] for c in reales)
        conteo_pred = Counter(modelo.names[int(caja.cls)] for caja in resultado.boxes)
        print(f"\n{nombre}  {ancho}x{alto}")
        print("  reales    :", dict(conteo_real))
        print("  predichas :", dict(conteo_pred))

        for clase, x1, y1, x2, y2 in reales:
            dibujar(img, x1, y1, x2, y2, modelo.names[clase], (0, 200, 0), 4)
        for caja in resultado.boxes:
            clase = int(caja.cls)
            if clase not in COMPARTIDAS:
                continue
            x1, y1, x2, y2 = (int(v) for v in caja.xyxy[0].tolist())
            dibujar(img, x1, y1, x2, y2, f"{modelo.names[clase]} {float(caja.conf):.2f}", (0, 0, 255), 2)
        cv2.imwrite(str(SALIDA / (nombre + ".jpg")), img)

    print("\nImagenes guardadas en", SALIDA)