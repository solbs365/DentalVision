import json
import random
import sys
from pathlib import Path

import cv2

RAW = Path("data/raw/oralxrays9")
SALIDA = Path("results/check_oralxrays9")
CONJUNTO = "train2017"
N = 8
SEMILLA = 42

COLORES = [
    (255, 80, 80),
    (80, 200, 80),
    (80, 80, 255),
    (0, 200, 255),
    (255, 0, 255),
    (255, 255, 0),
    (0, 128, 255),
    (200, 120, 255),
    (128, 255, 128),
]


def main():
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else RAW
    n = int(sys.argv[2]) if len(sys.argv) > 2 else N

    ruta_json = raw / "annotations" / f"instances_{CONJUNTO}.json"
    if not ruta_json.exists():
        print("No existe", ruta_json)
        sys.exit(1)
    with open(ruta_json, encoding="utf-8") as f:
        datos = json.load(f)

    nombres = {c["id"]: c["name"] for c in datos["categories"]}
    por_imagen = {}
    for a in datos["annotations"]:
        por_imagen.setdefault(a["image_id"], []).append(a)

    con_cajas = [i for i in datos["images"] if i["id"] in por_imagen]
    random.seed(SEMILLA)
    elegidas = random.sample(con_cajas, n)

    print("colores (BGR):")
    for cid in sorted(nombres):
        print(" ", cid, nombres[cid], COLORES[(cid - 1) % len(COLORES)])

    SALIDA.mkdir(parents=True, exist_ok=True)
    for info in elegidas:
        img = cv2.imread(str(raw / CONJUNTO / info["file_name"]))
        if img is None:
            print("no se pudo leer", info["file_name"])
            continue
        puntos = []
        for a in por_imagen[info["id"]]:
            x, y, w, h = [int(v) for v in a["bbox"]]
            color = COLORES[(a["category_id"] - 1) % len(COLORES)]
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            cv2.putText(img, nombres[a["category_id"]], (x, max(y - 5, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            seg = a.get("segmentation")
            if isinstance(seg, list) and seg:
                puntos.append(len(seg[0]) // 2)
        destino = SALIDA / Path(info["file_name"]).name
        cv2.imwrite(str(destino), img)
        print("guardada", destino, "| cajas:", len(por_imagen[info["id"]]), "| puntos por poligono:", min(puntos), "-", max(puntos))


if __name__ == "__main__":
    main()