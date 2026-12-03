import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2

CLASES = {
    5: "Missing Tooth",
    2: "Dental Caries",
    3: "Endodontically Treated Tooth",
    4: "Impacted Third Molar",
    9: "Retained Root",
    7: "Periapical Lesion",
    10: "Tooth Fracture",
}
MAPA = {original: nuevo for nuevo, original in enumerate(CLASES)}
NOMBRES = list(CLASES.values())
CONJUNTOS = {"train": "train", "valid": "val", "test": "test"}
COLORES = [(0, 200, 255), (255, 160, 0), (0, 220, 0), (255, 0, 200), (0, 0, 255), (255, 255, 0), (128, 128, 255)]


def ids_del_conjunto(raw, nombre):
    lineas = (raw / "splits" / f"{nombre}.txt").read_text().splitlines()
    return [Path(l.strip()).stem for l in lineas if l.strip()]


def filtrar_etiqueta(ruta):
    nuevas = []
    for linea in ruta.read_text().splitlines():
        partes = linea.split()
        if partes and int(partes[0]) in MAPA:
            nuevas.append(" ".join([str(MAPA[int(partes[0])])] + partes[1:]))
    return nuevas


def dibujar(out, n, seed, destino):
    destino.mkdir(parents=True, exist_ok=True)
    imagenes = sorted((out / "images").rglob("*.jpg"))
    for ruta in random.Random(seed).sample(imagenes, min(n, len(imagenes))):
        img = cv2.imread(str(ruta))
        alto, ancho = img.shape[:2]
        grosor = max(2, ancho // 1000)
        etiqueta = out / "labels" / ruta.parent.name / (ruta.stem + ".txt")
        for linea in etiqueta.read_text().splitlines():
            c, xc, yc, w, h = linea.split()
            c = int(c)
            x1 = int((float(xc) - float(w) / 2) * ancho)
            y1 = int((float(yc) - float(h) / 2) * alto)
            x2 = int((float(xc) + float(w) / 2) * ancho)
            y2 = int((float(yc) + float(h) / 2) * alto)
            cv2.rectangle(img, (x1, y1), (x2, y2), COLORES[c], grosor)
            cv2.putText(img, NOMBRES[c], (x1, max(y1 - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, ancho / 3000, COLORES[c], grosor)
        escala = 1600 / ancho
        cv2.imwrite(str(destino / f"{ruta.stem}.jpg"), cv2.resize(img, None, fx=escala, fy=escala))
    print("Imágenes de comprobación en", destino)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/panoradent")
    ap.add_argument("--out", default="data/processed/panoradent_det")
    ap.add_argument("--dibujar", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--check-dir", default="results/check_panoradent")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)

    if not raw.exists():
        raise SystemExit(f"No encuentro {raw}. Ejecuta el script desde la raíz del repositorio.")

    reparto = {destino: ids_del_conjunto(raw, origen) for origen, destino in CONJUNTOS.items()}
    faltan = [
        i for ids in reparto.values() for i in ids
        if not (raw / "images" / f"{i}.jpg").exists() or not (raw / "labels" / f"{i}.txt").exists()
    ]
    if faltan:
        raise SystemExit(f"Falta la imagen o la etiqueta de {len(faltan)} ids, por ejemplo: {faltan[:3]}")

    necesario = sum((raw / "images" / f"{i}.jpg").stat().st_size for ids in reparto.values() for i in ids)
    out.parent.mkdir(parents=True, exist_ok=True)
    libre = shutil.disk_usage(out.parent).free
    total_imgs = sum(len(ids) for ids in reparto.values())
    print(f"Imágenes a copiar: {total_imgs} | {necesario / 1e9:.2f} GB | espacio libre: {libre / 1e9:.1f} GB")
    if necesario * 1.1 > libre:
        raise SystemExit("No hay espacio suficiente en el disco.")

    if out.exists():
        shutil.rmtree(out)
    for destino, ids in reparto.items():
        (out / "images" / destino).mkdir(parents=True)
        (out / "labels" / destino).mkdir(parents=True)
        for i in ids:
            shutil.copy(raw / "images" / f"{i}.jpg", out / "images" / destino / f"{i}.jpg")
            nuevas = filtrar_etiqueta(raw / "labels" / f"{i}.txt")
            (out / "labels" / destino / f"{i}.txt").write_text("\n".join(nuevas) + ("\n" if nuevas else ""))

    nombres = "\n".join(f"  {i}: '{n}'" for i, n in enumerate(NOMBRES))
    (out / "dataset.yaml").write_text(f"train: images/train\nval: images/val\ntest: images/test\nnames:\n{nombres}\n")

    cuentas = {d: Counter() for d in reparto}
    vacias = 0
    for destino in reparto:
        for f in (out / "labels" / destino).glob("*.txt"):
            lineas = f.read_text().splitlines()
            vacias += not lineas
            for linea in lineas:
                cuentas[destino][int(linea.split()[0])] += 1

    print("\nCajas por clase tras filtrar (leídas de los ficheros escritos):")
    print(f"{'id':>2} {'clase':30s} {'train':>6} {'val':>6} {'test':>6}")
    for c, nombre in enumerate(NOMBRES):
        print(f"{c:2d} {nombre:30s} {cuentas['train'][c]:6d} {cuentas['val'][c]:6d} {cuentas['test'][c]:6d}")
    total = sum(sum(c.values()) for c in cuentas.values())
    print(f"Total de cajas: {total} (esperado: 7951) | imágenes sin ninguna caja: {vacias}")
    print("Datos en", out)

    if a.dibujar:
        dibujar(out, a.dibujar, a.seed, Path(a.check_dir))


if __name__ == "__main__":
    main()