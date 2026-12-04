import argparse
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2


def cargar_json(raw, conjunto):
    ruta = raw / "annotations" / f"instances_{conjunto}.json"
    if not ruta.exists():
        print("No existe", ruta)
        sys.exit(1)
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def agrupar(datos):
    por_imagen = {}
    for a in datos["annotations"]:
        por_imagen.setdefault(a["image_id"], []).append(a)
    return por_imagen


def convertir_caja(bbox, ancho, alto):
    x, y, w, h = bbox
    x1 = max(0.0, x)
    y1 = max(0.0, y)
    x2 = min(float(ancho), x + w)
    y2 = min(float(alto), y + h)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None, False
    recortada = x1 != x or y1 != y or x2 != x + w or y2 != y + h
    cx = (x1 + x2) / 2 / ancho
    cy = (y1 + y2) / 2 / alto
    return (cx, cy, (x2 - x1) / ancho, (y2 - y1) / alto), recortada


def comprobar_tamanos(raw, conjunto, imagenes, n, semilla):
    muestra = random.Random(semilla).sample(imagenes, min(n, len(imagenes)))
    distintos = 0
    for info in muestra:
        img = cv2.imread(str(raw / conjunto / info["file_name"]))
        if img is None:
            print("no se pudo leer", info["file_name"])
            distintos += 1
            continue
        alto, ancho = img.shape[:2]
        if (ancho, alto) != (info["width"], info["height"]):
            distintos += 1
    print(f"tamano real distinto del json ({conjunto}, muestra de {len(muestra)}):", distintos)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw/oralxrays9")
    parser.add_argument("--out", default="data/processed/oralxrays9_det")
    parser.add_argument("--splits", default="splits")
    parser.add_argument("--val-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    splits_dir = Path(args.splits)

    datos_train = cargar_json(raw, "train2017")
    datos_test = cargar_json(raw, "val2017")
    cats_train = {c["id"]: c["name"] for c in datos_train["categories"]}
    cats_test = {c["id"]: c["name"] for c in datos_test["categories"]}
    if cats_train != cats_test:
        print("Las categorias de train y val no coinciden")
        sys.exit(1)

    ids = sorted(cats_train)
    mapa = {cid: i for i, cid in enumerate(ids)}
    nombres = [cats_train[cid] for cid in ids]

    comprobar_tamanos(raw, "train2017", datos_train["images"], 20, args.seed)
    comprobar_tamanos(raw, "val2017", datos_test["images"], 20, args.seed)

    imagenes_train = sorted(datos_train["images"], key=lambda i: i["file_name"])
    elegidas = random.Random(args.seed).sample(imagenes_train, args.val_size)
    ids_val = {i["id"] for i in elegidas}

    trabajos = {
        "train": ([i for i in imagenes_train if i["id"] not in ids_val], agrupar(datos_train), "train2017"),
        "val": (sorted(elegidas, key=lambda i: i["file_name"]), agrupar(datos_train), "train2017"),
        "test": (sorted(datos_test["images"], key=lambda i: i["file_name"]), agrupar(datos_test), "val2017"),
    }

    total_bytes = 0
    faltan = []
    for _, (imagenes, _, carpeta) in trabajos.items():
        for info in imagenes:
            ruta = raw / carpeta / info["file_name"]
            if ruta.exists():
                total_bytes += ruta.stat().st_size
            else:
                faltan.append(str(ruta))
    if faltan:
        print("Faltan", len(faltan), "imagenes, por ejemplo:", faltan[:3])
        sys.exit(1)
    out.parent.mkdir(parents=True, exist_ok=True)
    libre = shutil.disk_usage(out.parent).free
    print(f"imagenes a copiar: {total_bytes / 1e9:.2f} GB | espacio libre: {libre / 1e9:.2f} GB")
    if libre < total_bytes * 1.1:
        print("No hay espacio suficiente")
        sys.exit(1)

    if out.exists():
        print("Borrando", out)
        shutil.rmtree(out)
    splits_dir.mkdir(parents=True, exist_ok=True)

    por_clase = {conjunto: Counter() for conjunto in trabajos}
    desconocidas = Counter()
    ejemplos = []
    resumen = {}
    for conjunto, (imagenes, por_imagen, carpeta) in trabajos.items():
        (out / "images" / conjunto).mkdir(parents=True, exist_ok=True)
        (out / "labels" / conjunto).mkdir(parents=True, exist_ok=True)
        cajas = 0
        recortadas = 0
        descartadas = 0
        vacias = 0
        raros = 0
        for info in imagenes:
            lineas = []
            for a in por_imagen.get(info["id"], []):
                if a["category_id"] not in mapa:
                    desconocidas[(conjunto, a["category_id"])] += 1
                    if len(ejemplos) < 10:
                        ejemplos.append((conjunto, info["file_name"], a["category_id"], a["bbox"]))
                    continue

                if a.get("iscrowd") or a.get("ignore"):
                    raros += 1
                caja, recortada = convertir_caja(a["bbox"], info["width"], info["height"])
                if caja is None:
                    descartadas += 1
                    continue
                recortadas += int(recortada)
                clase = mapa[a["category_id"]]
                por_clase[conjunto][clase] += 1
                cajas += 1
                lineas.append(f"{clase} {caja[0]:.6f} {caja[1]:.6f} {caja[2]:.6f} {caja[3]:.6f}")
            if not lineas:
                vacias += 1
            nombre = Path(info["file_name"]).name
            shutil.copy2(raw / carpeta / info["file_name"], out / "images" / conjunto / nombre)
            (out / "labels" / conjunto / (Path(nombre).stem + ".txt")).write_text("\n".join(lineas) + ("\n" if lineas else ""), encoding="utf-8")
        lista = [Path(i["file_name"]).name for i in imagenes]
        (splits_dir / f"oralxrays9_{conjunto}.txt").write_text("\n".join(lista) + "\n", encoding="utf-8")
        resumen[conjunto] = (len(imagenes), cajas, vacias, recortadas, descartadas, raros)

    yaml = ["train: images/train", "val: images/val", "test: images/test", "", f"nc: {len(nombres)}", "names:"]
    yaml += [f"  {i}: {n}" for i, n in enumerate(nombres)]
    (out / "dataset.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")

    print(f"\n{'conjunto':<8} {'imagenes':>9} {'cajas':>7} {'sin cajas':>10} {'recortadas':>11} {'descartadas':>12} {'iscrowd/ignore':>15}")
    for conjunto, (n_img, cajas, vacias, recortadas, descartadas, raros) in resumen.items():
        print(f"{conjunto:<8} {n_img:>9} {cajas:>7} {vacias:>10} {recortadas:>11} {descartadas:>12} {raros:>15}")

    print(f"\n{'id':>3} {'clase':<24} {'train':>7} {'val':>6} {'test':>6}")
    for i, nombre in enumerate(nombres):
        print(f"{i:>3} {nombre:<24} {por_clase['train'][i]:>7} {por_clase['val'][i]:>6} {por_clase['test'][i]:>6}")

    total = sum(sum(c.values()) for c in por_clase.values())
    n_desconocidas = sum(desconocidas.values())
    n_descartadas = sum(r[4] for r in resumen.values())
    esperado = len(datos_train["annotations"]) + len(datos_test["annotations"])
    if desconocidas:
        print("\nanotaciones con categoria que no esta en la lista de clases (ignoradas):")
        for (conjunto, cid), n in sorted(desconocidas.items()):
            print(f"  {conjunto}: category_id={cid} -> {n}")
        for conjunto, archivo, cid, bbox in ejemplos:
            print("  ejemplo:", conjunto, archivo, "category_id", cid, "bbox", bbox)
    print("\ncajas escritas:", total, "| ignoradas:", n_desconocidas, "| descartadas:", n_descartadas, "| anotaciones del json:", esperado, "->", "OK" if total + n_desconocidas + n_descartadas == esperado else "DISTINTO")


if __name__ == "__main__":
    main()