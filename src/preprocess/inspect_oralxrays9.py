import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

RAW = Path("data/raw/oralxrays9")
PAPER_IMAGENES = 12688
PAPER_INSTANCIAS = 84113
CONJUNTOS = ["train2017", "val2017"]


def cargar_json(raw, conjunto):
    ruta = raw / "annotations" / f"instances_{conjunto}.json"
    if not ruta.exists():
        print("No existe", ruta)
        sys.exit(1)
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def revisar(raw, conjunto, datos):
    imagenes = datos["images"]
    anotaciones = datos["annotations"]
    categorias = {c["id"]: c["name"] for c in datos["categories"]}
    dims = {i["id"]: (i.get("width"), i.get("height")) for i in imagenes}

    print("\n==", conjunto, "==")
    print("claves del json:", list(datos.keys()))
    print("imagenes:", len(imagenes), "| anotaciones:", len(anotaciones))
    print("campos de una anotacion:", list(anotaciones[0].keys()))

    con_bbox = sum(1 for a in anotaciones if a.get("bbox"))
    con_seg = sum(1 for a in anotaciones if a.get("segmentation"))
    print("con bbox:", con_bbox, "| con segmentacion:", con_seg)

    tamanos = Counter(dims.values())
    print("tamanos de imagen mas comunes:", tamanos.most_common(5))

    ids_con_anotacion = {a["image_id"] for a in anotaciones}
    sin_anotacion = [i for i in imagenes if i["id"] not in ids_con_anotacion]
    print("imagenes sin anotaciones:", len(sin_anotacion))

    carpeta = raw / conjunto
    en_disco = {p.name for p in carpeta.iterdir()} if carpeta.exists() else set()
    en_json = {Path(i["file_name"]).name for i in imagenes}
    print("en el json pero no en disco:", len(en_json - en_disco))
    print("en disco pero no en el json:", len(en_disco - en_json))

    fuera = 0
    cajas = {}
    imgs = {}
    for a in anotaciones:
        cid = a["category_id"]
        x, y, w, h = a["bbox"]
        ancho, alto = dims[a["image_id"]]
        if ancho and alto:
            if x < 0 or y < 0 or x + w > ancho + 1 or y + h > alto + 1:
                fuera += 1
            cajas.setdefault(cid, []).append((w / ancho, h / alto))
        imgs.setdefault(cid, set()).add(a["image_id"])
    print("cajas fuera de la imagen:", fuera)

    print(f"{'id':>3} {'clase':<28} {'cajas':>7} {'imagenes':>9} {'ancho %':>8} {'alto %':>7}")
    cuentas = Counter(a["category_id"] for a in anotaciones)
    for cid in sorted(categorias):
        medidas = cajas.get(cid, [])
        ancho_med = 100 * median(m[0] for m in medidas) if medidas else 0
        alto_med = 100 * median(m[1] for m in medidas) if medidas else 0
        print(f"{cid:>3} {categorias[cid]:<28} {cuentas[cid]:>7} {len(imgs.get(cid, [])):>9} {ancho_med:>8.2f} {alto_med:>7.2f}")
    return categorias, len(imagenes), len(anotaciones)


def main():
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else RAW
    if not raw.exists():
        print("No existe la carpeta", raw)
        sys.exit(1)

    total_imagenes = 0
    total_instancias = 0
    categorias_por_conjunto = {}
    for conjunto in CONJUNTOS:
        datos = cargar_json(raw, conjunto)
        categorias, n_img, n_ann = revisar(raw, conjunto, datos)
        categorias_por_conjunto[conjunto] = categorias
        total_imagenes += n_img
        total_instancias += n_ann

    print("\n== TOTAL ==")
    print("imagenes:", total_imagenes, "| articulo:", PAPER_IMAGENES, "->", "OK" if total_imagenes == PAPER_IMAGENES else "DISTINTO")
    print("instancias:", total_instancias, "| articulo:", PAPER_INSTANCIAS, "->", "OK" if total_instancias == PAPER_INSTANCIAS else "DISTINTO")
    iguales = categorias_por_conjunto["train2017"] == categorias_por_conjunto["val2017"]
    print("mismas categorias en train y val:", "OK" if iguales else "DISTINTAS")


if __name__ == "__main__":
    main()