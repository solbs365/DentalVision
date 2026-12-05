import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

MODELO = "models/findings_oral_n_1280_v1_best.pt"
ORIGEN = Path("data/processed/panoradent_det")
SALIDA = Path("data/processed/panoradent_val_oralmap")

REGLAS = {
    "missing": "Missing Tooth",
    "caries": "Decay",
    "endo": "Root Canal Filling",
    "periapical": "Apical Periodontitis",
}


def construir_dataset(nombres_modelo):
    ids_modelo = {nombre: i for i, nombre in nombres_modelo.items()}

    with open(ORIGEN / "dataset.yaml", encoding="utf-8") as f:
        nombres_origen = yaml.safe_load(f)["names"]
    if isinstance(nombres_origen, list):
        nombres_origen = dict(enumerate(nombres_origen))

    mapa = {}
    for idx, nombre in nombres_origen.items():
        destino = None
        for clave, clase in REGLAS.items():
            if clave in nombre.lower():
                destino = clase
        if destino is None:
            print(f"PanoraDent {idx} {nombre:<20} -> no se compara")
        else:
            mapa[int(idx)] = ids_modelo[destino]
            print(f"PanoraDent {idx} {nombre:<20} -> modelo {ids_modelo[destino]} {destino}")

    if SALIDA.exists():
        shutil.rmtree(SALIDA)
    (SALIDA / "images" / "val").mkdir(parents=True)
    (SALIDA / "labels" / "val").mkdir(parents=True)

    cajas = 0
    descartadas = 0
    imagenes = sorted((ORIGEN / "images" / "val").glob("*.jpg"))
    for img in imagenes:
        shutil.copy2(img, SALIDA / "images" / "val" / img.name)
        etiqueta = ORIGEN / "labels" / "val" / (img.stem + ".txt")
        lineas = []
        if etiqueta.exists():
            for linea in etiqueta.read_text().splitlines():
                partes = linea.split()
                if not partes:
                    continue
                if int(partes[0]) in mapa:
                    lineas.append(" ".join([str(mapa[int(partes[0])])] + partes[1:]))
                    cajas += 1
                else:
                    descartadas += 1
        (SALIDA / "labels" / "val" / (img.stem + ".txt")).write_text("\n".join(lineas) + ("\n" if lineas else ""))

    print(f"imagenes: {len(imagenes)} | cajas que se comparan: {cajas} | cajas de otras clases (fuera): {descartadas}")

    config = {
        "path": SALIDA.resolve().as_posix(),
        "train": "images/val",
        "val": "images/val",
        "names": dict(nombres_modelo),
    }
    ruta_yaml = SALIDA / "dataset.yaml"
    with open(ruta_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    return ruta_yaml


if __name__ == "__main__":
    modelo = YOLO(MODELO)
    ruta_yaml = construir_dataset(modelo.names)
    modelo.val(
        data=str(ruta_yaml),
        imgsz=1280,
        batch=4,
        device=0,
        workers=2,
        project="findings",
        name="oral_en_panoradent_val",
    )