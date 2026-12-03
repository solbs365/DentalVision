"""Inspecciona PanoraDent: comprueba los datos reales contra el README y mide el tamaño de las cajas."""
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from PIL import Image


RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/panoradent")
if not RAW.exists():
    sys.exit(f"No encuentro {RAW}. Ejecuta el script desde la raíz del repositorio.")
IMGSZ = 1280   
MINI = 16      

NOMBRES = ["Attrition", "Cyst", "Dental Caries", "Endodontically Treated Tooth",
           "Impacted Third Molar", "Missing Tooth", "Periapical Abnormality",
           "Periapical Lesion", "Periodontal Pocket", "Retained Root", "Tooth Fracture"]


README_CAJAS = [28, 10, 1281, 1059, 1043, 3628, 23, 97, 192, 781, 62]
README_IMAGENES = [16, 8, 658, 313, 552, 913, 15, 79, 33, 281, 46]


# cajas_por_imagen['OPG_0001'] = [(clase, ancho, alto), ...]
# (ancho y alto vienen como fracción de la imagen, entre 0 y 1)
cajas_por_imagen = {}
for fichero in sorted((RAW / "labels").glob("*.txt")):
    lista = []
    for linea in fichero.read_text().splitlines():
        if not linea.strip():
            continue                                  # línea vacía
        partes = linea.split()                        # clase, x_centro, y_centro, ancho, alto
        clase = int(partes[0])
        ancho, alto = float(partes[3]), float(partes[4])
        lista.append((clase, ancho, alto))
    cajas_por_imagen[fichero.stem] = lista            # stem = nombre sin extensión: 'OPG_0001'


# Comprobaciones básicas
imagenes = {p.stem: p for p in (RAW / "images").glob("*.jpg")}
print(f"Imágenes: {len(imagenes)} | ficheros de etiquetas: {len(cajas_por_imagen)}")
print("Imágenes sin etiqueta:", sorted(set(imagenes) - set(cajas_por_imagen))[:5])
print("Etiquetas sin imagen:", sorted(set(cajas_por_imagen) - set(imagenes))[:5])
sin_cajas = [im for im, lista in cajas_por_imagen.items() if not lista]
print(f"Imágenes sin ninguna caja: {len(sin_cajas)} (el README dice 37)")


# Cajas e imágenes por clase, comparadas con el README
cajas = Counter()
imagenes_con = Counter()
for lista in cajas_por_imagen.values():
    for clase, _, _ in lista:
        cajas[clase] += 1
    for clase in {c for c, _, _ in lista}:            # un set: cada clase cuenta una vez por imagen
        imagenes_con[clase] += 1

print(f"\n{'id':>2} {'clase':30s} {'cajas':>6} {'README':>6} {'imgs':>5} {'README':>6}")
for i, nombre in enumerate(NOMBRES):
    igual = (cajas[i], imagenes_con[i]) == (README_CAJAS[i], README_IMAGENES[i])
    print(f"{i:2d} {nombre:30s} {cajas[i]:6d} {README_CAJAS[i]:6d} "
          f"{imagenes_con[i]:5d} {README_IMAGENES[i]:6d}{'' if igual else '  <-- DIFIERE'}")
print("Total de cajas:", sum(cajas.values()), "(README: 8204)")


# Cajas por clase en cada conjunto
conjuntos = {}
for nombre in ("train", "valid", "test"):
    lineas = (RAW / "splits" / f"{nombre}.txt").read_text().splitlines()
    conjuntos[nombre] = [Path(l.strip()).stem for l in lineas if l.strip()]   # ids de las imágenes
print("\nImágenes por conjunto:", {n: len(ids) for n, ids in conjuntos.items()})

print(f"\n{'clase':30s} {'train':>6} {'valid':>6} {'test':>6}")
for i, nombre in enumerate(NOMBRES):
    fila = []
    for ids in conjuntos.values():
        fila.append(sum(1 for im in ids for c, _, _ in cajas_por_imagen.get(im, []) if c == i))
    print(f"{nombre:30s} {fila[0]:6d} {fila[1]:6d} {fila[2]:6d}")


# Tamaño de las cajas en píxeles, a la resolución IMGSZ 
# YOLO reduce la imagen para que su lado MAYOR mida IMGSZ, así que factor = IMGSZ / lado mayor.
anchos = defaultdict(list)
altos = defaultdict(list)
for im, lista in cajas_por_imagen.items():
    if not lista or im not in imagenes:
        continue
    with Image.open(imagenes[im]) as foto:
        W, H = foto.size                              # solo lee la cabecera, no carga los píxeles
    factor = IMGSZ / max(W, H)
    for clase, ancho, alto in lista:
        anchos[clase].append(ancho * W * factor)      # fracción x píxeles reales x reducción
        altos[clase].append(alto * H * factor)

print(f"\nTamaño típico (mediana) de las cajas con imgsz={IMGSZ}, en píxeles")
print(f"{'clase':30s} {'ancho':>7} {'alto':>7} {'muy pequeñas':>13}")
for i, nombre in enumerate(NOMBRES):
    if not anchos[i]:
        continue
    pequenas = sum(1 for a, h in zip(anchos[i], altos[i]) if min(a, h) < MINI)
    print(f"{nombre:30s} {median(anchos[i]):7.0f} {median(altos[i]):7.0f} {100 * pequenas / len(anchos[i]):12.0f}%")