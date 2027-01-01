"""Convierte UFBA-425 (una máscara .tiff por diente) a formato YOLO-seg y reparte en train/val/test.

Uso (desde la raíz del repositorio, con el entorno activado):
    python src/teeth_model/prepare_ufba425.py --dibujar 4
"""
import argparse
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

FDI = [f"{q}{n}" for q in (1, 2, 3, 4) for n in range(1, 9)]  # 11..18, 21..28, 31..38, 41..48
IDX = {f: i for i, f in enumerate(FDI)}  # '11' -> 0 ... '48' -> 31


def limpio(p: Path) -> bool:
    """Descarta la basura que macOS mete en los ZIP."""
    return "__MACOSX" not in p.parts and not p.name.startswith("._") and p.name != ".DS_Store"


def mascara_a_poligono(ruta: Path):
    """Lee una máscara y devuelve su contorno como puntos entre 0 y 1."""
    m = (np.array(Image.open(ruta)) > 0).astype(np.uint8)
    alto, ancho = m.shape
    contornos, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None, 0
    c = max(contornos, key=cv2.contourArea)  # si hay trozos sueltos, nos quedamos con el mayor
    c = cv2.approxPolyDP(c, 0.7, True).reshape(-1, 2)  # simplifica un poco el contorno
    if len(c) < 3:
        return None, len(contornos)
    return (c / [ancho, alto]).clip(0, 1), len(contornos)


def dibujar(out: Path, n: int, seed: int, destino: Path):
    """Lee de vuelta las etiquetas YOLO y las dibuja sobre las imágenes, para comprobarlas."""
    destino.mkdir(parents=True, exist_ok=True)
    imgs = sorted(p for s in ("train", "val", "test") for p in (out / "images" / s).glob("*.jpg"))
    for p in random.Random(seed).sample(imgs, min(n, len(imgs))):
        img = cv2.imread(str(p))
        alto, ancho = img.shape[:2]
        lab = out / "labels" / p.parent.name / (p.stem + ".txt")
        for linea in lab.read_text().splitlines():
            t = linea.split()
            pts = (np.array(t[1:], dtype=float).reshape(-1, 2) * [ancho, alto]).astype(np.int32)
            color = [(0, 200, 255), (255, 160, 0), (0, 220, 0), (255, 0, 200)][int(FDI[int(t[0])][0]) - 1]
            cv2.polylines(img, [pts], True, color, 1)
            cx, cy = pts.mean(axis=0).astype(int)
            cv2.putText(img, FDI[int(t[0])], (int(cx) - 8, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
        cv2.imwrite(str(destino / f"{p.stem}.png"), cv2.resize(img, None, fx=2, fy=2))
    print("Imágenes de comprobación en", destino)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/ufba425")
    ap.add_argument("--out", default="data/processed/ufba425_seg")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dibujar", type=int, default=0, help="nº de imágenes de comprobación a dibujar")
    ap.add_argument("--check-dir", default="results/check_ufba")
    a = ap.parse_args()
    raw, out, splits_dir = Path(a.raw), Path(a.out), Path(a.splits)

    # 1) Localizar imágenes y máscaras
    imagenes = {p.stem: p for p in (raw / "segmentation_xrays").rglob("*.jpg") if limpio(p)}
    mascaras = defaultdict(dict)
    for p in (raw / "polygon_masks").rglob("*.tiff"):
        m = re.match(r"^(.+)_(\d\d)\.ome$", p.stem)  # 'cate1-00002_11.ome' -> ('cate1-00002', '11')
        if limpio(p) and m and m.group(2) in IDX:  # las máscaras '_background' se ignoran
            mascaras[m.group(1)][m.group(2)] = p
    ids = sorted(set(imagenes) & set(mascaras))
    print(f"Imágenes: {len(imagenes)} | con máscaras: {len(ids)}")
    print("Imágenes sin máscaras:", sorted(set(imagenes) - set(mascaras)))
    print("Máscaras sin imagen:", sorted(set(mascaras) - set(imagenes)))

    # 2) Convertir cada máscara en una línea de etiqueta
    etiquetas, vacias, trozos = {}, 0, 0
    for i in ids:
        lineas = []
        for fdi, ruta in sorted(mascaras[i].items()):
            pol, n_trozos = mascara_a_poligono(ruta)
            if pol is None:
                vacias += 1
                continue
            trozos += n_trozos > 1
            lineas.append(f"{IDX[fdi]} " + " ".join(f"{v:.6f}" for v in pol.flatten()))
        etiquetas[i] = lineas
    print(f"Máscaras vacías o inválidas descartadas: {vacias} | máscaras con trozos sueltos: {trozos}")

    # 3) Reparto 70/15/15 por categoría (cate1 ... cate10), con semilla fija
    rng = random.Random(a.seed)
    por_cat = defaultdict(list)
    for i in ids:
        por_cat[re.match(r"(cate\d+)", i).group(1)].append(i)
    reparto = {"train": [], "val": [], "test": []}
    for cat, lista in sorted(por_cat.items()):
        lista = sorted(lista)
        rng.shuffle(lista)
        k = max(1, round(0.15 * len(lista))) if len(lista) >= 3 else 0
        reparto["test"] += lista[:k]
        reparto["val"] += lista[k:2 * k]
        reparto["train"] += lista[2 * k:]

    # 4) Escribir listas, imágenes, etiquetas y dataset.yaml
    if out.exists():
        shutil.rmtree(out)
    splits_dir.mkdir(parents=True, exist_ok=True)
    for s, lista in reparto.items():
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
        (splits_dir / f"ufba425_{s}.txt").write_text("\n".join(sorted(lista)) + "\n")
        for i in lista:
            shutil.copy(imagenes[i], out / "images" / s / f"{i}.jpg")
            (out / "labels" / s / f"{i}.txt").write_text("\n".join(etiquetas[i]) + "\n")
    nombres = "\n".join(f"  {i}: '{f}'" for i, f in enumerate(FDI))
    (out / "dataset.yaml").write_text(f"train: images/train\nval: images/val\ntest: images/test\nnames:\n{nombres}\n")

    # 5) Resumen
    print("\nResumen del reparto:")
    for s, lista in reparto.items():
        dientes = sum(len(etiquetas[i]) for i in lista)
        cats = Counter(re.match(r"(cate\d+)", i).group(1) for i in lista)
        print(f"  {s:5s}: {len(lista):3d} imágenes, {dientes:5d} dientes | categorías: {dict(sorted(cats.items()))}")
    por_clase = Counter(int(l.split()[0]) for ls in etiquetas.values() for l in ls)
    print(f"Dientes en total: {sum(por_clase.values())} | por clase (mín, máx): {min(por_clase.values())}, {max(por_clase.values())}")
    print("Datos en", out, "| listas en", splits_dir)

    if a.dibujar:
        dibujar(out, a.dibujar, a.seed, Path(a.check_dir))


if __name__ == "__main__":
    main()