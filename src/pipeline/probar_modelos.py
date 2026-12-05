
from ultralytics import YOLO
import cv2

"""
    Dada una radiografía el sistema produzca una fila por diente:
        Diente      Estado      Confianza       ¿Revisar?
"""
# Para ello necesitamos acceder al diente y ver que numero es (en FDI)
# ver donde hay problemas (caries...)
# cruzamos las dos respuestas

model_1 = YOLO("models/teeth_n_v1_best.pt")   # modelo entrenado para ver los dientes
model_2 = YOLO("models/findings_n_1280_v1_best.pt")   # modelo entrenado para ver los hallazgos de cada diente

# predict: le pasamos una imagen y dice lo que ve de ella 
resultado_dientes_original = model_1.predict("data/processed/ufba425_seg/images/val/cate1-00032.jpg", device="cpu", imgsz=640, save=True)
resultado_hallazgos = model_2.predict("data/processed/ufba425_seg/images/val/cate1-00032.jpg", device="cpu", imgsz=1280, save=True)

# comprobamos si el modelo de dientes encuentra mas dientes con la imagen aplastada
orig_img = cv2.imread("data/processed/ufba425_seg/images/val/cate1-00032.jpg")

#img_cuadrada = cv2.resize(orig_img, (512, 512))
#resultado_dientes_cuadrada = model_1.predict(img_cuadrada, device="cpu", imgsz=640, save=True)

print(resultado_dientes_original)
#print(resultado_dientes_cuadrada)
print(resultado_hallazgos)

