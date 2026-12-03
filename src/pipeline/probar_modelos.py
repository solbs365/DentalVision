
from ultralytics import YOLO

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
resultado_dientes = model_1.predict("data/processed/panoradent_det/images/val/OPG_0003.jpg", device="cpu", imgsz=640, save=True)
resultado_hallazgos = model_2.predict("data/processed/panoradent_det/images/val/OPG_0003.jpg", device="cpu", imgsz=1280, save=True)

print(resultado_dientes)
print(resultado_hallazgos)