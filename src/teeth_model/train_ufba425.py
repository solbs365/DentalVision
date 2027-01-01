# importamos yolo de ultralitics
from ultralytics import YOLO

if __name__ == "__main__":

    # ENTRENAR
    # cargar el modelo 
    model = YOLO("yolo26n-seg.pt")  # Carga un modelo preentrenado (recomendado para el entrenamiento)

    # Entrenar el modelo
    results = model.train(data="data/processed/ufba425_seg/dataset.yaml", epochs=100, 
                        batch=12, imgsz=640, device=0, fliplr=0.0, project="teeth", 
                        name="ufba425_yolo26n_640_v1", workers=2, seed=42, patience=20)

