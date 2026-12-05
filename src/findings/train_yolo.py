from ultralytics import YOLO


if __name__ == "__main__":

    # Cargar un modelo
    model = YOLO("yolo26n.pt")  # Carga un modelo preentrenado (recomendado para el entrenamiento)

    # Entrenar el modelo
    results = model.train(data="data/processed/panoradent_det/dataset.yaml", epochs=40, 
                            batch=4, imgsz=1280, device=0, project="findings", 
                            name="n_1280_e40", workers=2, seed=42, patience=40)
