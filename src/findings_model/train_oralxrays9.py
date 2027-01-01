from ultralytics import YOLO

if __name__ == "__main__":
    modelo = YOLO("yolo26n.pt")
    modelo.train(
        data="data/processed/oralxrays9_det/dataset.yaml",
        epochs=30,
        batch=4,
        imgsz=1280,
        device=0,
        project="findings",
        name="oralxrays9_yolo26n_1280_v1",
        workers=2,
        seed=42,
        patience=10,
    )