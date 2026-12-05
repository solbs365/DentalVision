from ultralytics import YOLO

if __name__ == "__main__":
    modelo = YOLO("models/findings_oral_n_1280_v1_best.pt")
    modelo.val(
        data="data/processed/oralxrays9_det/dataset.yaml",
        split="test",
        imgsz=1280,
        batch=4,
        device=0,
        workers=2,
        project="findings",
        name="n_1280_oral_v1_test",
    )