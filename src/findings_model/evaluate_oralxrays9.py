from ultralytics import YOLO

if __name__ == "__main__":
    modelo = YOLO("models/findings_oralxrays9_yolo26n_1280_v1.pt")
    modelo.val(
        data="data/processed/oralxrays9_det/dataset.yaml",
        split="test",
        imgsz=1280,
        batch=4,
        device=0,
        workers=2,
        project="findings",
        name="oralxrays9_yolo26n_1280_v1_test",
    )