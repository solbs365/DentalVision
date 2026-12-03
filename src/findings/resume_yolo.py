from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("runs/detect/findings/n_1280_v2/weights/last.pt")
    model.train(resume=True)