from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolov8n.pt")
    model.train(
        data="configs/data.yaml",
        epochs=5,
        imgsz=416,
        batch=8,
        device="cpu",
        project="models/yolo",
        name="traffic_v1"
    )
