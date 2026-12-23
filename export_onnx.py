import time
import numpy as np
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("runs/detect/models/yolo/traffic_v1/weights/best.pt")
    onnx_path = model.export(format="onnx", imgsz=416, simplify=True)
    print(f"Exported ONNX Edge Model -> {onnx_path}")

    # Benchmark PyTorch vs ONNX CPU Latency
    dummy_img = np.random.randint(0, 255, (416, 416, 3), dtype=np.uint8)
    onnx_model = YOLO(onnx_path)

    t0 = time.time()
    for _ in range(10):
        model.predict(dummy_img, imgsz=416, verbose=False)
    pt_ms = ((time.time() - t0) / 10) * 1000

    t0 = time.time()
    for _ in range(10):
        onnx_model.predict(dummy_img, imgsz=416, verbose=False)
    onnx_ms = ((time.time() - t0) / 10) * 1000

    print(f"Latency Benchmark (CPU) -> PyTorch: {pt_ms:.1f} ms ({1000/pt_ms:.1f} FPS) | ONNX: {onnx_ms:.1f} ms ({1000/onnx_ms:.1f} FPS)")
