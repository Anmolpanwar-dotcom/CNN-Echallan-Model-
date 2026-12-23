import cv2
import numpy as np
from collections import defaultdict
from ultralytics import YOLO

# Load your already-trained model
model = YOLO("runs/detect/models/yolo/traffic_v1/weights/best.pt")

# Perspective Homography (Road plane mapping to real-world meters)
SRC_PTS = np.float32([[200, 300], [600, 300], [750, 500], [50, 500]])
DST_PTS = np.float32([[0, 0], [10, 0], [10, 25], [0, 25]])  # 10m wide x 25m long road patch
H_MATRIX = cv2.getPerspectiveTransform(SRC_PTS, DST_PTS)

track_history = defaultdict(list)
SPEED_LIMIT_KMPH = 60.0

def pixel_to_meters(px, py):
    pt = np.array([[[px, py]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pt, H_MATRIX)[0][0]
    return mapped[0], mapped[1]

def process_video(video_path, out_path="evaluation/output_traffic.mp4"):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame_idx > 150:  # First 150 frames (~5 sec) for super-fast 1-min test
            break
        frame_idx += 1

        results = model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=416, verbose=False)[0]
        if results.boxes.id is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            ids = results.boxes.id.int().cpu().tolist()
            clss = results.boxes.cls.int().cpu().tolist()

            for box, track_id, cls in zip(boxes, ids, clss):
                x1, y1, x2, y2 = map(int, box)
                cx, cy = (x1 + x2) / 2, y2  # Bottom-center of vehicle
                mx, my = pixel_to_meters(cx, cy)
                track_history[track_id].append((frame_idx, mx, my))

                speed_kmph = 0.0
                if len(track_history[track_id]) >= 5:
                    f0, x0, y0 = track_history[track_id][-5]
                    dist_m = np.hypot(mx - x0, my - y0)
                    time_s = (frame_idx - f0) / fps
                    if time_s > 0:
                        speed_kmph = (dist_m / time_s) * 3.6

                is_violation = (cls == 3) or (speed_kmph > SPEED_LIMIT_KMPH)
                color = (0, 0, 255) if is_violation else (0, 255, 0)
                label = f"ID:{track_id} | {speed_kmph:.1f} km/h"
                if cls == 3:
                    label += " | NO HELMET!"
                elif speed_kmph > SPEED_LIMIT_KMPH:
                    label += " | OVERSPEED!"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        out.write(frame)

    cap.release()
    out.release()
    print(f"Done! Output video saved at: {out_path}")

if __name__ == "__main__":
    # Test on any image/video from validation folder or a road video
    sample_imgs = list(__import__("pathlib").Path("final_yolo_data/images/val").glob("*.jpg"))[:60]
    if sample_imgs:
        # Create a quick 2-second test video from validation images if no mp4 is present
        first = cv2.imread(str(sample_imgs[0]))
        vh, vw, _ = first.shape
        vwriter = cv2.VideoWriter("evaluation/test_clip.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 15, (vw, vh))
        for p in sample_imgs:
            img = cv2.imread(str(p))
            if img is not None:
                vwriter.write(cv2.resize(img, (vw, vh)))
        vwriter.release()
        process_video("evaluation/test_clip.mp4")
