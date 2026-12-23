import re
import csv
import cv2
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from difflib import SequenceMatcher
from ultralytics import YOLO
import sys

try:
    import easyocr
    HAS_EASYOCR = True
except ImportError:
    HAS_EASYOCR = False

sys.path.append(str(Path(__file__).resolve().parents[1] / "ocr"))
from crnn_model import IndianPlateCRNN, ctc_greedy_decode

INDIAN_PLATE_REGEX = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$")


class SmartTrafficEngine:
    def __init__(
        self,
        yolo_weights="runs/detect/models/yolo/traffic_v2_fast/weights/best.pt",
        crnn_weights="models/crnn/crnn_indian_plate.pth",
        speed_limit=60.0,
    ):
        self.yolo = YOLO(yolo_weights)
        self.speed_limit = speed_limit

        self.crnn = IndianPlateCRNN()
        if Path(crnn_weights).exists():
            self.crnn.load_state_dict(torch.load(crnn_weights, map_location="cpu"))
        self.crnn.eval()

        self.reader = None  # EasyOCR is initialized lazily on the first plate read.

        src_pts = np.float32([[200, 300], [600, 300], [750, 500], [50, 500]])
        dst_pts = np.float32([[0, 0], [10, 0], [10, 25], [0, 25]])
        self.h_matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)

        self.track_history = defaultdict(list)
        self.logged_violations = set()
        self.recent_violation_centers = []
        self.logged_plates = []
        self.plate_cache = {}
        self.plate_attempted = {}
        self.logged_vehicle_hashes = []
        self.violation_rows = {}
        self.helmet_recheck_cache = {}
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    def pixel_to_meters(self, px, py):
        pt = np.array([[[px, py]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.h_matrix)[0][0]
        return float(mapped[0]), float(mapped[1])

    def is_duplicate(self, frame_idx, cx, cy, min_dist=120, cooldown_frames=45):
        for f, x, y in self.recent_violation_centers:
            if abs(frame_idx - f) <= cooldown_frames and np.hypot(cx - x, cy - y) < min_dist:
                return True
        return False

    def is_same_plate(self, new_plate, threshold=0.55):
        if not new_plate or new_plate in ("NOT_VISIBLE", "PLATE_NOT_CLEAR", "DUPLICATE"):
            return False
        new_digits = re.sub(r"[^0-9]", "", new_plate)
        for old_plate in self.logged_plates:
            if SequenceMatcher(None, new_plate, old_plate).ratio() >= threshold:
                return True
            old_digits = re.sub(r"[^0-9]", "", old_plate)
            if len(new_digits) >= 4 and len(old_digits) >= 4 and new_digits[-4:] == old_digits[-4:]:
                return True
            if (len(new_plate) >= 5 and new_plate in old_plate) or (len(old_plate) >= 5 and old_plate in new_plate):
                return True
        return False

    def vehicle_signature(self, crop):
        """Hash the rider area so a fragmented tracker ID does not reissue a ticket."""
        if crop is None or crop.size == 0:
            return None
        appearance = crop[:max(1, int(crop.shape[0] * 0.75)), :]
        gray = cv2.cvtColor(appearance, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        bits = small[:, 1:] >= small[:, :-1]
        value = 0
        for bit in bits.flatten():
            value = (value << 1) | int(bit)
        hsv = cv2.cvtColor(appearance, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1, norm_type=cv2.NORM_L1)
        return value, hist

    def find_duplicate_vehicle(self, signature):
        if signature is None:
            return None
        value, hist = signature
        for old_value, old_hist, row_idx in self.logged_vehicle_hashes:
            hash_distance = bin(value ^ old_value).count("1")
            color_distance = cv2.compareHist(hist, old_hist, cv2.HISTCMP_BHATTACHARYYA)
            if hash_distance <= 9 or color_distance <= 0.36:
                return row_idx
        return None
    @staticmethod
    def helmet_overlaps_head(head_box, helmet_box):
        hx1, hy1, hx2, hy2 = map(int, head_box)
        lx1, ly1, lx2, ly2 = map(int, helmet_box)
        hcx, hcy = (hx1 + hx2) / 2.0, (hy1 + hy2) / 2.0
        lcx, lcy = (lx1 + lx2) / 2.0, (ly1 + ly2) / 2.0
        iw = max(0, min(hx2, lx2) - max(hx1, lx1))
        ih = max(0, min(hy2, ly2) - max(hy1, ly1))
        smaller_area = min(max(1, (hx2-hx1)*(hy2-hy1)), max(1, (lx2-lx1)*(ly2-ly1)))
        near = np.hypot(hcx-lcx, hcy-lcy) <= max(40, 0.75 * max(hx2-hx1, hy2-hy1))
        return (iw * ih) / smaller_area >= 0.20 or near
    def clean_indian_plate(self, text):
        t = re.sub(r"[^A-Z0-9]", "", text.upper())
        if len(t) == 10:
            chars = list(t)
            for i in (0, 1):
                if chars[i] == "0":
                    chars[i] = "O"
                elif chars[i] == "1":
                    chars[i] = "I"
            for i in (2, 3, 6, 7, 8, 9):
                if chars[i] == "O":
                    chars[i] = "0"
                elif chars[i] == "I":
                    chars[i] = "1"
                elif chars[i] == "S":
                    chars[i] = "5"
                elif chars[i] == "Z":
                    chars[i] = "2"
                elif chars[i] == "B":
                    chars[i] = "8"
            t = "".join(chars)
        return t

    def read_plate_hybrid(self, bike_bgr):
        """Read the likely rear plate area, then one wider lower-bike fallback."""
        if bike_bgr is None or bike_bgr.size == 0:
            return "NOT_VISIBLE", False
        bh, bw = bike_bgr.shape[:2]
        roi_list = [
            bike_bgr[int(bh * 0.80):int(bh * 0.95), :int(bw * 0.46)],
            bike_bgr[int(bh * 0.60):bh, :int(bw * 0.78)],
        ]
        for roi in roi_list:
            if roi is None or roi.size == 0:
                continue
            scale = max(2.0, min(4.0, 640.0 / max(1, roi.shape[1])))
            enlarged = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
            enhanced = self.clahe.apply(gray)
            if self.reader is None and HAS_EASYOCR:
                try:
                    # Defer EasyOCR model downloads until a scan actually needs OCR.
                    self.reader = easyocr.Reader(["en"], gpu=False, verbose=False)
                except Exception:
                    self.reader = None
            if self.reader is not None:
                try:
                    result = self.reader.readtext(
                        enhanced, detail=0,
                        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                    )
                    text = self.clean_indian_plate("".join(result))
                    if INDIAN_PLATE_REGEX.fullmatch(text):
                        return text, True
                except Exception:
                    pass
            resized = cv2.resize(enhanced, (128, 32)).astype(np.float32) / 255.0
            tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0)
            with torch.no_grad():
                text = self.clean_indian_plate(ctc_greedy_decode(self.crnn(tensor))[0])
            if INDIAN_PLATE_REGEX.fullmatch(text):
                return text, True
        return "PLATE_NOT_CLEAR", False
    def process_video(
        self,
        video_path,
        out_video="evaluation/processed_output.mp4",
        log_csv="evaluation/violations_log.csv",
        max_frames=None,
        process_every_n=2,
        progress_callback=None,
        write_video=True,
    ):
        Path(out_video).parent.mkdir(parents=True, exist_ok=True)
        evidence_dir = Path("evaluation/evidence")
        evidence_dir.mkdir(parents=True, exist_ok=True)

        # Reset per-video state so old IDs or plates cannot hide new events.
        self.track_history.clear()
        self.logged_violations.clear()
        self.recent_violation_centers.clear()
        self.logged_plates.clear()
        self.plate_cache.clear()
        self.plate_attempted.clear()
        self.logged_vehicle_hashes.clear()
        self.violation_rows.clear()
        self.helmet_recheck_cache.clear()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if write_video else None

        violations_data = []
        frame_idx = 0

        CLS_HELMET = 0
        CLS_NO_HELMET = {1, 3}
        CLS_BIKE = 2

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or (max_frames is not None and frame_idx >= max_frames):
                break
            frame_idx += 1
            if progress_callback is not None and frame_idx % 5 == 0:
                progress_callback(frame_idx, frame_total)

            if process_every_n > 1 and (frame_idx % process_every_n != 0):
                if writer is not None:
                    writer.write(frame)
                continue

            # Balanced conf=0.25 + imgsz=640 detects all bikes/helmets in 4K video
            res = self.yolo.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.05,
                iou=0.45,
                imgsz=640,
                verbose=False,
            )[0]

            if res.boxes.id is not None:
                boxes = res.boxes.xyxy.cpu().numpy()
                ids = res.boxes.id.int().cpu().tolist()
                clss = res.boxes.cls.int().cpu().tolist()
                confs = res.boxes.conf.cpu().tolist()

                no_helmet_heads = []
                helmet_heads = []
                bikes = []

                for box, tid, cls, conf in zip(boxes, ids, clss, confs):
                    if (cls == 1 and conf >= 0.60) or (cls == 3 and conf >= 0.40):
                        no_helmet_heads.append((box, tid, conf))
                    elif cls == CLS_HELMET and conf >= 0.10:
                        helmet_heads.append((box, tid, conf))
                    elif cls == CLS_BIKE and conf >= 0.25:
                        bikes.append((box, tid, conf))

                for hbox, htid, hconf in helmet_heads:
                    hx1, hy1, hx2, hy2 = map(int, hbox)
                    cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"HELMET OK ({hconf:.2f})",
                        (hx1, max(20, hy1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2,
                    )

                violating_bike_ids = set()
                for hbox, htid, hconf in no_helmet_heads:
                    hx1, hy1, hx2, hy2 = map(int, hbox)
                    hcx, hcy = (hx1 + hx2) / 2.0, (hy1 + hy2) / 2.0

                    overlaps_helmet = any(
                        self.helmet_overlaps_head(hbox, helm_box)
                        for helm_box, _, _ in helmet_heads
                    )
                    if overlaps_helmet:
                        continue

                    matched_bike = None
                    for bbox, btid, bconf in bikes:
                        bx1, by1, bx2, by2 = map(int, bbox)
                        if (bx1 - 15) <= hcx <= (bx2 + 15) and (by1 - 25) <= hcy <= (by2 + 15):
                            matched_bike = (bbox, btid, bconf)
                            break

                    if matched_bike is not None:
                        bbox, btid, bconf = matched_bike
                        violating_bike_ids.add(btid)
                        x1, y1, x2, y2 = map(int, bbox)
                        track_key = btid
                    else:
                        bw, bh = hx2 - hx1, hy2 - hy1
                        x1 = max(0, hx1 - int(bw * 1.2))
                        y1 = max(0, hy1 - 10)
                        x2 = min(w, hx2 + int(bw * 1.2))
                        y2 = min(h, hy2 + int(bh * 4.5))
                        track_key = htid

                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    mx, my = self.pixel_to_meters(cx, y2)
                    self.track_history[track_key].append((frame_idx, mx, my))

                    speed_kmph = 0.0
                    if len(self.track_history[track_key]) >= 2:
                        lookback = min(len(self.track_history[track_key]), 5)
                        f0, x0, y0 = self.track_history[track_key][-lookback]
                        dt = (frame_idx - f0) / fps
                        dist_m = np.hypot(mx - x0, my - y0)
                        if dt > 0 and dist_m > 0.2:
                            speed_kmph = min(140.0, (dist_m / dt) * 3.6)

                    offences = ["WITHOUT_HELMET (Sec 129 MV Act)"]
                    fine_inr = 1000
                    if speed_kmph > self.speed_limit:
                        offences.append("OVERSPEEDING (Sec 183 MV Act)")
                        fine_inr += 2000

                    box_w, box_h = max(1, x2 - x1), max(1, y2 - y1)
                    crop_x1 = max(0, x1 - int(box_w * 0.08))
                    crop_x2 = min(w, x2 + int(box_w * 0.08))
                    crop_y2 = min(h, y2 + int(box_h * 0.55))
                    bike_crop = frame[y1:crop_y2, crop_x1:crop_x2]
                    is_clipped = (x1 <= 15) or (x2 >= w - 15)
                    if track_key in self.plate_cache:
                        plate_text, valid_rto = self.plate_cache[track_key]
                    else:
                        tries, last_try = self.plate_attempted.get(track_key, (0, -100000))
                        if (not is_clipped) and tries < 3 and frame_idx - last_try >= 15:
                            self.plate_attempted[track_key] = (tries + 1, frame_idx)
                            plate_text, valid_rto = self.read_plate_hybrid(bike_crop)
                            if valid_rto and INDIAN_PLATE_REGEX.fullmatch(plate_text):
                                self.plate_cache[track_key] = (plate_text, valid_rto)
                                row_idx = self.violation_rows.get(track_key)
                                if row_idx is not None:
                                    violations_data[row_idx]["vehicle_plate"] = plate_text
                                    violations_data[row_idx]["rto_verified"] = True
                                    cv2.imwrite(violations_data[row_idx]["evidence_img"], bike_crop)
                                    if plate_text not in self.logged_plates:
                                        self.logged_plates.append(plate_text)
                        else:
                            plate_text, valid_rto = "PLATE_NOT_CLEAR", False
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (0, 165, 255), 2)
                    tag = f"CHALLAN ID:{track_key} | {plate_text} | {speed_kmph:.0f} km/h"
                    cv2.putText(
                        frame,
                        tag,
                        (x1, max(22, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 0, 255),
                        2,
                    )

                    if (
                        (not is_clipped)
                        and track_key not in self.logged_violations
                        and (not valid_rto or not self.is_same_plate(plate_text))
                    ):
                        signature = self.vehicle_signature(bike_crop)
                        duplicate_row = self.find_duplicate_vehicle(signature)
                        if duplicate_row is not None:
                            if valid_rto and violations_data[duplicate_row]["vehicle_plate"] == "PLATE_NOT_CLEAR":
                                violations_data[duplicate_row]["vehicle_plate"] = plate_text
                                violations_data[duplicate_row]["rto_verified"] = True
                            self.logged_violations.add(track_key)
                            continue
                        row_idx = len(violations_data)
                        if signature is not None:
                            self.logged_vehicle_hashes.append((signature[0], signature[1], row_idx))
                        self.violation_rows[track_key] = row_idx
                        self.logged_violations.add(track_key)
                        self.recent_violation_centers.append((frame_idx, cx, cy))
                        if valid_rto:
                            self.logged_plates.append(plate_text)

                        ev_path = evidence_dir / f"challan_ID{track_key}.jpg"
                        if bike_crop.size > 0:
                            cv2.imwrite(str(ev_path), bike_crop)
                        violations_data.append(
                            {
                                "challan_id": f"CH-{datetime.now().strftime('%H%M%S')}-{track_key}",
                                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "track_id": track_key,
                                "vehicle_plate": plate_text,
                                "rto_verified": valid_rto,
                                "offence": " + ".join(offences),
                                "speed_kmph": round(speed_kmph, 1),
                                "fine_amount_inr": fine_inr,
                                "status": "UNPAID - E-Challan Generated",
                                "evidence_img": str(ev_path),
                            }
                        )

                for bbox, btid, bconf in bikes:
                    if btid not in violating_bike_ids:
                        bx1, by1, bx2, by2 = map(int, bbox)
                        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
                        cv2.putText(
                            frame,
                            f"BIKE ID:{btid} | COMPLIANT",
                            (bx1, max(20, by1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 0),
                            2,
                        )

            if writer is not None:
                writer.write(frame)

        cap.release()
        if writer is not None:
            writer.release()
        if progress_callback is not None:
            progress_callback(frame_idx, frame_total)

        if violations_data:
            with open(log_csv, "w", newline="") as f:
                w_csv = csv.DictWriter(f, fieldnames=list(violations_data[0].keys()))
                w_csv.writeheader()
                w_csv.writerows(violations_data)

        return out_video, violations_data














































