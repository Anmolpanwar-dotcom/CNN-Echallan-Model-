from pathlib import Path
from uuid import uuid4
import shutil
import threading

from fastapi import FastAPI, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from engine import SmartTrafficEngine

app = FastAPI(title="Smart Traffic Intelligence API")
engine = SmartTrafficEngine()
engine_lock = threading.Lock()  # Ultralytics tracker state is shared across requests.
WORK_DIR = Path(__file__).resolve().parent / "evaluation"
WORK_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
ALLOWED_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


@app.get("/health")
def health():
    return {"status": "online", "models": ["configured YOLO model", "ByteTrack", "plate OCR"]}


@app.post("/analyze-video")
async def analyze_video(file: UploadFile = File(...), speed_limit: float = 60.0):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(415, "Upload a supported video: mp4, mov, avi, mkv, or m4v.")
    if not 1 <= speed_limit <= 200:
        raise HTTPException(422, "speed_limit must be between 1 and 200 km/h.")

    job_id = uuid4().hex
    input_path = WORK_DIR / f"upload_{job_id}{suffix}"
    output_path = WORK_DIR / f"processed_{job_id}.mp4"
    csv_path = WORK_DIR / f"violations_{job_id}.csv"
    size = 0
    try:
        with input_path.open("wb") as dst:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Video exceeds the 500 MB upload limit.")
                dst.write(chunk)
        if size == 0:
            raise HTTPException(400, "Uploaded video is empty.")

        def run_job():
            with engine_lock:
                engine.speed_limit = speed_limit
                return engine.process_video(str(input_path), str(output_path), str(csv_path))

        video, violations = await run_in_threadpool(run_job)
        return {
            "job_id": job_id,
            "output_video": str(Path(video).resolve()),
            "total_violations": len(violations),
            "violations": violations,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, f"Video analysis failed: {exc}") from exc
    finally:
        await file.close()
        input_path.unlink(missing_ok=True)



