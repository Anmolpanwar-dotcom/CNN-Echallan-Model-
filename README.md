# Roadwatch — Traffic Safety Review

A local Streamlit computer-vision demo for reviewing uploaded traffic video for potential helmet violations and number-plate reads. Results are **drafts for human review**. This project does not connect to an RTO or government challan service and does not issue legally enforceable notices.

## Run locally on Windows

From the project folder in PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run dashboard/app.py
```

Open `http://localhost:8501`. The YOLO and CRNN weights are expected at:

- `runs/detect/models/yolo/traffic_v2_fast/weights/best.pt`
- `models/crnn/crnn_indian_plate.pth`

The first EasyOCR initialization may download its English recognition model. Keep a stable internet connection for the first start if the cache is empty.

## Scan settings

- **Scan detail:** every frame is most detailed and slowest; every fourth frame is faster and can miss brief events.
- **Frame limit:** zero processes the complete clip.
- **Upload limit:** 200 MB.
- Upload processing and evidence are local to the running app. Container filesystems on hosted services are commonly temporary, so exported reports should be downloaded by the reviewer.

Speed estimation uses a fixed example perspective mapping. Calibrate the camera before relying on speed values. Plate format validation is not an RTO lookup. Check each result and plate manually before any real-world action.

## Docker

Build and start a local container:

```powershell
docker build -t roadwatch .
docker run --rm -p 8501:8501 roadwatch
```

Then open `http://localhost:8501`. The image copies the model weights and excludes training datasets and evaluation videos.

## Hosting notes

This is a CPU-heavy demo: it loads PyTorch, YOLO and EasyOCR, and 4K clips take substantial memory and processing time. Select a host with enough RAM and CPU; small free web tiers may fail during model startup or scans. The app currently has no user authentication, durable database, RTO integration, calibrated speed camera profile, or production audit trail. Add these before exposing it as a public or official enforcement service.
