from __future__ import annotations

import importlib
import sys
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import traffic_engine as traffic_engine_module

traffic_engine_module = importlib.reload(traffic_engine_module)
SmartTrafficEngine = traffic_engine_module.SmartTrafficEngine

st.set_page_config(
    page_title="Roadwatch | Traffic Safety Review",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#172235; --muted:#718096; --line:#e4eaf1; --paper:#f5f8fb; --navy:#13243a; --teal:#087f8c; --mint:#dff5f1; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
.stApp { background:var(--paper); }
[data-testid="stHeader"] { background:rgba(245,248,251,.88); }
.block-container { max-width:1440px; padding-top:1.2rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:#102137; border-right:1px solid #1d334c; }
[data-testid="stSidebar"] * { color:#edf4fb !important; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color:#b8c7d8 !important; }
[data-testid="stSidebar"] hr { border-color:#2d4057; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#b9c8d8 !important; }
.brand { display:flex; align-items:center; gap:13px; margin:0 0 1.6rem; }
.brand-mark { display:grid; place-items:center; width:44px; height:44px; border-radius:14px; background:#dff5f1; color:#087f8c; font-size:23px; }
.brand-name { font:800 19px Manrope,sans-serif; color:#15243a; letter-spacing:-.5px; }
.brand-sub { font-size:11px; color:#8090a2; margin-top:1px; }
.hero { background:linear-gradient(115deg,#14263d 0%,#1d3d55 72%,#126d75 130%); border-radius:22px; padding:30px 34px; color:#fff; margin-bottom:22px; box-shadow:0 14px 35px rgba(20,38,61,.12); position:relative; overflow:hidden; }
.hero:after { content:''; position:absolute; width:260px;height:260px;border:1px solid rgba(255,255,255,.10);border-radius:50%;right:-35px;top:-120px; box-shadow:0 0 0 34px rgba(255,255,255,.025),0 0 0 72px rgba(255,255,255,.025); }
.hero-kicker { color:#a5e1d9; text-transform:uppercase; letter-spacing:1.5px; font-size:11px; font-weight:700; }
.hero h1 { color:#fff; font:800 clamp(25px,3vw,36px) Manrope,sans-serif; margin:8px 0 6px; letter-spacing:-1.1px; }
.hero p { color:#c6d4df; margin:0; max-width:720px; font-size:14px; }
.hero-pill { display:inline-flex; align-items:center; gap:8px; margin-top:20px; border:1px solid rgba(192,238,231,.28); color:#c8eee8; border-radius:999px; padding:7px 12px; font-size:11px; font-weight:600; background:rgba(255,255,255,.05); }
.section-title { font:700 18px Manrope,sans-serif; margin:1.4rem 0 .75rem; color:#1b2a3d; }
.section-caption { color:#77879a; font-size:13px; margin-top:-7px; margin-bottom:14px; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); padding:17px 18px; border-radius:15px; box-shadow:0 4px 14px rgba(23,34,53,.025); }
[data-testid="stMetricLabel"] { color:#708096; font-size:12px; font-weight:600; }
[data-testid="stMetricValue"] { font:700 25px Manrope,sans-serif; color:#172b42; }
[data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border-color:var(--line); border-radius:17px; }
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] { background:rgba(255,255,255,.035); border-color:#2d4057; }
[data-testid="stSidebar"] [data-testid="stMetric"] { background:#172b42; border-color:#2d4057; }
[data-testid="stFileUploader"] section { background:#f8fbfd; border:1px dashed #b6c8d7; border-radius:14px; }
[data-testid="stFileUploader"] section:hover { border-color:#168b91; }
.stButton > button, .stDownloadButton > button { border-radius:10px; font-weight:700; min-height:42px; }
.stButton > button[kind="primary"] { background:#087f8c; border:1px solid #087f8c; color:white; }
.stButton > button[kind="primary"]:hover { background:#066b76; border-color:#066b76; }
.stProgress > div > div > div > div { background:#0a8791; }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:13px; overflow:hidden; }
.evidence-head { font:700 15px Manrope,sans-serif; color:#1c2a3a; margin:9px 0 3px; }
.evidence-meta { color:#748399; font-size:12px; line-height:1.65; }
.footer { text-align:center; color:#8492a3; font-size:11px; padding-top:32px; }
.note { border-left:3px solid #e4aa48; background:#fff9ed; color:#69562f; padding:11px 14px; border-radius:0 9px 9px 0; font-size:12px; line-height:1.5; }
</style>
""", unsafe_allow_html=True)

engine_path = PROJECT_ROOT / "traffic_engine.py"
weights_path = PROJECT_ROOT / "best.pt"
ocr_path = PROJECT_ROOT / "crnn_indian_plate.pth"

@st.cache_resource
def load_engine(engine_source_version: int, yolo_path: str, crnn_path: str):
    return SmartTrafficEngine(
        yolo_weights=yolo_path,
        crnn_weights=crnn_path,
    )

engine = load_engine(
    engine_path.stat().st_mtime_ns,
    str(weights_path),
    str(ocr_path),
)

with st.sidebar:
    st.markdown("<div style='font:800 11px Manrope;letter-spacing:1.5px;color:#8fa7bc!important'>CONTROL ROOM</div>", unsafe_allow_html=True)
    st.markdown("### Scan settings")
    speed_limit = st.slider("Speed threshold · km/h", 30, 120, 60, help="Speed estimation depends on camera calibration. Treat overspeed results as experimental until the camera is calibrated.")
    frame_skip = st.select_slider("Scan detail", options=[1, 2, 4], value=4, format_func=lambda x: {1:"Detailed · slower",2:"Balanced",4:"Quick · every 4th frame"}[x])
    max_frames = st.number_input("Frame limit · 0 means full clip", min_value=0, max_value=10000, value=0, step=100)
    st.divider()
    st.markdown("### Model status")
    st.markdown(f"{'●' if weights_path.exists() else '○'} Helmet model {'ready' if weights_path.exists() else 'missing'}")
    st.markdown(f"{'●' if ocr_path.exists() else '○'} Plate OCR {'ready' if ocr_path.exists() else 'missing'}")
    st.caption("Runs locally on this machine. Uploads and scan records are not a government/RTO service.")

st.markdown("""
<div class="brand"><div class="brand-mark">◉</div><div><div class="brand-name">ROADWATCH</div><div class="brand-sub">Traffic safety review console</div></div></div>
<div class="hero"><div class="hero-kicker">Computer vision · Review workspace</div><h1>Traffic safety, made easier to review.</h1><p>Scan a road clip for potential helmet violations, inspect plate reads and export a review report.</p><div class="hero-pill">● &nbsp; Detection workspace ready &nbsp; · &nbsp; Human review required</div></div>
""", unsafe_allow_html=True)

if "scan_result" not in st.session_state:
    st.session_state.scan_result = None

st.markdown('<div class="section-title">Start a new review</div><div class="section-caption">Choose a road video or capture one frame for a quick check.</div>', unsafe_allow_html=True)
mode = st.radio("Input source", ["Upload a traffic video", "Capture a frame"], horizontal=True, label_visibility="collapsed")
video_file = None
camera_file = None
with st.container(border=True):
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        if mode == "Upload a traffic video":
            video_file = st.file_uploader("Traffic video", type=["mp4", "avi", "mov", "m4v"], help="Up to 200 MB. Clear, stable rear views improve plate reads.")
        else:
            camera_file = st.camera_input("Capture review frame")
    with right:
        st.markdown("#### Review setup")
        st.markdown("**Helmet check** · checks detected riders against the helmet classes.")
        st.markdown("**Plate read** · OCR result is shown for review; uncertain reads need manual confirmation.")
        st.markdown("**Duplicate control** · repeat detections of the same rider are grouped during a scan.")
        st.caption(f"Scan interval: every {frame_skip} frame{'s' if frame_skip != 1 else ''}. " + ("Full clip." if max_frames == 0 else f"Up to {max_frames:,} frames."))
    scan_clicked = st.button("Run safety scan", type="primary", use_container_width=True)

if scan_clicked:
    media = video_file if mode == "Upload a traffic video" else camera_file
    if media is None:
        st.warning("Choose a video or capture a frame before starting the scan.")
    else:
        upload_bytes = media.getvalue()
        if len(upload_bytes) > 200 * 1024 * 1024:
            st.error("This file is over the 200 MB limit. Choose a shorter or smaller video.")
        else:
            upload_dir = PROJECT_ROOT / "evaluation" / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            suffix = ".jpg" if mode == "Capture a frame" else Path(media.name).suffix.lower()
            temp_path = upload_dir / f"review_{uuid.uuid4().hex}{suffix}"
            temp_path.write_bytes(upload_bytes)
            st.session_state.scan_result = None
            scan_status = st.empty()
            scan_status.info("Scan in progress. Wait for the frame counter to finish before reading the summary.")
            engine.speed_limit = float(speed_limit)
            progress = st.progress(0.0, text="Preparing scan…")
            try:
                def report_progress(done: int, total: int) -> None:
                    ratio = min(1.0, done / total) if total else 0.0
                    progress.progress(ratio, text=f"Scanning frame {done:,} of {total:,}…")
                with st.spinner("Checking the clip and collecting review evidence…"):
                    _, rows = engine.process_video(
                        str(temp_path),
                        max_frames=None if max_frames == 0 else int(max_frames),
                        process_every_n=int(frame_skip),
                        progress_callback=report_progress,
                        write_video=False,
                    )
                st.session_state.scan_result = {"rows": rows, "filename": media.name if mode == "Upload a traffic video" else "Camera capture", "frame_skip": int(frame_skip)}
                scan_status.success(f"Scan finished. {len(rows)} potential violation record(s) found.")
            except Exception as exc:
                scan_status.error(f"Scan could not finish: {exc}")
            finally:
                progress.empty()
                temp_path.unlink(missing_ok=True)

result = st.session_state.scan_result
if result is not None:
    rows = result["rows"]
    helmet_count = sum("WITHOUT_HELMET" in row["offence"] for row in rows)
    speed_count = sum("OVERSPEED" in row["offence"] for row in rows)
    total_fine = sum(int(row["fine_amount_inr"]) for row in rows)
    st.markdown('<div class="section-title">Review summary</div>', unsafe_allow_html=True)
    st.caption(f"Source: {result['filename']} · Scan interval: every {result['frame_skip']} frame(s)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Violation records", len(rows))
    st.caption("This count includes potential violations only; compliant bikes are not counted here.")
    c2.metric("Helmet review", helmet_count)
    c3.metric("Speed review", speed_count)
    c4.metric("Listed fine total", f"₹ {total_fine:,}")
    st.markdown('<div class="note">These are computer-vision review results, not issued government challans. Confirm the rider, plate and applicable offence before taking action. Speed output needs camera calibration.</div>', unsafe_allow_html=True)
    if rows:
        safe_rows = []
        for row in rows:
            safe_row = {key: value for key, value in row.items() if key != "evidence_img"}
            safe_row["rto_verified"] = "Plate format valid" if row.get("rto_verified") else "Review required"
            safe_row["status"] = "Draft · human review required"
            safe_rows.append(safe_row)
        df = pd.DataFrame(safe_rows).rename(columns={"rto_verified":"plate_format_check", "fine_amount_inr":"listed_fine_inr"})
        tab_records, tab_evidence = st.tabs(["Records", "Evidence"])
        with tab_records:
            st.dataframe(df, hide_index=True, use_container_width=True)
            st.download_button("Download review CSV", df.to_csv(index=False).encode("utf-8-sig"), "roadwatch_review.csv", "text/csv")
        with tab_evidence:
            cards = st.columns(3)
            for idx, row in enumerate(rows):
                with cards[idx % 3]:
                    with st.container(border=True):
                        evidence = Path(row["evidence_img"])
                        if evidence.exists():
                            st.image(str(evidence), use_column_width=True)
                        st.markdown(f'<div class="evidence-head">{row["challan_id"]}</div>', unsafe_allow_html=True)
                        plate_state = "Format check passed" if row.get("rto_verified") else "Plate needs review"
                        st.markdown(f'<div class="evidence-meta">Plate: <b>{row["vehicle_plate"]}</b><br>{plate_state}<br>{row["offence"]}<br>Speed estimate: {row["speed_kmph"]} km/h</div>', unsafe_allow_html=True)
    else:
        st.success("Scan finished with no potential violations. Compliant bikes are not included in this count.")

st.markdown('<div class="footer">ROADWATCH · Local computer-vision review tool · Verify every result before action</div>', unsafe_allow_html=True)





