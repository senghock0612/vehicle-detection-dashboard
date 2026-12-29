import os
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# -----------------------------------------------------------------------------
# Configuration & Constants
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "vehicle-dashboard" / "models"
MODEL_PATH = ASSETS_DIR / "best.pt"
OVERALL_CSV = ASSETS_DIR / "model_comparison_overall.csv"
PER_CLASS_CSV = ASSETS_DIR / "model_comparison_per_class.csv"
COMPARISON_IMG = ASSETS_DIR / "model_comparison_summary.png"

SUPPORTED_CLASSES = ["Ambulance", "Bus", "Car", "Truck"]

st.set_page_config(
    page_title="Real-Time Vehicle Detection Dashboard",
    page_icon="🚦",
    layout="wide",
)


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading YOLO26n model...")
def load_model(model_path: str) -> YOLO:
    return YOLO(model_path, task="detect")


def get_allowed_class_ids(model: YOLO, selected_names: list[str]) -> list[int]:
    """Map selected class names strictly to matching trained IDs in model.names."""
    name_to_id = {str(v).strip().lower(): int(k) for k, v in model.names.items()}
    return [name_to_id[n.lower()] for n in selected_names if n.lower() in name_to_id]


def classify_traffic_density(vehicle_count: int) -> tuple[str, str]:
    if vehicle_count == 0:
        return "Clear", "No supported vehicles detected"
    if vehicle_count <= 3:
        return "Low", "Light traffic flow"
    if vehicle_count <= 8:
        return "Moderate", "Steady traffic flow"
    return "Heavy", "Congested scene"


def run_image_inference(
    model: YOLO,
    pil_image: Image.Image,
    conf: float,
    iou: float,
    class_ids: list[int],
):
    rgb_img = pil_image.convert("RGB")
    start = time.perf_counter()
    results = model.predict(
        source=rgb_img,
        conf=conf,
        iou=iou,
        imgsz=640,
        classes=class_ids,
        verbose=False,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    res = results[0]
    annotated_rgb = cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB)

    detections = []
    counts = Counter()
    if res.boxes is not None and len(res.boxes) > 0:
        cls_list = res.boxes.cls.int().tolist()
        conf_list = res.boxes.conf.float().tolist()
        xyxy_list = res.boxes.xyxy.float().tolist()
        for cid, score, box in zip(cls_list, conf_list, xyxy_list):
            label = str(model.names[cid])
            counts[label] += 1
            detections.append(
                {
                    "Vehicle Type": label,
                    "Confidence": round(score, 3),
                    "x1": round(box[0], 1),
                    "y1": round(box[1], 1),
                    "x2": round(box[2], 1),
                    "y2": round(box[3], 1),
                }
            )

    return annotated_rgb, counts, detections, elapsed_ms


def render_detection_summary(counts: Counter, detections: list[dict], elapsed_ms: float):
    total = sum(counts.values())
    fps = 1000.0 / elapsed_ms if elapsed_ms > 0 else 0.0
    density_label, density_note = classify_traffic_density(total)

    if counts.get("Ambulance", 0) > 0:
        st.error(
            f"Emergency vehicle alert: {counts['Ambulance']} Ambulance(s) detected in frame.",
            icon="🚑",
        )

    m_cols = st.columns(7)
    m_cols[0].metric("Total Vehicles", total)
    m_cols[1].metric("Traffic Density", density_label, help=density_note)
    m_cols[2].metric("Inference (ms)", f"{elapsed_ms:.1f}")
    m_cols[3].metric("Est. FPS", f"{fps:.1f}")
    m_cols[4].metric("🚑 Ambulance", counts.get("Ambulance", 0))
    m_cols[5].metric("🚌 Bus", counts.get("Bus", 0))
    m_cols[6].metric("🚗 Car / 🚚 Truck", f"{counts.get('Car', 0)} / {counts.get('Truck', 0)}")

    if detections:
        st.dataframe(pd.DataFrame(detections), width="stretch", hide_index=True)
    else:
        st.info("No vehicles from the 4 supported classes were detected above the current confidence threshold.")


def encode_h264_if_available(raw_mp4: str, final_mp4: str) -> tuple[str, bool]:
    """Re-encode OpenCV MP4 to browser-compatible H.264 (yuv420p) using ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return raw_mp4, False

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        raw_mp4,
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        final_mp4,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if proc.returncode == 0 and Path(final_mp4).exists() and Path(final_mp4).stat().st_size > 0:
        return final_mp4, True
    return raw_mp4, False


def process_video_file(
    model: YOLO,
    video_bytes: bytes,
    suffix: str,
    conf: float,
    iou: float,
    class_ids: list[int],
    frame_stride: int,
    max_processed_frames: int,
    show_live_preview: bool,
):
    raw_in_path = None
    raw_out_path = None
    h264_out_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f_in:
            f_in.write(video_bytes)
            raw_in_path = f_in.name

        cap = cv2.VideoCapture(raw_in_path)
        if not cap.isOpened():
            raise RuntimeError("Could not open the uploaded video file.")

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or src_fps <= 0 or np.isnan(src_fps):
            src_fps = 25.0
        out_fps = max(1.0, src_fps / frame_stride)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        # Scale down large videos to stay responsive within Community Cloud CPU/RAM limits
        max_dim = 960
        if max(width, height) > max_dim:
            scale = max_dim / max(width, height)
            out_w = max(2, (int(width * scale) // 2) * 2)
            out_h = max(2, (int(height * scale) // 2) * 2)
        else:
            out_w = max(2, (width // 2) * 2)
            out_h = max(2, (height // 2) * 2)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as f_out:
            raw_out_path = f_out.name
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as f_h264:
            h264_out_path = f_h264.name

        writer = cv2.VideoWriter(
            raw_out_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            out_fps,
            (out_w, out_h),
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Could not initialize OpenCV VideoWriter.")

        progress_bar = st.progress(0, text="Processing video frames...")
        preview_slot = st.empty() if show_live_preview else None

        frame_idx = 0
        processed = 0
        total_ms = 0.0
        ambulance_frames = 0
        frame_logs = []

        est_total = (
            min(max_processed_frames, max(1, (total_frames + frame_stride - 1) // frame_stride))
            if total_frames > 0
            else max_processed_frames
        )

        try:
            while processed < max_processed_frames:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                if frame_idx % frame_stride != 0:
                    frame_idx += 1
                    continue

                if (frame_bgr.shape[1], frame_bgr.shape[0]) != (out_w, out_h):
                    frame_bgr = cv2.resize(frame_bgr, (out_w, out_h))

                start = time.perf_counter()
                results = model.predict(
                    source=frame_bgr,
                    conf=conf,
                    iou=iou,
                    imgsz=640,
                    classes=class_ids,
                    verbose=False,
                )
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                total_ms += elapsed_ms

                res = results[0]
                annotated_bgr = res.plot()
                writer.write(annotated_bgr)

                counts = Counter()
                if res.boxes is not None and len(res.boxes) > 0:
                    for cid in res.boxes.cls.int().tolist():
                        counts[str(model.names[cid])] += 1

                if counts.get("Ambulance", 0) > 0:
                    ambulance_frames += 1

                frame_logs.append(
                    {
                        "Frame": frame_idx,
                        "Time (s)": round(frame_idx / src_fps, 2),
                        "Total": sum(counts.values()),
                        "Ambulance": counts.get("Ambulance", 0),
                        "Bus": counts.get("Bus", 0),
                        "Car": counts.get("Car", 0),
                        "Truck": counts.get("Truck", 0),
                        "Inference (ms)": round(elapsed_ms, 1),
                    }
                )

                processed += 1
                frame_idx += 1

                pct = min(100, int((processed / max(1, est_total)) * 100))
                progress_bar.progress(
                    pct,
                    text=f"Processed {processed} sampled frame(s) ({elapsed_ms:.1f} ms/frame on CPU)",
                )

                if preview_slot is not None and (processed == 1 or processed % 5 == 0):
                    preview_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                    preview_slot.image(preview_rgb, caption=f"Preview — Frame {frame_idx - 1}", width="stretch")
        finally:
            cap.release()
            writer.release()

        progress_bar.progress(100, text="Encoding video for browser playback...")
        playable_path, is_h264 = encode_h264_if_available(raw_out_path, h264_out_path)
        output_bytes = Path(playable_path).read_bytes()
        progress_bar.empty()
        if preview_slot is not None:
            preview_slot.empty()

        avg_ms = (total_ms / processed) if processed > 0 else 0.0
        return {
            "bytes": output_bytes,
            "is_h264": is_h264,
            "df_log": pd.DataFrame(frame_logs),
            "avg_ms": avg_ms,
            "amb_frames": ambulance_frames,
            "processed": processed,
        }

    finally:
        for p in (raw_in_path, raw_out_path, h264_out_path):
            if p and Path(p).exists():
                try:
                    Path(p).unlink()
                except OSError:
                    pass


# -----------------------------------------------------------------------------
# Header & Model Loading
# -----------------------------------------------------------------------------
st.title("🚦 Real-Time Traffic Vehicle Detection Dashboard")
st.caption(
    "Object detection powered by **YOLO26n** (selected after comparing YOLO26n, YOLO26m, and RT-DETR-L). "
    "Deployed on Streamlit Community Cloud (CPU)."
)

if not MODEL_PATH.exists():
    st.error(
        f"Model file not found at `{MODEL_PATH}`.\n\n"
        "Copy your trained YOLO26n `best.pt` from Google Drive "
        "(`traffic_runs/YOLO26n/weights/best.pt`) into `models/best.pt` in this repository."
    )
    st.stop()

model = load_model(str(MODEL_PATH))

# -----------------------------------------------------------------------------
# Sidebar Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Detection Settings")
    conf_threshold = st.slider(
        "Confidence threshold",
        min_value=0.15,
        max_value=0.95,
        value=0.45,
        step=0.05,
        help="Higher values help suppress false detections on untrained objects.",
    )
    iou_threshold = st.slider(
        "IoU threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
        help="Overlap threshold for duplicate box suppression (if applicable).",
    )
    selected_classes = st.multiselect(
        "Classes to detect",
        options=SUPPORTED_CLASSES,
        default=SUPPORTED_CLASSES,
    )

    st.divider()
    st.subheader("Supported Vehicle Scope")
    st.info(
        "This model is trained **only** on 4 vehicle classes:\n"
        "- 🚑 **Ambulance**\n"
        "- 🚌 **Bus**\n"
        "- 🚗 **Car**\n"
        "- 🚚 **Truck**\n\n"
        "Other objects (motorcycles, bicycles, vans, pedestrians, etc.) are **out of scope** "
        "and may be ignored or misclassified as one of the 4 classes above."
    )
    st.caption(f"Loaded weights: `YOLO26n` ({MODEL_PATH.stat().st_size / (1024 * 1024):.1f} MB)")

active_class_ids = get_allowed_class_ids(model, selected_classes)
if not active_class_ids:
    st.warning("Select at least one of the 4 supported vehicle classes in the sidebar.")
    st.stop()

# -----------------------------------------------------------------------------
# Main Tabs
# -----------------------------------------------------------------------------
tab_img, tab_cam, tab_vid, tab_cmp = st.tabs(
    ["🖼️ Image Upload", "📷 Webcam", "🎞️ Video Upload", "📊 Model Comparison"]
)

# --- Tab 1: Image Upload ---
with tab_img:
    st.subheader("Detect Vehicles in an Image")
    uploaded_img = st.file_uploader(
        "Upload a traffic image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="img_uploader",
    )
    if uploaded_img is not None:
        pil_img = Image.open(uploaded_img)
        annotated_rgb, counts, detections, elapsed_ms = run_image_inference(
            model, pil_img, conf_threshold, iou_threshold, active_class_ids
        )

        col_orig, col_det = st.columns(2)
        with col_orig:
            st.image(pil_img.convert("RGB"), caption="Original Image", width="stretch")
        with col_det:
            st.image(annotated_rgb, caption="Detected Vehicles (YOLO26n)", width="stretch")

        render_detection_summary(counts, detections, elapsed_ms)

        ok, png_buf = cv2.imencode(".png", cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))
        if ok:
            st.download_button(
                "Download Annotated Image (PNG)",
                data=png_buf.tobytes(),
                file_name=f"detected_{Path(uploaded_img.name).stem}.png",
                mime="image/png",
            )

# --- Tab 2: Webcam Snapshot ---
with tab_cam:
    st.subheader("Detect Vehicles from Webcam")
    st.caption(
        "Uses browser snapshot capture (`st.camera_input`) for reliable operation on "
        "Streamlit Community Cloud's CPU-only tier. Grant camera permission when prompted."
    )
    cam_file = st.camera_input("Capture a traffic frame", key="webcam_input")
    if cam_file is not None:
        cam_img = Image.open(cam_file)
        annotated_rgb, counts, detections, elapsed_ms = run_image_inference(
            model, cam_img, conf_threshold, iou_threshold, active_class_ids
        )

        col_orig, col_det = st.columns(2)
        with col_orig:
            st.image(cam_img.convert("RGB"), caption="Captured Frame", width="stretch")
        with col_det:
            st.image(annotated_rgb, caption="Detected Vehicles (YOLO26n)", width="stretch")

        render_detection_summary(counts, detections, elapsed_ms)

# --- Tab 3: Video Upload ---
with tab_vid:
    st.subheader("Detect Vehicles in a Traffic Video")
    st.caption(
        "On CPU-only cloud hosting, short clips (5–20 s) with frame skipping process much faster. "
        "Counts reflect per-frame detections (not unique tracked vehicles)."
    )
    uploaded_vid = st.file_uploader(
        "Upload a traffic video",
        type=["mp4", "mov", "avi", "mkv", "webm"],
        key="vid_uploader",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        frame_stride = st.slider(
            "Process every Nth frame",
            min_value=1,
            max_value=10,
            value=3,
            help="Higher values run faster on CPU.",
        )
    with c2:
        max_frames = st.slider(
            "Max sampled frames",
            min_value=30,
            max_value=300,
            value=150,
            step=30,
            help="Caps runtime and memory usage on free cloud hosting.",
        )
    with c3:
        live_preview = st.checkbox("Show live preview while processing", value=True)

    if uploaded_vid is not None:
        run_key = (
            uploaded_vid.name,
            uploaded_vid.size,
            conf_threshold,
            iou_threshold,
            tuple(active_class_ids),
            frame_stride,
            max_frames,
        )
        if st.button("Run Video Detection", type="primary"):
            vid_bytes = uploaded_vid.getvalue()
            ext = Path(uploaded_vid.name).suffix or ".mp4"
            with st.spinner("Running YOLO26n inference across video frames..."):
                result = process_video_file(
                    model=model,
                    video_bytes=vid_bytes,
                    suffix=ext,
                    conf=conf_threshold,
                    iou=iou_threshold,
                    class_ids=active_class_ids,
                    frame_stride=frame_stride,
                    max_processed_frames=max_frames,
                    show_live_preview=live_preview,
                )
            st.session_state["video_result"] = result
            st.session_state["video_run_key"] = run_key
            st.session_state["video_stem"] = Path(uploaded_vid.name).stem

        # Keep video result visible across reruns (e.g., when clicking Download buttons)
        res_state = st.session_state.get("video_result")
        if res_state is not None and st.session_state.get("video_run_key") == run_key:
            processed = res_state["processed"]
            if processed == 0:
                st.warning("No frames could be read from this video.")
            else:
                df_log = res_state["df_log"]
                avg_ms = res_state["avg_ms"]
                amb_frames = res_state["amb_frames"]
                stem = st.session_state.get("video_stem", "video")

                if amb_frames > 0:
                    st.error(
                        f"Emergency vehicle alert: Ambulance detected in {amb_frames} of {processed} sampled frame(s).",
                        icon="🚑",
                    )

                if res_state["is_h264"]:
                    st.video(res_state["bytes"], format="video/mp4")
                else:
                    st.warning(
                        "`ffmpeg` was not found, so browser playback may not work. "
                        "Use the download button below to watch the annotated MP4 locally."
                    )

                v1, v2, v3, v4 = st.columns(4)
                v1.metric("Sampled Frames", processed)
                v2.metric("Avg Inference (ms)", f"{avg_ms:.1f}")
                v3.metric("Avg CPU FPS", f"{(1000.0 / avg_ms):.1f}" if avg_ms > 0 else "0.0")
                v4.metric("Peak Vehicles / Frame", int(df_log["Total"].max()))

                st.markdown("#### Frame-Level Detection Counts")
                chart_df = df_log.set_index("Time (s)")[["Ambulance", "Bus", "Car", "Truck"]]
                st.line_chart(chart_df)

                with st.expander("View Per-Frame Log Table"):
                    st.dataframe(df_log, width="stretch", hide_index=True)

                dl_col1, dl_col2 = st.columns(2)
                with dl_col1:
                    st.download_button(
                        "Download Annotated Video (MP4)",
                        data=res_state["bytes"],
                        file_name=f"detected_{stem}.mp4",
                        mime="video/mp4",
                    )
                with dl_col2:
                    st.download_button(
                        "Download Detection Log (CSV)",
                        data=df_log.to_csv(index=False).encode("utf-8"),
                        file_name=f"video_log_{stem}.csv",
                        mime="text/csv",
                    )

# --- Tab 4: Model Comparison ---
with tab_cmp:
    st.subheader("3-Model Evaluation & Selection Justification")
    st.markdown(
        "**Selected model: `YOLO26n`** — highest **mAP@50 (0.9812)** and **mAP@50-95 (0.8133)**, "
        "strongest **Car AP@50 (0.9505)**, **2.25× faster** than YOLO26m (9.46 ms vs. 21.28 ms on Colab GPU), "
        "**4.06× faster** than RT-DETR-L (38.39 ms), and only **5.2 MB** — ideal for CPU-only Streamlit Community Cloud."
    )

    if OVERALL_CSV.exists():
        st.markdown("#### Overall Test-Set Performance")
        st.dataframe(pd.read_csv(OVERALL_CSV), width="stretch", hide_index=True)
    else:
        st.info("Add `model_comparison_overall.csv` to the repository root to display overall metrics.")

    if PER_CLASS_CSV.exists():
        st.markdown("#### Per-Class AP@50 Performance")
        st.dataframe(pd.read_csv(PER_CLASS_CSV), width="stretch", hide_index=True)
    else:
        st.info("Add `model_comparison_per_class.csv` to the repository root to display per-class metrics.")

    if COMPARISON_IMG.exists():
        st.image(str(COMPARISON_IMG), caption="Model Comparison Summary Chart", width="stretch")
