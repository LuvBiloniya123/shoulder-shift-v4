import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tempfile
import os
from pathlib import Path
from ultralytics import YOLO

st.set_page_config(page_title="SHOULDER-SHIFT v4", page_icon="🛣️", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #081226; color: #f0f6fc; }
section[data-testid="stSidebar"] { background-color: #0d1b36; border-right: 1px solid #1e3a5f; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {
    background: rgba(0, 212, 255, 0.10);
    border-left: 4px solid #00d4ff;
    padding: 0.45rem 0.75rem;
    border-radius: 6px;
    color: #ffffff;
    font-size: 1.02rem;
    margin-top: 0.85rem;
    margin-bottom: 0.65rem;
}
section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] > div {
    margin-bottom: 0.35rem;
}
.portal-banner {
    background: linear-gradient(135deg, #0b1f3a 0%, #102e54 100%);
    padding: 1.1rem 1.4rem;
    border-radius: 12px;
    border: 1px solid #1f4b7a;
    border-left: 6px solid #00d4ff;
    margin-bottom: 0.85rem;
    box-shadow: 0 6px 18px rgba(0,0,0,0.35);
}
.portal-badge {
    display: inline-block;
    background: rgba(0, 212, 255, 0.14);
    color: #38e8ff;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    border: 1px solid rgba(0, 212, 255, 0.35);
    margin-bottom: 0.35rem;
}
.portal-title { color: #ffffff; font-size: 1.6rem; font-weight: 800; margin: 0; }
.portal-sub { color: #cbd8e6; font-size: 0.88rem; margin: 0.2rem 0 0.65rem 0; }
.wf-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.5rem; }
.wf-card { background: rgba(8, 18, 38, 0.75); border: 1px solid #1f4b7a; border-radius: 8px; padding: 0.4rem 0.6rem; }
.wf-step { color: #38e8ff; font-size: 0.68rem; font-weight: 700; }
.wf-label { color: #ffffff; font-size: 0.8rem; font-weight: 600; }
div[data-testid="stMetric"] { background: #0d1b36; border: 1px solid #1e3a5f; border-radius: 10px; padding: 0.6rem 0.85rem; }
div[data-testid="stVideo"] video { max-height: 360px !important; width: auto !important; border-radius: 10px; }
</style>
<div class="portal-banner">
    <div class="portal-badge">IITM CoERS ROAD SAFETY HACKATHON | THEME 2 RESEARCH PROTOTYPE</div>
    <h1 class="portal-title">SHOULDER-SHIFT v4 - Road Safety Video Audit Portal</h1>
    <p class="portal-sub">Offline trajectory-consistent screening of candidate two-wheeler shoulder-to-carriageway transitions</p>
    <div class="wf-grid">
        <div class="wf-card"><div class="wf-step">01 - INGEST</div><div class="wf-label">Upload Road Video</div></div>
        <div class="wf-card"><div class="wf-step">02 - CALIBRATE</div><div class="wf-label">Define Edge Corridor</div></div>
        <div class="wf-card"><div class="wf-step">03 - SCREEN</div><div class="wf-label">State-Machine Audit</div></div>
        <div class="wf-card"><div class="wf-step">04 - EXPORT</div><div class="wf-label">CSV, TXT & Annotated MP4</div></div>
    </div>
</div>
""", unsafe_allow_html=True)
st.warning(
    "Research prototype only. Automatically detected events are candidate transitions requiring "
    "visual verification—not physically confirmed crash or re-entry ground truth."
)

TRACKER_CONFIG = Path(__file__).with_name("botsort_shoulder_shift.yaml")

@st.cache_resource
def load_model(model_name):
    return YOLO(model_name)

def box_foot_point(box):
    x1, y1, x2, y2 = box
    return (int((x1 + x2) / 2), int(y2))

def box_center(box):
    x1, y1, x2, y2 = box
    return (int((x1 + x2) / 2), int((y1 + y2) / 2))

def update_transition_state(state, region, edge_dist, frame_index, id_bridge_frames=10, min_shoulder_frames=5, min_carriageway_frames=3, min_lateral_shift_px=8, max_on_edge_frames=8):
    if frame_index - state.get("last_frame", frame_index) > max(2, id_bridge_frames):
        state["shoulder_frames"] = 0
        state["on_edge_frames"] = 0
        state["carriageway_frames"] = 0
        state["shoulder_start_edge_dist"] = None
    state["last_frame"] = frame_index
    if region == "uncertain" or edge_dist is None:
        state["shoulder_frames"] = 0
        state["on_edge_frames"] = 0
        state["carriageway_frames"] = 0
        state["shoulder_start_edge_dist"] = None
        return False, 0.0
    if region == "shoulder":
        if state.get("carriageway_frames", 0) > 0 or state.get("on_edge_frames", 0) > 0:
            state["shoulder_frames"] = 0
            state["on_edge_frames"] = 0
            state["carriageway_frames"] = 0
            state["shoulder_start_edge_dist"] = None
        if state.get("shoulder_frames", 0) == 0:
            state["shoulder_start_edge_dist"] = edge_dist
        state["shoulder_frames"] = state.get("shoulder_frames", 0) + 1
        return False, 0.0
    if region == "on_edge":
        if state.get("shoulder_frames", 0) >= min_shoulder_frames and state.get("carriageway_frames", 0) == 0:
            state["on_edge_frames"] = state.get("on_edge_frames", 0) + 1
            if state["on_edge_frames"] > max_on_edge_frames:
                state["shoulder_frames"] = 0
                state["on_edge_frames"] = 0
                state["shoulder_start_edge_dist"] = None
        else:
            state["shoulder_frames"] = 0
            state["on_edge_frames"] = 0
            state["carriageway_frames"] = 0
            state["shoulder_start_edge_dist"] = None
        return False, 0.0
    if region == "carriageway":
        if state.get("shoulder_frames", 0) >= min_shoulder_frames:
            state["carriageway_frames"] = state.get("carriageway_frames", 0) + 1
            start_dist = state.get("shoulder_start_edge_dist")
            shift = (edge_dist - start_dist) if start_dist is not None else 0.0
            if not state.get("logged", False) and state["carriageway_frames"] >= min_carriageway_frames and shift >= min_lateral_shift_px:
                return True, float(shift)
        else:
            state["shoulder_frames"] = 0
            state["on_edge_frames"] = 0
            state["carriageway_frames"] = 0
            state["shoulder_start_edge_dist"] = None
        return False, 0.0
    state["shoulder_frames"] = 0
    state["on_edge_frames"] = 0
    state["carriageway_frames"] = 0
    state["shoulder_start_edge_dist"] = None
    return False, 0.0

class RoadEdgeTracker:
    """Per-analysis stateful road-edge tracker supporting quadratic curves and uncertainty expiry."""

    def __init__(self, max_hold_frames=18, alpha=0.22):
        self.max_hold_frames = max_hold_frames
        self.alpha = alpha
        self.coeffs = None  # (a, b, c) for x(y) = a*y^2 + b*y + c
        self.hold_count = 0
        self.confidence = 0.0
        self.mode = "uncertain"

    def eval_x(self, y):
        if self.coeffs is None:
            return None
        a, b, c = self.coeffs
        return float(a * (y ** 2) + b * y + c)

    def signed_edge_distance(self, point):
        x, y = point
        if self.coeffs is None or self.mode == "uncertain":
            return None
        edge_x = self.eval_x(y)
        return float(x - edge_x)

    def set_manual_line(self, x_top, y_top, x_bottom, y_bottom):
        """Set a straight, operator-calibrated road edge x(y)."""
        dy = float(y_bottom - y_top)
        if abs(dy) < 1.0:
            raise ValueError("Manual edge points must have different y-coordinates.")
        b = float(x_bottom - x_top) / dy
        c = float(x_top) - b * float(y_top)
        self.coeffs = (0.0, b, c)
        self.hold_count = 0
        self.confidence = 0.0  # Not a measured model confidence.
        self.mode = "manual_calibration"

    def update(self, frame, sx1, sx2, edge_ty, edge_by):
        h, w = frame.shape[:2]
        sx1 = max(0, min(w - 2, int(sx1)))
        sx2 = max(sx1 + 2, min(w, int(sx2)))
        ty = max(0, min(h - 10, int(edge_ty)))
        by = max(ty + 10, min(h, int(edge_by)))

        roi = frame[ty:by, sx1:sx2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 35, 110)

        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=15, minLineLength=18, maxLineGap=12)

        pts_x, pts_y = [], []
        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                dy = y2 - y1
                dx = x2 - x1
                if abs(dy) < 10:
                    continue
                m_seg = dx / float(dy)
                # Accept either road-edge orientation: negative or positive dx/dy.
                if 0.20 < abs(m_seg) < 2.35:
                    pts_x.extend([x1 + sx1, x2 + sx1])
                    pts_y.extend([y1 + ty, y2 + ty])

        if len(pts_y) >= 8:
            pts_y_arr = np.array(pts_y, dtype=np.float64)
            pts_x_arr = np.array(pts_x, dtype=np.float64)
            y_span = float(pts_y_arr.max() - pts_y_arr.min())

            if y_span >= 45.0 and len(np.unique(pts_y_arr)) >= 4:
                a_new, b_new, c_new = np.polyfit(pts_y_arr, pts_x_arr, 2)
            else:
                b_new, c_new = np.polyfit(pts_y_arr, pts_x_arr, 1)
                a_new = 0.0

            predicted_x = a_new * (pts_y_arr ** 2) + b_new * pts_y_arr + c_new
            residuals = np.abs(pts_x_arr - predicted_x)
            median_error = float(np.median(residuals))
            inlier_ratio = float(np.mean(residuals <= 12.0))
            mid_y = 0.5 * (ty + by)
            slope_mid = 2.0 * a_new * mid_y + b_new
            x_top_new = a_new * (ty ** 2) + b_new * ty + c_new
            x_bot_new = a_new * (by ** 2) + b_new * by + c_new

            valid_fit = (
                abs(a_new) < 0.0025
                and 0.20 < abs(slope_mid) < 2.35
                and (sx1 - 20) <= x_top_new <= (sx2 + 20)
                and (sx1 - 180) <= x_bot_new <= (sx2 + 20)
                and median_error <= 12.0
                and inlier_ratio >= 0.55
                and y_span >= 25.0
            )
            if valid_fit:
                fit_quality = (
                    0.45 * inlier_ratio
                    + 0.35 * max(0.0, 1.0 - median_error / 12.0)
                    + 0.20 * min(1.0, len(pts_y) / 32.0)
                )
                if self.coeffs is not None:
                    prev_mid_x = self.eval_x(mid_y)
                    new_mid_x = a_new * (mid_y ** 2) + b_new * mid_y + c_new
                    if abs(new_mid_x - prev_mid_x) <= 20.0:
                        pa, pb, pc = self.coeffs
                        self.coeffs = (
                            self.alpha * a_new + (1.0 - self.alpha) * pa,
                            self.alpha * b_new + (1.0 - self.alpha) * pb,
                            self.alpha * c_new + (1.0 - self.alpha) * pc,
                        )
                        self.hold_count = 0
                        self.confidence = float(fit_quality)
                        self.mode = "curved_fit" if abs(self.coeffs[0]) > 1e-6 else "linear_fit"
                        return
                else:
                    self.coeffs = (float(a_new), float(b_new), float(c_new))
                    self.hold_count = 0
                    self.confidence = float(fit_quality)
                    self.mode = "curved_fit" if abs(a_new) > 1e-6 else "linear_fit"
                    return

        if self.coeffs is not None and self.hold_count < self.max_hold_frames:
            self.hold_count += 1
            self.confidence = max(0.1, self.confidence * 0.92)
            self.mode = "held_prev"
            return

        self.coeffs = None
        self.confidence = 0.0
        self.mode = "uncertain"

    def classify_point(self, point, left_bound, right_bound, top_y, bottom_y, margin_px=6):
        x, y = point
        if not (top_y <= y <= bottom_y and left_bound <= x <= right_bound):
            return "outside"
        if self.mode == "uncertain" or self.coeffs is None:
            return "uncertain"
        edge_x = self.eval_x(y)
        if x < edge_x - margin_px:
            return "shoulder"
        elif x > edge_x + margin_px:
            return "carriageway"
        return "on_edge"


uploaded = st.file_uploader("Upload a road video (MP4, AVI, MOV)", type=["mp4", "avi", "mov", "mkv"])
video_url = st.text_input("Or paste direct MP4 / Google Drive link (for large 0.5–2 GB files without RAM crash)")


with st.sidebar:
    st.header("Analysis settings")
    model_name = st.selectbox("YOLO model", ["yolo11n.pt", "yolo11s.pt", "yolov8n.pt"], index=0)
    confidence = st.slider("Detection confidence", 0.10, 0.90, 0.15, 0.05)
    proximity_px = st.slider("Nearby-vehicle screening distance (pixels)", 30, 300, 120, 10)
    frame_skip = st.slider("Process every Nth frame", 1, 5, 1)

    st.divider()
    st.subheader("v4 Edge & Trajectory Settings")
    edge_mode_choice = st.radio(
        "Road-edge calibration",
        ["Automatic detection", "Manual calibration (fixed camera only)"],
        index=0
    )
    max_hold_frames = st.slider("Max edge-hold expiry (frames)", 5, 45, 18)
    min_shoulder_frames = st.slider("Min consecutive frames in shoulder", 3, 25, 5)
    min_carriageway_frames = st.slider("Min consecutive frames in carriageway", 2, 15, 3)
    min_lateral_shift_px = st.slider("Min rightward crossing shift (px)", 0, 50, 8)
    id_bridge_frames = st.slider("Direction-checked ID bridge (frames)", 0, 20, 10)
    allow_uncertain_logging = st.checkbox("Allow low-confidence held-edge candidates (Needs review)", value=False)
    st.caption("Per-analysis quadratic edge state + contiguous trajectory validation.")

            if uploaded or video_url.strip():
                import shutil, urllib.request, re
                suffix = os.path.splitext(uploaded.name)[1] if uploaded else ".mp4"
                if not suffix:
                    suffix = ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                    if uploaded:
                        uploaded.seek(0)
                        shutil.copyfileobj(uploaded, f)
                    else:
                        url = video_url.strip()
                        m = re.search(r"/d/([a-zA-Z0-9_-]+)", url) or re.search(r"id=([a-zA-Z0-9_-]+)", url)
                        if "google.com" in url and m:
                            url = f"https://google.com{m.group(1)}&export=download&confirm=t"
                        with urllib.request.urlopen(url) as resp:
                            shutil.copyfileobj(resp, f)
                    video_path = f.name
    
            cap = cv2.VideoCapture(video_path)
            ok, first_frame = cap.read()
            if not ok:
                st.error("Could not read this video. Try a different MP4/AVI file.")
                cap.release()
                os.unlink(video_path)
                st.stop()
        
            height, width = first_frame.shape[:2]
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
        
            st.subheader("1. Define road corridor & edge-line search zone")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Outer road corridor & vertical bounds**")
                road_left_pct = st.slider("Shoulder outer left (%)", 0, 90, 0)
                road_right_pct = st.slider("Carriageway outer right (%)", 10, 100, 100)
                roi_top_pct = st.slider("ROI top boundary (%)", 0, 90, 5)
                roi_bottom_pct = st.slider("ROI bottom boundary (%)", 10, 100, 100)
            with col2:
                st.markdown("**White edge-line search band (user-controlled)**")
                edge_search_left_pct = st.slider("Edge search left (%)", 0, 95, 0)
                edge_search_right_pct = st.slider("Edge search right (%)", 5, 100, 38)
                edge_search_top_pct = st.slider("Edge search top (%)", 0, 90, 12)
                edge_search_bottom_pct = st.slider("Edge search bottom (%)", 5, 100, 42)
        
            road_left = int(width * road_left_pct / 100)
            road_right = int(width * road_right_pct / 100)
            top_y = int(height * roi_top_pct / 100)
            bottom_y = int(height * roi_bottom_pct / 100)
            search_x1 = int(width * edge_search_left_pct / 100)
            search_x2 = int(width * edge_search_right_pct / 100)
            edge_ty = int(height * edge_search_top_pct / 100)
            edge_by = int(height * edge_search_bottom_pct / 100)
        
            manual_x_top_pct = 35
            manual_x_bottom_pct = 15
            if edge_mode_choice.startswith("Manual"):
                st.markdown("**Manual road-edge line (set both points on the visible road edge)**")
                st.caption(
                    "Use only for a stationary/fixed camera and a road edge that stays in the same image position. "
                    "This is a straight line, not a curved-edge calibration."
                )
                mc1, mc2 = st.columns(2)
                with mc1:
                    manual_x_top_pct = st.slider("Manual edge X at search-band top (%)", 0, 100, 35)
                with mc2:
                    manual_x_bottom_pct = st.slider("Manual edge X at search-band bottom (%)", 0, 100, 15)
        
            preview_tracker = RoadEdgeTracker(max_hold_frames=max_hold_frames)
            if edge_mode_choice.startswith("Manual"):
                preview_tracker.set_manual_line(
                    int(width * manual_x_top_pct / 100), edge_ty,
                    int(width * manual_x_bottom_pct / 100), edge_by
                )
            else:
                preview_tracker.update(first_frame, search_x1, search_x2, edge_ty, edge_by)
        
            preview = first_frame.copy()
            cv2.rectangle(preview, (search_x1, edge_ty), (search_x2, edge_by), (200, 200, 200), 1)
            cv2.rectangle(preview, (road_left, top_y), (road_right, bottom_y), (0, 220, 0), 2)
        
            if preview_tracker.coeffs is not None:
                ys_draw = np.linspace(top_y, bottom_y, 30)
                pts = []
                for yv in ys_draw:
                    xv = int(np.clip(preview_tracker.eval_x(yv), road_left, road_right))
                    pts.append([xv, int(yv)])
                cv2.polylines(preview, [np.array(pts, dtype=np.int32)], False, (255, 180, 0), 3)
                edge_label = (
                    "EDGE: MANUAL CALIBRATION (operator-set)"
                    if preview_tracker.mode == "manual_calibration"
                    else f"EDGE ({preview_tracker.mode}, model_conf={preview_tracker.confidence:.2f})"
                )
                cv2.putText(preview, edge_label,
                            (max(8, pts[0][0] + 8), max(28, top_y + 28)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 180, 0), 2)
            else:
                        cv2.putText(preview, "EDGE UNCERTAIN (adjust search band if white line is visible)",
                            (road_left + 12, max(28, top_y + 28)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 140, 255), 2)
        
            _, col_left, _, col_right, _ = st.columns([0.14, 0.55, 0.08, 1.45, 0.14])
            with col_left:
                st.image(
                    cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
                    caption=f"First frame preview — {width}×{height} | Edge status: {preview_tracker.mode}",
                    use_container_width=True
                )
        
                run_btn = st.button("Run SHOULDER-SHIFT v4 analysis", type="primary")
            with col_right:
                top_right_slot = st.empty()
                top_right_slot.info('Live widescreen processing view will appear right here when you click Run.')
            if run_btn:
                if not TRACKER_CONFIG.exists():
                    st.error("BoT-SORT configuration file is missing. Keep botsort_shoulder_shift.yaml beside app_v4.py.")
                    st.stop()
        
                model = load_model(model_name)
                cap = cv2.VideoCapture(video_path)
                out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(out_path, fourcc, max(1.0, fps / max(1, frame_skip)), (width, height))
        
                edge_tracker = RoadEdgeTracker(max_hold_frames=max_hold_frames)
                track_states = {}
                events = []
                audit_rows = []
                frame_index = 0
                processed = 0
        
                progress = st.progress(0)
                status = st.empty()
                video_display = top_right_slot
        
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frame_index += 1
                    if (frame_index - 1) % frame_skip != 0:
                        continue
                    if frame_index % 200 == 0:
                        import gc
                        gc.collect()
                        
                    if edge_mode_choice.startswith("Manual"):
                        edge_tracker.set_manual_line(
                            int(width * manual_x_top_pct / 100), edge_ty,
                            int(width * manual_x_bottom_pct / 100), edge_by
                        )
                    else:
                        edge_tracker.update(frame, search_x1, search_x2, edge_ty, edge_by)
        
                    if edge_tracker.coeffs is not None:
                        edge_ys = np.linspace(top_y, bottom_y, 30)
                        edge_pts = np.array([
                            [int(np.clip(edge_tracker.eval_x(yv), road_left, road_right)), int(yv)]
                            for yv in edge_ys
                        ], dtype=np.int32)
                        edge_color = (255, 180, 0) if edge_tracker.mode == "manual_calibration" else (0, 220, 255)
                        cv2.polylines(frame, [edge_pts], False, edge_color, 2)
                        edge_text = "EDGE: MANUAL (operator-set)" if edge_tracker.mode == "manual_calibration" else f"EDGE: {edge_tracker.mode}"
                        cv2.putText(frame, edge_text, (road_left + 10, max(22, top_y + 22)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, edge_color, 2)
        
                    result = model.track(
                        frame,
                        persist=True,
                        tracker=str(TRACKER_CONFIG),
                        conf=confidence,
                        classes=[2, 3, 5, 7],
                        verbose=False
                    )[0]
        
                    detections = []
                    if result.boxes is not None and result.boxes.id is not None:
                        boxes = result.boxes.xyxy.cpu().numpy()
                        ids = result.boxes.id.cpu().numpy().astype(int)
                        classes = result.boxes.cls.cpu().numpy().astype(int)
                        confs = result.boxes.conf.cpu().numpy()
                        for box, tid, cls, conf in zip(boxes, ids, classes, confs):
                            detections.append({
                                "id": int(tid),
                                "cls": int(cls),
                                "box": box.astype(int),
                                "center": box_center(box),
                                "foot": box_foot_point(box),
                                "conf": float(conf)
                            })
        
                    motorcycle_seen_this_frame = False
                    for det in detections:
                        if det["cls"] != 3:
                            continue
                        motorcycle_seen_this_frame = True
                        tid = det["id"]
                        foot = det["foot"]
                        region = edge_tracker.classify_point(foot, road_left, road_right, top_y, bottom_y)
                        audit_rows.append({
                            "frame": frame_index,
                            "time_seconds": round(frame_index / fps, 3),
                            "track_id": tid,
                            "object_class": "motorcycle",
                            "detection_confidence": round(float(det["conf"]), 3),
                            "foot_x_px": int(foot[0]),
                            "foot_y_px": int(foot[1]),
                            "region": region,
                            "edge_mode": edge_tracker.mode,
                            "edge_model_confidence": (
                                None if edge_tracker.mode == "manual_calibration"
                                else round(float(edge_tracker.confidence), 3)
                            ),
                            "edge_distance_px": (
                                round(float(edge_tracker.signed_edge_distance(foot)), 2)
                                if edge_tracker.signed_edge_distance(foot) is not None else None
                            )
                        })
        
                                        # Conservative ID bridging for brief detection dropouts
                        if tid not in track_states and id_bridge_frames > 0:
                            possible_matches = []
                            for old_id, st_data in track_states.items():
                                if st_data["logged"]:
                                    continue
                                gap = frame_index - st_data["last_frame"]
                                if not (0 < gap <= id_bridge_frames):
                                    continue
                                if st_data["shoulder_frames"] < min_shoulder_frames:
                                    continue
                                old_pt = st_data.get("last_pt")
                                if old_pt is None:
                                    continue
                                dx = foot[0] - old_pt[0]
                                dy = foot[1] - old_pt[1]
                                dist = float(np.hypot(dx, dy))
                                # Conservative motion and distance checks
                                if dist <= 35.0 and dx >= -5.0:
                                    possible_matches.append((dist, old_id))
        
                            # Bridge only when there is one unambiguous match (15px ambiguity margin)
                            possible_matches.sort(key=lambda item: item[0])
                            if len(possible_matches) == 1 or (
                                len(possible_matches) > 1
                                and (possible_matches[1][0] - possible_matches[0][0]) >= 15.0
                            ):
                                best_prev = possible_matches[0][1]
                                track_states[tid] = dict(track_states[best_prev])
                                track_states[best_prev]["logged"] = True
        
                        if tid not in track_states:
                            track_states[tid] = {"shoulder_frames": 0, "on_edge_frames": 0, "carriageway_frames": 0, "shoulder_start_edge_dist": None, "logged": False, "last_frame": frame_index, "last_pt": foot}
                        state = track_states[tid]
                        state["last_pt"] = foot
                        edge_dist = edge_tracker.signed_edge_distance(foot)
                        triggered, edge_relative_shift = update_transition_state(
                            state, region, edge_dist, frame_index,
                            id_bridge_frames=id_bridge_frames,
                            min_shoulder_frames=min_shoulder_frames,
                            min_carriageway_frames=min_carriageway_frames,
                            min_lateral_shift_px=min_lateral_shift_px,
                            max_on_edge_frames=8
                        )
                        if triggered:
                            is_uncertain = (edge_tracker.mode == "uncertain" or (edge_tracker.mode != "manual_calibration" and edge_tracker.confidence < 0.35))
                            if not is_uncertain or allow_uncertain_logging:
                                state["logged"] = True
                                nearby = [float(np.linalg.norm(np.array(det["center"]) - np.array(other["center"]))) for other in detections if other["id"] != tid and other["cls"] in (2, 5, 7) and float(np.linalg.norm(np.array(det["center"]) - np.array(other["center"]))) <= proximity_px]
                                min_dist = min(nearby) if nearby else None
                                val_status = "Needs review (uncertain edge)" if is_uncertain else ("Candidate (review proximity)" if nearby else "Candidate re-entry")
                                events.append({"frame": frame_index, "time_seconds": round(frame_index / fps, 2), "track_id": tid, "consecutive_shoulder_frames": state["shoulder_frames"], "lateral_shift_px": round(float(edge_relative_shift), 1), "edge_mode": edge_tracker.mode, "edge_confidence": None if edge_tracker.mode == "manual_calibration" else round(edge_tracker.confidence, 2), "nearby_vehicle_count": len(nearby), "nearest_vehicle_distance_px": round(min_dist, 1) if min_dist is not None else None, "validation_status": val_status})
        
                    if not motorcycle_seen_this_frame:
                        audit_rows.append({
                            "frame": frame_index,
                            "time_seconds": round(frame_index / fps, 3),
                            "track_id": None,
                            "object_class": "no_motorcycle_detection",
                            "detection_confidence": None,
                            "foot_x_px": None,
                            "foot_y_px": None,
                            "region": "no_motorcycle_detection",
                            "edge_mode": edge_tracker.mode,
                            "edge_model_confidence": (
                                None if edge_tracker.mode == "manual_calibration"
                                else round(float(edge_tracker.confidence), 3)
                            ),
                            "edge_distance_px": None
                        })
        
                    if edge_tracker.coeffs is None:
                        cv2.putText(frame, "EDGE: UNCERTAIN", (road_left + 10, max(22, top_y + 22)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)
        
                    for det in detections:
                        x1, y1, x2, y2 = det["box"]
                        label = "motorcycle" if det["cls"] == 3 else "vehicle"
                        color = (0, 255, 255) if det["cls"] == 3 else (180, 180, 255)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        if det["cls"] == 3:
                            cv2.circle(frame, det["foot"], 4, (0, 0, 255), -1)
                        cv2.putText(frame, f"{label} ID {det['id']}", (x1, max(18, y1 - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
                    writer.write(frame)
                    processed += 1
                    if total_frames:
                        progress.progress(min(1.0, frame_index / total_frames))
                    if processed % 15 == 0:
                        status.write(f"Processed frame {frame_index} of approximately {total_frames or 'unknown'}")
                        small = cv2.resize(frame, (min(960, width), int(height * min(960, width) / width)))
                        video_display.image(cv2.cvtColor(cv2.resize(frame, (580, 580)), cv2.COLOR_BGR2RGB), caption=f'Live Processing Frame {frame_index}', width=580)
        
                cap.release()
                writer.release()
                progress.progress(1.0)
                status.success(f"Analysis complete. Processed {processed} frames; identified {len(events)} candidate re-entry events.")
        
                df = pd.DataFrame(events, columns=[
                    "frame", "time_seconds", "track_id", "consecutive_shoulder_frames",
                    "lateral_shift_px", "edge_mode", "edge_confidence",
                    "nearby_vehicle_count", "nearest_vehicle_distance_px", "validation_status"
                ])
                st.subheader("2. Results")
                m1, m2, m3 = st.columns(3)
                m1.metric("Frames processed", processed)
                m2.metric("Candidate re-entry events", len(df))
                review_count = int(df["validation_status"].str.lower().str.contains("review", na=False).sum()) if len(df) else 0
                m3.metric("Events flagged for review", review_count)
        
                if len(df):
                    st.dataframe(df, width=320)
                else:
                    st.info("No candidate re-entry events met the configured trajectory and edge-confidence thresholds. This does not prove that no unsafe transition occurred.")
        
                audit_df = pd.DataFrame(audit_rows, columns=[
                    "frame", "time_seconds", "track_id", "object_class",
                    "detection_confidence", "foot_x_px", "foot_y_px", "region",
                    "edge_mode", "edge_model_confidence", "edge_distance_px"
                ])
        
                report_lines = [
                    "SHOULDER-SHIFT — ROAD-SAFETY SCREENING ACTION REPORT",
                    "=" * 58,
                    f"Input video: {uploaded.name}",
                    f"Frames processed: {processed}",
                    f"Frame sampling: every {frame_skip} frame(s)",
                    f"FPS used for timestamps: {fps:.3f}",
                    f"Road-edge mode: {'Manual operator calibration' if edge_mode_choice.startswith('Manual') else 'Automatic detection'}",
                    f"Candidate events: {len(df)}",
                    f"Events flagged for review: {review_count}",
                    "",
                    "INTERPRETATION",
                    "This is an offline video-screening prototype. Candidate events are not confirmed",
                    "unsafe manoeuvres, crashes, or ground-truth re-entry events. Pixel distances are",
                    "image-space measurements, not metres, speed, TTC, or collision probability.",
                    "A zero-event result does not establish that the road segment is safe.",
                    "",
                    "RECOMMENDED HUMAN INSPECTION",
                    "1. Review each candidate timestamp against the original video.",
                    "2. Confirm the road edge and motorcycle path manually before accepting an event.",
                    "3. Inspect shoulder continuity, edge-line visibility, surface condition and usable width.",
                    "4. Inspect roadside access points, junctions, bus stops, markets and pedestrian activity.",
                    "5. Check sight distance, lighting, signs and any obstruction near the shoulder.",
                    "6. Treat nearby-vehicle pixel distances as screening cues only, not physical risk measures.",
                    "",
                    "CANDIDATE EVENT DETAILS"
                ]
                if len(df):
                    for _, event in df.iterrows():
                        report_lines.append(
                            f"- {event['time_seconds']} s | frame {event['frame']} | track {event['track_id']} | "
                            f"status: {event['validation_status']} | nearby vehicles: {event['nearby_vehicle_count']} | "
                            f"edge mode: {event['edge_mode']}"
                        )
                else:
                    report_lines.append("- No candidate events were logged in this processed clip.")
                report_lines.extend([
                    "",
                    "LIMITATIONS",
                    "- No independently annotated ground-truth labels were supplied to this run.",
                    "- False-negative rate, recall and real-world crash-risk performance are not established.",
                    "- Road-safety actions must be decided by qualified human reviewers after site inspection."
                ])
        
                # Persist generated outputs across Streamlit reruns (e.g. download clicks).
                st.session_state["shoulder_shift_outputs"] = {
                    "candidate_csv": df.to_csv(index=False).encode("utf-8"),
                    "audit_csv": audit_df.to_csv(index=False).encode("utf-8"),
                    "action_report": "\n".join(report_lines).encode("utf-8"),
                    "annotated_mp4": Path(out_path).read_bytes(),
                    "input_name": uploaded.name,
                    "processed_frames": processed,
                    "candidate_count": len(df),
                }
        
                try:
                    os.unlink(out_path)
                except OSError:
                    pass
        
            # Keep download controls visible after Streamlit reruns caused by download clicks.
            saved_outputs = st.session_state.get("shoulder_shift_outputs")
            if saved_outputs:
                st.subheader("3. Downloadable audit records")
                st.caption(
                    "These outputs remain available across Streamlit reruns until a new analysis replaces them."
                )
                st.download_button(
                    "Download candidate event report (CSV)",
                    data=saved_outputs["candidate_csv"],
                    file_name="shoulder_shift_v4_candidates.csv",
                    mime="text/csv",
                    key="download_candidate_csv",
                )
                st.download_button(
                    "Download frame-wise audit log (CSV)",
                    data=saved_outputs["audit_csv"],
                    file_name="shoulder_shift_v4_frame_audit.csv",
                    mime="text/csv",
                    key="download_frame_audit_csv",
                )
                st.download_button(
                    "Download Road-Safety Action Report (TXT)",
                    data=saved_outputs["action_report"],
                    file_name="shoulder_shift_road_safety_action_report.txt",
                    mime="text/plain",
                    key="download_action_report_txt",
                )
                st.download_button(
                    "Download annotated video (MP4)",
                    data=saved_outputs["annotated_mp4"],
                    file_name="shoulder_shift_v4_annotated.mp4",
                    mime="video/mp4",
                    key="download_annotated_mp4",
                )
        
            try:
                os.unlink(video_path)
            except OSError:
                pass
        
        
    else:
        st.info("Upload a video to begin. SHOULDER-SHIFT v4 tracks curved road-edge markings with confidence expiry and logs candidate re-entry trajectories.")



