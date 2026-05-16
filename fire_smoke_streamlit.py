"""
fire_smoke_streamlit.py
=======================
Real-time FireSmokeNet inference on video files — Streamlit UI.

HOW TO RUN:
    streamlit run fire_smoke_streamlit.py

REQUIREMENTS:
    pip install streamlit torch torchvision opencv-python-headless Pillow numpy

FOLDER STRUCTURE EXPECTED:
    ├── fire_smoke_streamlit.py       ← this file
    ├── outputs/
    │   └── checkpoints/
    │       └── best_model.pth        ← your trained checkpoint
    └── test_videos/
        ├── clip1.mp4
        └── ...

WRITTEN FOR: FireSmokeNet (4-block CNN, 3 classes: fire / neither / smoke)
"""

import time
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# 0 · CONFIG  (mirror your notebook globals)
# ─────────────────────────────────────────────────────────────────────────────

CKPT_PATH   = Path("outputs/checkpoints/best_model.pth")
VIDEO_DIR   = Path("test_videos")          # folder that holds your test clips
CLASS_NAMES = ["fire", "neither", "smoke"] # must match training order
NUM_CLASSES = 3
IMG_SIZE    = 224
MEAN        = [0.485, 0.456, 0.406]
STD         = [0.229, 0.224, 0.225]

# Colours per class  (BGR for OpenCV, RGB for Streamlit overlays)
CLASS_COLORS_RGB = {
    "fire":    (255,  80,  40),   # fiery orange-red
    "neither": ( 80, 200, 120),   # calm green
    "smoke":   (180, 180, 200),   # cool grey-blue
}

# Confidence threshold below which we show "uncertain"
CONF_THRESHOLD = 0.50


# ─────────────────────────────────────────────────────────────────────────────
# 1 · MODEL DEFINITION  (copy-paste from your notebook — must match exactly)
# ─────────────────────────────────────────────────────────────────────────────

class FireSmokeNet(nn.Module):
    def __init__(self, num_classes=3, dropout_conv=0.25, dropout_fc=0.5):
        super().__init__()
        self.conv1 = self._conv_block(3,   32,  dropout_conv)
        self.conv2 = self._conv_block(32,  64,  dropout_conv)
        self.conv3 = self._conv_block(64,  128, dropout_conv)
        self.conv4 = self._conv_block(128, 256, dropout_conv)
        self.gap   = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout_fc),
            nn.Linear(512, num_classes),
        )

    @staticmethod
    def _conv_block(in_ch, out_ch, dropout):
        return nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(p=dropout),
        )

    def forward(self, x):
        x = self.conv1(x); x = self.conv2(x)
        x = self.conv3(x); x = self.conv4(x)
        x = self.gap(x).flatten(1)
        return self.classifier(x)


# ─────────────────────────────────────────────────────────────────────────────
# 2 · CACHED MODEL LOADER  (Streamlit caches this across reruns)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading FireSmokeNet checkpoint…")
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = FireSmokeNet(num_classes=NUM_CLASSES).to(device)
    model.eval()

    if CKPT_PATH.exists():
        ckpt = torch.load(CKPT_PATH, map_location=device)
        # Support both raw state-dict and wrapped checkpoint
        state = ckpt.get("model_state", ckpt)
        model.load_state_dict(state)
        return model, device, str(CKPT_PATH)
    else:
        return model, device, "⚠️  No checkpoint found — random weights"


# ─────────────────────────────────────────────────────────────────────────────
# 3 · INFERENCE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


@torch.no_grad()
def predict_frame(model, device, bgr_frame: np.ndarray):
    """Run one frame through the model. Returns (class_name, confidence, all_probs)."""
    rgb   = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    pil   = Image.fromarray(rgb)
    tensor = _transform(pil).unsqueeze(0).to(device)
    logits = model(tensor)
    probs  = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    idx    = int(probs.argmax())
    return CLASS_NAMES[idx], float(probs[idx]), probs


def draw_overlay(frame: np.ndarray, label: str, confidence: float, probs: np.ndarray) -> np.ndarray:
    """Burn a semi-transparent HUD onto the frame."""
    out   = frame.copy()
    h, w  = out.shape[:2]
    color_rgb = CLASS_COLORS_RGB.get(label, (200, 200, 200))
    color_bgr = color_rgb[::-1]  # OpenCV is BGR

    # ── Top banner ──────────────────────────────────────────────────────────
    banner_h = 64
    overlay  = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (15, 15, 20), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)

    # Label
    tag = label.upper() if confidence >= CONF_THRESHOLD else "UNCERTAIN"
    cv2.putText(out, tag, (16, 44), cv2.FONT_HERSHEY_DUPLEX,
                1.4, color_bgr, 2, cv2.LINE_AA)

    # Confidence %
    conf_txt = f"{confidence*100:.1f}%"
    (tw, _), _ = cv2.getTextSize(conf_txt, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    cv2.putText(out, conf_txt, (w - tw - 16, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color_bgr, 2, cv2.LINE_AA)

    # ── Bottom mini-bar chart for all 3 class probs ──────────────────────────
    bar_region_h = 56
    bar_top      = h - bar_region_h
    overlay2     = out.copy()
    cv2.rectangle(overlay2, (0, bar_top), (w, h), (15, 15, 20), -1)
    cv2.addWeighted(overlay2, 0.72, out, 0.28, 0, out)

    bar_w    = (w - 40) // NUM_CLASSES
    bar_maxh = bar_region_h - 18

    for i, (cls, prob) in enumerate(zip(CLASS_NAMES, probs)):
        c_rgb = CLASS_COLORS_RGB[cls]
        c_bgr = c_rgb[::-1]
        bx    = 20 + i * bar_w
        filled = int(prob * bar_maxh)
        # Background track
        cv2.rectangle(out, (bx, bar_top + 6), (bx + bar_w - 8, bar_top + bar_maxh + 6),
                      (50, 50, 55), -1)
        # Filled bar
        cv2.rectangle(out,
                      (bx, bar_top + 6 + bar_maxh - filled),
                      (bx + bar_w - 8, bar_top + bar_maxh + 6),
                      c_bgr, -1)
        # Label
        cv2.putText(out, f"{cls[:3].upper()} {prob*100:.0f}%",
                    (bx, h - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, c_bgr, 1, cv2.LINE_AA)

    # ── Coloured border flash when fire/smoke detected ────────────────────────
    if label in ("fire", "smoke") and confidence >= CONF_THRESHOLD:
        thickness = 6
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), color_bgr, thickness)

    return out


# ─────────────────────────────────────────────────────────────────────────────
# 4 · STREAMLIT UI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title  = "🔥 FireSmokeNet — Live Detection",
        page_icon   = "🔥",
        layout      = "wide",
        initial_sidebar_state = "expanded",
    )

    # ── Dark theme injection ─────────────────────────────────────────────────
    st.markdown("""
    <style>
        body, .stApp { background-color: #0d0d10; color: #e8e8ec; }
        .metric-box {
            background: #1a1a22; border-radius: 10px;
            padding: 14px 18px; margin-bottom: 10px;
            border-left: 4px solid;
        }
        .fire-box   { border-color: #ff5028; }
        .smoke-box  { border-color: #b4b4c8; }
        .neither-box{ border-color: #50c878; }
        .alert-fire { background: #3a1a10; border: 2px solid #ff5028;
                      border-radius: 8px; padding: 10px; text-align:center;
                      font-size: 1.1rem; font-weight: bold; color: #ff8060; }
        .alert-smoke{ background: #22222e; border: 2px solid #b4b4c8;
                      border-radius: 8px; padding: 10px; text-align:center;
                      font-size: 1.1rem; font-weight: bold; color: #d4d4e8; }
        .stButton>button {
            background: #ff5028; color: white; border: none;
            border-radius: 6px; font-weight: bold;
        }
    </style>
    """, unsafe_allow_html=True)

    # ── Load model ───────────────────────────────────────────────────────────
    model, device, ckpt_info = load_model()

    # ─────────────────────────────────────────────────────────────────────────
    # SIDEBAR
    # ─────────────────────────────────────────────────────────────────────────
    with st.sidebar:
        st.title("🔥 FireSmokeNet")
        st.caption("Real-time fire & smoke detection")
        st.divider()

        # Model info
        device_icon = "⚡ GPU" if device.type == "cuda" else "🖥️ CPU"
        st.markdown(f"**Device:** {device_icon}")
        st.markdown(f"**Checkpoint:** `{ckpt_info}`")
        st.markdown(f"**Classes:** {', '.join(CLASS_NAMES)}")
        st.divider()

        # Video source
        st.subheader("📁 Video Source")
        source_mode = st.radio("Source", ["Local test_videos/", "Upload a file"],
                               label_visibility="collapsed")

        selected_video = None

        if source_mode == "Local test_videos/":
            video_files = sorted(VIDEO_DIR.glob("*")) if VIDEO_DIR.exists() else []
            exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
            video_files = [v for v in video_files if v.suffix.lower() in exts]
            if video_files:
                names = [v.name for v in video_files]
                choice = st.selectbox("Pick a video", names)
                selected_video = VIDEO_DIR / choice
            else:
                st.warning(f"No videos found in `{VIDEO_DIR}/`")
        else:
            uploaded = st.file_uploader("Upload video", type=["mp4","avi","mov","mkv"])
            if uploaded:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix)
                tmp.write(uploaded.read()); tmp.flush()
                selected_video = Path(tmp.name)

        st.divider()

        # Playback controls
        st.subheader("⚙️ Settings")
        conf_thresh  = st.slider("Confidence threshold", 0.3, 0.99, CONF_THRESHOLD, 0.01)
        skip_frames  = st.slider("Process every N frames", 1, 8, 2,
                                  help="Higher = faster playback, lower accuracy")
        max_fps      = st.slider("Target FPS display", 5, 60, 24)
        show_raw     = st.checkbox("Show raw frame alongside", value=False)

    # ─────────────────────────────────────────────────────────────────────────
    # MAIN PANEL
    # ─────────────────────────────────────────────────────────────────────────
    st.title("🔥 FireSmokeNet — Real-time Detection")

    if selected_video is None:
        st.info("👈 Select or upload a video in the sidebar to begin.")
        return

    st.markdown(f"**Playing:** `{selected_video.name}`")

    # Layout: video | live stats
    col_vid, col_stats = st.columns([3, 1])

    with col_stats:
        st.markdown("### Live Stats")
        stat_label    = st.empty()
        stat_conf     = st.empty()
        stat_fire     = st.empty()
        stat_smoke    = st.empty()
        stat_neither  = st.empty()
        st.divider()
        alert_box     = st.empty()
        st.divider()
        stat_fps      = st.empty()
        stat_frame    = st.empty()

    with col_vid:
        frame_display = st.empty()

    # ── Run button ──────────────────────────────────────────────────────────
    run_col, stop_col = st.columns([1, 1])
    with run_col:
        run = st.button("▶️  Start Detection", use_container_width=True)
    with stop_col:
        stop = st.button("⏹️  Stop", use_container_width=True)

    if not run:
        # Show first frame as preview
        cap = cv2.VideoCapture(str(selected_video))
        ret, frame = cap.read()
        cap.release()
        if ret:
            frame_display.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                channels="RGB", use_container_width=True)
        return

    # ─────────────────────────────────────────────────────────────────────────
    # INFERENCE LOOP
    # ─────────────────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(str(selected_video))
    if not cap.isOpened():
        st.error(f"Cannot open video: {selected_video}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx    = 0
    last_label   = "neither"
    last_conf    = 0.0
    last_probs   = np.ones(NUM_CLASSES) / NUM_CLASSES
    frame_delay  = 1.0 / max_fps

    # Keep a rolling detection log
    detection_log = []  # list of (frame, label, conf)

    stop_flag = st.session_state.get("stop_flag", False)

    try:
        while True:
            t_start = time.time()
            ret, frame = cap.read()
            if not ret:
                st.success("✅ Video finished.")
                break

            frame_idx += 1

            # Only run inference every N frames
            if frame_idx % skip_frames == 0:
                label, conf, probs = predict_frame(model, device, frame)
                last_label  = label
                last_conf   = conf
                last_probs  = probs
                if label in ("fire", "smoke") and conf >= conf_thresh:
                    detection_log.append((frame_idx, label, conf))

            # Draw HUD (uses last known prediction for skipped frames)
            annotated = draw_overlay(frame, last_label, last_conf, last_probs)

            # ── Show frame ──────────────────────────────────────────────────
            if show_raw:
                combined = np.hstack([
                    cv2.cvtColor(frame,     cv2.COLOR_BGR2RGB),
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                ])
                frame_display.image(combined, channels="RGB", use_container_width=True)
            else:
                frame_display.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                    channels="RGB", use_container_width=True)

            # ── Live stats panel ────────────────────────────────────────────
            c_rgb = CLASS_COLORS_RGB.get(last_label, (200, 200, 200))
            hex_c = "#{:02x}{:02x}{:02x}".format(*c_rgb)
            stat_label.markdown(
                f"<div class='metric-box' style='border-color:{hex_c}'>"
                f"<b>Prediction</b><br>"
                f"<span style='font-size:1.5rem;color:{hex_c}'>"
                f"{last_label.upper()}</span></div>",
                unsafe_allow_html=True
            )
            stat_conf.markdown(
                f"<div class='metric-box' style='border-color:{hex_c}'>"
                f"<b>Confidence</b><br>"
                f"<span style='font-size:1.5rem;color:{hex_c}'>"
                f"{last_conf*100:.1f}%</span></div>",
                unsafe_allow_html=True
            )
            stat_fire.markdown(
                f"🔥 **Fire** &nbsp;&nbsp; `{last_probs[0]*100:.1f}%`"
            )
            stat_smoke.markdown(
                f"💨 **Smoke** &nbsp;&nbsp; `{last_probs[2]*100:.1f}%`"
            )
            stat_neither.markdown(
                f"✅ **Neither** &nbsp;&nbsp; `{last_probs[1]*100:.1f}%`"
            )

            # Alert box
            if last_label == "fire" and last_conf >= conf_thresh:
                alert_box.markdown(
                    "<div class='alert-fire'>🚨 FIRE DETECTED</div>",
                    unsafe_allow_html=True
                )
            elif last_label == "smoke" and last_conf >= conf_thresh:
                alert_box.markdown(
                    "<div class='alert-smoke'>⚠️ SMOKE DETECTED</div>",
                    unsafe_allow_html=True
                )
            else:
                alert_box.empty()

            elapsed = time.time() - t_start
            actual_fps = 1.0 / max(elapsed, 1e-6)
            stat_fps.caption(f"⚡ {actual_fps:.1f} FPS")
            stat_frame.caption(f"Frame {frame_idx} / {total_frames}")

            # Throttle to target FPS
            sleep_time = frame_delay - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    finally:
        cap.release()

    # ── Post-run summary ─────────────────────────────────────────────────────
    st.divider()
    st.subheader("📊 Detection Summary")
    n_fire  = sum(1 for _, l, _ in detection_log if l == "fire")
    n_smoke = sum(1 for _, l, _ in detection_log if l == "smoke")

    s1, s2, s3 = st.columns(3)
    s1.metric("Total frames",    frame_idx)
    s2.metric("🔥 Fire alerts",  n_fire)
    s3.metric("💨 Smoke alerts", n_smoke)

    if detection_log:
        st.markdown("**Alert log (first 20):**")
        rows = [f"Frame {f:>5d} | {l:>7s} | {c*100:.1f}%"
                for f, l, c in detection_log[:20]]
        st.code("\n".join(rows))


if __name__ == "__main__":
    main()
