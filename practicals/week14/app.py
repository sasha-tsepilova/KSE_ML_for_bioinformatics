import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
DEFAULT_PARAMS = {"eval_conf": 0.25, "eval_iou": 0.50, "imgsz": 896, "max_det": 1500}


def locate_project_root() -> Path:
    current = Path.cwd().resolve()
    for base in (current, *current.parents):
        for cand in (base, base / "week7", base / "practicals" / "week7"):
            if (cand / "runs").is_dir() or (cand / "artifacts").is_dir():
                return cand
    return current


def discover_models(root: Path) -> list[Path]:
    patterns = [
        "artifacts/**/colony_best.pt",
        "artifacts/**/colony_best.onnx",
        "runs/**/weights/best.pt",
        "runs/**/weights/last.pt",
    ]
    found, seen = [], set()
    for pat in patterns:
        for p in sorted(root.glob(pat)):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(p)
    return found


def discover_sample_images(root: Path) -> list[Path]:
    test_dir = root / "detection" / "prepared_datasets" / "all_colonies" / "images" / "test"
    if not test_dir.is_dir():
        return []
    return sorted(p for p in test_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def load_saved_defaults(model_path: Path) -> dict:
    cfg_path = model_path.parent / "inference_config.json"
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            return {
                "eval_conf": float(data.get("eval_conf", data.get("best_conf", 0.25))),
                "eval_iou": float(data.get("eval_iou", 0.50)),
                "imgsz": int(data.get("imgsz", 896)),
                "max_det": int(data.get("max_det", 1500)),
            }
        except Exception:
            pass
    return DEFAULT_PARAMS.copy()


@st.cache_resource(show_spinner="Loading YOLO model...")
def load_model(weights_path: str) -> YOLO:
    return YOLO(weights_path)


def resolve_device(choice: str, weights_path: Path) -> str:
    if choice != "auto":
        return choice
    if weights_path.suffix.lower() == ".onnx":
        return "cpu"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def run_inference(
    model: YOLO,
    img_rgb: np.ndarray,
    conf: float,
    iou: float,
    imgsz: int,
    max_det: int,
    device: str,
) -> tuple[pd.DataFrame, float]:
    t0 = time.perf_counter()
    res = model.predict(
        source=img_rgb,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        max_det=max_det,
        device=device,
        verbose=False,
    )[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if res.boxes is None or len(res.boxes) == 0:
        cols = ["colony_id", "x1", "y1", "x2", "y2", "cx", "cy", "width_px", "height_px", "confidence"]
        return pd.DataFrame(columns=cols), elapsed_ms

    xyxy = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    order = np.argsort(-confs)
    xyxy, confs = xyxy[order], confs[order]

    df = pd.DataFrame(
        {
            "colony_id": np.arange(1, len(confs) + 1),
            "x1": xyxy[:, 0],
            "y1": xyxy[:, 1],
            "x2": xyxy[:, 2],
            "y2": xyxy[:, 3],
            "cx": (xyxy[:, 0] + xyxy[:, 2]) / 2.0,
            "cy": (xyxy[:, 1] + xyxy[:, 3]) / 2.0,
            "width_px": xyxy[:, 2] - xyxy[:, 0],
            "height_px": xyxy[:, 3] - xyxy[:, 1],
            "confidence": confs,
        }
    )
    return df, elapsed_ms


def build_zoomable_figure(
    img_rgb: np.ndarray,
    det_df: pd.DataFrame,
    overlay_mode: str,
    box_color: str,
    line_width: int,
    uirevision_key: str,
) -> go.Figure:
    fig = px.imshow(img_rgb, binary_string=True)

    if not det_df.empty and overlay_mode != "Raw image (hide overlay)":
        # Single vectorized trace renders 1,500+ crisp boxes at 60 FPS even at high zoom
        if overlay_mode in {"Boxes + Centers", "Boxes only"}:
            x1, y1 = det_df["x1"].to_numpy(), det_df["y1"].to_numpy()
            x2, y2 = det_df["x2"].to_numpy(), det_df["y2"].to_numpy()
            n = len(det_df)
            bx, by = np.empty(n * 6, dtype=object), np.empty(n * 6, dtype=object)
            bx[0::6], bx[1::6], bx[2::6], bx[3::6], bx[4::6], bx[5::6] = x1, x2, x2, x1, x1, None
            by[0::6], by[1::6], by[2::6], by[3::6], by[4::6], by[5::6] = y1, y1, y2, y2, y1, None

            fig.add_trace(
                go.Scatter(
                    x=bx.tolist(),
                    y=by.tolist(),
                    mode="lines",
                    line=dict(color=box_color, width=line_width),
                    hoverinfo="skip",
                    showlegend=False,
                    name="Boxes",
                )
            )

        show_dots = overlay_mode in {"Boxes + Centers", "Centers only"}
        fig.add_trace(
            go.Scatter(
                x=det_df["cx"],
                y=det_df["cy"],
                mode="markers",
                marker=dict(
                    color=box_color,
                    size=5 if show_dots else 8,
                    opacity=0.9 if show_dots else 0.0,
                    line=dict(color="black", width=0.5) if show_dots else dict(width=0),
                ),
                customdata=det_df[["colony_id", "confidence", "width_px", "height_px"]].to_numpy(),
                hovertemplate=(
                    "<b>Colony #%{customdata[0]}</b><br>"
                    "Confidence: %{customdata[1]:.2f}<br>"
                    "Size: %{customdata[2]:.0f} × %{customdata[3]:.0f} px"
                    "<extra></extra>"
                ),
                showlegend=False,
                name="Colonies",
            )
        )

    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        height=720,
        dragmode="zoom",
        uirevision=uirevision_key,  # Keeps current zoom region when sliders change
    )
    return fig


def render_annotated_png(
    img_pil: Image.Image,
    det_df: pd.DataFrame,
    overlay_mode: str,
    box_color: str,
    line_width: int,
) -> bytes:
    out = img_pil.copy()
    if not det_df.empty and overlay_mode != "Raw image (hide overlay)":
        draw = ImageDraw.Draw(out)
        for row in det_df.itertuples(index=False):
            if overlay_mode in {"Boxes + Centers", "Boxes only"}:
                draw.rectangle([row.x1, row.y1, row.x2, row.y2], outline=box_color, width=line_width)
            if overlay_mode in {"Boxes + Centers", "Centers only"}:
                r = max(2, line_width + 1)
                draw.ellipse([row.cx - r, row.cy - r, row.cx + r, row.cy + r], fill=box_color)
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


# --- Page Setup ---
st.set_page_config(page_title="Bacterial Colony Counter", layout="wide")
st.title("Bacterial Colony Counter")

ROOT = locate_project_root()
discovered_models = discover_models(ROOT)
sample_images = discover_sample_images(ROOT)

# --- Sidebar: Model, Inference Parameters & Display Controls ---
with st.sidebar:
    st.header("1. Model")
    model_labels = [str(p.relative_to(ROOT)) for p in discovered_models]
    selected_label = st.selectbox(
        "Saved checkpoint",
        options=model_labels + ["Custom path..."],
        index=0 if model_labels else 0,
    )
    if selected_label == "Custom path...":
        custom_str = st.text_input("Path to .pt or .onnx weights", value="")
        model_path = Path(custom_str).expanduser() if custom_str.strip() else None
    else:
        model_path = ROOT / selected_label

    defaults = load_saved_defaults(model_path) if model_path and model_path.is_file() else DEFAULT_PARAMS

    st.header("2. Inference Parameters")
    conf = st.slider("Confidence threshold", 0.05, 0.95, float(defaults["eval_conf"]), 0.01)
    iou = st.slider("NMS IoU threshold", 0.10, 0.95, float(defaults["eval_iou"]), 0.05)
    imgsz_options = [640, 768, 896, 1024, 1280]
    default_imgsz_idx = imgsz_options.index(defaults["imgsz"]) if defaults["imgsz"] in imgsz_options else 2
    imgsz = st.selectbox("Inference size (imgsz)", imgsz_options, index=default_imgsz_idx)
    max_det = st.number_input("Max detections", min_value=50, max_value=3000, value=int(defaults["max_det"]), step=100)
    device_choice = st.selectbox("Device", ["auto", "mps", "cpu"], index=0)

    st.header("3. Visual Inspection")
    overlay_mode = st.radio(
        "Overlay style",
        ["Boxes + Centers", "Boxes only", "Centers only", "Raw image (hide overlay)"],
        index=0,
    )
    box_color = st.color_picker("Overlay color", "#00FF88")
    line_width = st.slider("Line width (px)", 1, 4, 2)

if not model_path or not model_path.is_file():
    st.warning("Select a valid `.pt` or `.onnx` model checkpoint in the sidebar to begin.")
    st.stop()

col_up, col_sample = st.columns([2, 1])
with col_up:
    uploaded = st.file_uploader("Upload Petri dish image", type=[ext.lstrip(".") for ext in sorted(IMAGE_EXTENSIONS)])
with col_sample:
    sample_names = ["— None —"] + [p.name for p in sample_images]
    picked_sample = st.selectbox("Or load test split plate", sample_names, index=0)

img_pil, image_id = None, None
if uploaded is not None:
    img_pil = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
    image_id = f"upload_{uploaded.name}_{uploaded.size}"
elif picked_sample != "— None —":
    sample_path = next(p for p in sample_images if p.name == picked_sample)
    img_pil = ImageOps.exif_transpose(Image.open(sample_path)).convert("RGB")
    image_id = f"sample_{sample_path.name}"

if img_pil is None:
    st.info("Upload a plate image above or pick one from your test split to run colony counting.")
    st.stop()

# --- Run Inference ---
img_rgb = np.array(img_pil)
device = resolve_device(device_choice, model_path)
model = load_model(str(model_path))
det_df, elapsed_ms = run_inference(model, img_rgb, conf, iou, imgsz, int(max_det), device)

# --- Separate Colony Count & Summary Fields ---
count = len(det_df)
mean_conf = float(det_df["confidence"].mean()) if count else 0.0

m1, m2, m3, m4 = st.columns(4)
m1.metric("Detected Colonies", f"{count}")
m2.metric("Mean Confidence", f"{mean_conf:.2f}" if count else "—")
m3.metric("Inference Time", f"{elapsed_ms:.1f} ms")
m4.metric("Image Resolution", f"{img_pil.width} × {img_pil.height}")

# --- Interactive Zoomable Plate Viewer ---
st.caption("Scroll to zoom · Drag a rectangle to inspect dense clusters · Double-click to reset view · Hover any colony for details")
fig = build_zoomable_figure(img_rgb, det_df, overlay_mode, box_color, line_width, uirevision_key=image_id)
st.plotly_chart(
    fig,
    config={
        "scrollZoom": True,
        "displaylogo": False,
        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    },
)

# --- Export & Per-Colony Table ---
dl1, dl2 = st.columns(2)
with dl1:
    st.download_button(
        "Download Annotated Image (PNG)",
        data=render_annotated_png(img_pil, det_df, overlay_mode, box_color, line_width),
        file_name="annotated_colonies.png",
        mime="image/png",
    )
with dl2:
    st.download_button(
        "Download Colony Coordinates (CSV)",
        data=det_df.to_csv(index=False).encode("utf-8"),
        file_name="colony_detections.csv",
        mime="text/csv",
    )

with st.expander(f"Detection Details ({count} colonies)"):
    st.dataframe(det_df.round(2), hide_index=True)