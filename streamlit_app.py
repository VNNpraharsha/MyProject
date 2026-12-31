import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from transformers import pipeline

st.set_page_config(page_title="Pothole Severity Estimator", layout="wide")
st.title("Monocular Depth-Aware Pothole Severity Estimator")
st.write("Upload any 2D road image to run YOLO11s-Seg segmentation and Depth Anything V2 3D severity estimation.")

@st.cache_resource
def load_models():
    seg = YOLO("best.pt")
    depth = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=-1)
    return seg, depth

seg_model, depth_estimator = load_models()

def calculate_severity(depth_map, binary_mask, ring_thickness=18):
    depth_norm = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_thickness, ring_thickness))
    dilated_mask = cv2.dilate(binary_mask, kernel, iterations=1)
    road_ring_mask = cv2.subtract(dilated_mask, binary_mask)
    
    pothole_pixels = depth_norm[binary_mask == 1]
    ring_pixels = depth_norm[road_ring_mask == 1]
    if len(pothole_pixels) == 0 or len(ring_pixels) == 0:
        return 0.0, 0.0, "Low", (0, 255, 0)
    
    mean_road = np.mean(ring_pixels)
    delta_d_mean = max(0.0, mean_road - np.mean(pothole_pixels))
    delta_d_max = max(0.0, mean_road - np.min(pothole_pixels))
    area_ratio = np.sum(binary_mask) / (binary_mask.shape[0] * binary_mask.shape[1])
    
    score = (0.3 * (area_ratio * 100)) + (0.4 * (delta_d_mean * 10)) + (0.3 * (delta_d_max * 10))
    if score >= 1.2:
        return round(delta_d_max, 3), round(score, 2), "Critical", (255, 0, 0)
    elif score >= 0.55:
        return round(delta_d_max, 3), round(score, 2), "Moderate", (255, 165, 0)
    return round(delta_d_max, 3), round(score, 2), "Low", (0, 255, 0)

conf_thresh = st.sidebar.slider("Detection Confidence Threshold", 0.05, 0.75, 0.25, 0.05)
uploaded_file = st.file_uploader("Upload a road image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    input_image = Image.open(uploaded_file).convert("RGB")
    img_np = np.array(input_image)
    h, w, _ = img_np.shape
    overlay = img_np.copy()

    with st.spinner("Analyzing 2D segmentation and 3D monocular depth..."):
        depth_out = depth_estimator(input_image)["depth"]
        depth_np = np.array(depth_out.resize((w, h)))
        depth_vis = cv2.normalize(depth_np, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        depth_heatmap = cv2.cvtColor(cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

        results = seg_model.predict(img_np, conf=conf_thresh, iou=0.45, imgsz=640, verbose=False)[0]
        rows = []
        if results.masks is not None:
            for idx, mask in enumerate(results.masks.data.cpu().numpy()):
                binary_mask = (cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
                area_pct = round((np.sum(binary_mask) / (h * w)) * 100, 2)
                delta_d, score, level, color = calculate_severity(depth_np, binary_mask)

                colored_mask = np.zeros_like(img_np)
                colored_mask[binary_mask == 1] = color
                overlay = cv2.addWeighted(overlay, 1.0, colored_mask, 0.45, 0)
                rows.append({"Pothole ID": f"#{idx+1}", "Area (%)": area_pct, "Max Depth Drop (ΔD)": delta_d, "Severity Score": score, "Hazard Level": level})

    col1, col2 = st.columns(2)
    col1.image(overlay, caption="Segmented Severity Overlay", use_container_width=True)
    col2.image(depth_heatmap, caption="Depth Anything V2 Map", use_container_width=True)

    if rows:
        st.subheader("3D Structural Severity Analysis")
        st.table(rows)
    else:
        st.info("No potholes detected. Try lowering the confidence threshold in the sidebar.")
