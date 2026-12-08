import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
import streamlit as st

st.set_page_config(page_title="Surface Defect Segmentation", layout="centered")
st.title("Industrial Surface Defect Segmentation")

MODEL_PATH = "m4_full_effb0.pth"
H, W = 128, 800
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = np.array([
    [255, 0, 0],    # defect_a (Red)
    [0, 255, 0],    # defect_b (Green)
    [0, 0, 255],    # defect_c (Blue)
    [255, 255, 0],  # defect_d (Yellow)
])
COLOR_NAMES = ["Red", "Green", "Blue", "Yellow"]

@st.cache_resource
def load_model():
    device = torch.device("cpu")
    model = smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=1,
        classes=4,
    ).to(device)
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    state_dict = ckpt["state"] if isinstance(ckpt, dict) and "state" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return model

model = load_model()

uploaded = st.file_uploader("Upload Steel Surface Image", type=["png", "jpg", "jpeg", "bmp", "tif"])
threshold = st.slider("Confidence Threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05)

if uploaded is not None:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    gray = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    gray_resized = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA)

    x = torch.from_numpy(gray_resized.astype(np.float32) / 255.0)[None, None]
    with torch.no_grad():
        probs = torch.sigmoid(model(x))[0].numpy()
    masks = probs >= threshold

    overlay = np.repeat(gray_resized[..., None], 3, axis=-1).astype(float)
    st.subheader("Detection Summary")
    for k, cls_name in enumerate(CLASSES):
        pixel_count = int(masks[k].sum())
        max_conf = float(probs[k].max())
        if pixel_count > 0:
            overlay[masks[k]] = 0.5 * overlay[masks[k]] + 0.5 * COLORS[k]
            st.write(f"✅ **{cls_name}** ({COLOR_NAMES[k]}): {pixel_count} px detected (max prob: {max_conf:.2f})")
        else:
            st.write(f"❌ **{cls_name}**: None (max prob: {max_conf:.2f})")

    st.image(overlay.astype(np.uint8), caption="Predicted Defect Overlay", use_container_width=True)
