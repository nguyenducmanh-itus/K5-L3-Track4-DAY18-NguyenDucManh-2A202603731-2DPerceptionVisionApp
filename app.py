"""Web app for classifying one uploaded image with a locally trained model."""

from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models" / "image_classifier.pth"
IMAGE_SIZE = 224


@st.cache_resource
def load_model(path: str, modified: float):
    del modified  # Cache is invalidated when the checkpoint timestamp changes.
    data = torch.load(path, map_location="cpu", weights_only=True)
    labels = data["classes"]
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(labels))
    model.load_state_dict(data["state_dict"])
    model.eval()
    return model, labels


st.set_page_config(page_title="Phân loại ảnh", page_icon="🖼️", layout="centered")
st.title("🖼️ Phân loại ảnh")
st.write("Tải ảnh lên để xem lớp dự đoán từ model đã được train trên dữ liệu của bạn.")

if not CHECKPOINT.exists():
    st.info("Chưa có model. Thêm ảnh vào `data/train/<tên_lớp>/` và `data/val/<tên_lớp>/`, sau đó chạy lệnh train trong README.")
    st.stop()

model, classes = load_model(str(CHECKPOINT), CHECKPOINT.stat().st_mtime)
uploaded = st.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png", "webp"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption=uploaded.name, use_container_width=True)
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    with torch.inference_mode():
        probabilities = model(preprocess(image).unsqueeze(0)).softmax(dim=1)[0]
    scores, indices = probabilities.topk(min(3, len(classes)))
    st.subheader(f"Dự đoán: {classes[indices[0].item()]}")
    st.metric("Độ tin cậy", f"{scores[0].item():.1%}")
    st.caption("Độ tin cậy là điểm softmax, không đảm bảo xác suất đúng đã được hiệu chuẩn.")
    st.write("Các lớp có điểm cao nhất")
    for score, index in zip(scores.tolist(), indices.tolist()):
        st.write(f"**{classes[index]}** — {score:.1%}")
