"""
Demo UI đơn giản - Tương thích với mọi Gradio version
"""

import gradio as gr
from ultralytics import YOLO
import cv2
import os


# Load model
MODEL_PATH = 'runs/detect/furniture_detector/weights/best.pt'

if not os.path.exists(MODEL_PATH):
    print(f"❌ Không tìm thấy model tại: {MODEL_PATH}")
    print("💡 Hãy train model trước: python train.py")
    exit(1)

print(f"📦 Loading model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)


def detect_furniture(image, confidence):
    """
    Detect nội thất trong ảnh

    Args:
        image: PIL Image
        confidence: Confidence threshold

    Returns:
        annotated_image: Ảnh với bounding boxes
    """

    if image is None:
        return None

    # Predict
    results = model.predict(
        image,
        conf=confidence,
        verbose=False
    )

    # Vẽ bounding boxes
    annotated_img = results[0].plot(line_width=2)

    # Convert BGR to RGB
    annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)

    return annotated_img


# Tạo interface đơn giản
demo = gr.Interface(
    fn=detect_furniture,
    inputs=[
        gr.Image(type="pil", label="📤 Upload ảnh"),
        gr.Slider(
            minimum=0.1,
            maximum=0.9,
            value=0.25,
            step=0.05,
            label="⚙️ Confidence Threshold"
        )
    ],
    outputs=gr.Image(type="numpy", label="📊 Kết quả Detection"),
    title="🏠 Furniture Detector - YOLOv8",
    description="""
    **Detect 12 loại nội thất:**
    bed, sofa, chair, table, lamp, tv, laptop, wardrobe, window, door, potted plant, photo frame

    **Hướng dẫn:**
    1. Upload ảnh
    2. Điều chỉnh confidence (0.25 mặc định)
    3. Click Submit
    """,
    examples=[
        ["room/images/val/" + f, 0.25]
        for f in os.listdir("room/images/val")[:3]
        if f.endswith(('.jpg', '.png'))
    ] if os.path.exists("room/images/val") else None,
    cache_examples=False
)


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🚀 Starting Furniture Detector UI (Simple Version)")
    print("=" * 60)
    print("\n📱 Gradio interface đang khởi động...")
    print("🌐 Truy cập tại: http://localhost:7860")
    print("⚡ Nhấn Ctrl+C để dừng\n")

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True
    )
