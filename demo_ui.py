"""
Demo UI với Gradio - Chọn ảnh và xem kết quả detection
"""

import gradio as gr
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import os


# Load model
MODEL_PATH = 'runs/detect/furniture_detector/weights/best_finetune.pt'

# Kiểm tra model
if not os.path.exists(MODEL_PATH):
    print(f"❌ Không tìm thấy model tại: {MODEL_PATH}")
    print("💡 Hãy train model trước: python train.py")
    exit(1)

print(f"📦 Loading model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

# Classes
CLASSES = {
    0: "bed (giường)",
    1: "sofa (ghế sofa)",
    2: "chair (ghế)",
    3: "table (bàn)",
    4: "lamp (đèn)",
    5: "tv (tivi)",
    6: "laptop (máy tính)",
    7: "wardrobe (tủ quần áo)",
    8: "window (cửa sổ)",
    9: "door (cửa)",
    10: "potted plant (cây cảnh)",
    11: "photo frame (khung ảnh)"
}


def detect_furniture(image, confidence, show_labels, show_conf):
    """
    Detect nội thất trong ảnh và trả về ảnh đã vẽ bounding boxes

    Args:
        image: PIL Image hoặc numpy array
        confidence: Confidence threshold (0-1)
        show_labels: Hiển thị tên class
        show_conf: Hiển thị confidence score

    Returns:
        annotated_image: Ảnh đã vẽ bounding boxes
        detection_info: Thông tin các objects detected (text)
    """

    if image is None:
        return None, "⚠️ Vui lòng upload ảnh!"

    # Predict
    results = model.predict(
        image,
        conf=confidence,
        verbose=False
    )

    result = results[0]

    # Vẽ bounding boxes
    annotated_img = result.plot(
        line_width=2,
        labels=show_labels,
        conf=show_conf
    )

    # Convert BGR to RGB
    annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)

    # Tạo thông tin detection
    boxes = result.boxes

    if len(boxes) == 0:
        detection_info = "❌ Không tìm thấy nội thất nào trong ảnh!"
    else:
        # Đếm theo loại
        furniture_count = {}
        all_detections = []

        for box in boxes:
            cls_id = int(box.cls[0])
            cls_name = result.names[cls_id]
            conf = float(box.conf[0])

            # Đếm
            if cls_name not in furniture_count:
                furniture_count[cls_name] = 0
            furniture_count[cls_name] += 1

            # Lưu thông tin
            all_detections.append({
                'class': cls_name,
                'confidence': conf
            })

        # Format text
        detection_info = f"✅ **Tìm thấy {len(boxes)} objects:**\n\n"

        # Chi tiết từng detection
        detection_info += "📋 **Chi tiết:**\n"
        for i, det in enumerate(all_detections, 1):
            cls_name = det['class']
            conf = det['confidence']
            cls_name_vn = CLASSES.get(int([k for k, v in result.names.items() if v == cls_name][0]), cls_name)
            detection_info += f"{i}. {cls_name_vn}: **{conf:.1%}**\n"

        # Tóm tắt
        detection_info += f"\n📊 **Tóm tắt:**\n"
        for cls_name, count in sorted(furniture_count.items()):
            cls_id = [k for k, v in result.names.items() if v == cls_name][0]
            cls_name_vn = CLASSES.get(cls_id, cls_name)
            detection_info += f"• {cls_name_vn}: **{count}**\n"

    return annotated_img, detection_info


# Tạo Gradio interface
with gr.Blocks(title="🏠 Furniture Detector") as demo:

    gr.Markdown("""
    # 🏠 Furniture Detector - YOLOv8

    Detect **12 loại nội thất** trong ảnh:
    bed, sofa, chair, table, lamp, tv, laptop, wardrobe, window, door, potted plant, photo frame
    """)

    with gr.Row():
        # Cột trái: Input
        with gr.Column():
            gr.Markdown("### 📤 Upload Ảnh")
            input_image = gr.Image(
                type="pil",
                label="Chọn ảnh từ máy tính",
                sources=["upload", "clipboard", "webcam"]
            )

            gr.Markdown("### ⚙️ Cài đặt")

            confidence_slider = gr.Slider(
                minimum=0.1,
                maximum=0.9,
                value=0.25,
                step=0.05,
                label="Confidence Threshold",
                info="Ngưỡng tin cậy (càng cao càng chính xác)"
            )

            with gr.Row():
                show_labels_checkbox = gr.Checkbox(
                    value=True,
                    label="Hiển thị tên class"
                )
                show_conf_checkbox = gr.Checkbox(
                    value=True,
                    label="Hiển thị confidence"
                )

            detect_button = gr.Button(
                "🔍 Detect Furniture",
                variant="primary",
                size="lg"
            )

            clear_button = gr.Button("🗑️ Clear", variant="secondary")

        # Cột phải: Output
        with gr.Column():
            gr.Markdown("### 📊 Kết quả Detection")
            output_image = gr.Image(
                type="numpy",
                label="Ảnh với Bounding Boxes"
            )

            detection_text = gr.Markdown(
                label="Thông tin Detection",
                value="⏳ Chưa có kết quả..."
            )

    # Examples
    gr.Markdown("### 💡 Ảnh mẫu")

    # Lấy ảnh mẫu từ validation set
    example_images = []
    val_dir = 'room/images/val'
    if os.path.exists(val_dir):
        img_files = [f for f in os.listdir(val_dir) if f.endswith(('.jpg', '.jpeg', '.png'))][:5]
        example_images = [os.path.join(val_dir, f) for f in img_files]

    if example_images:
        gr.Examples(
            examples=[[img, 0.25, True, True] for img in example_images],
            inputs=[input_image, confidence_slider, show_labels_checkbox, show_conf_checkbox],
            outputs=[output_image, detection_text],
            fn=detect_furniture,
            cache_examples=False
        )

    # Footer
    gr.Markdown("""
    ---
    ### 📚 Hướng dẫn:
    1. **Upload ảnh** hoặc chọn từ ảnh mẫu
    2. **Điều chỉnh** confidence threshold (mặc định 0.25)
    3. **Click** "Detect Furniture" để xem kết quả

    ### 💡 Tips:
    - Tăng confidence lên 0.5 để giảm false positives
    - Giảm confidence xuống 0.15 để detect nhiều objects hơn
    - Bỏ tick "Hiển thị confidence" để ảnh sạch hơn

    **Model:** YOLOv8n trained từ đầu trên HomeObjects-3K dataset
    """)

    # Event handlers
    detect_button.click(
        fn=detect_furniture,
        inputs=[input_image, confidence_slider, show_labels_checkbox, show_conf_checkbox],
        outputs=[output_image, detection_text]
    )

    clear_button.click(
        fn=lambda: (None, None, "⏳ Chưa có kết quả..."),
        outputs=[input_image, output_image, detection_text]
    )


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🚀 Starting Furniture Detector UI")
    print("=" * 60)
    print("\n📱 Gradio interface đang khởi động...")
    print("🌐 Truy cập tại: http://localhost:7860")
    print("⚡ Nhấn Ctrl+C để dừng server\n")

    demo.launch(
        server_name="0.0.0.0",  # Cho phép truy cập từ mạng LAN
        server_port=7860,
        share=False,  # Đặt True để tạo public link
        inbrowser=True  # Tự động mở browser
    )
