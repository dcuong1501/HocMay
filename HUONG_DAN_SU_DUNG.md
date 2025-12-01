# 📖 HƯỚNG DẪN SỬ DỤNG MODEL ĐÃ TRAIN

Model đã được train xong! Dưới đây là các cách sử dụng model.

---

## 🎯 1. DEMO NHANH

Cách đơn giản nhất để xem model hoạt động:

```bash
python demo.py
```

Script này sẽ:
- Tự động chọn 3 ảnh ngẫu nhiên từ validation set
- Detect nội thất trong các ảnh
- Hiển thị kết quả và lưu ảnh đã detect vào `runs/demo/results`

---

## 🔍 2. DETECT TRÊN ẢNH/VIDEO

### 2.1. Detect 1 ảnh

```bash
python use_model.py --mode image --source path/to/image.jpg
```

### 2.2. Detect nhiều ảnh (batch)

```bash
python use_model.py --mode batch --source path/to/folder
```

### 2.3. Detect từ webcam

```bash
python use_model.py --mode webcam
```

Nhấn `q` để thoát.

### 2.4. Detect video

```bash
python use_model.py --mode video --source path/to/video.mp4
```

### 2.5. Điều chỉnh confidence threshold

```bash
python use_model.py --mode image --source image.jpg --conf 0.5
```

Confidence càng cao, detection càng chính xác nhưng có thể bỏ lỡ objects.

---

## 📊 3. ĐÁNH GIÁ MODEL

### 3.1. Đánh giá chi tiết

```bash
python evaluate_model.py
```

Hiển thị:
- Metrics tổng quan (Precision, Recall, mAP@50, mAP@50-95)
- Metrics cho từng class (bed, sofa, chair, ...)
- Kết luận và đề xuất

### 3.2. So sánh nhiều models

```bash
python evaluate_model.py --compare \
    runs/detect/furniture_detector/weights/best.pt \
    runs/detect/furniture_detector/weights/last.pt
```

---

## 📦 4. EXPORT MODEL

### 4.1. Export tất cả formats

```bash
python export_model.py
```

Export sang: ONNX, TorchScript, TensorFlow, TFLite, CoreML, OpenVINO, etc.

### 4.2. Export format cụ thể

```bash
# Export sang ONNX (khuyến nghị cho deploy)
python export_model.py --format onnx

# Export sang TFLite (cho mobile)
python export_model.py --format tflite

# Export sang CoreML (cho iOS/macOS)
python export_model.py --format coreml
```

---

## 🐍 5. SỬ DỤNG TRONG CODE PYTHON

### 5.1. Detect đơn giản

```python
from ultralytics import YOLO

# Load model
model = YOLO('runs/detect/furniture_detector/weights/best.pt')

# Predict
results = model.predict('path/to/image.jpg', conf=0.25)

# Lấy thông tin
for result in results:
    boxes = result.boxes
    for box in boxes:
        cls_id = int(box.cls[0])
        cls_name = result.names[cls_id]
        confidence = float(box.conf[0])
        bbox = box.xyxy[0].tolist()  # [x1, y1, x2, y2]

        print(f"{cls_name}: {confidence:.2%} at {bbox}")
```

### 5.2. Detect và vẽ bounding boxes

```python
import cv2
from ultralytics import YOLO

# Load model
model = YOLO('runs/detect/furniture_detector/weights/best.pt')

# Load image
img = cv2.imread('image.jpg')

# Predict
results = model.predict(img, conf=0.25)

# Vẽ boxes
for result in results:
    boxes = result.boxes
    for box in boxes:
        # Lấy tọa độ
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        # Lấy class và confidence
        cls_id = int(box.cls[0])
        cls_name = result.names[cls_id]
        conf = float(box.conf[0])

        # Vẽ box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Vẽ label
        label = f"{cls_name} {conf:.2f}"
        cv2.putText(img, label, (x1, y1-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

# Lưu/hiển thị
cv2.imwrite('result.jpg', img)
cv2.imshow('Result', img)
cv2.waitKey(0)
```

### 5.3. Detect real-time từ webcam

```python
from ultralytics import YOLO
import cv2

model = YOLO('runs/detect/furniture_detector/weights/best.pt')

# Mở webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Predict
    results = model.predict(frame, conf=0.25, verbose=False)

    # Vẽ kết quả
    annotated_frame = results[0].plot()

    # Hiển thị
    cv2.imshow('Furniture Detection', annotated_frame)

    # Nhấn 'q' để thoát
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### 5.4. Lưu kết quả dạng JSON

```python
from ultralytics import YOLO
import json

model = YOLO('runs/detect/furniture_detector/weights/best.pt')
results = model.predict('image.jpg')

# Convert sang dict
detections = []
for result in results:
    for box in result.boxes:
        detection = {
            'class': result.names[int(box.cls[0])],
            'confidence': float(box.conf[0]),
            'bbox': box.xyxy[0].tolist()  # [x1, y1, x2, y2]
        }
        detections.append(detection)

# Lưu JSON
with open('detections.json', 'w') as f:
    json.dump(detections, f, indent=2)
```

---

## 🎨 6. SỬ DỤNG VỚI GRADIO (WEB UI)

Tạo file `app.py`:

```python
import gradio as gr
from ultralytics import YOLO
from PIL import Image

# Load model
model = YOLO('runs/detect/furniture_detector/weights/best.pt')

def detect_furniture(image, confidence):
    """Detect furniture trong ảnh"""
    results = model.predict(image, conf=confidence)
    return results[0].plot()[:, :, ::-1]  # BGR to RGB

# Tạo interface
demo = gr.Interface(
    fn=detect_furniture,
    inputs=[
        gr.Image(type="pil", label="Upload ảnh"),
        gr.Slider(0, 1, 0.25, label="Confidence Threshold")
    ],
    outputs=gr.Image(type="numpy", label="Kết quả"),
    title="🏠 Furniture Detector",
    description="Detect 12 loại nội thất: bed, sofa, chair, table, lamp, tv, laptop, wardrobe, window, door, potted plant, photo frame"
)

demo.launch()
```

Chạy:
```bash
pip install gradio
python app.py
```

Mở trình duyệt tại `http://localhost:7860`

---

## 📱 7. DEPLOY

### 7.1. Deploy với FastAPI

```python
from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
import cv2
import numpy as np
from io import BytesIO

app = FastAPI()
model = YOLO('runs/detect/furniture_detector/weights/best.pt')

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    # Đọc ảnh
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Predict
    results = model.predict(img, conf=0.25)

    # Trả về JSON
    detections = []
    for box in results[0].boxes:
        detections.append({
            'class': results[0].names[int(box.cls[0])],
            'confidence': float(box.conf[0]),
            'bbox': box.xyxy[0].tolist()
        })

    return {'detections': detections}
```

### 7.2. Deploy với Docker

Tạo `Dockerfile`:

```dockerfile
FROM ultralytics/ultralytics:latest

WORKDIR /app
COPY . /app

CMD ["python", "use_model.py"]
```

Build và run:
```bash
docker build -t furniture-detector .
docker run -it furniture-detector
```

---

## 🔧 8. TROUBLESHOOTING

### Model detect sai
- Tăng confidence threshold: `--conf 0.5`
- Train thêm epochs
- Dùng model lớn hơn (yolov8m, yolov8l)

### Chậm khi inference
- Dùng GPU nếu có
- Export sang ONNX để tăng tốc
- Giảm image size

### Bị lỗi import
```bash
pip install --upgrade ultralytics opencv-python
```

---

## 📚 9. CÁC LỆNH HAY DÙNG

```bash
# Kiểm tra dataset
python check_dataset.py --visualize

# Train model
python train.py

# Demo nhanh
python demo.py

# Detect ảnh
python use_model.py --mode image --source image.jpg

# Đánh giá model
python evaluate_model.py

# Export model
python export_model.py --format onnx
```

---

## 💡 10. TIPS

1. **Tăng độ chính xác**: Dùng `conf=0.5` thay vì `0.25`
2. **Giảm false positives**: Tăng confidence threshold
3. **Tăng tốc độ**: Export sang ONNX
4. **Mobile deployment**: Export sang TFLite
5. **Web deployment**: Export sang TFJS

---

## 📞 11. HỖ TRỢ

Nếu gặp vấn đề:
1. Kiểm tra log trong `runs/detect/`
2. Đọc documentation: [Ultralytics Docs](https://docs.ultralytics.com/)
3. Kiểm tra version: `pip list | grep ultralytics`

---

**Happy Detecting! 🚀**
