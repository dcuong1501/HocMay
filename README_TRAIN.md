# Hướng dẫn Training Model Detect Nội Thất

Project này train model YOLOv8 để detect **12 loại nội thất**:
- bed (giường)
- sofa (ghế sofa)
- chair (ghế)
- table (bàn)
- lamp (đèn)
- tv (tivi)
- laptop (máy tính xách tay)
- wardrobe (tủ quần áo)
- window (cửa sổ)
- door (cửa)
- potted plant (cây cảnh)
- photo frame (khung ảnh)

## 📋 Yêu cầu hệ thống

- Python 3.8+
- CUDA (nếu train trên GPU - khuyến nghị)
- RAM: 8GB+ (16GB khuyến nghị)
- GPU: 4GB+ VRAM (khuyến nghị để train nhanh)

## 🚀 Cài đặt

### 1. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

### 2. Kiểm tra cài đặt

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

## 🏋️ Training

### Train mặc định (100 epochs, YOLOv8n)

```bash
python train.py
```

### Tùy chỉnh training

Mở file [train.py](train.py) và chỉnh sửa các tham số:

**Chọn model size:**
```python
# model = YOLO('yolov8n.yaml')  # Nano - nhẹ nhất, nhanh nhất
# model = YOLO('yolov8s.yaml')  # Small
model = YOLO('yolov8m.yaml')    # Medium - cân bằng
# model = YOLO('yolov8l.yaml')  # Large
# model = YOLO('yolov8x.yaml')  # XLarge - chính xác nhất, chậm nhất
```

**Điều chỉnh epochs:**
```python
epochs=100,  # Tăng lên 200-300 cho kết quả tốt hơn
```

**Điều chỉnh batch size:**
```python
batch=16,  # Giảm xuống 8 hoặc 4 nếu GPU hết RAM
           # Tăng lên 32 nếu GPU mạnh
```

**Điều chỉnh image size:**
```python
imgsz=640,  # 640x640 (mặc định)
            # Có thể dùng 1280 cho độ chính xác cao hơn
            # Hoặc 320 cho training nhanh hơn
```

## 📊 Theo dõi Training

Kết quả training sẽ lưu tại:
```
runs/detect/furniture_detector/
├── weights/
│   ├── best.pt      # Model tốt nhất
│   └── last.pt      # Model ở epoch cuối
├── train_batch*.jpg # Ảnh batch training
├── val_batch*.jpg   # Ảnh batch validation
├── results.png      # Đồ thị metrics
├── confusion_matrix.png
└── args.yaml        # Config đã dùng
```

### Xem kết quả real-time

Training sẽ hiển thị:
- Loss (box, cls, dfl)
- Metrics (Precision, Recall, mAP50, mAP50-95)
- GPU memory usage
- Time per epoch

## 🔍 Testing / Inference

### Test với ảnh

```bash
python predict.py --source room/images/val
```

### Test với 1 ảnh cụ thể

```bash
python predict.py --source path/to/image.jpg --show
```

### Test với video

```bash
python predict.py --source path/to/video.mp4
```

### Test với webcam

```bash
python predict.py --webcam
```

### Điều chỉnh confidence threshold

```bash
python predict.py --source image.jpg --conf 0.5  # Chỉ hiển thị detections với confidence >= 50%
```

### Sử dụng model khác

```bash
python predict.py --model runs/detect/furniture_detector/weights/last.pt
```

## 📈 Metrics giải thích

- **mAP50**: Mean Average Precision với IoU threshold = 0.5 (metric phổ biến nhất)
- **mAP50-95**: Mean Average Precision trung bình từ IoU 0.5 đến 0.95 (metric chặt chẽ hơn)
- **Precision**: Tỷ lệ predictions đúng / tất cả predictions
- **Recall**: Tỷ lệ objects được detect / tất cả objects thực tế

## 🎯 Tips để cải thiện model

1. **Tăng epochs**: Train lâu hơn (200-300 epochs)
2. **Dùng model lớn hơn**: Chuyển từ yolov8n sang yolov8m hoặc yolov8l
3. **Tăng image size**: Từ 640 lên 1280
4. **Data augmentation**: Đã tích hợp sẵn trong train.py
5. **Transfer learning**: Thay `pretrained=False` thành `pretrained=True` để dùng pretrained weights

## 🔧 Troubleshooting

### GPU hết memory
```python
# Giảm batch size
batch=8  # hoặc 4

# Hoặc giảm image size
imgsz=416
```

### Training quá chậm
```python
# Dùng model nhỏ hơn
model = YOLO('yolov8n.yaml')

# Giảm workers
workers=4

# Giảm image size
imgsz=320
```

### Model overfitting
```python
# Tăng augmentation
mosaic=1.0
mixup=0.1
copy_paste=0.1

# Hoặc dùng early stopping (đã tích hợp)
patience=50
```

## 📁 Cấu trúc Dataset

```
room/
├── HomeObjects-3K.yaml  # Config file
├── images/
│   ├── train/          # 2285 ảnh train
│   └── val/            # 404 ảnh val
└── labels/
    ├── train/          # 2285 labels
    └── val/            # 404 labels
```

## 📝 Format Labels (YOLO)

Mỗi file `.txt` chứa:
```
class_id x_center y_center width height
```

Ví dụ:
```
0 0.5 0.5 0.3 0.4  # bed ở giữa ảnh
1 0.2 0.3 0.15 0.2 # sofa ở góc trái
```

Tất cả giá trị được normalize (0-1).

## 🎓 Export model

Sau khi train, có thể export sang các format khác:

```python
from ultralytics import YOLO

model = YOLO('runs/detect/furniture_detector/weights/best.pt')

# Export to ONNX
model.export(format='onnx')

# Export to TensorFlow
model.export(format='tflite')

# Export to CoreML
model.export(format='coreml')
```

## 📚 Tài liệu tham khảo

- [Ultralytics YOLOv8 Docs](https://docs.ultralytics.com/)
- [YOLOv8 Training Tips](https://docs.ultralytics.com/modes/train/)
- [HomeObjects-3K Dataset](https://docs.ultralytics.com/datasets/detect/homeobjects-3k/)

## 🤝 Support

Nếu gặp vấn đề, hãy:
1. Kiểm tra log trong `runs/detect/furniture_detector/`
2. Đọc phần Troubleshooting ở trên
3. Xem docs của Ultralytics

---

**Happy Training! 🚀**
