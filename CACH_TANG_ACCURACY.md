# 🎯 HƯỚNG DẪN TĂNG TỈ LỆ NHẬN DIỆN - FURNITURE DETECTOR

## 📊 Hiện Trạng

**Kết quả hiện tại:**
- Model: YOLOv8n (nano)
- Pretrained: ❌ No (train from scratch)
- mAP@50: **49.5%** (Trung bình)
- Recall: 46.6% (Thấp - miss nhiều objects)

**Vấn đề:**
1. Model quá nhỏ (nano)
2. Train from scratch (không dùng pretrained weights)
3. Dataset nhỏ (2,285 images)

---

## 🚀 CÁC CÁCH CẢI THIỆN (Ưu tiên cao → thấp)

### 1. ⭐⭐⭐ DÙNG PRETRAINED WEIGHTS (Hiệu quả nhất!)

**Tại sao quan trọng:**
- Transfer learning từ COCO dataset (330K images, 80 classes)
- Model đã học features cơ bản: edges, shapes, textures
- Tăng accuracy **20-30%** so với train from scratch
- Giảm thời gian training 50%

**Cách làm:**
```bash
# Thay vì train from scratch
python train_improved.py

# Hoặc với model lớn hơn
python train_advanced.py --size m
```

**Kỳ vọng:**
- mAP@50: 49% → **65-70%** ✅
- Recall: 47% → **55-60%**

---

### 2. ⭐⭐⭐ NÂNG CẤP MODEL SIZE

**So sánh models:**

| Model | Params | Speed | mAP@50 (ước tính) | GPU RAM |
|-------|--------|-------|-------------------|---------|
| YOLOv8n | 3.2M | ⚡⚡⚡ | 45-50% | 2-4GB |
| **YOLOv8s** | 11.2M | ⚡⚡ | **60-65%** ⭐ | 4-6GB |
| **YOLOv8m** | 25.9M | ⚡ | **65-70%** ⭐⭐ | 6-8GB |
| YOLOv8l | 43.7M | 🐢 | 70-75% | 10-12GB |
| YOLOv8x | 68.2M | 🐢🐢 | 72-77% | 16GB+ |

**Khuyến nghị:**
- **YOLOv8s**: Cân bằng speed/accuracy tốt nhất
- **YOLOv8m**: Nếu có GPU mạnh, accuracy cao nhất mà vẫn practical

**Cách làm:**
```bash
# YOLOv8s (Khuyến nghị)
python train_improved.py

# YOLOv8m (Accuracy cao hơn)
python train_advanced.py --size m

# YOLOv8l (Cần GPU mạnh)
python train_advanced.py --size l
```

---

### 3. ⭐⭐ TĂNG EPOCHS & PATIENCE

**Hiện tại:**
- Epochs: 100
- Training dừng ở epoch 53

**Cải thiện:**
```python
epochs=200,          # Tăng lên 200
patience=50,         # Đợi 50 epochs không cải thiện
```

**Lưu ý:**
- Model nhỏ (n, s): 150-200 epochs
- Model lớn (m, l): 200-300 epochs

---

### 4. ⭐⭐ TĂNG DATA AUGMENTATION

**Các augmentation hiệu quả:**

```python
# Color augmentation
hsv_h=0.015,          # Hue
hsv_s=0.7,            # Saturation
hsv_v=0.4,            # Value

# Geometric augmentation
degrees=10.0,         # Rotation ±10°
translate=0.1,        # Translation ±10%
scale=0.9,            # Scale 0.1-1.9x
shear=2.0,            # Shear ±2°
perspective=0.0001,   # Perspective

# Advanced augmentation
mosaic=1.0,           # Mosaic (ghép 4 ảnh)
mixup=0.15,           # ⭐ Mixup (blend 2 ảnh)
copy_paste=0.1,       # ⭐ Copy-paste objects
```

**Đã implement trong:** [train_improved.py](train_improved.py)

---

### 5. ⭐ PHÂN TÍCH DATASET

**Kiểm tra vấn đề:**
```bash
# Phân tích chi tiết
python analyze_dataset.py

# Xem distribution
# Tìm class imbalance
# Kiểm tra object size
```

**Vấn đề có thể gặp:**
- **Class imbalance**: Một số class có quá ít samples
  - ✅ Fix: Tăng augmentation cho class thiếu
  - ✅ Fix: Weighted loss

- **Annotations sai**: Labels không chính xác
  - ✅ Fix: Re-label data

- **Objects quá nhỏ**: Nhiều objects < 32x32 pixels
  - ✅ Fix: Tăng image size lên 1280

---

### 6. ⭐ HYPERPARAMETER TUNING

**Optimizer:**
```python
# AdamW thường tốt hơn SGD cho fine-tuning
optimizer='AdamW',
lr0=0.001,           # Lower LR cho pretrained model
```

**Loss weights:**
```python
box=7.5,             # Box loss
cls=0.5,             # Classification loss
dfl=1.5,             # Distribution Focal Loss

# Điều chỉnh nếu:
# - Precision thấp: Tăng cls
# - Localization sai: Tăng box
```

**Label smoothing:**
```python
label_smoothing=0.1   # Giúp generalization
```

---

### 7. ⭐ TEST TIME AUGMENTATION (TTA)

Tăng accuracy khi inference (trade-off: chậm hơn 5-10x):

```python
from ultralytics import YOLO

model = YOLO('runs/detect/furniture_improved/weights/best.pt')

# Validate với TTA
results = model.val(
    augment=True  # Enable TTA
)

# Predict với TTA
results = model.predict(
    'image.jpg',
    augment=True
)
```

**Kỳ vọng:** +2-5% mAP

---

### 8. ⭐ THU THẬP THÊM DATA

**Nếu có thời gian:**

1. **Tăng gấp đôi dataset** (4,000+ images)
   - Crawl từ internet
   - Tự chụp
   - Data synthesis

2. **Data augmentation offline:**
   ```bash
   # Tạo thêm data bằng augmentation
   # albumentations, imgaug, etc.
   ```

3. **Active learning:**
   - Train model → Predict unlabeled data
   - Chọn hard examples → Label thêm
   - Retrain

**Kỳ vọng:** +5-10% mAP với gấp đôi data

---

### 9. ⭐ ENSEMBLE MODELS

Kết hợp nhiều models:

```python
# Train 3 models khác nhau
# YOLOv8s, YOLOv8m, YOLOv8l

# Ensemble predictions
# Weighted Box Fusion (WBF)
# hoặc Non-Maximum Weighted (NMW)
```

**Kỳ vọng:** +3-7% mAP

---

### 10. ⭐ TĂNG IMAGE SIZE

```python
imgsz=1280,  # Thay vì 640
```

**Pros:**
- Detect objects nhỏ tốt hơn
- +5-10% mAP cho small objects

**Cons:**
- Chậm hơn 4x
- Cần GPU RAM gấp 4x

---

## 📋 CHECKLIST CẢI THIỆN

### ✅ Mức độ ưu tiên cao (Làm ngay)

- [ ] **Dùng pretrained weights** (`yolov8s.pt`)
- [ ] **Nâng cấp lên YOLOv8s hoặc YOLOv8m**
- [ ] **Tăng epochs lên 150-200**
- [ ] **Tăng data augmentation** (mixup, copy-paste)
- [ ] **Phân tích dataset** (class imbalance)

### ⭐ Mức độ ưu tiên trung bình

- [ ] Hyperparameter tuning
- [ ] Test Time Augmentation
- [ ] Optimizer: Thử AdamW
- [ ] Label smoothing

### 💡 Mức độ ưu tiên thấp (Nếu có thời gian)

- [ ] Thu thập thêm data
- [ ] Ensemble models
- [ ] Tăng image size lên 1280
- [ ] Transfer learning từ model tương tự

---

## 🎯 KỲ VỌNG TĂNG ACCURACY

| Cải thiện | Tăng mAP@50 | Tổng |
|-----------|-------------|------|
| Hiện tại | - | **49.5%** |
| + Pretrained weights | +15-20% | **65-69%** |
| + Model lớn hơn (s→m) | +5% | **70-74%** |
| + Tăng epochs | +2-3% | **72-77%** |
| + Data augmentation | +2-3% | **74-80%** |
| + TTA | +2-3% | **76-83%** |

**Target:** 70-80% mAP@50 là rất tốt cho furniture detection!

---

## 🚀 HƯỚNG DẪN THỰC HIỆN

### Bước 1: Phân tích dataset (5 phút)
```bash
python analyze_dataset.py
```

### Bước 2: Train với pretrained weights (2-3 giờ)
```bash
# YOLOv8s - Khuyến nghị
python train_improved.py

# Hoặc YOLOv8m nếu có GPU mạnh
python train_advanced.py --size m
```

### Bước 3: Đánh giá kết quả (5 phút)
```bash
python evaluate_model.py --model runs/detect/furniture_improved/weights/best.pt
```

### Bước 4: So sánh models
```bash
python evaluate_model.py --compare \
    runs/detect/furniture_detector/weights/best.pt \
    runs/detect/furniture_improved/weights/best.pt
```

### Bước 5: Test trên ảnh thật
```bash
python demo_ui.py
# Hoặc
python use_model.py --source test_image.jpg
```

---

## 🔧 TROUBLESHOOTING

### GPU Out of Memory
```bash
# Giảm batch size
batch=8  # hoặc 4

# Hoặc dùng model nhỏ hơn
python train_improved.py  # YOLOv8s thay vì m
```

### Training quá chậm
```bash
# Giảm workers
workers=4

# Hoặc giảm epochs
epochs=100
```

### Overfitting (train tốt, val kém)
```python
# Tăng augmentation
mixup=0.2
copy_paste=0.15

# Tăng weight decay
weight_decay=0.001

# Tăng label smoothing
label_smoothing=0.15
```

### Underfitting (cả train lẫn val đều kém)
- Dùng model lớn hơn
- Tăng epochs
- Giảm weight decay
- Giảm augmentation

---

## 📚 TÀI LIỆU THAM KHẢO

- [Ultralytics YOLOv8 Docs](https://docs.ultralytics.com/)
- [YOLOv8 Training Tips](https://docs.ultralytics.com/guides/model-training-tips/)
- [Data Augmentation Guide](https://docs.ultralytics.com/modes/train/#augmentation-settings)

---

**Good luck! 🚀**

Nếu cần hỗ trợ thêm, hãy hỏi!
