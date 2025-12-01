# 🔥 HƯỚNG DẪN TRAIN FROM SCRATCH - TĂNG ACCURACY

## ⚠️ Lưu Ý Quan Trọng

**Train from scratch (không dùng pretrained weights) CÓ THỂ cho kết quả thấp hơn 15-25% so với dùng pretrained.**

Tuy nhiên, nếu bạn PHẢI train from scratch (vì lý do nghiên cứu, dataset đặc thù, etc.), đây là cách tối ưu nhất.

---

## 📊 Hiện Trạng

**Kết quả hiện tại (YOLOv8n from scratch):**
- mAP@50: 49.5%
- Recall: 46.6%
- Epochs: 100 (dừng sớm ở epoch 53)

**Vấn đề:**
1. Model quá nhỏ (YOLOv8n - 3.2M params)
2. Epochs quá ít (100)
3. Data augmentation yếu
4. Hyperparameters chưa tối ưu

---

## 🎯 Mục Tiêu

Tăng mAP@50 từ **49.5%** lên **60-70%** (khi train from scratch)

**Lưu ý:** 60-70% from scratch ≈ 70-80% với pretrained

---

## 🚀 CÁCH CẢI THIỆN (Ưu tiên cao → thấp)

### 1. ⭐⭐⭐ DÙNG MODEL LỚN HƠN (Quan trọng nhất!)

Model càng lớn → Capacity cao hơn → Học tốt hơn from scratch

**So sánh:**

| Model | Params | Speed | mAP@50 (from scratch) | GPU RAM |
|-------|--------|-------|------------------------|---------|
| YOLOv8n | 3.2M | ⚡⚡⚡ | 45-50% | 2-4GB |
| **YOLOv8s** | 11.2M | ⚡⚡ | **58-65%** ⭐ | 4-6GB |
| **YOLOv8m** | 25.9M | ⚡ | **62-70%** ⭐⭐ | 6-10GB |
| YOLOv8l | 43.7M | 🐢 | 65-72% | 12-16GB |
| YOLOv8x | 68.2M | 🐢🐢 | 68-75% | 20GB+ |

**Khuyến nghị:**
- **YOLOv8s**: Tốt nhất cho from scratch với dataset nhỏ
- **YOLOv8m**: Nếu có GPU mạnh + dataset > 2000 images

**Cách dùng:**
```bash
# YOLOv8s (Khuyến nghị)
python train_from_scratch_improved.py --size s

# YOLOv8m (Nếu có GPU mạnh)
python train_from_scratch_improved.py --size m
```

---

### 2. ⭐⭐⭐ TĂNG EPOCHS (Rất quan trọng!)

From scratch cần **gấp 2-3 lần epochs** so với pretrained

**Khuyến nghị:**

| Model | Min Epochs | Optimal | Max |
|-------|-----------|---------|-----|
| YOLOv8s | 200 | **250** ⭐ | 300 |
| YOLOv8m | 200 | **250-300** ⭐ | 400 |
| YOLOv8l | 250 | **300-350** | 500 |

**Trong script đã set:**
- Epochs: 250 (tăng từ 100)
- Patience: 80 (tăng từ 50)

---

### 3. ⭐⭐⭐ DATA AUGMENTATION MẠNH

From scratch cần augmentation mạnh để tránh overfitting

**Các augmentation được tăng cường:**

```python
# Color augmentation
hsv_h=0.02          # Hue ±2%
hsv_s=0.7           # Saturation ±70%
hsv_v=0.4           # Value ±40%

# Geometric augmentation
degrees=15.0        # ⭐ Rotation ±15° (tăng từ 0)
translate=0.2       # ⭐ Translation ±20% (tăng từ 0.1)
scale=0.9           # ⭐ Scale 0.1-1.9x (tăng từ 0.5)
shear=3.0           # ⭐ Shear ±3° (tăng từ 0)
perspective=0.0005  # ⭐ Perspective

# Advanced augmentation
mosaic=1.0          # Mosaic (ghép 4 ảnh)
mixup=0.2           # ⭐ Mixup 20% (tăng từ 0)
copy_paste=0.15     # ⭐ Copy-paste 15% (tăng từ 0)

# Auto augmentation
auto_augment='randaugment'  # ⭐ RandAugment
erasing=0.4                 # ⭐ Random erasing 40%
```

---

### 4. ⭐⭐ LEARNING RATE TỐI ƯU

From scratch cần LR cao hơn pretrained

**Settings tối ưu:**
```python
optimizer='SGD',        # SGD tốt hơn AdamW cho from scratch
lr0=0.01,              # Initial LR (cao hơn pretrained: 0.001)
lrf=0.01,              # Final LR
momentum=0.937,
weight_decay=0.0005,
warmup_epochs=5.0,     # Warmup dài hơn (5 vs 3)
```

---

### 5. ⭐⭐ PHÂN TÍCH DATASET

Kiểm tra class imbalance và chất lượng data:

```bash
python analyze_dataset.py
```

**Xem:**
- Phân bố classes (imbalance?)
- Số objects/image
- Object size (quá nhỏ?)
- Annotation quality

**Nếu có class imbalance (ratio > 5x):**
- Tăng augmentation cho class thiếu
- Weighted loss
- Oversample class thiếu

---

### 6. ⭐ THU THẬP THÊM DATA

Dataset càng lớn → From scratch càng tốt

**Hiện tại:** 2,285 images (nhỏ)
**Khuyến nghị:** 5,000+ images

**Cách thu thập:**
1. Web scraping (Bing, Google Images)
2. Data synthesis (3D rendering)
3. Augmentation offline (tạo thêm variants)
4. Active learning (label hard examples)

**Kỳ vọng:**
- Gấp đôi data → +5-10% mAP

---

### 7. ⭐ TĂNG IMAGE SIZE

Nếu có nhiều small objects:

```python
imgsz=1280  # Thay vì 640
```

**Pros:**
- Detect small objects tốt hơn
- +5-10% mAP cho small objects

**Cons:**
- Chậm 4x
- Cần GPU RAM gấp 4x
- Training lâu hơn

---

### 8. ⭐ HYPERPARAMETER TUNING

Tìm hyperparameters tối ưu:

```bash
# Sẽ tạo script này ở bước sau
python tune_hyperparameters.py
```

Tune:
- Learning rate
- Batch size
- Augmentation strength
- Loss weights

---

## 📋 CHECKLIST THỰC HIỆN

### ✅ Bước 1: Chuẩn bị (10 phút)

- [ ] Kiểm tra GPU: `nvidia-smi` hoặc `python -c "import torch; print(torch.cuda.is_available())"`
- [ ] Phân tích dataset: `python analyze_dataset.py`
- [ ] Xem phân bố classes, tìm imbalance

### ✅ Bước 2: Chọn model size (1 phút)

**Chọn theo GPU:**
- GPU 4-6GB: YOLOv8s
- GPU 8-12GB: YOLOv8m
- GPU 16GB+: YOLOv8l

### ✅ Bước 3: Train (3-6 giờ)

```bash
# YOLOv8s (Khuyến nghị)
python train_from_scratch_improved.py --size s

# YOLOv8m (Nếu có GPU mạnh)
python train_from_scratch_improved.py --size m
```

**Thời gian ước tính:**
- YOLOv8s: ~3-4 giờ (250 epochs, GPU)
- YOLOv8m: ~5-6 giờ (250 epochs, GPU)

### ✅ Bước 4: Đánh giá (5 phút)

```bash
# Đánh giá chi tiết
python evaluate_model.py --model runs/detect/furniture_scratch_s/weights/best.pt

# So sánh với baseline
python compare_results.py
```

### ✅ Bước 5: Test (5 phút)

```bash
python demo_ui.py
```

---

## 📈 KỲ VỌNG KẾT QUẢ

### Với YOLOv8s from scratch + 250 epochs:

```
Hiện tại (YOLOv8n, 100 epochs):  49.5% mAP@50
                                    ↓
Model lớn hơn (YOLOv8s):         +8-10%
Tăng epochs (250):               +3-5%
Strong augmentation:             +2-4%
Optimizer tối ưu:                +1-2%
                                    ↓
Kỳ vọng:                         63-70% mAP@50 ✅
```

### Với YOLOv8m from scratch + 250 epochs:

```
Hiện tại:                        49.5% mAP@50
                                    ↓
Kỳ vọng:                         65-72% mAP@50 ✅
```

---

## 🔧 TROUBLESHOOTING

### 1. GPU Out of Memory

**Giải pháp:**
```python
# Trong train_from_scratch_improved.py, sửa:
batch=8   # Giảm từ 16
# hoặc
batch=4   # Nếu vẫn OOM
```

### 2. Training quá chậm

**Giải pháp:**
- Giảm workers: `workers=4`
- Giảm epochs: `epochs=200`
- Tắt cache: `cache=False`

### 3. Overfitting (train tốt, val kém)

**Dấu hiệu:**
- Train loss giảm, val loss tăng
- Train mAP >> Val mAP

**Giải pháp:**
```python
# Tăng augmentation
mixup=0.3
copy_paste=0.2
erasing=0.5

# Tăng regularization
weight_decay=0.001
label_smoothing=0.15

# Tăng dropout
dropout=0.1
```

### 4. Underfitting (cả train và val đều kém)

**Dấu hiệu:**
- Train mAP < 70%
- Loss không giảm nữa

**Giải pháp:**
- Dùng model lớn hơn (s → m)
- Tăng epochs (250 → 300)
- Giảm augmentation
- Tăng learning rate
- Kiểm tra data quality

### 5. Một số class detect kém

**Giải pháp:**
```bash
# Kiểm tra class nào kém
python evaluate_model.py --model runs/detect/furniture_scratch_s/weights/best.pt

# Nếu class imbalance:
# 1. Tăng augmentation cho class đó
# 2. Oversample class thiếu
# 3. Thu thập thêm data cho class đó
```

---

## 📊 SO SÁNH FROM SCRATCH vs PRETRAINED

| Metric | From Scratch (s) | Pretrained (s) | Chênh lệch |
|--------|------------------|----------------|------------|
| mAP@50 | 63-70% | 70-80% | -7-10% |
| Training time | 3-4 giờ | 2 giờ | +50% |
| Epochs needed | 250 | 150 | +67% |
| Data needed | 5000+ | 1000+ | +400% |
| Overfitting risk | Cao | Thấp | - |

**Kết luận:**
- Pretrained tốt hơn ~10% mAP
- From scratch cần 2x thời gian
- From scratch cần 5x data

**Khi nào dùng from scratch:**
- Dataset rất khác COCO (medical, satellite, etc.)
- Nghiên cứu học thuật
- Yêu cầu không dùng pretrained

---

## 💡 TIPS & TRICKS

### 1. Monitor training

```bash
# Xem results realtime
tensorboard --logdir runs/detect/furniture_scratch_s

# Hoặc xem log file
tail -f runs/detect/furniture_scratch_s/results.csv
```

### 2. Resume training nếu bị gián đoạn

```python
from ultralytics import YOLO

# Load last checkpoint
model = YOLO('runs/detect/furniture_scratch_s/weights/last.pt')

# Resume training
model.train(resume=True)
```

### 3. Early stopping

Nếu không cải thiện sau 80 epochs → tự động dừng

Xem: `patience=80` trong script

### 4. Multi-GPU training

```python
device='0,1,2,3'  # Dùng 4 GPUs
```

---

## 🎯 ROADMAP CẢI THIỆN

### Phase 1: Baseline (Hiện tại)
- [x] YOLOv8n, 100 epochs
- [x] mAP@50: 49.5%

### Phase 2: Quick wins (3-4 giờ)
- [ ] YOLOv8s, 250 epochs, strong augmentation
- [ ] Target: 63-70% mAP@50

### Phase 3: Advanced (1-2 ngày)
- [ ] YOLOv8m, 300 epochs
- [ ] Fix class imbalance
- [ ] Hyperparameter tuning
- [ ] Target: 68-75% mAP@50

### Phase 4: Data-centric (1-2 tuần)
- [ ] Thu thập thêm data (2x)
- [ ] Clean labels
- [ ] Active learning
- [ ] Target: 75-80% mAP@50

---

## 🚀 BẮT ĐẦU NGAY

```bash
# Phân tích dataset
python analyze_dataset.py

# Train YOLOv8s from scratch
python train_from_scratch_improved.py --size s

# Đợi 3-4 giờ...

# So sánh kết quả
python compare_results.py

# Test
python demo_ui.py
```

---

## 📚 TÀI LIỆU THAM KHẢO

- [YOLOv8 Training Tips](https://docs.ultralytics.com/guides/model-training-tips/)
- [Data Augmentation](https://docs.ultralytics.com/modes/train/#augmentation-settings)
- [Hyperparameter Tuning](https://docs.ultralytics.com/guides/hyperparameter-tuning/)

---

**Good luck với from scratch training! 🔥**

Nhớ rằng: From scratch khó hơn pretrained, nhưng vẫn có thể đạt kết quả tốt nếu làm đúng cách!
