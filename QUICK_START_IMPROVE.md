# ⚡ QUICK START - TĂNG ACCURACY NGAY

## 🎯 Mục tiêu
Tăng mAP@50 từ **49.5%** lên **65-75%** trong vòng 2-3 giờ

---

## 📋 Bước 1: Phân tích dataset hiện tại (5 phút)

```bash
python analyze_dataset.py
```

**Xem:**
- Class imbalance?
- Phân bố objects
- Chất lượng data

---

## 🚀 Bước 2: Train model mới (2-3 giờ)

### Option A: YOLOv8s - Cân bằng (Khuyến nghị) ⭐

```bash
python train_improved.py
```

**Đặc điểm:**
- Model: YOLOv8s
- Pretrained: ✅ Yes
- Epochs: 150
- Kỳ vọng mAP@50: **65-70%**
- Thời gian: ~2 giờ (GPU)
- GPU RAM: 4-6GB

### Option B: YOLOv8m - Accuracy cao hơn ⭐⭐

```bash
python train_advanced.py --size m
```

**Đặc điểm:**
- Model: YOLOv8m (lớn hơn 2x)
- Pretrained: ✅ Yes
- Epochs: 200
- Kỳ vọng mAP@50: **70-75%**
- Thời gian: ~3 giờ (GPU)
- GPU RAM: 6-8GB

---

## 📊 Bước 3: Đánh giá kết quả (5 phút)

```bash
# Đánh giá model mới
python evaluate_model.py --model runs/detect/furniture_improved/weights/best.pt

# So sánh với model cũ
python compare_results.py
```

---

## 🎉 Bước 4: Test thử

```bash
# Demo UI
python demo_ui.py

# Hoặc test trên ảnh
python use_model.py --source test_image.jpg \
    --model runs/detect/furniture_improved/weights/best.pt
```

---

## 📈 Kỳ vọng kết quả

| Metric | Hiện tại | Sau cải thiện | Tăng |
|--------|----------|---------------|------|
| mAP@50 | 49.5% | **65-75%** | +15-25% ✅ |
| Recall | 46.6% | **55-65%** | +10-20% ✅ |
| Precision | 61.5% | **65-75%** | +5-15% ✅ |

---

## ⚙️ Tuỳ chỉnh nếu cần

### GPU Out of Memory?

**Option 1: Giảm batch size**
```python
# Trong train_improved.py, sửa:
batch=8  # thay vì 16
```

**Option 2: Dùng model nhỏ hơn**
```bash
# Dùng YOLOv8s thay vì m
python train_improved.py
```

### Training quá chậm?

```python
# Giảm epochs
epochs=100  # thay vì 150

# Giảm workers
workers=4
```

### Kết quả vẫn chưa tốt?

1. **Kiểm tra class imbalance:**
   ```bash
   python analyze_dataset.py
   ```

2. **Thử model lớn hơn:**
   ```bash
   python train_advanced.py --size l
   ```

3. **Tăng epochs:**
   ```python
   epochs=250
   ```

---

## 🔍 Troubleshooting

### ❓ Không có GPU?

Training sẽ rất chậm trên CPU. Xem xét:
- Google Colab (free GPU)
- Kaggle Notebooks (free GPU)
- Cloud GPU (AWS, GCP, Lambda Labs)

### ❓ Model overfitting (train tốt, val kém)?

```python
# Tăng augmentation
mixup=0.2
copy_paste=0.15
label_smoothing=0.15
```

### ❓ Một số class detect kém?

```bash
# Phân tích xem class nào kém
python evaluate_model.py --model runs/detect/furniture_improved/weights/best.pt
```

Nếu class imbalance:
- Tăng augmentation cho class ít
- Thu thập thêm data cho class đó

---

## 📚 Đọc thêm

Chi tiết đầy đủ: [CACH_TANG_ACCURACY.md](CACH_TANG_ACCURACY.md)

---

## 🎯 Checklist

- [ ] Chạy `python analyze_dataset.py`
- [ ] Chạy `python train_improved.py` hoặc `python train_advanced.py --size m`
- [ ] Đợi training xong (2-3 giờ)
- [ ] Chạy `python compare_results.py`
- [ ] Test với `python demo_ui.py`

---

**Good luck! 🚀**

Nếu gặp vấn đề, hãy kiểm tra:
1. GPU có đủ RAM?
2. Dataset có vấn đề? (class imbalance?)
3. Đã dùng pretrained weights?
