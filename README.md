# 🏠 Furniture Detector - YOLOv8

Detect 12 loại nội thất trong ảnh/video sử dụng YOLOv8.

## 📋 Classes (12 loại)

```
0: bed           (giường)
1: sofa          (ghế sofa)
2: chair         (ghế)
3: table         (bàn)
4: lamp          (đèn)
5: tv            (tivi)
6: laptop        (máy tính xách tay)
7: wardrobe      (tủ quần áo)
8: window        (cửa sổ)
9: door          (cửa)
10: potted plant (cây cảnh)
11: photo frame  (khung ảnh)
```

## 🚀 Quick Start

### 1. Cài đặt

```bash
pip install -r requirements.txt
```

### 2. Kiểm tra dataset

```bash
python check_dataset.py
```

### 3. Train model

```bash
python train.py
```

### 4. Demo với UI (Khuyến nghị)

```bash
python demo_ui.py
```

Hoặc demo đơn giản (terminal):

```bash
python demo.py
```

## 📖 Documentation

### Sử dụng model

- **[HUONG_DAN_SU_DUNG.md](HUONG_DAN_SU_DUNG.md)** - Hướng dẫn chi tiết sử dụng model
- **[README_TRAIN.md](README_TRAIN.md)** - Hướng dẫn training cơ bản

### 🎯 Tăng Accuracy

- **[QUICK_COMPARISON.md](QUICK_COMPARISON.md)** - ⚖️ So sánh Pretrained vs From Scratch
- **[QUICK_START_IMPROVE.md](QUICK_START_IMPROVE.md)** - ⚡ Quick start với pretrained (Khuyến nghị)
- **[CACH_TANG_ACCURACY.md](CACH_TANG_ACCURACY.md)** - 📚 Hướng dẫn tăng accuracy với pretrained
- **[TRAIN_FROM_SCRATCH_GUIDE.md](TRAIN_FROM_SCRATCH_GUIDE.md)** - 🔥 Hướng dẫn train from scratch

## 🔧 Scripts

| Script | Mô tả |
|--------|-------|
| `train.py` | Train model từ đầu (baseline) |
| **`train_improved.py`** | **⭐ Train với pretrained weights (YOLOv8s) - Khuyến nghị** |
| **`train_advanced.py`** | **⭐ Train với pretrained (YOLOv8m/l/x)** |
| **`train_from_scratch_improved.py`** | **🔥 Train from scratch với cải tiến** |
| `demo_ui.py` | **Demo với UI (Gradio) - Khuyến nghị** |
| `demo.py` | Demo nhanh (terminal only) |
| `use_model.py` | Sử dụng model cho ảnh/video/webcam |
| `predict.py` | Predict với nhiều options |
| `evaluate_model.py` | Đánh giá chi tiết model |
| **`analyze_dataset.py`** | **Phân tích dataset (class imbalance, etc.)** |
| **`compare_results.py`** | **So sánh nhiều models** |
| **`tune_hyperparameters.py`** | **Tự động tune hyperparameters** |
| `export_model.py` | Export sang ONNX, TFLite, etc. |
| `check_dataset.py` | Kiểm tra và visualize dataset |

## 📊 Dataset

- **Train**: 2285 images
- **Val**: 404 images
- **Format**: YOLO format
- **Source**: HomeObjects-3K dataset

## 🎯 Usage Examples

```bash
# Detect ảnh
python use_model.py --mode image --source image.jpg

# Detect từ webcam
python use_model.py --mode webcam

# Đánh giá model
python evaluate_model.py

# Export sang ONNX
python export_model.py --format onnx
```

## 📈 Results

Xem kết quả training tại: `runs/detect/furniture_detector/`

---

**Happy Detecting! 🚀**
