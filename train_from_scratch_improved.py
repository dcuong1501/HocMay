"""
Train YOLOv8 FROM SCRATCH với các cải tiến để tăng accuracy
- Model lớn hơn (YOLOv8s hoặc YOLOv8m)
- Epochs nhiều hơn (200-300)
- Data augmentation mạnh
- Hyperparameters tối ưu
"""

from ultralytics import YOLO
import torch


def train_from_scratch_improved(model_size='s'):
    """
    Train from scratch với các cải tiến

    Args:
        model_size: 'n', 's', 'm', 'l', 'x'
                   s (small) - Khuyến nghị cho from scratch ⭐
                   m (medium) - Nếu có GPU mạnh ⭐⭐
    """

    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"🖥️  Device: {device}")

    # Load YAML architecture (train from scratch)
    model_yaml = f'yolov8{model_size}.yaml'
    model = YOLO(model_yaml)

    print("\n" + "=" * 70)
    print("🚀 TRAIN FROM SCRATCH - IMPROVED")
    print("=" * 70)
    print(f"\n⚙️  Configuration:")
    print(f"   Model: YOLOv8{model_size} (architecture only)")
    print(f"   Pretrained: ❌ NO (train from scratch)")
    print(f"   Epochs: 250 (cao hơn vì from scratch)")
    print(f"   Augmentation: ✅ STRONG")
    print(f"   Learning rate: Optimized for from scratch")

    # Batch size theo model size
    batch_sizes = {
        'n': 32,
        's': 16,
        'm': 8,
        'l': 4,
        'x': 2
    }
    batch = batch_sizes.get(model_size, 16)

    print(f"   Batch size: {batch}")
    print("\n" + "=" * 70)

    results = model.train(
        data='room/HomeObjects-3K.yaml',

        # ⭐ EPOCHS CAO HƠN cho from scratch
        epochs=250,                        # 250 thay vì 100
        imgsz=640,
        batch=batch,
        name=f'furniture_scratch_{model_size}',
        patience=80,                       # Patience cao hơn
        save=True,
        save_period=20,                    # Lưu mỗi 20 epochs
        device=device,
        workers=8,
        project='runs/detect',
        exist_ok=True,

        # ⭐ KHÔNG DÙNG PRETRAINED
        pretrained=False,

        # ⭐ OPTIMIZER - SGD tốt hơn cho from scratch
        optimizer='SGD',                   # SGD thường tốt hơn AdamW cho from scratch
        verbose=True,
        seed=42,
        deterministic=True,

        # ⭐ LEARNING RATE - Cao hơn cho from scratch
        lr0=0.01,                          # Higher initial LR (0.01 thay vì 0.001)
        lrf=0.01,                          # Final LR
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5.0,                 # Warmup dài hơn (5 thay vì 3)
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,

        # Learning rate scheduler
        cos_lr=True,                       # Cosine LR scheduler

        # ⭐ LOSS GAINS - Điều chỉnh cho furniture detection
        box=7.5,                           # Box loss
        cls=0.5,                           # Classification loss
        dfl=1.5,                           # DFL loss

        # ⭐ DATA AUGMENTATION - RẤT MẠNH
        # Color augmentation
        hsv_h=0.02,                        # Hue (tăng lên 0.02)
        hsv_s=0.7,                         # Saturation
        hsv_v=0.4,                         # Value

        # Geometric augmentation
        degrees=15.0,                      # ⭐ Rotation ±15° (tăng từ 0)
        translate=0.2,                     # ⭐ Translation ±20% (tăng từ 0.1)
        scale=0.9,                         # ⭐ Scale 0.1x-1.9x (tăng từ 0.5)
        shear=3.0,                         # ⭐ Shear ±3° (tăng từ 0)
        perspective=0.0005,                # ⭐ Perspective (tăng từ 0)
        flipud=0.0,                        # Vertical flip (tắt)
        fliplr=0.5,                        # Horizontal flip 50%

        # Advanced augmentation
        mosaic=1.0,                        # Mosaic (ghép 4 ảnh)
        mixup=0.2,                         # ⭐ Mixup (blend 2 ảnh) - tăng lên 0.2
        copy_paste=0.15,                   # ⭐ Copy-paste objects - tăng lên 0.15

        # Other augmentation
        auto_augment='randaugment',        # ⭐ Auto augmentation
        erasing=0.4,                       # ⭐ Random erasing
        crop_fraction=1.0,                 # Crop fraction

        # ⭐ REGULARIZATION
        label_smoothing=0.1,               # Label smoothing
        nbs=64,                            # Nominal batch size
        overlap_mask=True,                 # Overlap mask
        mask_ratio=4,                      # Mask downsample ratio
        dropout=0.0,                       # Dropout (0 for detection)

        # Mosaic và mixup settings
        close_mosaic=15,                   # Tắt mosaic ở 15 epochs cuối

        # Mixed precision
        amp=True,                          # Automatic Mixed Precision

        # Multi-scale training
        fraction=1.0,                      # Use 100% of dataset
        profile=False,
        freeze=None,

        # Cache images for faster training (nếu RAM đủ)
        cache=False,                       # Set True nếu RAM > 16GB
    )

    print("\n" + "=" * 70)
    print("✅ TRAINING HOÀN THÀNH!")
    print("=" * 70)
    print(f"\n📁 Kết quả lưu tại: runs/detect/furniture_scratch_{model_size}")
    print(f"🏆 Best model: runs/detect/furniture_scratch_{model_size}/weights/best.pt")

    # Validate
    print("\n🔍 Đang đánh giá model trên validation set...")
    metrics = model.val()

    print("\n" + "=" * 70)
    print("📈 KẾT QUẢ")
    print("=" * 70)
    print(f"\n   mAP@50:    {metrics.box.map50:.4f} ({metrics.box.map50*100:.2f}%)")
    print(f"   mAP@50-95: {metrics.box.map:.4f} ({metrics.box.map*100:.2f}%)")
    print(f"   Precision: {metrics.box.mp:.4f} ({metrics.box.mp*100:.2f}%)")
    print(f"   Recall:    {metrics.box.mr:.4f} ({metrics.box.mr*100:.2f}%)")

    # So sánh với baseline
    baseline_map50 = 0.495  # Current result
    improvement = (metrics.box.map50 - baseline_map50) / baseline_map50 * 100

    print("\n" + "=" * 70)
    print("📊 SO SÁNH VỚI BASELINE")
    print("=" * 70)
    print(f"\n   Baseline (YOLOv8n):  49.5% mAP@50")
    print(f"   Current (YOLOv8{model_size}):   {metrics.box.map50*100:.1f}% mAP@50")
    print(f"   Improvement:         {improvement:+.1f}%")

    if improvement > 10:
        print("\n   ✅ CẢI THIỆN ĐÁNG KỂ!")
    elif improvement > 5:
        print("\n   ✓ Cải thiện tốt")
    elif improvement > 0:
        print("\n   → Cải thiện nhẹ")
    else:
        print("\n   ⚠️  Cần điều chỉnh thêm")

    print("\n" + "=" * 70)

    return model, results, metrics


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train from scratch with improvements')
    parser.add_argument('--size', type=str, default='s',
                       choices=['n', 's', 'm', 'l', 'x'],
                       help='Model size: n/s/m/l/x (khuyến nghị: s hoặc m)')
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print(f"🚀 TRAINING YOLOv8{args.size.upper()} FROM SCRATCH")
    print("=" * 70)

    if args.size in ['l', 'x']:
        print("\n⚠️  WARNING: Model rất lớn!")
        print("   - Cần GPU mạnh (16GB+ VRAM)")
        print("   - Training sẽ rất lâu (10+ giờ)")
        print("   - Xem xét dùng YOLOv8m thay thế\n")

    if args.size == 'n':
        print("\n💡 GỢI Ý:")
        print("   YOLOv8n quá nhỏ cho from scratch training")
        print("   Khuyến nghị dùng YOLOv8s (-size s) hoặc YOLOv8m (-size m)\n")

    print("Bắt đầu training...\n")
    model, results, metrics = train_from_scratch_improved(args.size)

    print("\n🎉 HOÀN THÀNH!")
    print("\n💡 Bước tiếp theo:")
    print(f"   1. So sánh kết quả: python compare_results.py")
    print(f"   2. Test model: python demo_ui.py")
    print(f"   3. Đánh giá chi tiết: python evaluate_model.py --model runs/detect/furniture_scratch_{args.size}/weights/best.pt")
