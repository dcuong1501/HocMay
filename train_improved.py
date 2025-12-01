"""
Script train YOLOv8 với pretrained weights - CẢI THIỆN ACCURACY
"""

from ultralytics import YOLO
import torch

def train_improved():
    """
    Train với pretrained weights + model lớn hơn = Accuracy cao hơn
    """

    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"🖥️  Device: {device}")

    # ⭐ THAY ĐỔI 1: Dùng YOLOv8s (small) thay vì nano + PRETRAINED weights
    model = YOLO('yolov8s.pt')  # Tải pretrained weights từ COCO

    print("\n📋 Cải tiến:")
    print("✅ Dùng pretrained weights (COCO)")
    print("✅ Model YOLOv8s (lớn hơn nano)")
    print("✅ Tăng epochs lên 150")
    print("✅ Data augmentation mạnh hơn")

    results = model.train(
        data='room/HomeObjects-3K.yaml',
        epochs=150,                        # ⭐ Tăng epochs
        imgsz=640,
        batch=16,                          # Giảm xuống 8 nếu GPU không đủ RAM
        name='furniture_improved',
        patience=50,
        save=True,
        save_period=10,
        device=device,
        workers=8,
        project='runs/detect',
        exist_ok=True,

        # ⭐ PRETRAINED = True (mặc định khi load .pt file)
        pretrained=True,

        # Training settings
        optimizer='AdamW',                 # AdamW thường tốt hơn SGD
        verbose=True,
        seed=42,
        cos_lr=True,
        close_mosaic=10,
        amp=True,

        # Learning rate
        lr0=0.001,                         # Lower initial LR cho fine-tuning
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,

        # Loss gains
        box=7.5,
        cls=0.5,
        dfl=1.5,

        # ⭐ TĂNG DATA AUGMENTATION
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,                      # Tăng rotation
        translate=0.1,
        scale=0.9,                         # Tăng scale augmentation
        shear=2.0,                         # Thêm shear
        perspective=0.0001,                # Thêm perspective
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,                         # ⭐ Thêm mixup augmentation
        copy_paste=0.1,                    # ⭐ Thêm copy-paste augmentation

        # Label smoothing giúp generalization
        label_smoothing=0.1,
    )

    print("\n✅ Training hoàn thành!")
    print(f"📁 Kết quả: runs/detect/furniture_improved")

    # Validate
    metrics = model.val()
    print("\n📈 Metrics:")
    print(f"- mAP50: {metrics.box.map50:.4f}")
    print(f"- mAP50-95: {metrics.box.map:.4f}")
    print(f"- Precision: {metrics.box.mp:.4f}")
    print(f"- Recall: {metrics.box.mr:.4f}")

    return model, results, metrics


if __name__ == '__main__':
    print("🚀 Training với PRETRAINED WEIGHTS...\n")
    model, results, metrics = train_improved()
    print("\n🎉 Done!")
