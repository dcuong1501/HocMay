"""
Train với YOLOv8m hoặc YOLOv8l cho accuracy tối đa
CHỈ DÙNG KHI CÓ GPU MẠNH
"""

from ultralytics import YOLO
import torch

def train_advanced(model_size='m'):
    """
    Train với model size lớn hơn

    Args:
        model_size: 'n', 's', 'm', 'l', 'x'
                   n (nano) - nhanh nhất, accuracy thấp
                   s (small) - cân bằng
                   m (medium) - accuracy tốt ⭐ Khuyến nghị
                   l (large) - accuracy rất tốt, cần GPU mạnh
                   x (xlarge) - accuracy tốt nhất, rất chậm
    """

    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"🖥️  Device: {device}")

    # Chọn model size
    model_file = f'yolov8{model_size}.pt'
    print(f"\n📦 Model: {model_file}")

    # Tự động điều chỉnh batch size theo model size
    batch_sizes = {
        'n': 32,
        's': 16,
        'm': 8,   # ⭐ Medium model cần GPU ~6-8GB
        'l': 4,   # Large model cần GPU ~10-12GB
        'x': 2    # XLarge model cần GPU ~16GB+
    }
    batch = batch_sizes.get(model_size, 8)

    model = YOLO(model_file)

    print(f"\n⚙️  Settings:")
    print(f"   Model: YOLOv8{model_size}")
    print(f"   Batch size: {batch}")
    print(f"   Epochs: 200")
    print(f"   Pretrained: Yes")

    results = model.train(
        data='room/HomeObjects-3K.yaml',
        epochs=200,                        # Tăng lên 200 epochs
        imgsz=640,
        batch=batch,
        name=f'furniture_yolov8{model_size}',
        patience=50,
        save=True,
        save_period=10,
        device=device,
        workers=8,
        project='runs/detect',
        exist_ok=True,

        # Fine-tuning settings
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,

        # Data augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.9,
        shear=2.0,
        perspective=0.0001,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.1,

        # Other settings
        cos_lr=True,
        label_smoothing=0.1,
        close_mosaic=10,
        amp=True,
    )

    print(f"\n✅ Training complete!")
    print(f"📁 Results: runs/detect/furniture_yolov8{model_size}")

    metrics = model.val()
    print(f"\n📈 Final Metrics:")
    print(f"   mAP@50:    {metrics.box.map50:.4f} ({metrics.box.map50*100:.2f}%)")
    print(f"   mAP@50-95: {metrics.box.map:.4f} ({metrics.box.map*100:.2f}%)")
    print(f"   Precision: {metrics.box.mp:.4f} ({metrics.box.mp*100:.2f}%)")
    print(f"   Recall:    {metrics.box.mr:.4f} ({metrics.box.mr*100:.2f}%)")

    return model, results, metrics


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=str, default='m',
                       choices=['n', 's', 'm', 'l', 'x'],
                       help='Model size: n/s/m/l/x')
    args = parser.parse_args()

    print(f"🚀 Training YOLOv8{args.size} với pretrained weights...\n")

    if args.size in ['l', 'x']:
        print("⚠️  WARNING: Model size lớn, cần GPU mạnh!")
        print("   Nếu bị out of memory, giảm batch size hoặc dùng model nhỏ hơn\n")

    model, results, metrics = train_advanced(args.size)
    print("\n🎉 Done!")
