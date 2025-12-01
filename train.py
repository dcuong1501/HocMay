"""
Script để train YOLO model detect 12 loại nội thất
- bed, sofa, chair, table, lamp, tv, laptop, wardrobe, window, door, potted plant, photo frame
"""

from ultralytics import YOLO
import torch
import os

def train_furniture_detector():
    """
    Train YOLOv8 model từ đầu để detect 12 loại nội thất
    """

    # Kiểm tra GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🖥️  Sử dụng device: {device}")

    # Khởi tạo model YOLOv8 từ đầu
    # Có thể chọn các size khác nhau: yolov8n.yaml (nano), yolov8s.yaml (small),
    # yolov8m.yaml (medium), yolov8l.yaml (large), yolov8x.yaml (xlarge)
    model = YOLO('yolov8n.yaml')  # Bắt đầu với model nano (nhẹ nhất)

    print("\n📋 Thông tin training:")
    print("- Model: YOLOv8n (nano)")
    print("- Dataset: HomeObjects-3K")
    print("- Classes: 12 loại nội thất")
    print("- Train images: 2285")
    print("- Val images: 404")

    # Cấu hình training
    results = model.train(
        data='room/HomeObjects-3K.yaml',  # Đường dẫn đến file config dataset
        epochs=100,                        # Số epochs (có thể tăng lên 200-300)
        imgsz=640,                         # Kích thước ảnh input
        batch=16,                          # Batch size (giảm nếu GPU không đủ RAM)
        name='furniture_detector',         # Tên của experiment
        patience=50,                       # Early stopping patience
        save=True,                         # Lưu checkpoint
        save_period=10,                    # Lưu checkpoint mỗi 10 epochs
        device=device,                     # GPU hoặc CPU
        workers=8,                         # Số workers cho dataloader
        project='runs/detect',             # Thư mục lưu kết quả
        exist_ok=True,                     # Cho phép ghi đè folder cũ
        pretrained=False,                  # Không dùng pretrained weights
        optimizer='auto',                  # Tự động chọn optimizer
        verbose=True,                      # Hiển thị chi tiết
        seed=42,                           # Random seed
        deterministic=True,                # Reproducible results
        single_cls=False,                  # Multi-class detection
        rect=False,                        # Rectangular training
        cos_lr=True,                       # Cosine learning rate scheduler
        close_mosaic=10,                   # Tắt mosaic augmentation ở 10 epochs cuối
        amp=True,                          # Automatic Mixed Precision training
        fraction=1.0,                      # Sử dụng 100% dataset
        profile=False,                     # Không profile ONNX
        freeze=None,                       # Không freeze layers
        lr0=0.01,                          # Initial learning rate
        lrf=0.01,                          # Final learning rate (lr0 * lrf)
        momentum=0.937,                    # SGD momentum
        weight_decay=0.0005,               # Optimizer weight decay
        warmup_epochs=3.0,                 # Warmup epochs
        warmup_momentum=0.8,               # Warmup momentum
        warmup_bias_lr=0.1,                # Warmup bias lr
        box=7.5,                           # Box loss gain
        cls=0.5,                           # Class loss gain
        dfl=1.5,                           # DFL loss gain
        pose=12.0,                         # Pose loss gain (unused)
        kobj=1.0,                          # Keypoint obj loss gain (unused)
        label_smoothing=0.0,               # Label smoothing epsilon
        nbs=64,                            # Nominal batch size
        hsv_h=0.015,                       # Hue augmentation
        hsv_s=0.7,                         # Saturation augmentation
        hsv_v=0.4,                         # Value augmentation
        degrees=0.0,                       # Rotation augmentation (-deg to +deg)
        translate=0.1,                     # Translation augmentation (+/- fraction)
        scale=0.5,                         # Scaling augmentation (+/- gain)
        shear=0.0,                         # Shear augmentation (-deg to +deg)
        perspective=0.0,                   # Perspective augmentation
        flipud=0.0,                        # Vertical flip augmentation probability
        fliplr=0.5,                        # Horizontal flip augmentation probability
        mosaic=1.0,                        # Mosaic augmentation probability
        mixup=0.0,                         # Mixup augmentation probability
        copy_paste=0.0,                    # Copy-paste augmentation probability
    )

    print("\n✅ Training hoàn thành!")
    print(f"📁 Kết quả lưu tại: runs/detect/furniture_detector")
    print(f"🏆 Best model: runs/detect/furniture_detector/weights/best.pt")
    print(f"📊 Last model: runs/detect/furniture_detector/weights/last.pt")

    # Đánh giá model trên validation set
    print("\n🔍 Đang đánh giá model trên validation set...")
    metrics = model.val()

    print("\n📈 Metrics:")
    print(f"- mAP50: {metrics.box.map50:.4f}")
    print(f"- mAP50-95: {metrics.box.map:.4f}")
    print(f"- Precision: {metrics.box.mp:.4f}")
    print(f"- Recall: {metrics.box.mr:.4f}")

    return model, results, metrics


if __name__ == '__main__':
    # Chạy training
    print("🚀 Bắt đầu training model detect nội thất...\n")
    model, results, metrics = train_furniture_detector()

    print("\n🎉 Hoàn thành! Model đã sẵn sàng để sử dụng.")
    print("\n💡 Hướng dẫn sử dụng model:")
    print("   python predict.py --source <đường_dẫn_ảnh>")
