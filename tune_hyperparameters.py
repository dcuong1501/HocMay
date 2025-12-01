"""
Tự động tìm hyperparameters tối ưu cho training from scratch
Sử dụng Ultralytics Tuner
"""

from ultralytics import YOLO


def tune_hyperparameters(model_size='s', iterations=30):
    """
    Tune hyperparameters tự động

    Args:
        model_size: 's', 'm', 'l'
        iterations: Số lần thử (mặc định 30, nhiều hơn = tốt hơn nhưng lâu hơn)
    """

    print("=" * 70)
    print("🔧 HYPERPARAMETER TUNING")
    print("=" * 70)
    print(f"\n⚙️  Configuration:")
    print(f"   Model: YOLOv8{model_size}")
    print(f"   Iterations: {iterations}")
    print(f"   Thời gian ước tính: {iterations * 0.5:.1f} giờ")
    print("\n" + "=" * 70)

    # Load model
    model = YOLO(f'yolov8{model_size}.yaml')

    # Tune hyperparameters
    # Ultralytics sẽ tự động thử các combinations khác nhau
    results = model.tune(
        data='room/HomeObjects-3K.yaml',
        epochs=50,                  # Mỗi iteration train 50 epochs
        iterations=iterations,       # Số iterations
        optimizer='SGD',
        plots=True,
        save=True,
        val=True,
        device='cuda' if __import__('torch').cuda.is_available() else 'cpu',

        # Search space cho các hyperparameters
        # Ultralytics sẽ tự động search trong các ranges này
        # lr0: 1e-5 to 1e-1
        # lrf: 0.01 to 1.0
        # momentum: 0.6 to 0.98
        # weight_decay: 0.0 to 0.001
        # warmup_epochs: 0.0 to 5.0
        # warmup_momentum: 0.0 to 0.95
        # box: 0.02 to 0.2
        # cls: 0.2 to 4.0
        # dfl: 0.4 to 6.0
        # hsv_h: 0.0 to 0.1
        # hsv_s: 0.0 to 0.9
        # hsv_v: 0.0 to 0.9
        # degrees: 0.0 to 45.0
        # translate: 0.0 to 0.9
        # scale: 0.0 to 0.95
        # shear: 0.0 to 10.0
        # perspective: 0.0 to 0.001
        # flipud: 0.0 to 1.0
        # fliplr: 0.0 to 1.0
        # mosaic: 0.0 to 1.0
        # mixup: 0.0 to 1.0
        # copy_paste: 0.0 to 1.0
    )

    print("\n" + "=" * 70)
    print("✅ TUNING HOÀN THÀNH!")
    print("=" * 70)

    print("\n📊 Best hyperparameters được lưu tại:")
    print(f"   runs/detect/tune/best_hyperparameters.yaml")

    print("\n💡 Bước tiếp theo:")
    print("   1. Copy best hyperparameters vào train script")
    print("   2. Train lại với hyperparameters tối ưu")
    print("   3. So sánh kết quả")

    return results


def quick_tune(model_size='s'):
    """
    Quick tune với ít iterations (nhanh hơn nhưng kém chính xác)
    """
    print("\n⚡ QUICK TUNE MODE")
    print("   Chạy 10 iterations (thay vì 30)")
    print("   Thời gian: ~5 giờ\n")
    return tune_hyperparameters(model_size, iterations=10)


def full_tune(model_size='s'):
    """
    Full tune với nhiều iterations (chậm hơn nhưng chính xác)
    """
    print("\n🔬 FULL TUNE MODE")
    print("   Chạy 50 iterations")
    print("   Thời gian: ~25 giờ")
    print("   Khuyến nghị chạy overnight\n")
    return tune_hyperparameters(model_size, iterations=50)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Tune hyperparameters')
    parser.add_argument('--size', type=str, default='s',
                       choices=['s', 'm', 'l'],
                       help='Model size (khuyến nghị: s)')
    parser.add_argument('--mode', type=str, default='normal',
                       choices=['quick', 'normal', 'full'],
                       help='Tuning mode: quick (10), normal (30), full (50)')

    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("🔧 HYPERPARAMETER TUNING")
    print("=" * 70)

    if args.mode == 'quick':
        results = quick_tune(args.size)
    elif args.mode == 'full':
        results = full_tune(args.size)
    else:
        results = tune_hyperparameters(args.size, iterations=30)

    print("\n🎉 DONE!")
