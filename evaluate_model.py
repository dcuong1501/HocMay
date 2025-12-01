"""
Đánh giá chi tiết performance của model
"""

from ultralytics import YOLO
import os
import json
from pathlib import Path


def evaluate_model(model_path='runs/detect/furniture_detector/weights/best.pt',
                  data_yaml='room/HomeObjects-3K.yaml'):
    """
    Đánh giá model trên validation set

    Args:
        model_path: Đường dẫn đến model
        data_yaml: Đường dẫn đến file config dataset
    """

    print("=" * 60)
    print("📊 ĐÁNH GIÁ MODEL")
    print("=" * 60)

    # Kiểm tra files
    if not os.path.exists(model_path):
        print(f"\n❌ Không tìm thấy model: {model_path}")
        return

    if not os.path.exists(data_yaml):
        print(f"\n❌ Không tìm thấy data config: {data_yaml}")
        return

    print(f"\n📦 Model: {model_path}")
    print(f"📂 Dataset: {data_yaml}")

    # Load model
    model = YOLO(model_path)

    # Validate
    print("\n🔍 Đang đánh giá trên validation set...\n")
    metrics = model.val(data=data_yaml, split='val', save_json=True, plots=True)

    # Hiển thị kết quả tổng quan
    print("\n" + "=" * 60)
    print("📈 KẾT QUẢ TỔNG QUAN")
    print("=" * 60)

    print(f"\n🎯 Box Metrics:")
    print(f"   • Precision:    {metrics.box.mp:.4f} ({metrics.box.mp*100:.2f}%)")
    print(f"   • Recall:       {metrics.box.mr:.4f} ({metrics.box.mr*100:.2f}%)")
    print(f"   • mAP@50:       {metrics.box.map50:.4f} ({metrics.box.map50*100:.2f}%)")
    print(f"   • mAP@50-95:    {metrics.box.map:.4f} ({metrics.box.map*100:.2f}%)")

    # Per-class metrics
    print(f"\n📋 METRICS THEO TỪNG CLASS:")
    print("-" * 60)
    print(f"{'Class':<20} {'Precision':<12} {'Recall':<12} {'mAP@50':<12}")
    print("-" * 60)

    for i, name in model.names.items():
        try:
            precision = metrics.box.p[i]
            recall = metrics.box.r[i]
            map50 = metrics.box.ap50[i]

            print(f"{name:<20} {precision:.4f}       {recall:.4f}       {map50:.4f}")
        except:
            pass

    print("-" * 60)

    # Chi tiết theo class
    print(f"\n🔍 CHI TIẾT THEO CLASS:")
    print("=" * 60)

    for i, name in model.names.items():
        try:
            precision = metrics.box.p[i]
            recall = metrics.box.r[i]
            map50 = metrics.box.ap50[i]
            map75 = metrics.box.ap[i]

            print(f"\n📌 {name.upper()}")
            print(f"   Precision:  {precision:.4f} ({precision*100:.2f}%)")
            print(f"   Recall:     {recall:.4f} ({recall*100:.2f}%)")
            print(f"   mAP@50:     {map50:.4f} ({map50*100:.2f}%)")
            print(f"   mAP@50-95:  {map75:.4f} ({map75*100:.2f}%)")

            # Đánh giá
            if map50 >= 0.8:
                status = "✅ Rất tốt"
            elif map50 >= 0.6:
                status = "✓ Tốt"
            elif map50 >= 0.4:
                status = "⚠️  Trung bình"
            else:
                status = "❌ Cần cải thiện"

            print(f"   Status:     {status}")
        except:
            pass

    # Model info
    print(f"\n" + "=" * 60)
    print("ℹ️  THÔNG TIN MODEL")
    print("=" * 60)

    # Đếm parameters (ước tính)
    try:
        import torch
        model_pt = torch.load(model_path, map_location='cpu')
        total_params = sum(p.numel() for p in model_pt['model'].parameters())
        trainable_params = sum(p.numel() for p in model_pt['model'].parameters() if p.requires_grad)

        print(f"\n📊 Parameters:")
        print(f"   Total:      {total_params:,}")
        print(f"   Trainable:  {trainable_params:,}")
    except:
        pass

    # File size
    file_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
    print(f"\n💾 Model size: {file_size:.2f} MB")

    # Kết luận
    print(f"\n" + "=" * 60)
    print("💡 KẾT LUẬN")
    print("=" * 60)

    avg_map50 = metrics.box.map50
    avg_map = metrics.box.map

    print(f"\nModel có mAP@50 = {avg_map50:.4f} ({avg_map50*100:.2f}%)")

    if avg_map50 >= 0.7:
        print("✅ Model hoạt động RẤT TỐT!")
        print("   → Có thể deploy production")
    elif avg_map50 >= 0.5:
        print("✓ Model hoạt động TốT")
        print("   → Có thể sử dụng, nhưng nên tiếp tục train để cải thiện")
    elif avg_map50 >= 0.3:
        print("⚠️  Model hoạt động TRUNG BÌNH")
        print("   → Nên train thêm epochs hoặc dùng model lớn hơn")
    else:
        print("❌ Model hoạt động CHƯA TỐT")
        print("   → Cần train lại với:")
        print("      • Nhiều epochs hơn (200-300)")
        print("      • Model lớn hơn (yolov8m, yolov8l)")
        print("      • Hoặc dùng pretrained weights")

    print(f"\n📁 Kết quả chi tiết lưu tại:")
    val_dir = Path(model_path).parent.parent / 'val'
    if val_dir.exists():
        print(f"   {val_dir}")
    else:
        print(f"   runs/detect/furniture_detector/val")

    print("\n" + "=" * 60)


def compare_models(model_paths, data_yaml='room/HomeObjects-3K.yaml'):
    """
    So sánh nhiều models

    Args:
        model_paths: List đường dẫn đến các models
        data_yaml: Đường dẫn đến file config dataset
    """

    print("=" * 60)
    print("🔄 SO SÁNH MODELS")
    print("=" * 60)

    results = []

    for model_path in model_paths:
        if not os.path.exists(model_path):
            print(f"⚠️  Skip: {model_path} (không tồn tại)")
            continue

        print(f"\n📦 Evaluating: {model_path}")
        model = YOLO(model_path)
        metrics = model.val(data=data_yaml, split='val', verbose=False)

        results.append({
            'path': model_path,
            'name': Path(model_path).stem,
            'map50': metrics.box.map50,
            'map': metrics.box.map,
            'precision': metrics.box.mp,
            'recall': metrics.box.mr
        })

    # Hiển thị bảng so sánh
    print("\n" + "=" * 60)
    print("📊 BẢNG SO SÁNH")
    print("=" * 60)
    print(f"\n{'Model':<15} {'mAP@50':<12} {'mAP@50-95':<12} {'Precision':<12} {'Recall':<12}")
    print("-" * 60)

    for result in results:
        print(f"{result['name']:<15} {result['map50']:.4f}       "
              f"{result['map']:.4f}       {result['precision']:.4f}       {result['recall']:.4f}")

    # Tìm best model
    if results:
        best = max(results, key=lambda x: x['map50'])
        print("\n✨ Best model:")
        print(f"   {best['path']}")
        print(f"   mAP@50: {best['map50']:.4f} ({best['map50']*100:.2f}%)")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Đánh giá model')

    parser.add_argument('--model', type=str,
                       default='runs/detect/furniture_detector/weights/best.pt',
                       help='Đường dẫn đến model')

    parser.add_argument('--data', type=str,
                       default='room/HomeObjects-3K.yaml',
                       help='Đường dẫn đến data config')

    parser.add_argument('--compare', nargs='+',
                       help='So sánh nhiều models (cách nhau bởi space)')

    args = parser.parse_args()

    if args.compare:
        compare_models(args.compare, args.data)
    else:
        evaluate_model(args.model, args.data)
