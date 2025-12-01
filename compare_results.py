"""
So sánh kết quả giữa model cũ và model mới
"""

from ultralytics import YOLO
import pandas as pd
import matplotlib.pyplot as plt
import os


def compare_models():
    """So sánh các models đã train"""

    print("=" * 70)
    print("🔄 SO SÁNH MODELS")
    print("=" * 70)

    # Danh sách models cần so sánh
    models = {
        'Current (YOLOv8n scratch)': 'runs/detect/furniture_detector/weights/best.pt',
        'Improved (YOLOv8s pretrained)': 'runs/detect/furniture_improved/weights/best.pt',
        'Advanced (YOLOv8m pretrained)': 'runs/detect/furniture_yolov8m/weights/best.pt',
    }

    results = []
    data_yaml = 'room/HomeObjects-3K.yaml'

    for name, path in models.items():
        if not os.path.exists(path):
            print(f"⚠️  Skip: {name} (chưa train)")
            continue

        print(f"\n📦 Evaluating: {name}")
        model = YOLO(path)
        metrics = model.val(data=data_yaml, split='val', verbose=False)

        # Lấy file size
        size_mb = os.path.getsize(path) / (1024 * 1024)

        results.append({
            'Model': name,
            'mAP@50': metrics.box.map50,
            'mAP@50-95': metrics.box.map,
            'Precision': metrics.box.mp,
            'Recall': metrics.box.mr,
            'Size (MB)': size_mb
        })

        print(f"   ✅ mAP@50: {metrics.box.map50:.4f}")

    if not results:
        print("\n❌ Không tìm thấy model nào để so sánh")
        print("\n💡 Hãy train model mới:")
        print("   python train_improved.py")
        return

    # Tạo DataFrame
    df = pd.DataFrame(results)

    # Hiển thị bảng
    print("\n" + "=" * 70)
    print("📊 BẢNG SO SÁNH")
    print("=" * 70)
    print()
    print(df.to_string(index=False))

    # Tính improvement
    if len(results) >= 2:
        baseline = results[0]
        best = max(results[1:], key=lambda x: x['mAP@50'])

        print("\n" + "=" * 70)
        print("📈 CẢI THIỆN")
        print("=" * 70)

        map_improvement = (best['mAP@50'] - baseline['mAP@50']) / baseline['mAP@50'] * 100
        recall_improvement = (best['Recall'] - baseline['Recall']) / baseline['Recall'] * 100

        print(f"\n   mAP@50:    {baseline['mAP@50']:.4f} → {best['mAP@50']:.4f}")
        print(f"              (+{map_improvement:+.1f}%) {'✅' if map_improvement > 0 else '❌'}")

        print(f"\n   Recall:    {baseline['Recall']:.4f} → {best['Recall']:.4f}")
        print(f"              (+{recall_improvement:+.1f}%) {'✅' if recall_improvement > 0 else '❌'}")

        print(f"\n   Precision: {baseline['Precision']:.4f} → {best['Precision']:.4f}")

    # Visualize
    visualize_comparison(df)

    print("\n" + "=" * 70)
    print("💡 KẾT LUẬN")
    print("=" * 70)

    if len(results) >= 2:
        if map_improvement > 15:
            print("\n✅ CẢI THIỆN ĐÁNG KỂ!")
            print("   → Pretrained weights + model lớn hơn giúp rất nhiều")
        elif map_improvement > 5:
            print("\n✓ Cải thiện tốt")
            print("   → Cân nhắc train thêm epochs hoặc dùng model lớn hơn")
        else:
            print("\n⚠️  Cải thiện chưa rõ rệt")
            print("   → Kiểm tra dataset (class imbalance?)")
            print("   → Thử tăng epochs hoặc data augmentation")

        # Recommendations
        best_model = max(results, key=lambda x: x['mAP@50'])
        print(f"\n🏆 Best model: {best_model['Model']}")
        print(f"   mAP@50: {best_model['mAP@50']:.4f} ({best_model['mAP@50']*100:.1f}%)")

        if best_model['mAP@50'] >= 0.7:
            print("\n✅ Model rất tốt, có thể deploy!")
        elif best_model['mAP@50'] >= 0.5:
            print("\n✓ Model khá tốt, có thể dùng được")
            print("💡 Gợi ý cải thiện thêm:")
            print("   - Train thêm epochs")
            print("   - Dùng model lớn hơn")
            print("   - Thu thập thêm data")
        else:
            print("\n⚠️  Model cần cải thiện")
            print("💡 Gợi ý:")
            print("   - Đảm bảo đã dùng pretrained weights")
            print("   - Dùng YOLOv8m thay vì YOLOv8n/s")
            print("   - Kiểm tra dataset (python analyze_dataset.py)")

    print("\n" + "=" * 70)


def visualize_comparison(df):
    """Vẽ biểu đồ so sánh"""

    if df.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # mAP@50
    axes[0, 0].barh(df['Model'], df['mAP@50'], color='steelblue')
    axes[0, 0].set_xlabel('mAP@50')
    axes[0, 0].set_title('mAP@50 Comparison')
    axes[0, 0].grid(axis='x', alpha=0.3)
    for i, v in enumerate(df['mAP@50']):
        axes[0, 0].text(v, i, f' {v:.3f}', va='center')

    # mAP@50-95
    axes[0, 1].barh(df['Model'], df['mAP@50-95'], color='coral')
    axes[0, 1].set_xlabel('mAP@50-95')
    axes[0, 1].set_title('mAP@50-95 Comparison')
    axes[0, 1].grid(axis='x', alpha=0.3)
    for i, v in enumerate(df['mAP@50-95']):
        axes[0, 1].text(v, i, f' {v:.3f}', va='center')

    # Precision vs Recall
    axes[1, 0].scatter(df['Recall'], df['Precision'], s=200, alpha=0.6, c=range(len(df)), cmap='viridis')
    for i, model in enumerate(df['Model']):
        axes[1, 0].annotate(model, (df['Recall'][i], df['Precision'][i]),
                           xytext=(5, 5), textcoords='offset points', fontsize=8)
    axes[1, 0].set_xlabel('Recall')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].set_title('Precision vs Recall')
    axes[1, 0].grid(alpha=0.3)

    # Model Size
    axes[1, 1].barh(df['Model'], df['Size (MB)'], color='lightgreen')
    axes[1, 1].set_xlabel('Size (MB)')
    axes[1, 1].set_title('Model Size')
    axes[1, 1].grid(axis='x', alpha=0.3)
    for i, v in enumerate(df['Size (MB)']):
        axes[1, 1].text(v, i, f' {v:.1f} MB', va='center')

    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
    print(f"\n📊 Đã lưu biểu đồ: model_comparison.png")


if __name__ == '__main__':
    compare_models()
