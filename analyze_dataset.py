"""
Phân tích chi tiết dataset để tìm vấn đề
- Class imbalance
- Chất lượng annotations
- Phân bố object size
"""

import os
import yaml
from collections import Counter
import matplotlib.pyplot as plt


def analyze_dataset(yaml_path='room/HomeObjects-3K.yaml'):
    """Phân tích dataset chi tiết"""

    print("=" * 70)
    print("🔍 PHÂN TÍCH DATASET CHI TIẾT")
    print("=" * 70)

    # Load config
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)

    dataset_path = config['path']
    train_path = config['train']
    val_path = config['val']
    classes = config['names']

    # Paths
    train_label_dir = os.path.join(dataset_path, train_path.replace('images', 'labels'))
    val_label_dir = os.path.join(dataset_path, val_path.replace('images', 'labels'))

    # Phân tích train set
    print("\n📊 PHÂN TÍCH TRAIN SET")
    print("-" * 70)
    train_stats = analyze_split(train_label_dir, classes, "Train")

    # Phân tích val set
    print("\n📊 PHÂN TÍCH VAL SET")
    print("-" * 70)
    val_stats = analyze_split(val_label_dir, classes, "Val")

    # Tìm class imbalance
    print("\n⚠️  CLASS IMBALANCE CHECK")
    print("-" * 70)

    train_counts = train_stats['class_counts']
    if train_counts:
        max_count = max(train_counts.values())
        min_count = min(train_counts.values())
        ratio = max_count / min_count if min_count > 0 else 0

        print(f"   Nhiều nhất: {max_count} instances")
        print(f"   Ít nhất: {min_count} instances")
        print(f"   Tỉ lệ: {ratio:.2f}x\n")

        if ratio > 10:
            print("   ❌ IMBALANCE NGHIÊM TRỌNG (>10x)")
            print("   → Cần data augmentation hoặc class weighting")
        elif ratio > 5:
            print("   ⚠️  Imbalance vừa phải (5-10x)")
            print("   → Nên cân nhắc augmentation")
        else:
            print("   ✅ Cân bằng tốt (<5x)")

        # Top 5 và bottom 5 classes
        sorted_classes = sorted(train_counts.items(), key=lambda x: x[1], reverse=True)

        print("\n   📈 Top 5 classes nhiều nhất:")
        for cls_id, count in sorted_classes[:5]:
            cls_name = classes.get(cls_id, 'unknown')
            print(f"      {cls_name:<15} {count:>5} instances")

        print("\n   📉 Top 5 classes ít nhất:")
        for cls_id, count in sorted_classes[-5:]:
            cls_name = classes.get(cls_id, 'unknown')
            print(f"      {cls_name:<15} {count:>5} instances")

    # Visualize distribution
    visualize_distribution(train_stats, val_stats, classes)

    # Recommendations
    print("\n" + "=" * 70)
    print("💡 GỢI Ý CẢI THIỆN")
    print("=" * 70)

    avg_objects = train_stats['total_objects'] / train_stats['total_images']
    print(f"\n📊 Thống kê:")
    print(f"   Trung bình {avg_objects:.1f} objects/image")

    if ratio > 10:
        print("\n1️⃣  CLASS IMBALANCE - Ưu tiên cao")
        print("   → Tăng augmentation cho classes ít")
        print("   → Dùng weighted loss")
        print("   → Thu thập thêm data cho classes thiếu")

    if avg_objects < 2:
        print("\n2️⃣  ÍT OBJECTS/IMAGE")
        print("   → Mosaic augmentation sẽ giúp ích")
        print("   → Copy-paste augmentation")

    if train_stats['total_images'] < 1000:
        print("\n3️⃣  DATASET NHỎ")
        print("   → BẮT BUỘC dùng pretrained weights")
        print("   → Tăng data augmentation")
        print("   → Xem xét thu thập thêm data")

    print("\n" + "=" * 70)


def analyze_split(label_dir, classes, split_name):
    """Phân tích một split (train/val)"""

    if not os.path.exists(label_dir):
        print(f"❌ Không tìm thấy: {label_dir}")
        return {}

    # Đếm
    class_counts = Counter()
    total_objects = 0
    total_images = 0
    object_sizes = []

    for label_file in os.listdir(label_dir):
        if not label_file.endswith('.txt'):
            continue

        total_images += 1
        label_path = os.path.join(label_dir, label_file)

        with open(label_path, 'r') as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                w = float(parts[3])
                h = float(parts[4])

                class_counts[cls_id] += 1
                total_objects += 1
                object_sizes.append(w * h)

    # Hiển thị
    print(f"   Images: {total_images}")
    print(f"   Objects: {total_objects}")
    print(f"   Avg objects/image: {total_objects/total_images:.2f}")

    print(f"\n   Phân bố theo class:")
    for cls_id, count in sorted(class_counts.items()):
        cls_name = classes.get(cls_id, 'unknown')
        pct = (count / total_objects * 100) if total_objects > 0 else 0
        print(f"      {cls_id}: {cls_name:<15} {count:>5} ({pct:>5.1f}%)")

    # Object size stats
    if object_sizes:
        avg_size = sum(object_sizes) / len(object_sizes)
        print(f"\n   Avg object size: {avg_size:.4f} (normalized)")
        if avg_size < 0.01:
            print("      ⚠️  Nhiều objects nhỏ - cân nhắc tăng image size")

    return {
        'class_counts': class_counts,
        'total_objects': total_objects,
        'total_images': total_images,
        'object_sizes': object_sizes
    }


def visualize_distribution(train_stats, val_stats, classes):
    """Vẽ biểu đồ phân bố classes"""

    train_counts = train_stats.get('class_counts', {})
    val_counts = val_stats.get('class_counts', {})

    if not train_counts:
        return

    # Chuẩn bị data
    class_ids = sorted(train_counts.keys())
    class_names = [classes.get(i, f'class_{i}') for i in class_ids]
    train_values = [train_counts.get(i, 0) for i in class_ids]
    val_values = [val_counts.get(i, 0) for i in class_ids]

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Train distribution
    ax1.barh(class_names, train_values, color='steelblue')
    ax1.set_xlabel('Number of instances')
    ax1.set_title(f'Train Set Distribution ({sum(train_values)} objects)')
    ax1.grid(axis='x', alpha=0.3)

    # Val distribution
    ax2.barh(class_names, val_values, color='coral')
    ax2.set_xlabel('Number of instances')
    ax2.set_title(f'Val Set Distribution ({sum(val_values)} objects)')
    ax2.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig('dataset_distribution.png', dpi=150, bbox_inches='tight')
    print(f"\n📊 Đã lưu visualization: dataset_distribution.png")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--yaml', type=str, default='room/HomeObjects-3K.yaml',
                       help='Path to dataset YAML')
    args = parser.parse_args()

    analyze_dataset(args.yaml)
