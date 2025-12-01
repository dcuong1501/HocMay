"""
Script kiểm tra dataset trước khi train
Hiển thị thông tin về dataset và visualize một số mẫu
"""

import os
import yaml
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import random


def load_yaml_config(yaml_path):
    """Load YAML config file"""
    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    return data


def count_files(directory):
    """Đếm số file trong thư mục"""
    if not os.path.exists(directory):
        return 0
    return len([f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))])


def check_dataset(yaml_path='room/HomeObjects-3K.yaml'):
    """
    Kiểm tra dataset và hiển thị thông tin
    """

    print("=" * 60)
    print("🔍 KIỂM TRA DATASET")
    print("=" * 60)

    # Load config
    if not os.path.exists(yaml_path):
        print(f"❌ Error: Không tìm thấy file {yaml_path}")
        return

    config = load_yaml_config(yaml_path)

    # Thông tin dataset
    dataset_path = config.get('path', '')
    train_path = config.get('train', '')
    val_path = config.get('val', '')
    classes = config.get('names', {})

    print(f"\n📁 Dataset: {dataset_path}")
    print(f"📂 Train path: {train_path}")
    print(f"📂 Val path: {val_path}")

    # Đường dẫn đầy đủ
    train_img_dir = os.path.join(dataset_path, train_path)
    val_img_dir = os.path.join(dataset_path, val_path)
    train_label_dir = train_img_dir.replace('images', 'labels')
    val_label_dir = val_img_dir.replace('images', 'labels')

    # Đếm số file
    print("\n📊 Thống kê:")
    train_imgs = count_files(train_img_dir)
    val_imgs = count_files(val_img_dir)
    train_labels = count_files(train_label_dir)
    val_labels = count_files(val_label_dir)

    print(f"   Train images: {train_imgs}")
    print(f"   Train labels: {train_labels}")
    print(f"   Val images: {val_imgs}")
    print(f"   Val labels: {val_labels}")

    # Kiểm tra consistency
    print("\n✅ Kiểm tra:")
    if train_imgs == train_labels:
        print(f"   ✓ Train: {train_imgs} images = {train_labels} labels")
    else:
        print(f"   ✗ Train: {train_imgs} images ≠ {train_labels} labels")

    if val_imgs == val_labels:
        print(f"   ✓ Val: {val_imgs} images = {val_labels} labels")
    else:
        print(f"   ✗ Val: {val_imgs} images ≠ {val_labels} labels")

    # Classes
    print(f"\n🏷️  Classes ({len(classes)} loại):")
    for idx, name in classes.items():
        print(f"   {idx}: {name}")

    # Tổng hợp
    total_imgs = train_imgs + val_imgs
    print(f"\n📈 Tổng: {total_imgs} images")
    print(f"   Train: {train_imgs} ({train_imgs/total_imgs*100:.1f}%)")
    print(f"   Val: {val_imgs} ({val_imgs/total_imgs*100:.1f}%)")

    # Kiểm tra một vài file
    print("\n🔎 Kiểm tra mẫu ngẫu nhiên...")

    if os.path.exists(train_img_dir):
        img_files = [f for f in os.listdir(train_img_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]

        if img_files:
            sample_file = random.choice(img_files)
            img_path = os.path.join(train_img_dir, sample_file)
            label_path = os.path.join(train_label_dir, sample_file.replace('.jpg', '.txt').replace('.png', '.txt'))

            print(f"\n   Sample image: {sample_file}")

            # Đọc image
            img = cv2.imread(img_path)
            if img is not None:
                h, w = img.shape[:2]
                print(f"   Image size: {w}x{h}")

                # Đọc label
                if os.path.exists(label_path):
                    with open(label_path, 'r') as f:
                        labels = f.readlines()
                    print(f"   Objects: {len(labels)}")

                    # Hiển thị các objects
                    for label in labels[:5]:  # Chỉ hiển thị 5 objects đầu
                        parts = label.strip().split()
                        if len(parts) >= 5:
                            cls_id = int(parts[0])
                            cls_name = classes.get(cls_id, 'unknown')
                            print(f"      - {cls_name}")
                else:
                    print(f"   ⚠️  Không tìm thấy label file")
            else:
                print(f"   ⚠️  Không thể đọc image")

    print("\n" + "=" * 60)
    print("✅ Kiểm tra hoàn tất!")
    print("=" * 60)

    # Hướng dẫn
    print("\n💡 Hướng dẫn tiếp theo:")
    print("   1. Nếu mọi thứ OK, chạy: python train.py")
    print("   2. Để visualize dataset, chạy: python visualize_dataset.py")
    print("   3. Đọc hướng dẫn chi tiết: README_TRAIN.md")


def visualize_samples(yaml_path='room/HomeObjects-3K.yaml', num_samples=4):
    """
    Visualize một số mẫu từ dataset
    """

    config = load_yaml_config(yaml_path)
    dataset_path = config.get('path', '')
    train_path = config.get('train', '')
    classes = config.get('names', {})

    train_img_dir = os.path.join(dataset_path, train_path)
    train_label_dir = train_img_dir.replace('images', 'labels')

    if not os.path.exists(train_img_dir):
        print(f"❌ Không tìm thấy thư mục: {train_img_dir}")
        return

    img_files = [f for f in os.listdir(train_img_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]

    if len(img_files) < num_samples:
        num_samples = len(img_files)

    samples = random.sample(img_files, num_samples)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()

    for idx, sample_file in enumerate(samples):
        img_path = os.path.join(train_img_dir, sample_file)
        label_path = os.path.join(train_label_dir, sample_file.replace('.jpg', '.txt').replace('.png', '.txt'))

        # Đọc image
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        # Đọc labels và vẽ bounding boxes
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                labels = f.readlines()

            for label in labels:
                parts = label.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    x_center = float(parts[1]) * w
                    y_center = float(parts[2]) * h
                    bbox_w = float(parts[3]) * w
                    bbox_h = float(parts[4]) * h

                    # Tính tọa độ góc
                    x1 = int(x_center - bbox_w / 2)
                    y1 = int(y_center - bbox_h / 2)
                    x2 = int(x_center + bbox_w / 2)
                    y2 = int(y_center + bbox_h / 2)

                    # Vẽ box
                    color = tuple([random.randint(0, 255) for _ in range(3)])
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

                    # Vẽ label
                    cls_name = classes.get(cls_id, 'unknown')
                    cv2.putText(img, cls_name, (x1, y1 - 5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        axes[idx].imshow(img)
        axes[idx].set_title(f'{sample_file}')
        axes[idx].axis('off')

    plt.tight_layout()
    plt.savefig('dataset_samples.png', dpi=150, bbox_inches='tight')
    print(f"\n📸 Đã lưu visualization: dataset_samples.png")
    plt.show()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Kiểm tra dataset')
    parser.add_argument('--yaml', type=str, default='room/HomeObjects-3K.yaml',
                       help='Đường dẫn đến file YAML')
    parser.add_argument('--visualize', action='store_true',
                       help='Visualize dataset samples')
    parser.add_argument('--samples', type=int, default=4,
                       help='Số samples để visualize')

    args = parser.parse_args()

    # Check dataset
    check_dataset(args.yaml)

    # Visualize nếu được yêu cầu
    if args.visualize:
        print("\n📊 Visualizing samples...")
        visualize_samples(args.yaml, args.samples)
