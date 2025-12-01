"""
Hiển thị kết quả training của model
"""

import csv
import os
from pathlib import Path


def show_training_results(results_path='runs/detect/furniture_detector'):
    """
    Hiển thị kết quả training từ file results.csv
    """

    csv_file = os.path.join(results_path, 'results.csv')

    if not os.path.exists(csv_file):
        print(f"❌ Không tìm thấy file: {csv_file}")
        print("💡 Hãy train model trước: python train.py")
        return

    # Đọc CSV
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Lấy kết quả epoch cuối
    last_epoch = rows[-1]
    total_epochs = len(rows)

    print("=" * 60)
    print("📊 KẾT QUẢ TRAINING MODEL")
    print("=" * 60)

    print(f"\n🏋️  Thông tin training:")
    print(f"   • Tổng số epochs đã train: {total_epochs}")
    time_val = float(last_epoch['time'])
    print(f"   • Thời gian train: {time_val:.0f} giây ({time_val/3600:.1f} giờ)")

    epoch_num = int(float(last_epoch['epoch']))
    print(f"\n📈 Metrics tại epoch {epoch_num}:")
    print("-" * 60)

    # Precision
    precision = float(last_epoch['metrics/precision(B)'])
    print(f"   ✓ Precision:     {precision:.4f}  ({precision*100:.2f}%)")

    # Recall
    recall = float(last_epoch['metrics/recall(B)'])
    print(f"   ✓ Recall:        {recall:.4f}  ({recall*100:.2f}%)")

    # mAP50
    map50 = float(last_epoch['metrics/mAP50(B)'])
    print(f"   ✓ mAP@50:        {map50:.4f}  ({map50*100:.2f}%)")

    # mAP50-95
    map50_95 = float(last_epoch['metrics/mAP50-95(B)'])
    print(f"   ✓ mAP@50-95:     {map50_95:.4f}  ({map50_95*100:.2f}%)")

    print("-" * 60)

    # Đánh giá
    print(f"\n💡 Đánh giá:")

    if map50 >= 0.7:
        status = "✅ RẤT TỐT"
        suggestion = "Model đã sẵn sàng để sử dụng!"
    elif map50 >= 0.5:
        status = "✓ TỐT"
        suggestion = "Model khá tốt, có thể train thêm để cải thiện."
    elif map50 >= 0.3:
        status = "⚠️  TRUNG BÌNH"
        suggestion = "Nên train thêm epochs hoặc dùng model lớn hơn."
    else:
        status = f"❌ CHƯA TỐT (chỉ {map50*100:.1f}%)"
        suggestion = "Cần train thêm nhiều epochs!"

    print(f"   • Độ chính xác (mAP@50): {status}")
    print(f"   • Đề xuất: {suggestion}")

    # Nếu model chưa tốt, đưa ra gợi ý
    if map50 < 0.5:
        print(f"\n🔧 Cách cải thiện:")
        print(f"   1. Train thêm epochs (hiện tại: {total_epochs}, khuyến nghị: 100-300)")
        print(f"   2. Trong file train.py, sửa: epochs=100 (hoặc 200)")
        print(f"   3. Hoặc dùng model lớn hơn: yolov8m.yaml thay vì yolov8n.yaml")
        print(f"   4. Sau đó chạy lại: python train.py")

    # Best metrics trong quá trình training
    all_precisions = [float(row['metrics/precision(B)']) for row in rows]
    all_recalls = [float(row['metrics/recall(B)']) for row in rows]
    all_map50s = [float(row['metrics/mAP50(B)']) for row in rows]
    all_map50_95s = [float(row['metrics/mAP50-95(B)']) for row in rows]

    print(f"\n🏆 Best metrics trong {total_epochs} epochs:")
    print(f"   • Best Precision:  {max(all_precisions):.4f} ({max(all_precisions)*100:.2f}%)")
    print(f"   • Best Recall:     {max(all_recalls):.4f} ({max(all_recalls)*100:.2f}%)")
    print(f"   • Best mAP@50:     {max(all_map50s):.4f} ({max(all_map50s)*100:.2f}%)")
    print(f"   • Best mAP@50-95:  {max(all_map50_95s):.4f} ({max(all_map50_95s)*100:.2f}%)")

    # Xu hướng
    print(f"\n📊 Xu hướng:")
    if len(rows) >= 5:
        # So sánh 3 epoch đầu vs 3 epoch cuối
        first_3_map = sum(all_map50s[:3]) / 3
        last_3_map = sum(all_map50s[-3:]) / 3

        if last_3_map > first_3_map * 1.1:
            trend = "📈 Đang cải thiện tốt"
        elif last_3_map > first_3_map * 0.9:
            trend = "➡️  Ổn định"
        else:
            trend = "📉 Giảm (có thể overfitting)"

        print(f"   • {trend}")
        print(f"   • mAP@50: {first_3_map:.4f} → {last_3_map:.4f}")

    # Files kết quả
    print(f"\n📁 Files kết quả:")
    print(f"   • Model weights: {results_path}/weights/best.pt")
    print(f"   • Results plot:  {results_path}/results.png")
    print(f"   • Confusion matrix: {results_path}/confusion_matrix.png")

    print("\n" + "=" * 60)

    # Hiển thị ảnh results.png nếu có
    results_png = os.path.join(results_path, 'results.png')
    if os.path.exists(results_png):
        print(f"\n💡 Xem biểu đồ chi tiết tại: {results_png}")


def compare_epochs(results_path='runs/detect/furniture_detector'):
    """
    So sánh metrics qua các epochs
    """

    csv_file = os.path.join(results_path, 'results.csv')

    if not os.path.exists(csv_file):
        print(f"❌ Không tìm thấy file: {csv_file}")
        return

    # Đọc CSV
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print("\n" + "=" * 60)
    print("📈 TIẾN TRÌNH TRAINING QUA CÁC EPOCHS")
    print("=" * 60)
    print(f"\n{'Epoch':<8} {'Precision':<12} {'Recall':<12} {'mAP@50':<12} {'mAP@50-95':<12}")
    print("-" * 60)

    for row in rows:
        epoch = int(float(row['epoch']))
        precision = float(row['metrics/precision(B)'])
        recall = float(row['metrics/recall(B)'])
        map50 = float(row['metrics/mAP50(B)'])
        map50_95 = float(row['metrics/mAP50-95(B)'])

        print(f"{epoch:<8} {precision:.4f}       {recall:.4f}       {map50:.4f}       {map50_95:.4f}")

    print("-" * 60)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Hiển thị kết quả training')
    parser.add_argument('--path', type=str,
                       default='runs/detect/furniture_detector',
                       help='Đường dẫn đến folder results')
    parser.add_argument('--compare', action='store_true',
                       help='Hiển thị so sánh qua các epochs')

    args = parser.parse_args()

    show_training_results(args.path)

    if args.compare:
        compare_epochs(args.path)
