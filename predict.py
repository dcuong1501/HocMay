"""
Script để test/predict model YOLO đã train
Detect 12 loại nội thất trong ảnh/video
"""

from ultralytics import YOLO
import cv2
import argparse
import os
from pathlib import Path


def predict_image(model_path, source, conf=0.25, save=True, show=False):
    """
    Predict/detect objects trong ảnh hoặc video

    Args:
        model_path: Đường dẫn đến model weights (.pt file)
        source: Đường dẫn đến ảnh/video/folder/webcam (0 cho webcam)
        conf: Confidence threshold (0-1)
        save: Lưu kết quả hay không
        show: Hiển thị kết quả hay không
    """

    # Load model
    print(f"📦 Đang load model từ: {model_path}")
    model = YOLO(model_path)

    print(f"🔍 Đang detect objects trong: {source}")
    print(f"⚙️  Confidence threshold: {conf}")

    # Predict
    results = model.predict(
        source=source,
        conf=conf,           # Confidence threshold
        iou=0.45,            # NMS IoU threshold
        show=show,           # Hiển thị kết quả
        save=save,           # Lưu kết quả
        save_txt=False,      # Lưu labels
        save_conf=False,     # Lưu confidence
        save_crop=False,     # Lưu cropped predictions
        show_labels=True,    # Hiển thị labels
        show_conf=True,      # Hiển thị confidence
        line_width=2,        # Độ dày của bounding box
        project='runs/predict',  # Thư mục lưu kết quả
        name='furniture_detection',  # Tên experiment
        exist_ok=True,       # Cho phép ghi đè
        verbose=True,        # Hiển thị chi tiết
    )

    # Hiển thị kết quả
    print("\n✅ Detection hoàn thành!")

    for i, result in enumerate(results):
        print(f"\n📸 Ảnh {i+1}: {result.path}")

        # Lấy thông tin detection
        boxes = result.boxes
        if len(boxes) > 0:
            print(f"   Tìm thấy {len(boxes)} objects:")

            # Đếm số lượng mỗi class
            class_counts = {}
            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = result.names[cls_id]
                conf = float(box.conf[0])

                if cls_name not in class_counts:
                    class_counts[cls_name] = 0
                class_counts[cls_name] += 1

                print(f"   - {cls_name}: {conf:.2f}")

            print(f"\n   📊 Tóm tắt:")
            for cls_name, count in class_counts.items():
                print(f"   - {cls_name}: {count}")
        else:
            print("   Không tìm thấy object nào")

    if save:
        print(f"\n💾 Kết quả đã lưu tại: runs/predict/furniture_detection")

    return results


def predict_webcam(model_path, conf=0.25):
    """
    Predict real-time từ webcam

    Args:
        model_path: Đường dẫn đến model weights
        conf: Confidence threshold
    """

    # Load model
    print(f"📦 Đang load model từ: {model_path}")
    model = YOLO(model_path)

    print("📹 Mở webcam...")
    print("⚡ Nhấn 'q' để thoát")

    # Predict từ webcam
    results = model.predict(
        source=0,            # Webcam
        conf=conf,
        show=True,           # Hiển thị kết quả
        stream=True,         # Stream mode cho video
        verbose=False,
    )

    # Process stream
    for result in results:
        # Nhấn 'q' để thoát
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Detect nội thất trong ảnh/video')

    parser.add_argument(
        '--model',
        type=str,
        default='runs/detect/furniture_detector/weights/best.pt',
        help='Đường dẫn đến model weights'
    )

    parser.add_argument(
        '--source',
        type=str,
        default='room/images/val',
        help='Đường dẫn đến ảnh/video/folder (hoặc 0 cho webcam)'
    )

    parser.add_argument(
        '--conf',
        type=float,
        default=0.25,
        help='Confidence threshold (0-1)'
    )

    parser.add_argument(
        '--save',
        action='store_true',
        default=True,
        help='Lưu kết quả'
    )

    parser.add_argument(
        '--show',
        action='store_true',
        help='Hiển thị kết quả'
    )

    parser.add_argument(
        '--webcam',
        action='store_true',
        help='Sử dụng webcam'
    )

    args = parser.parse_args()

    # Kiểm tra model có tồn tại không
    if not os.path.exists(args.model):
        print(f"❌ Error: Model không tồn tại tại {args.model}")
        print("💡 Hãy train model trước bằng lệnh: python train.py")
        return

    # Predict
    if args.webcam:
        predict_webcam(args.model, args.conf)
    else:
        predict_image(args.model, args.source, args.conf, args.save, args.show)


if __name__ == '__main__':
    main()
