"""
Script sử dụng model đã train để detect nội thất
"""

from ultralytics import YOLO
import cv2
import os


def detect_furniture(image_path, model_path='runs/detect/furniture_detector/weights/best.pt', conf=0.25):
    """
    Detect nội thất trong ảnh

    Args:
        image_path: Đường dẫn đến ảnh
        model_path: Đường dẫn đến model weights
        conf: Confidence threshold
    """

    # Load model
    print(f"📦 Loading model: {model_path}")
    model = YOLO(model_path)

    # Predict
    print(f"🔍 Detecting furniture in: {image_path}")
    results = model.predict(
        source=image_path,
        conf=conf,
        save=True,
        show_labels=True,
        show_conf=True,
        line_width=2
    )

    # Hiển thị kết quả
    for result in results:
        boxes = result.boxes

        print(f"\n✅ Tìm thấy {len(boxes)} objects:")

        # Thống kê theo loại
        furniture_count = {}

        for box in boxes:
            cls_id = int(box.cls[0])
            cls_name = result.names[cls_id]
            confidence = float(box.conf[0])

            if cls_name not in furniture_count:
                furniture_count[cls_name] = []
            furniture_count[cls_name].append(confidence)

            print(f"   - {cls_name}: {confidence:.2%}")

        # Tóm tắt
        print(f"\n📊 Tóm tắt:")
        for name, confs in furniture_count.items():
            print(f"   {name}: {len(confs)} (avg confidence: {sum(confs)/len(confs):.2%})")

    return results


def detect_batch(folder_path, model_path='runs/detect/furniture_detector/weights/best.pt', conf=0.25):
    """
    Detect nội thất trong nhiều ảnh

    Args:
        folder_path: Đường dẫn đến folder chứa ảnh
        model_path: Đường dẫn đến model weights
        conf: Confidence threshold
    """

    # Load model
    print(f"📦 Loading model: {model_path}")
    model = YOLO(model_path)

    # Predict
    print(f"🔍 Processing folder: {folder_path}")
    results = model.predict(
        source=folder_path,
        conf=conf,
        save=True,
        project='runs/batch_predict',
        name='results',
        exist_ok=True
    )

    print(f"\n✅ Processed {len(results)} images")
    print(f"💾 Results saved to: runs/batch_predict/results")

    return results


def detect_webcam(model_path='runs/detect/furniture_detector/weights/best.pt', conf=0.25):
    """
    Detect nội thất real-time từ webcam

    Args:
        model_path: Đường dẫn đến model weights
        conf: Confidence threshold
    """

    # Load model
    print(f"📦 Loading model: {model_path}")
    model = YOLO(model_path)

    print("📹 Starting webcam...")
    print("⚡ Press 'q' to quit")

    # Stream từ webcam
    results = model.predict(
        source=0,
        conf=conf,
        show=True,
        stream=True,
        verbose=False
    )

    for result in results:
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()


def detect_video(video_path, model_path='runs/detect/furniture_detector/weights/best.pt', conf=0.25):
    """
    Detect nội thất trong video

    Args:
        video_path: Đường dẫn đến video
        model_path: Đường dẫn đến model weights
        conf: Confidence threshold
    """

    # Load model
    print(f"📦 Loading model: {model_path}")
    model = YOLO(model_path)

    # Predict
    print(f"🎥 Processing video: {video_path}")
    results = model.predict(
        source=video_path,
        conf=conf,
        save=True,
        stream=True
    )

    # Process frames
    frame_count = 0
    for result in results:
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"   Processed {frame_count} frames...")

    print(f"\n✅ Processed {frame_count} frames")
    print(f"💾 Video saved to: runs/predict")

    return results


# ==================== MAIN ====================

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Sử dụng model detect nội thất')

    parser.add_argument('--mode', type=str, default='image',
                       choices=['image', 'batch', 'webcam', 'video'],
                       help='Chế độ: image (1 ảnh), batch (nhiều ảnh), webcam, video')

    parser.add_argument('--source', type=str, default='room/images/val',
                       help='Đường dẫn đến ảnh/folder/video')

    parser.add_argument('--model', type=str,
                       default='runs/detect/furniture_detector/weights/best.pt',
                       help='Đường dẫn đến model')

    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold (0-1)')

    args = parser.parse_args()

    # Kiểm tra model
    if not os.path.exists(args.model):
        print(f"❌ Model không tồn tại: {args.model}")
        print("💡 Hãy train model trước: python train.py")
        exit(1)

    # Chạy theo mode
    print("=" * 60)
    print("🏠 FURNITURE DETECTOR")
    print("=" * 60)

    if args.mode == 'image':
        detect_furniture(args.source, args.model, args.conf)

    elif args.mode == 'batch':
        detect_batch(args.source, args.model, args.conf)

    elif args.mode == 'webcam':
        detect_webcam(args.model, args.conf)

    elif args.mode == 'video':
        detect_video(args.source, args.model, args.conf)

    print("\n" + "=" * 60)
    print("✅ DONE!")
    print("=" * 60)
