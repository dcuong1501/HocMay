"""
Demo đơn giản: Sử dụng model detect nội thất
"""

from ultralytics import YOLO
import os
import random


def main():
    print("=" * 60)
    print("🏠 DEMO: FURNITURE DETECTOR")
    print("=" * 60)

    # Đường dẫn model
    model_path = 'runs/detect/furniture_detector/weights/best.pt'

    # Kiểm tra model
    if not os.path.exists(model_path):
        print(f"\n❌ Không tìm thấy model tại: {model_path}")
        print("\n💡 Hướng dẫn:")
        print("   1. Train model: python train.py")
        print("   2. Sau đó chạy lại: python demo.py")
        return

    print(f"\n📦 Loading model: {model_path}")
    model = YOLO(model_path)

    # Lấy ngẫu nhiên một ảnh từ validation set
    val_dir = 'room/images/val'

    if os.path.exists(val_dir):
        images = [f for f in os.listdir(val_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]

        if images:
            # Chọn ngẫu nhiên 3 ảnh
            sample_images = random.sample(images, min(3, len(images)))

            print(f"\n🔍 Detecting furniture trong {len(sample_images)} ảnh mẫu...")

            for i, img_name in enumerate(sample_images, 1):
                img_path = os.path.join(val_dir, img_name)

                print(f"\n📸 Ảnh {i}/{len(sample_images)}: {img_name}")

                # Predict
                results = model.predict(
                    source=img_path,
                    conf=0.25,
                    save=True,
                    project='runs/demo',
                    name='results',
                    exist_ok=True,
                    verbose=False
                )

                # Hiển thị kết quả
                for result in results:
                    boxes = result.boxes

                    if len(boxes) > 0:
                        # Đếm theo loại
                        furniture_count = {}
                        for box in boxes:
                            cls_id = int(box.cls[0])
                            cls_name = result.names[cls_id]
                            conf = float(box.conf[0])

                            if cls_name not in furniture_count:
                                furniture_count[cls_name] = 0
                            furniture_count[cls_name] += 1

                        print(f"   ✅ Tìm thấy {len(boxes)} objects:")
                        for name, count in furniture_count.items():
                            print(f"      • {name}: {count}")
                    else:
                        print(f"   ⚠️  Không tìm thấy object")

            print(f"\n💾 Kết quả đã lưu tại: runs/demo/results")
            print("\n💡 Tips:")
            print("   - Xem ảnh kết quả trong folder runs/demo/results")
            print("   - Điều chỉnh confidence: thay conf=0.25 thành conf=0.5")
            print("   - Detect ảnh của bạn: python use_model.py --mode image --source <đường_dẫn_ảnh>")

        else:
            print(f"❌ Không tìm thấy ảnh trong {val_dir}")
    else:
        print(f"❌ Không tìm thấy folder {val_dir}")

    print("\n" + "=" * 60)
    print("✅ DEMO HOÀN THÀNH!")
    print("=" * 60)

    # In ra thông tin model
    print("\n📊 Thông tin model:")
    print(f"   Classes: {list(model.names.values())}")
    print(f"   Total classes: {len(model.names)}")


if __name__ == '__main__':
    main()
