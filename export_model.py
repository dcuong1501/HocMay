"""
Export model sang các format khác nhau
ONNX, TensorFlow, TFLite, CoreML, TensorRT, etc.
"""

from ultralytics import YOLO
import os


def export_model(model_path='runs/detect/furniture_detector/weights/best.pt'):
    """
    Export model sang nhiều format

    Args:
        model_path: Đường dẫn đến model .pt
    """

    print("=" * 60)
    print("📦 EXPORT MODEL")
    print("=" * 60)

    # Kiểm tra model
    if not os.path.exists(model_path):
        print(f"\n❌ Không tìm thấy model: {model_path}")
        print("💡 Hãy train model trước: python train.py")
        return

    print(f"\n📂 Model: {model_path}")

    # Load model
    model = YOLO(model_path)

    print("\n🔄 Bắt đầu export...\n")

    # 1. ONNX (Khuyến nghị - tương thích nhiều platform)
    print("1️⃣  Export to ONNX...")
    try:
        onnx_path = model.export(format='onnx', simplify=True)
        print(f"   ✅ ONNX: {onnx_path}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")

    # 2. TorchScript
    print("\n2️⃣  Export to TorchScript...")
    try:
        torchscript_path = model.export(format='torchscript')
        print(f"   ✅ TorchScript: {torchscript_path}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")

    # 3. TensorFlow SavedModel
    print("\n3️⃣  Export to TensorFlow SavedModel...")
    try:
        tf_path = model.export(format='saved_model')
        print(f"   ✅ TensorFlow: {tf_path}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")

    # 4. TensorFlow Lite
    print("\n4️⃣  Export to TFLite...")
    try:
        tflite_path = model.export(format='tflite')
        print(f"   ✅ TFLite: {tflite_path}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")

    # 5. TensorFlow Edge TPU
    print("\n5️⃣  Export to Edge TPU...")
    try:
        edgetpu_path = model.export(format='edgetpu')
        print(f"   ✅ Edge TPU: {edgetpu_path}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")

    # 6. TensorFlow.js
    print("\n6️⃣  Export to TensorFlow.js...")
    try:
        tfjs_path = model.export(format='tfjs')
        print(f"   ✅ TF.js: {tfjs_path}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")

    # 7. CoreML (chỉ trên macOS)
    print("\n7️⃣  Export to CoreML...")
    try:
        coreml_path = model.export(format='coreml')
        print(f"   ✅ CoreML: {coreml_path}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")

    # 8. OpenVINO
    print("\n8️⃣  Export to OpenVINO...")
    try:
        openvino_path = model.export(format='openvino')
        print(f"   ✅ OpenVINO: {openvino_path}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")

    print("\n" + "=" * 60)
    print("✅ EXPORT HOÀN TẤT!")
    print("=" * 60)

    print("\n📋 Các format đã export:")
    print("   • ONNX: Deploy trên nhiều platform (khuyến nghị)")
    print("   • TorchScript: Python/C++ deployment")
    print("   • TensorFlow: TensorFlow ecosystem")
    print("   • TFLite: Mobile & embedded devices")
    print("   • Edge TPU: Google Coral devices")
    print("   • TF.js: Web browsers")
    print("   • CoreML: iOS/macOS apps")
    print("   • OpenVINO: Intel hardware acceleration")


def export_specific(model_path='runs/detect/furniture_detector/weights/best.pt',
                   format='onnx'):
    """
    Export model sang 1 format cụ thể

    Args:
        model_path: Đường dẫn đến model
        format: Format cần export (onnx, torchscript, tflite, etc.)
    """

    if not os.path.exists(model_path):
        print(f"❌ Không tìm thấy model: {model_path}")
        return

    print(f"📦 Loading model: {model_path}")
    model = YOLO(model_path)

    print(f"🔄 Exporting to {format.upper()}...")

    try:
        exported_path = model.export(format=format)
        print(f"✅ Success: {exported_path}")
        return exported_path
    except Exception as e:
        print(f"❌ Failed: {e}")
        return None


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Export model sang format khác')

    parser.add_argument('--model', type=str,
                       default='runs/detect/furniture_detector/weights/best.pt',
                       help='Đường dẫn đến model')

    parser.add_argument('--format', type=str, default='all',
                       choices=['all', 'onnx', 'torchscript', 'saved_model',
                               'tflite', 'edgetpu', 'tfjs', 'coreml', 'openvino'],
                       help='Format cần export')

    args = parser.parse_args()

    if args.format == 'all':
        export_model(args.model)
    else:
        export_specific(args.model, args.format)
