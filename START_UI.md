# 🚀 Chạy Furniture Detector UI

## Bước 1: Cài đặt Gradio

Nếu chưa cài đặt Gradio:

```bash
pip install gradio
```

Hoặc cài đặt lại tất cả dependencies:

```bash
pip install -r requirements.txt
```

**Nếu gặp lỗi về Gradio version**, cập nhật version mới:

```bash
pip install --upgrade gradio
```

Hoặc chạy script fix:

```bash
bash fix_gradio.sh
```

## Bước 2: Chọn version UI

### Option 1: UI đầy đủ (khuyến nghị)

```bash
python demo_ui.py
```

### Option 2: UI đơn giản (nếu gặp lỗi với option 1)

```bash
python demo_simple_ui.py
```

## Bước 3: Sử dụng

1. **Trình duyệt tự động mở** tại `http://localhost:7860`
2. **Upload ảnh** hoặc chọn từ ảnh mẫu
3. **Điều chỉnh** confidence threshold (0.1 - 0.9)
4. **Click** "Detect Furniture" để xem kết quả
5. Kết quả hiển thị **ảnh với bounding boxes** + **thông tin chi tiết**

## ⚙️ Tùy chỉnh

### Thay đổi port

Sửa trong file `demo_ui.py`:

```python
demo.launch(server_port=8080)  # Thay 7860 thành 8080
```

### Tạo public link (chia sẻ qua internet)

```python
demo.launch(share=True)  # Sẽ tạo link dạng https://xxxx.gradio.live
```

### Cho phép truy cập từ mạng LAN

Mặc định đã bật, các máy trong mạng có thể truy cập qua:
```
http://YOUR_IP:7860
```

## 💡 Features

✅ Upload ảnh từ máy tính
✅ Chụp ảnh từ webcam
✅ Paste ảnh từ clipboard
✅ Chọn ảnh mẫu (examples)
✅ Điều chỉnh confidence threshold
✅ Bật/tắt hiển thị labels và confidence
✅ Hiển thị kết quả chi tiết (số lượng, loại nội thất)
✅ Interface đẹp, dễ sử dụng

## 🎨 Screenshots

Interface bao gồm:
- **Cột trái**: Upload ảnh + settings
- **Cột phải**: Ảnh kết quả + thông tin detection
- **Phía dưới**: Ảnh mẫu để test nhanh

## ⚡ Tips

- **Confidence = 0.25**: Mặc định, cân bằng
- **Confidence = 0.5**: Chỉ hiển thị detections chắc chắn
- **Confidence = 0.15**: Detect nhiều hơn (có thể có false positives)

## 🛑 Dừng server

Nhấn `Ctrl + C` trong terminal

---

**Enjoy! 🎉**
