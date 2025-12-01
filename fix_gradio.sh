#!/bin/bash

# Script cài đặt/cập nhật Gradio

echo "🔧 Cài đặt/Cập nhật Gradio..."

# Gỡ version cũ
pip uninstall -y gradio

# Cài version mới
pip install "gradio>=4.0.0"

echo "✅ Xong! Hãy chạy: python demo_ui.py"
