#!/bin/bash

# 啟動 Spam Email Detection Streamlit 應用程式

echo "🚀 Starting Spam Email Detection System..."
echo ""

# 檢查虛擬環境是否存在
if [ ! -d ".venv" ]; then
    echo "❌ Virtual environment not found. Creating one..."
    uv venv
    echo "📦 Installing dependencies..."
    uv pip install -r requirements.txt
fi

# 啟動 Streamlit 應用
echo "🌐 Launching Streamlit app..."
echo "📧 Open your browser at: http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

source .venv/bin/activate
streamlit run streamlit_app.py
