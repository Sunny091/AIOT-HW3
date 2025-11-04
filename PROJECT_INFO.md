# HW3 - 垃圾訊息檢測系統

> 物聯網課程作業 - 機器學習應用

## 專案概述

這是一個基於機器學習的垃圾訊息（Spam）檢測系統，使用 Streamlit 框架建立互動式網頁應用程式。專案遵循 CRISP-DM 方法論，提供完整的數據探索、預處理、模型訓練和預測功能。

### 主要特點
- ✅ 4種機器學習模型比較
- ✅ 互動式視覺化介面
- ✅ 即時訊息分類功能
- ✅ 完整的 CRISP-DM 流程
- ✅ 詳細的性能評估指標

## 功能特色

### 1. 📊 數據概覽 (Data Overview)
- 數據集統計資訊
- 類別分佈圖表
- 訊息長度分析
- 字數分佈視覺化

### 2. 🔍 數據預處理 (Preprocessing)
- 文本清理與標準化
- 原始與處理後訊息對比
- Ham/Spam 常用詞彙分析
- 互動式詞頻圖表

### 3. 🤖 模型訓練 (Model Training)
- **多種機器學習演算法**:
  - Naive Bayes (適合文本分類)
  - SVM (支持向量機)
  - Logistic Regression (邏輯迴歸)
  - Perceptron (感知器)

- **特徵提取方法**:
  - TF-IDF (詞頻-逆文檔頻率)
  - Count Vectorizer (詞頻統計)

- **性能評估指標**:
  - Accuracy (準確率)
  - Precision (精確率)
  - Recall (召回率)
  - F1-Score (F1 分數)
  - Confusion Matrix (混淆矩陣)
  - Feature Importance (特徵重要性)

### 4. 🎯 即時預測 (Real-time Prediction)
- 自定義訊息分類
- 信心度指標
- 預定義範例測試
- 預處理步驟展示

## 技術架構

### 核心技術
- **Python**: 3.12+
- **Streamlit**: 1.51.0 - 網頁應用框架
- **Scikit-learn**: 1.7.2 - 機器學習演算法
- **Plotly**: 6.3.1 - 互動式視覺化
- **Pandas**: 2.3.3 - 資料處理
- **NumPy**: 2.3.4 - 數值運算

### 數據集資訊
- **來源**: SMS Spam Collection Dataset
- **規模**: 5,574 筆簡訊
- **類別**: Ham（正常訊息）/ Spam（垃圾訊息）
- **格式**: CSV

## 快速開始

### 安裝與執行

1. **克隆專案**
```bash
git clone <repository-url>
cd HW3
```

2. **安裝依賴**
```bash
pip install -r requirements.txt
```

3. **啟動應用**

使用啟動腳本（推薦）：
```bash
chmod +x run.sh
./run.sh
```

或手動啟動：
```bash
streamlit run streamlit_app.py
```

4. **開啟瀏覽器**
   - 自動開啟或手動訪問: `http://localhost:8501`

### 推薦配置
- **模型**: Naive Bayes
- **特徵提取**: TF-IDF
- **測試集比例**: 20%
- **隨機種子**: 42

**預期準確率**: ~97-98%

## 使用指南

### 步驟 1: 探索數據
1. 開啟 "📊 Data Overview" 標籤
2. 查看數據集統計資訊
3. 分析訊息長度和類別分佈

### 步驟 2: 了解預處理
1. 切換到 "🔍 Preprocessing" 標籤
2. 選擇不同的樣本索引
3. 比較原始與處理後的文本
4. 觀察 Ham/Spam 常用詞彙差異

### 步驟 3: 訓練模型
1. 進入 "🤖 Model Training" 標籤
2. 在側邊欄選擇:
   - 模型類型
   - 特徵提取方法
   - 測試集比例
   - 隨機種子
3. 等待模型訓練完成
4. 查看性能指標和混淆矩陣
5. 分析特徵重要性

### 步驟 4: 測試預測
1. 切換到 "🎯 Prediction" 標籤
2. 輸入自定義訊息或點擊預定義範例
3. 點擊 "🔍 Classify Message" 按鈕
4. 查看分類結果和信心度

## 專案結構

```
HW3/
├── streamlit_app.py           # 主應用程式
├── requirements.txt           # Python 依賴套件
├── run.sh                     # 啟動腳本
├── .gitignore                 # Git 忽略配置
├── README.md                  # 英文說明文件
├── PROJECT_INFO.md            # 中文說明文件（本文件）
└── data/
    ├── sms_spam_no_header.csv      # SMS 垃圾訊息數據集 (5,574筆)
    ├── phishing_dataset.csv        # 釣魚網站數據集
    ├── sms_spam_svm.csv            # SVM 結果
    └── sms_spam_perceptron.csv     # Perceptron 結果
```

## CRISP-DM 方法論實施

本專案完整實施資料探勘標準流程：

| 階段 | 說明 | 實作內容 |
|------|------|----------|
| **1. 業務理解** | 定義目標 | 自動識別垃圾訊息，保護用戶 |
| **2. 資料理解** | 探索分析 | 數據統計、類別分佈、訊息長度分析 |
| **3. 資料準備** | 清理處理 | 文本清理、特徵提取（TF-IDF/Count） |
| **4. 建模訓練** | 模型建立 | 4種ML模型訓練與調優 |
| **5. 模型評估** | 性能分析 | 多維度指標、混淆矩陣、特徵重要性 |
| **6. 部署應用** | 實際應用 | Streamlit互動式網頁應用 |

## 模型性能比較

| 模型 | 優點 | 缺點 | 適用場景 |
|------|------|------|----------|
| **Naive Bayes** | 快速、效果好、適合文本 | 假設特徵獨立 | 文本分類首選 |
| **SVM** | 高準確率、魯棒性強 | 訓練較慢 | 高精度需求 |
| **Logistic Regression** | 可解釋性強、穩定 | 線性模型限制 | 需要解釋結果 |
| **Perceptron** | 簡單、快速 | 性能相對較低 | 基準測試 |

## 特徵提取比較

| 方法 | 說明 | 優點 | 缺點 |
|------|------|------|------|
| **TF-IDF** | 考慮詞頻和文檔頻率 | 效果好、降低常見詞權重 | 計算複雜 |
| **Count Vectorizer** | 單純計數詞頻 | 簡單、直觀 | 常見詞影響大 |

## 性能優化建議

1. **使用 TF-IDF**: 通常比 Count Vectorizer 效果更好
2. **選擇 Naive Bayes**: 對於文本分類最適合
3. **調整測試集大小**: 20-30% 是較好的選擇
4. **固定隨機種子**: 確保結果可重現

## 常見問題

**Q: 為什麼需要先訓練模型？**  
A: 模型需要從訓練資料中學習模式，才能對新訊息進行分類。請先到「Model Training」標籤訓練模型。

**Q: 哪個模型效果最好？**  
A: 對於垃圾訊息檢測，Naive Bayes + TF-IDF 通常表現最好（準確率約 97-98%）。

**Q: 如何提高準確率？**  
A: 
- 使用 TF-IDF 特徵提取
- 選擇 Naive Bayes 或 SVM 模型
- 設定適當的測試集比例（20-30%）
- 固定隨機種子以確保結果可重現

**Q: 遇到錯誤怎麼辦？**  
A: 
- 確認已安裝所有依賴套件：`pip install -r requirements.txt`
- 確認資料檔案存在：`ls data/sms_spam_no_header.csv`
- 如端口被占用，使用其他端口：`streamlit run streamlit_app.py --server.port 8502`

## 參考資源

- [SMS Spam Collection Dataset](http://www.dt.fee.unicamp.br/~tiago/smsspamcollection/)
- [Streamlit 官方文檔](https://docs.streamlit.io/)
- [Scikit-learn 官方文檔](https://scikit-learn.org/)
- [CRISP-DM 方法論](https://www.datascience-pm.com/crisp-dm-2/)

---

**Built with ❤️ using Streamlit | Following CRISP-DM Methodology**
