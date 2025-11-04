# Spam Email Detection System

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.51.0-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-Educational-green.svg)]()

An interactive machine learning application for detecting spam messages using various classification algorithms. Built with Streamlit and following CRISP-DM methodology.

## 📖 About This Project

This is a homework assignment for IoT course, demonstrating:

-   Machine learning model training and evaluation
-   Interactive web application development
-   Data science best practices with CRISP-DM methodology
-   Text classification with multiple algorithms

## 🎯 Features

-   **Data Exploration**: Visualize dataset statistics and distributions
-   **Text Preprocessing**: Clean and prepare text data for machine learning
-   **Multiple Models**: Compare Naive Bayes, SVM, Logistic Regression, and Perceptron
-   **Real-time Prediction**: Test the model with your own messages
-   **Interactive Visualizations**: Powered by Plotly for rich, interactive charts
-   **CRISP-DM Methodology**: Follows industry-standard data mining process

## 📊 Dataset

The application uses the SMS Spam Collection dataset containing:

-   **5,574** SMS messages
-   **Binary classification** (ham/spam)
-   **Real-world** spam examples

## 🚀 Quick Start

### Prerequisites

-   Python 3.12 or higher
-   pip or uv package manager

### Installation

1. **Clone the repository**

```bash
git clone git@github.com:Sunny091/AIOT-HW3.git
cd HW3
```

2. **Install dependencies**

Using pip:

```bash
pip install -r requirements.txt
```

Or using uv (recommended):

```bash
uv pip install -r requirements.txt
```

### Running the Application

**Method 1: Using the startup script (Recommended)**

```bash
chmod +x run.sh
./run.sh
```

**Method 2: Manual startup**

```bash
streamlit run streamlit_app.py
```

The application will automatically open in your default web browser at `http://localhost:8501`

## 📖 Usage Guide

### Step 1: Data Overview

1. Navigate to the **"📊 Data Overview"** tab
2. Explore dataset statistics and class distribution
3. Analyze message length patterns
4. Understand the data characteristics

### Step 2: Preprocessing

1. Go to **"🔍 Preprocessing"** tab
2. View text cleaning demonstrations
3. Compare original vs. processed messages
4. Analyze word frequency for ham and spam messages

### Step 3: Model Training

1. Open **"🤖 Model Training"** tab
2. Configure settings in the sidebar:
    - **Model**: Choose from Naive Bayes, SVM, Logistic Regression, or Perceptron
    - **Feature Extraction**: Select TF-IDF or Count Vectorizer
    - **Test Size**: Set the percentage of data for testing (10-50%)
    - **Random Seed**: Set for reproducible results
3. Click **"Train Model"** button
4. Review performance metrics:
    - Accuracy, Precision, Recall, F1-Score
    - Confusion Matrix
    - Feature Importance

### Step 4: Make Predictions

1. Switch to **"🎯 Prediction"** tab
2. Enter your own message or click a pre-defined example
3. Click **"🔍 Classify Message"**
4. View prediction results and confidence score

## 🔧 Model Comparison

| Model                   | Advantages               | Best For                         |
| ----------------------- | ------------------------ | -------------------------------- |
| **Naive Bayes**         | Fast, excellent for text | Recommended for spam detection   |
| **SVM**                 | High accuracy, robust    | When precision is critical       |
| **Logistic Regression** | Interpretable, stable    | When you need to explain results |
| **Perceptron**          | Simple, fast             | Baseline comparison              |

### Recommended Configuration

-   **Model**: Naive Bayes
-   **Feature Extraction**: TF-IDF
-   **Test Size**: 20%
-   **Random Seed**: 42

**Expected Performance**: ~97-98% accuracy

## 📈 Performance Metrics

The application evaluates models using:

-   **Accuracy**: Overall correctness of predictions
-   **Precision**: Correctness of spam predictions (avoiding false positives)
-   **Recall**: Ability to find all spam messages (avoiding false negatives)
-   **F1-Score**: Harmonic mean of precision and recall
-   **Confusion Matrix**: Visual representation of prediction results

## 🎨 Visualizations

-   Class distribution pie charts
-   Message length histograms
-   Word frequency bar charts
-   Confusion matrices with heatmaps
-   Metrics comparison charts
-   Feature importance plots
-   Real-time confidence gauges

## 📁 Project Structure

```
HW3/
├── streamlit_app.py           # Main Streamlit application
├── requirements.txt           # Python dependencies
├── run.sh                     # Quick start script
├── .gitignore                 # Git ignore configuration
├── README.md                  # English documentation (this file)
├── PROJECT_INFO.md            # Chinese documentation (中文說明)
└── data/
    ├── sms_spam_no_header.csv # SMS Spam dataset (5,574 messages)
    ├── phishing_dataset.csv   # Additional phishing dataset
    ├── sms_spam_svm.csv       # SVM results
    └── sms_spam_perceptron.csv # Perceptron results
```

## 🔬 CRISP-DM Methodology

This project implements the complete CRISP-DM (Cross-Industry Standard Process for Data Mining) methodology:

1. **Business Understanding**: Detect spam messages to protect users from unwanted content
2. **Data Understanding**: Comprehensive analysis of SMS spam patterns and characteristics
3. **Data Preparation**: Text cleaning, tokenization, and vectorization
4. **Modeling**: Training and comparison of multiple ML algorithms
5. **Evaluation**: Multi-metric evaluation and model comparison
6. **Deployment**: Interactive Streamlit web application for real-time predictions

## 💡 Tips for Best Results

1. **Start with Naive Bayes + TF-IDF**: This combination typically achieves the best performance
2. **Experiment with Different Models**: Each model has unique strengths
3. **Check Feature Importance**: Understand which words indicate spam
4. **Use Adequate Test Size**: 20-30% provides reliable evaluation
5. **Fix Random Seed**: Ensures reproducible results for comparison

## 🛠️ Technical Stack

-   **Framework**: Streamlit 1.51.0
-   **ML Library**: Scikit-learn 1.7.2
-   **Data Processing**: Pandas 2.3.3, NumPy 2.3.4
-   **Visualization**: Plotly 6.3.1
-   **Python**: 3.12+

## 📝 Example Messages

### Ham (Legitimate Messages)

```
"Hey, don't forget about our meeting tomorrow at 3pm"
"Are you free for dinner tonight? Let me know!"
"Can you send me the report when you get a chance?"
```

### Spam (Unwanted Messages)

```
"WINNER!! You have won a £1000 prize! Call now to claim!"
"FREE entry to win! Text WIN to 12345"
"URGENT! You have been selected for a special offer"
```

## 🐛 Troubleshooting

### Application won't start

```bash
# Reinstall dependencies
pip install -r requirements.txt
```

### Dataset not found

```bash
# Ensure data file exists
ls data/sms_spam_no_header.csv
```

### Prediction not available

-   Train a model first in the "Model Training" tab before making predictions

### Port already in use

```bash
# Use a different port
streamlit run streamlit_app.py --server.port 8502
```

## 📚 Additional Resources

-   [SMS Spam Collection Dataset](http://www.dt.fee.unicamp.br/~tiago/smsspamcollection/)
-   [Streamlit Documentation](https://docs.streamlit.io/)
-   [Scikit-learn Documentation](https://scikit-learn.org/)
-   [CRISP-DM Methodology](https://www.datascience-pm.com/crisp-dm-2/)

## 📄 License

This project is for educational purposes only.

## 🙏 Acknowledgments

-   **Dataset**: SMS Spam Collection
-   **Framework**: Streamlit
-   **ML Library**: Scikit-learn
-   **Visualization**: Plotly

---

**Built with ❤️ using Streamlit | Following CRISP-DM Methodology**
