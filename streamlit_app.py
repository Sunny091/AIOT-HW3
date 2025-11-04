"""
Spam Email Detection - Interactive Streamlit Application

This application demonstrates spam detection following the CRISP-DM methodology
with preprocessing, visualization, and model evaluation.

Usage: streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Configure page
st.set_page_config(
    page_title="Spam Email Detection",
    page_icon="📧",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-header">📧 Spam Email Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Machine Learning for Text Classification</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("🔄 CRISP-DM Methodology")
    st.markdown("""
    1. **Business Understanding**
       - Detect spam messages
    
    2. **Data Understanding**
       - SMS spam dataset analysis
    
    3. **Data Preparation**
       - Text preprocessing
       - Feature extraction
    
    4. **Modeling**
       - Multiple ML algorithms
    
    5. **Evaluation**
       - Metrics & confusion matrix
    
    6. **Deployment**
       - This Streamlit app!
    """)
    
    st.markdown("---")
    st.header("⚙️ Settings")
    
    # Model selection
    model_option = st.selectbox(
        "Select Model",
        ["Naive Bayes", "SVM", "Logistic Regression", "Perceptron"]
    )
    
    # Feature extraction method
    vectorizer_option = st.selectbox(
        "Feature Extraction",
        ["TF-IDF", "Count Vectorizer"]
    )
    
    # Test size
    test_size = st.slider(
        "Test Size (%)",
        min_value=10,
        max_value=50,
        value=20,
        step=5
    ) / 100
    
    # Random seed
    random_seed = st.number_input(
        "Random Seed",
        min_value=0,
        max_value=1000,
        value=42
    )

# Load data
@st.cache_data
def load_data():
    """Load spam dataset"""
    try:
        df = pd.read_csv('data/sms_spam_no_header.csv', names=['label', 'message'])
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

# Text preprocessing
def preprocess_text(text):
    """Clean and preprocess text"""
    # Convert to lowercase
    text = text.lower()
    # Remove special characters and digits
    text = re.sub(r'[^a-z\s]', '', text)
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text

# Load data
df = load_data()

if df is not None:
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Overview", "🔍 Preprocessing", "🤖 Model Training", "🎯 Prediction"])
    
    with tab1:
        st.header("Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Messages", len(df))
        with col2:
            spam_count = len(df[df['label'] == 'spam'])
            st.metric("Spam Messages", spam_count)
        with col3:
            ham_count = len(df[df['label'] == 'ham'])
            st.metric("Ham Messages", ham_count)
        with col4:
            spam_ratio = (spam_count / len(df)) * 100
            st.metric("Spam Ratio", f"{spam_ratio:.1f}%")
        
        st.markdown("---")
        
        # Show sample data
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📨 Sample Data")
            st.dataframe(df.head(10), use_container_width=True)
        
        with col2:
            st.subheader("📈 Class Distribution")
            
            # Pie chart
            label_counts = df['label'].value_counts()
            fig = go.Figure(data=[go.Pie(
                labels=label_counts.index,
                values=label_counts.values,
                hole=0.3,
                marker=dict(colors=['#2ecc71', '#e74c3c'])
            )])
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
        
        # Message length analysis
        st.subheader("📏 Message Length Analysis")
        
        df['message_length'] = df['message'].apply(len)
        df['word_count'] = df['message'].apply(lambda x: len(x.split()))
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = go.Figure()
            for label in ['ham', 'spam']:
                data = df[df['label'] == label]['message_length']
                fig.add_trace(go.Histogram(
                    x=data,
                    name=label.capitalize(),
                    opacity=0.7
                ))
            fig.update_layout(
                title="Character Count Distribution",
                xaxis_title="Number of Characters",
                yaxis_title="Frequency",
                barmode='overlay'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = go.Figure()
            for label in ['ham', 'spam']:
                data = df[df['label'] == label]['word_count']
                fig.add_trace(go.Histogram(
                    x=data,
                    name=label.capitalize(),
                    opacity=0.7
                ))
            fig.update_layout(
                title="Word Count Distribution",
                xaxis_title="Number of Words",
                yaxis_title="Frequency",
                barmode='overlay'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.header("Data Preprocessing")
        
        # Preprocess all messages
        df['processed_message'] = df['message'].apply(preprocess_text)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Message")
            sample_idx = st.number_input("Sample Index", 0, len(df)-1, 0)
            st.text_area("Original", df.iloc[sample_idx]['message'], height=150)
        
        with col2:
            st.subheader("Processed Message")
            st.text_area("Processed", df.iloc[sample_idx]['processed_message'], height=150)
        
        # Word frequency analysis
        st.subheader("🔤 Most Common Words")
        
        col1, col2 = st.columns(2)
        
        # Ham messages
        with col1:
            st.markdown("**Ham Messages**")
            ham_text = ' '.join(df[df['label'] == 'ham']['processed_message'])
            ham_words = ham_text.split()
            ham_counter = Counter(ham_words)
            ham_common = pd.DataFrame(ham_counter.most_common(15), columns=['Word', 'Count'])
            
            fig = px.bar(ham_common, x='Count', y='Word', orientation='h', 
                        color='Count', color_continuous_scale='Greens')
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        # Spam messages
        with col2:
            st.markdown("**Spam Messages**")
            spam_text = ' '.join(df[df['label'] == 'spam']['processed_message'])
            spam_words = spam_text.split()
            spam_counter = Counter(spam_words)
            spam_common = pd.DataFrame(spam_counter.most_common(15), columns=['Word', 'Count'])
            
            fig = px.bar(spam_common, x='Count', y='Word', orientation='h',
                        color='Count', color_continuous_scale='Reds')
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.header("Model Training & Evaluation")
        
        # Prepare data
        X = df['processed_message']
        y = df['label'].map({'ham': 0, 'spam': 1})
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_seed, stratify=y
        )
        
        # Feature extraction
        if vectorizer_option == "TF-IDF":
            vectorizer = TfidfVectorizer(max_features=3000, stop_words='english')
        else:
            vectorizer = CountVectorizer(max_features=3000, stop_words='english')
        
        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)
        
        # Model selection
        if model_option == "Naive Bayes":
            model = MultinomialNB()
        elif model_option == "SVM":
            model = SVC(kernel='linear', random_state=random_seed)
        elif model_option == "Logistic Regression":
            model = LogisticRegression(max_iter=1000, random_state=random_seed)
        else:  # Perceptron
            # Perceptron needs scaled data
            scaler = StandardScaler(with_mean=False)
            X_train_vec = scaler.fit_transform(X_train_vec)
            X_test_vec = scaler.transform(X_test_vec)
            model = Perceptron(max_iter=1000, random_state=random_seed)
        
        # Train model
        with st.spinner("Training model..."):
            model.fit(X_train_vec, y_train)
            y_pred = model.predict(X_test_vec)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Display metrics
        st.subheader("📊 Performance Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Accuracy", f"{accuracy:.4f}")
        with col2:
            st.metric("Precision", f"{precision:.4f}")
        with col3:
            st.metric("Recall", f"{recall:.4f}")
        with col4:
            st.metric("F1-Score", f"{f1:.4f}")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Confusion Matrix
            st.subheader("🎯 Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred)
            
            fig = go.Figure(data=go.Heatmap(
                z=cm,
                x=['Ham', 'Spam'],
                y=['Ham', 'Spam'],
                colorscale='Blues',
                text=cm,
                texttemplate='%{text}',
                textfont={"size": 20}
            ))
            fig.update_layout(
                xaxis_title="Predicted",
                yaxis_title="Actual",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Metrics comparison
            st.subheader("📈 Metrics Comparison")
            
            metrics_df = pd.DataFrame({
                'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                'Score': [accuracy, precision, recall, f1]
            })
            
            fig = px.bar(metrics_df, x='Metric', y='Score', 
                        color='Score', color_continuous_scale='Viridis')
            fig.update_layout(height=400, showlegend=False)
            fig.update_yaxes(range=[0, 1])
            st.plotly_chart(fig, use_container_width=True)
        
        # Classification report
        st.subheader("📋 Classification Report")
        report = classification_report(y_test, y_pred, target_names=['Ham', 'Spam'], output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df.round(4), use_container_width=True)
        
        # Feature importance (for models that support it)
        if model_option in ["Naive Bayes", "Logistic Regression"]:
            st.subheader("🔍 Most Important Features")
            
            if model_option == "Naive Bayes":
                feature_importance = model.feature_log_prob_[1] - model.feature_log_prob_[0]
            else:  # Logistic Regression
                feature_importance = model.coef_[0]
            
            # Get top spam-indicating features
            feature_names = vectorizer.get_feature_names_out()
            top_spam_idx = np.argsort(feature_importance)[-20:]
            top_spam_features = [(feature_names[i], feature_importance[i]) for i in top_spam_idx]
            
            spam_df = pd.DataFrame(top_spam_features, columns=['Feature', 'Importance'])
            
            fig = px.bar(spam_df, x='Importance', y='Feature', orientation='h',
                        color='Importance', color_continuous_scale='Reds')
            fig.update_layout(height=500, showlegend=False, title="Top Spam-Indicating Words")
            st.plotly_chart(fig, use_container_width=True)
        
        # Store model in session state for prediction
        st.session_state['model'] = model
        st.session_state['vectorizer'] = vectorizer
        st.session_state['scaler'] = scaler if model_option == "Perceptron" else None
    
    with tab4:
        st.header("Real-time Prediction")
        
        if 'model' not in st.session_state:
            st.warning("⚠️ Please train a model first in the 'Model Training' tab!")
        else:
            st.markdown("### Test your own messages")
            
            # Text input
            user_message = st.text_area(
                "Enter a message to classify:",
                height=150,
                placeholder="Type or paste a message here..."
            )
            
            col1, col2, col3 = st.columns([1, 1, 1])
            
            with col2:
                predict_button = st.button("🔍 Classify Message", type="primary", use_container_width=True)
            
            if predict_button and user_message:
                # Preprocess
                processed = preprocess_text(user_message)
                
                # Vectorize
                message_vec = st.session_state['vectorizer'].transform([processed])
                
                # Scale if using Perceptron
                if st.session_state['scaler'] is not None:
                    message_vec = st.session_state['scaler'].transform(message_vec)
                
                # Predict
                prediction = st.session_state['model'].predict(message_vec)[0]
                
                # Get probability if available
                if hasattr(st.session_state['model'], 'predict_proba'):
                    proba = st.session_state['model'].predict_proba(message_vec)[0]
                    confidence = max(proba) * 100
                else:
                    confidence = None
                
                # Display result
                st.markdown("---")
                st.subheader("📊 Classification Result")
                
                if prediction == 1:
                    st.error("🚨 **SPAM DETECTED**")
                    result_color = "#e74c3c"
                else:
                    st.success("✅ **HAM (Not Spam)**")
                    result_color = "#2ecc71"
                
                if confidence:
                    st.metric("Confidence", f"{confidence:.2f}%")
                    
                    # Confidence gauge
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=confidence,
                        title={'text': "Confidence Level"},
                        gauge={
                            'axis': {'range': [None, 100]},
                            'bar': {'color': result_color},
                            'steps': [
                                {'range': [0, 50], 'color': "lightgray"},
                                {'range': [50, 75], 'color': "gray"},
                                {'range': [75, 100], 'color': "darkgray"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 90
                            }
                        }
                    ))
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Show preprocessing
                with st.expander("🔍 View Preprocessing Steps"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**Original:**")
                        st.text(user_message)
                    with col2:
                        st.markdown("**Processed:**")
                        st.text(processed)
            
            # Pre-defined examples
            st.markdown("---")
            st.subheader("📝 Try These Examples")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Ham Examples:**")
                if st.button("Example: Meeting tomorrow"):
                    st.session_state['example'] = "Hey, don't forget about our meeting tomorrow at 3pm"
                if st.button("Example: Dinner plans"):
                    st.session_state['example'] = "Are you free for dinner tonight? Let me know!"
                if st.button("Example: Work question"):
                    st.session_state['example'] = "Can you send me the report when you get a chance?"
            
            with col2:
                st.markdown("**Spam Examples:**")
                if st.button("Example: Prize winner"):
                    st.session_state['example'] = "WINNER!! You have won a £1000 prize! Call now to claim!"
                if st.button("Example: Free offer"):
                    st.session_state['example'] = "FREE entry to win! Text WIN to 12345. Standard rates apply"
                if st.button("Example: Urgent offer"):
                    st.session_state['example'] = "URGENT! You have been selected for a special offer. Click here now!"

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Built with ❤️ using Streamlit | Following CRISP-DM Methodology</p>
    <p>📧 Spam Email Detection System | Machine Learning for Text Classification</p>
</div>
""", unsafe_allow_html=True)
