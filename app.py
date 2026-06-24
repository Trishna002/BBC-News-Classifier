# ===============================
# 📰 Streamlit BBC News Classifier - Predict Button Version
# ===============================

import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="BBC News Classifier", layout="wide")

# -------------------------------
# Load Dataset
# -------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("bbc_news_text.csv")

df = load_data()

# -------------------------------
# Feature & Target
# -------------------------------
X = df['text']
y = df['labels']

# -------------------------------
# Split & Vectorize
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -------------------------------
# Models
# -------------------------------
model_dict = {
    "SVM (LinearSVC)": LinearSVC(),
    "Decision Tree": DecisionTreeClassifier(max_depth=20, random_state=42),
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5)
}

# -------------------------------
# Sidebar Options
# -------------------------------
st.sidebar.title("⚙️ Settings")
selected_model_name = st.sidebar.selectbox("Select Model", list(model_dict.keys()))
show_metrics = st.sidebar.checkbox("Show Model Metrics")
show_cm = st.sidebar.checkbox("Show Confusion Matrix")
mode = st.sidebar.radio("Mode", ["Single Article", "Batch CSV Upload"])

# -------------------------------
# Train Selected Model
# -------------------------------
@st.cache_data
def train_model(name):
    model = model_dict[name]
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)
    acc = round(accuracy_score(y_test, y_pred), 4)
    report = classification_report(y_test, y_pred, output_dict=True)
    return model, acc, report, y_pred

model, acc, report, y_pred_test = train_model(selected_model_name)

# -------------------------------
# Single Article Prediction
# -------------------------------
if mode == "Single Article":
    st.subheader("📝 Classify a News Article")
    news_input = st.text_area("Enter News Text:", height=150)
    
    if st.button("Predict"):
        if news_input.strip() == "":
            st.warning("Please enter some text!")
        else:
            text_vec = vectorizer.transform([news_input])
            prediction = model.predict(text_vec)[0]
            st.success(f"Predicted Category: **{prediction}**")
            
            if show_metrics:
                st.write(f"**Accuracy:** {acc}")
                report_df = pd.DataFrame(report).transpose()
                st.dataframe(report_df)
            
            if show_cm:
                cm = confusion_matrix(y_test, y_pred_test)
                fig, ax = plt.subplots(figsize=(6,5))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                ax.set_xlabel("Predicted Labels")
                ax.set_ylabel("Actual Labels")
                ax.set_title(f"Confusion Matrix - {selected_model_name}")
                st.pyplot(fig)

# -------------------------------
# Batch CSV Upload Prediction
# -------------------------------
if mode == "Batch CSV Upload":
    st.subheader("📂 Upload CSV File with News Articles")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        if 'text' not in batch_df.columns:
            st.error("CSV must have a column named 'text'.")
        else:
            st.write("Preview of uploaded file:")
            st.dataframe(batch_df.head())
            
            if st.button("Predict Batch"):
                batch_vec = vectorizer.transform(batch_df['text'])
                batch_pred = model.predict(batch_vec)
                batch_df['Predicted_Category'] = batch_pred
                
                st.success("✅ Batch Predictions Completed!")
                st.dataframe(batch_df)
                
                # Option to download results
                csv = batch_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Predictions CSV",
                    data=csv,
                    file_name="news_predictions.csv",
                    mime="text/csv"
                )
