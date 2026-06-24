# 📰 Multi-Class News Article Classification Using Machine Learning

> An intelligent news classification system that automatically categorizes news articles into **Business, Entertainment, Politics, Sport, and Technology** using Machine Learning and Natural Language Processing (NLP).

---

## 📌 Project Overview

With the rapid growth of digital news platforms, manually organizing articles into categories has become challenging and time-consuming. This project automates the classification process using Machine Learning algorithms and TF-IDF feature extraction.

The application is deployed through an interactive **Streamlit Web Interface**, allowing users to classify individual news articles or upload CSV files for batch predictions.

---

## 🎯 Objectives

- Automate news article classification.
- Convert textual data into numerical features using TF-IDF.
- Compare the performance of multiple Machine Learning models.
- Provide a user-friendly web interface for predictions.
- Evaluate models using standard classification metrics.

---

## 🗂 Dataset

The project uses the **BBC News Dataset**, containing articles categorized into:

- 💼 Business
- 🎭 Entertainment
- 🏛 Politics
- ⚽ Sport
- 💻 Technology

The dataset is balanced, clean, and suitable for multi-class text classification tasks.

---

## ⚙️ Technologies Used

| Technology | Purpose |
|------------|----------|
| Python | Core Programming Language |
| Pandas | Data Processing |
| Scikit-learn | Machine Learning Models |
| Streamlit | Web Application |
| TF-IDF | Feature Extraction |
| Matplotlib | Data Visualization |
| Seaborn | Confusion Matrix Visualization |

---

## 🧠 Machine Learning Models

The following algorithms are implemented and compared:

### 1️⃣ Support Vector Machine (SVM)
- Effective for high-dimensional text data
- Excellent classification performance

### 2️⃣ Logistic Regression
- Fast and highly accurate
- Performs exceptionally well for text classification

### 3️⃣ Naive Bayes
- Probabilistic classifier
- Computationally efficient

### 4️⃣ Decision Tree
- Easy to interpret
- May suffer from overfitting

### 5️⃣ K-Nearest Neighbors (KNN)
- Instance-based learning
- Suitable for similarity-based classification

---

## 🔍 Feature Extraction

Text data is transformed into numerical vectors using:

### TF-IDF (Term Frequency – Inverse Document Frequency)

TF-IDF assigns:
- Higher weight to important words
- Lower weight to commonly occurring words

```python
TfidfVectorizer(stop_words='english', max_features=5000)
```

---

## 🚀 Application Features

### 📝 Single Article Classification
- Enter news content manually.
- Predict category instantly.

### 📂 Batch CSV Prediction
- Upload CSV files containing news articles.
- Predict categories for multiple articles simultaneously.

### 📊 Performance Metrics
- Accuracy Score
- Precision
- Recall
- F1-Score

### 🔥 Confusion Matrix Visualization
- Interactive heatmap representation.

### 📥 Export Results
- Download prediction results as CSV.

---

## 📈 Model Performance

| Model | Accuracy |
|---------|----------|
| Logistic Regression | 98.59% |
| SVM | 97.89% |
| Naive Bayes | 97.65% |
| KNN | 93.66% |
| Decision Tree | 80.52% |

---

## 🏗 Project Structure

```text
├── app.py
├── bbc_news_text.csv
├── Documentation.docx
├── ML Project.pptx
├── requirements.txt
└── README.md
```

---

## ▶️ Installation & Setup

### Clone Repository

```bash
git clone https://github.com/your-username/news-classifier.git
cd news-classifier
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
streamlit run app.py
```

---

## 📸 Application Workflow

1. Load BBC News Dataset
2. Preprocess Text Data
3. Convert Text to TF-IDF Features
4. Train Machine Learning Models
5. Evaluate Performance
6. Predict News Categories
7. Visualize Results

---

## 📊 Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

These metrics help compare the effectiveness of different classifiers.

---

## 🌟 Future Enhancements

- Integrate Deep Learning Models (LSTM, BERT)
- Real-time News Classification API
- Multilingual News Support
- Cloud Deployment
- News Recommendation System

---

## 📚 References

- Scikit-learn Documentation
- BBC News Dataset
- Streamlit Documentation
- Natural Language Processing Resources

---

## 📄 License

This project is developed for educational and academic purposes.

---

⭐ If you found this project useful, consider giving it a star on GitHub!
