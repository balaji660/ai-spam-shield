# 🛡️ AI Email & SMS Spam Shield

An end-to-end Machine Learning and Natural Language Processing (NLP) web application that detects whether an email or SMS message is **Spam** or **Safe (Not Spam)** in real time.

---

## ✨ Key Features
* **Real-Time Classification:** Instantly analyzes any email or text message and predicts if it is Spam or Genuine.
* **Confidence Score & Visual Meter:** Displays prediction probability percentages alongside an interactive progress bar.
* **One-Click Quick Test Samples:** Built-in sample buttons to test spam and normal messages effortlessly.
* **Message Analytics:** Provides instant character and word counts for the analyzed text.
* **Clean & Responsive UI:** Modern dashboard built with Streamlit featuring a helpful sidebar guide.

---

## 🛠️ Tech Stack
* **Programming Language:** Python
* **Machine Learning & NLP:** Scikit-Learn, NLTK (Tokenization, Stopword Removal, Porter Stemming), TF-IDF Vectorizer
* **Frontend / Web Framework:** Streamlit
* **Data Handling:** Pandas, Pickle

---

## ⚙️ How It Works
1. **Text Preprocessing:** Converts text to lowercase, removes special characters/punctuation, filters out English stopwords, and applies stemming using `PorterStemmer`.
2. **Feature Extraction:** Transforms cleaned text into numerical vectors using a pre-trained **TF-IDF Vectorizer** (`vectorizer.pkl`).
3. **Prediction:** Feeds the vectorized input into a trained Machine Learning classifier (`model.pkl`) achieving **~97% accuracy** to output the final result and confidence score.

---

## 🚀 Run Locally
If you want to run this project on your local machine:

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd ai-spam-shield
   ```

2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit app:**
   ```bash
   streamlit run email.py
   ```

---

## 📂 Project Structure
```text
├── email.py            # Main Streamlit web application
├── model.pkl           # Pre-trained Machine Learning classification model
├── vectorizer.pkl      # Pre-trained TF-IDF vectorizer
├── requirements.txt    # Python dependencies for deployment
└── README.md           # Project documentation
```

---

## 🙏 Acknowledgments
* Dataset & base problem concept inspired by the open-source **UCI SMS Spam Collection Dataset**.
*
