import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Page configuration (Must be the first Streamlit command)
st.set_page_config(
    page_title="AI Spam Shield",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Download required NLTK data silently
@st.cache_resource
def download_nltk_data():
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)

download_nltk_data()

ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    y = [i for i in text if i.isalnum()]
    text = [i for i in y if i not in stopwords.words('english') and i not in string.punctuation]
    y = [ps.stem(i) for i in text]
    return " ".join(y)

# Load vectorizer and model with caching for fast performance
@st.cache_resource
def load_models():
    tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
    model = pickle.load(open('model.pkl', 'rb'))
    return tfidf, model

tfidf, model = load_models()

# Custom CSS for a cleaner, modern look
st.markdown("""
    <style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #888888;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://flaticon.com", width=80)
    st.title("🛡️ AI Spam Shield")
    st.markdown("---")
    st.markdown("### 📌 About Project")
    st.write(
        "This Machine Learning app analyzes email and SMS text using **NLP (Natural Language Processing)** "
        "and **TF-IDF Vectorization** to detect spam with high accuracy."
    )
    st.markdown("### ⚙️ How to Use")
    st.markdown(
        "1. Paste your message or click a **Sample** button.\n"
        "2. Click **Analyze Message**.\n"
        "3. View the prediction and confidence score."
    )
    st.markdown("---")
    st.caption("Built with Python, Scikit-Learn & Streamlit")

# --- MAIN PAGE ---
st.markdown('<div class="main-header">🛡️ Email & SMS Spam Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Powered by Machine Learning & Natural Language Processing</div>', unsafe_allow_html=True)

# Session state to handle sample text buttons
if "sample_text" not in st.session_state:
    st.session_state.sample_text = ""

st.markdown("**Quick Test Samples (Click to auto-fill):**")
col1, col2, col3 = st.columns([1, 1, 0.8])

with col1:
    if st.button("📩 Try Spam Sample", use_container_width=True):
        st.session_state.sample_text = "URGENT! You have won a $1,000 Walmart gift card. Go to http://bit.ly to claim your prize before it expires!"

with col2:
    if st.button("✅ Try Normal Sample", use_container_width=True):
        st.session_state.sample_text = "Hi team, just a reminder that our weekly project sync is scheduled for tomorrow at 10:30 AM. Please bring your updates."

with col3:
    if st.button("🗑️ Clear", use_container_width=True):
        st.session_state.sample_text = ""

# Text input area
input_sms = st.text_area(
    "Message Content:",
    value=st.session_state.sample_text,
    height=160,
    placeholder="Type or paste the email/SMS text you want to check here..."
)

# Analyze button
if st.button("🔍 Analyze Message", type="primary", use_container_width=True):
    if input_sms.strip() == "":
        st.warning("⚠️ Please enter or select a message to analyze.")
    else:
        with st.spinner("Analyzing message patterns..."):
            # 1. Preprocess & Vectorize
            transformed_sms = transform_text(input_sms)
            vector_input = tfidf.transform([transformed_sms])
            
            # 2. Predict
            result = model.predict(vector_input)[0]
            
            # Get probability if supported by the model
            try:
                proba = model.predict_proba(vector_input)[0]
                spam_prob = round(proba[1] * 100, 2)
                ham_prob = round(proba[0] * 100, 2)
            except Exception:
                spam_prob = 100.0 if result == 1 else 0.0
                ham_prob = 100.0 - spam_prob

        st.markdown("---")
        st.subheader("📊 Analysis Result")

        if result == 1:
            st.error(f"🚨 **SPAM DETECTED!** (Spam Confidence: **{spam_prob}%**)")
            st.progress(int(spam_prob))
            st.caption("⚠️ Caution: This message contains patterns commonly found in phishing, promotional, or scam messages.")
        else:
            st.success(f"✅ **SAFE / NOT SPAM** (Safety Confidence: **{ham_prob}%**)")
            st.progress(int(ham_prob))
            st.caption("👍 This message appears to be genuine and safe.")

        # Message Statistics
        st.markdown("---")
        m_col1, m_col2 = st.columns(2)
        m_col1.metric("Character Count", len(input_sms))
        m_col2.metric("Word Count", len(input_sms.split()))