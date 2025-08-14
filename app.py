import os
import sys
import builtins

# --- Critical: Must be first before any Streamlit imports ---
os.environ["STREAMLIT_GLOBAL_METRICS"] = "0"  # Completely disable metrics
os.environ["STREAMLIT_CONFIG_DIR"] = "/tmp/.streamlit"
os.environ["STREAMLIT_CACHE_DIR"] = "/tmp/.streamlit-cache"
os.environ["STREAMLIT_BROWSER_GATHERUSAGESTATS"] = "false"
os.environ["HOME"] = "/tmp"

# Create required directories
os.makedirs("/tmp/.streamlit", exist_ok=True)
os.makedirs("/tmp/.streamlit-cache", exist_ok=True)

# Create minimal config file
CONFIG_PATH = "/tmp/.streamlit/config.toml"
if not os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "w") as f:
        f.write("""
[server]
enableXsrfProtection = false
enableCORS = false
headless = true
port = 7860  # Hugging Face requires port 7860

[browser]
gatherUsageStats = false
""")

# Save the original os.makedirs function
original_makedirs = os.makedirs

# Define our safe directory creation function
def safe_makedirs(path, mode=0o777, exist_ok=False):
    # Redirect any attempts to create /.streamlit to /tmp/.streamlit
    if path.startswith('/.streamlit'):
        path = path.replace('/.streamlit', '/tmp/.streamlit', 1)
    return original_makedirs(path, mode, exist_ok=exist_ok)

# Apply the monkey patch
os.makedirs = safe_makedirs

# Now import Streamlit
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# --- Page Configuration ---
st.set_page_config(page_title="Sentiment Analyzer", page_icon="💬", layout="centered")

# --- Custom CSS ---
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
        font-family: 'Segoe UI', sans-serif;
    }
    .stButton>button {
        background-color: #007bff;
        color: white;
        border-radius: 8px;
        padding: 10px 24px;
        font-size: 16px;
        border: none;
        box-shadow: 0 2px 6px rgba(0,0,0,0.1);
    }
    .stButton>button:hover {
        background-color: #0056b3;
    }
    .result-box {
        padding: 16px;
        margin-top: 20px;
        border-radius: 10px;
        font-size: 18px;
        font-weight: 500;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        background-color: #ffffff;
    }
    .positive {
        color: #28a745;
        border-left: 5px solid #28a745;
    }
    .negative {
        color: #dc3545;
        border-left: 5px solid #dc3545;
    }
    .neutral {
        color: #ffc107;
        border-left: 5px solid #ffc107;
        background-color: #fff3cd;
    }
    .title {
        color: #007bff;
        text-align: center;
        margin-bottom: 20px;
    }
    .footer {
        margin-top: 50px;
        text-align: center;
        color: #6c757d;
        font-size: 14px;
    }
    </style>
""", unsafe_allow_html=True)

# --- Title ---
st.markdown("<h1 class='title'>💬 Sentiment Analyzer</h1>", unsafe_allow_html=True)

# --- Load Data ---
@st.cache_data
def load_data():
    # First try the correct filename
    try:
        return pd.read_csv("sentimant.csv")
    except FileNotFoundError:
        # Try common misspellings
        try:
            return pd.read_csv("sentiment.csv")
        except FileNotFoundError:
            st.error("❌ Dataset file not found. Expected 'sentimant.csv' or 'sentiment.csv'")
            st.stop()

data = load_data()

# Show sample data
with st.expander("🔍 View Training Data Sample"):
    st.dataframe(data.head(10))

# --- Validate Columns ---
if 'text' not in data.columns or 'label' not in data.columns:
    st.error("❌ CSV must have 'text' and 'label' columns")
    st.stop()

# --- Train Model ---
with st.spinner("🧠 Training model..."):
    vectorizer = CountVectorizer(stop_words='english', ngram_range=(1, 2), max_features=5000)
    X = vectorizer.fit_transform(data['text'].astype('U'))
    model = MultinomialNB()
    model.fit(X, data['label'])

st.success("✅ Model ready! Enter a sentence below.")

# --- Input & Button ---
user_input = st.text_input("📝 Enter a sentence to analyze:", key="input_text")
analyze_btn = st.button("🔍 Analyze Sentiment")

# --- Handle Result ---
if 'result' not in st.session_state:
    st.session_state.result = None

# Clear result if input changed
current_input = user_input.strip() if user_input else ""
if st.session_state.get('last_input') != current_input:
    st.session_state.result = None
    st.session_state.last_input = current_input

# Run only on button click
if analyze_btn:
    if not current_input:
        st.error("⚠️ Please enter a valid sentence before analyzing.")
    else:
        input_vec = vectorizer.transform([current_input])
        probabilities = model.predict_proba(input_vec)[0]
        max_confidence = probabilities.max()

        # 🔍 Confidence threshold
        CONFIDENCE_THRESHOLD = 0.65

        if max_confidence < CONFIDENCE_THRESHOLD:
            st.session_state.result = {
                "prediction": None,
                "confidence": max_confidence
            }
        else:
            prediction = model.predict(input_vec)[0].capitalize()
            st.session_state.result = {
                "prediction": prediction,
                "confidence": max_confidence
            }

# --- Display Result ---
if st.session_state.result:
    result = st.session_state.result

    if result["prediction"] is None:
        st.markdown("""
            <div class="result-box neutral">
                🤔 Sorry, we couldn't analyze this sentiment.
            </div>
        """, unsafe_allow_html=True)
    else:
        emoji = "😊" if result["prediction"] == "Positive" else "😞"
        result_class = "positive" if result["prediction"] == "Positive" else "negative"
        st.markdown(f"""
            <div class="result-box {result_class}">
                Sentiment: <strong>{result['prediction']}</strong> {emoji}
                <div style="font-size:14px; margin-top:8px; opacity:0.8;">
                    Confidence: {result['confidence']:.2f}
                </div>
            </div>
        """, unsafe_allow_html=True)

# --- Footer ---
st.markdown("<div class='footer'>Built with ❤️</div>", unsafe_allow_html=True)