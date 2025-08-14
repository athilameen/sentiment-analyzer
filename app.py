import os

# Force Streamlit to use writable directories on HF Spaces
os.environ["STREAMLIT_CONFIG_DIR"] = "/tmp/.streamlit"
os.environ["STREAMLIT_CACHE_DIR"] = "/tmp/.streamlit-cache"
os.environ["STREAMLIT_BROWSER_GATHERUSAGESTATS"] = "false"
os.environ["HOME"] = "/tmp"  # Redirect home for machine_id file

# Create required directories in /tmp
os.makedirs("/tmp/.streamlit", exist_ok=True)
os.makedirs("/tmp/.streamlit-cache", exist_ok=True)

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# --- Page Configuration ---
st.set_page_config(page_title="Sentiment Analyzer", page_icon="💬", layout="centered")

# --- Custom CSS ---
# (Keep your existing CSS styles here)
# ... [Your existing CSS code] ...

# --- Title ---
st.markdown("<h1 class='title'>💬 Sentiment Analyzer</h1>", unsafe_allow_html=True)

# --- Load Data ---
@st.cache_data
def load_data():
    # FIXED: Corrected filename from sentiment.csv
    return pd.read_csv("sentiment.csv")  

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

# --- Rest of your existing code ---
# ... [Keep the rest of your existing code unchanged] ...