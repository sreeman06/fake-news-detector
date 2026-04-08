import requests
import streamlit as st
import pickle

# Page config
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# Custom CSS
st.markdown("""
    <style>
    body {
        background-color: #0E1117;
    }
    .title {
        text-align: center;
        font-size: 45px;
        font-weight: bold;
        background: -webkit-linear-gradient(#00FFFF, #00FF7F);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .card {
        background-color: #161B22;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0px 0px 15px rgba(0,255,255,0.2);
    }
    .stButton>button {
        background: linear-gradient(90deg, #00FFFF, #00FF7F);
        color: black;
        font-weight: bold;
        border-radius: 12px;
        height: 50px;
        width: 100%;
    }
    </style>
""", unsafe_allow_html=True)

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Title
st.markdown('<div class="title">📰 Fake News Detector</div>', unsafe_allow_html=True)
st.markdown("### 🔍 AI-powered News Verification System")
API_KEY = "e499b21dc3dd44d9bd627835675e1128"

st.subheader("📰 Live News Headlines")

url = f"https://newsapi.org/v2/top-headlines?country=us&apiKey={API_KEY}"
response = requests.get(url).json()

if "articles" in response:
    for article in response["articles"][:5]:
        st.write("👉", article["title"])
# Card UI
st.markdown('<div class="card">', unsafe_allow_html=True)

# Input
user_input = st.text_area("✍️ Enter News Content", height=200)

# Button
if st.button("🚀 Analyze News"):
    if user_input.strip() != "":
        vec = vectorizer.transform([user_input])
        result = model.predict(vec)

        # Confidence score
        prob = model.predict_proba(vec)[0]
        confidence = max(prob) * 100

        # Output
        if result[0] == 1:
            st.success(f"✅ REAL News ({confidence:.2f}% confidence)")
        else:
            st.error(f"❌ FAKE News ({confidence:.2f}% confidence)")

        # Progress bar
        st.progress(int(confidence))

    else:
        st.warning("⚠️ Please enter news text")

st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("🚀 Built with Machine Learning | 💡 NLP Project")