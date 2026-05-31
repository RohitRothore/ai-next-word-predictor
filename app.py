import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(
    page_title="AI Next Word Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_resources():
    model = load_model("next_word_lstm.h5")

    with open("tokenizer.pickle", "rb") as handle:
        tokenizer = pickle.load(handle)

    return model, tokenizer


model, tokenizer = load_resources()

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

.stApp{
    background: linear-gradient(
        135deg,
        #020617 0%,
        #0F172A 50%,
        #1E1B4B 100%
    );
    color: white;
}

/* Main Container */
.block-container{
    max-width:1200px;
    padding-top:1rem;
}

/* Sidebar */
section[data-testid="stSidebar"]{
    background:#0F172A;
    border-right:1px solid rgba(255,255,255,0.08);
    color:#CBD5E1;
}

[data-testid=stMetricLabel] {
    color:#CBD5E1;
}

[data-testid=stMetricValue] {
    color:#CBD5E1;
}
/* Hero */

.hero{
    text-align:center;
    margin-bottom:30px;
}

.hero-title{
    font-size:3rem;
    font-weight:700;
    line-height:1.1;
}

.hero-subtitle{
    color:#CBD5E1;
    font-size:1.5rem;
    margin-top:10px;
}

.stTextArea p {
    color:#CBD5E1;
    font-size:2rem;
    margin-bottom:10px;
}

.stTextArea div {
    border-radius: 24px !important;
}

/* Text Area */

    .stTextArea textarea {
        border: 1px solid rgba(148, 163, 184, 0.22) !important;
        border-radius: 24px !important;
        background: rgba(15,23,42,0.95) !important;
        color: #fff !important;
        padding: 22px !important;
        font-size: 17px !important;
    }
    
        .stTextArea {
        border-radius: 24px !important;
        border: 1px solid rgba(148, 163, 184, 0.22) !important;
        background: rgba(15,23,42,0.95) !important;
        padding: 22px !important;
    }

    .stTextArea textarea:focus {
        border-color: rgba(124, 58, 237, 0.8) !important;
        box-shadow: 0 0 24px rgba(124,58,237,0.24) !important;
    }

/* Predict Button */

.stButton button{
    width:100%;
    height:60px;

    background:linear-gradient(
        90deg,
        #2563EB,
        #7C3AED
    );

    color:white;

    border:none;

    border-radius:14px;

    font-size:18px;
    font-weight:700;

    transition:0.3s;
    min-width: 300px;
}

.stButton button:hover{
    transform:translateY(-2px);
}

/* Prediction Card */

.prediction-card{
    background:linear-gradient(
        135deg,
        #2563EB,
        #7C3AED
    );

    padding:16px;

    border-radius:24px;

    text-align:center;

    margin-top:20px;

    box-shadow:
    0 20px 40px rgba(124,58,237,.35);
    display: flex;
    gap: 24px;
    justify-content: space-evenly;
}

.prediction-label{
    color:#E2E8F0;
    font-size:32px;
}

.prediction-word{
    color:white;
    font-size:32px;
    font-weight:700;
}

.prediction-score{
    color:white;
    font-size:32px;
}

/* Footer */

.footer{
    text-align:center;
    color:#94A3B8;
    margin-top:50px;
    padding-bottom:20px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("📊 AI Analytics")

    st.metric(
        "Vocabulary",
        f"{len(tokenizer.word_index):,}"
    )

    st.metric(
        "Parameters",
        f"{model.count_params():,}"
    )

    st.metric(
        "Sequence Length",
        model.input_shape[1]
    )

    st.divider()

    st.success("✅ Model Loaded")

    st.info("""
    This application uses a trained
    LSTM Neural Network to predict
    the next word in a sentence.
    """)

# ==========================================
# HERO SECTION
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-title">
        🧠 AI Next Word Predictor
    </div>
    <div class="hero-subtitle">
        Predict the next word using Deep Learning,
        NLP and LSTM Networks
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# INPUT CARD
# ==========================================

input_text = st.text_area(
    "✍️ Enter Your Text",
    height=160,
    placeholder="Example: Then a command to",
)

# ==========================================
# EXAMPLES
# ==========================================

st.markdown("### 🚀 Quick Examples")

example_cols = st.columns(5)

examples = [
    "Then a command to",
    "Artificial intelligence is",
    "Machine learning can",
    "The future of technology",
    "Deep learning models"
]

for col, text in zip(example_cols, examples):
    with col:
        st.caption(text)

# ==========================================
# PREDICTION BUTTON
# ==========================================

predict_clicked = st.button("🚀 Predict Next Word")

if predict_clicked:

    if not input_text.strip():
        st.warning("Please enter some text.")
        st.stop()

    with st.spinner("🧠 AI is analyzing your sentence..."):

        max_sequence_len = model.input_shape[1] + 1

        token_list = tokenizer.texts_to_sequences(
            [input_text]
        )[0]

        if len(token_list) == 0:
            st.error("Words not found in vocabulary.")
            st.stop()

        token_list = pad_sequences(
            [token_list],
            maxlen=max_sequence_len - 1,
            padding="pre"
        )

        predictions = model.predict(
            token_list,
            verbose=0
        )[0]

        top_indices = predictions.argsort()[-5:][::-1]

        best_index = top_indices[0]

        predicted_word = tokenizer.index_word.get(
            best_index,
            "Unknown"
        )

        confidence = float(
            predictions[best_index] * 100
        )

    # ==========================================
    # MAIN PREDICTION CARD
    # ==========================================

    st.markdown(
        f"""
        <div class="prediction-card">
            <div class="prediction-label">
                Predicted Next Word ->
            </div>
            <div class="prediction-word">
                {predicted_word}
            </div>
            <div class="prediction-score">
                Confidence: {confidence:.2f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ==========================================
    # TOP 5 PREDICTIONS
    # ==========================================

    st.subheader("🎯 Top 5 Predictions")

    for idx in top_indices:

        word = tokenizer.index_word.get(
            idx,
            "Unknown"
        )

        probability = float(
            predictions[idx] * 100
        )

        col1, col2 = st.columns([5, 1])

        with col1:
            st.progress(probability / 100)

        with col2:
            st.write(
                f"**{word}**"
            )

        st.caption(
            f"{probability:.2f}% confidence"
        )

# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
Built with ❤️ using TensorFlow • Keras • Streamlit • Deep Learning
</div>
""", unsafe_allow_html=True)