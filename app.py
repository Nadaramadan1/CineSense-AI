
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="CineSense AI | Movie Sentiment Analyzer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL_ID = "Nadaramadan10/cinesense-distilbert"

# =====================================================
# THEME
# =====================================================

if "theme_choice" not in st.session_state:
    st.session_state.theme_choice = "🌙 Dark"

if "review_text" not in st.session_state:
    st.session_state.review_text = ""

theme_choice = st.session_state.theme_choice
is_dark = theme_choice == "🌙 Dark"

if is_dark:
    BG = "#090D18"
    SURFACE = "#111827"
    SURFACE_2 = "#172235"
    TEXT = "#F4F0E8"
    MUTED = "#A3ADBD"
    GOLD = "#D9B56D"
    BORDER = "#293449"
    INPUT_BG = "#101827"
    SHADOW = "rgba(0,0,0,0.25)"
else:
    BG = "#F4F3EF"
    SURFACE = "#FFFFFF"
    SURFACE_2 = "#F0EDE5"
    TEXT = "#172033"
    MUTED = "#697386"
    GOLD = "#A47B32"
    BORDER = "#E3DED2"
    INPUT_BG = "#FFFFFF"
    SHADOW = "rgba(35,35,35,0.06)"

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown(f"""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

:root {{
    --bg: {BG};
    --surface: {SURFACE};
    --surface-2: {SURFACE_2};
    --text: {TEXT};
    --muted: {MUTED};
    --gold: {GOLD};
    --border: {BORDER};
    --input-bg: {INPUT_BG};
    --shadow: {SHADOW};
}}

.stApp {{
    background: var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}}

.block-container {{
    max-width: 1120px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}}

header[data-testid="stHeader"] {{
    background: transparent;
}}

h1, h2, h3, p, label {{
    color: var(--text);
}}

#MainMenu, footer {{
    visibility: hidden;
}}

div[data-testid="stRadio"] > label {{
    display: none;
}}

div[data-testid="stRadio"] > div {{
    gap: 0.5rem;
}}

div[data-testid="stRadio"] label {{
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 0.35rem 0.8rem;
    border-radius: 20px;
}}

.brand {{
    display: flex;
    align-items: center;
    gap: 12px;
}}

.brand-icon {{
    width: 43px;
    height: 43px;
    border-radius: 13px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(145deg, #D9B56D, #94713A);
    font-size: 23px;
}}

.brand-name {{
    font-size: 1.25rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    color: var(--text);
}}

.brand-sub {{
    font-size: 0.7rem;
    color: var(--muted);
    letter-spacing: 2px;
    text-transform: uppercase;
}}

.hero {{
    position: relative;
    overflow: hidden;
    background: linear-gradient(120deg, var(--surface), var(--surface-2));
    border: 1px solid var(--border);
    border-radius: 24px;
    padding: 3.2rem 2.5rem;
    margin-top: 1.5rem;
    margin-bottom: 2rem;
    box-shadow: 0 15px 40px var(--shadow);
}}

.hero::after {{
    content: "CINEMA";
    position: absolute;
    right: -15px;
    bottom: -35px;
    font-size: 6rem;
    font-weight: 800;
    letter-spacing: 8px;
    color: var(--gold);
    opacity: 0.055;
    pointer-events: none;
}}

.eyebrow {{
    color: var(--gold);
    text-transform: uppercase;
    letter-spacing: 3px;
    font-size: 0.75rem;
    font-weight: 700;
    margin-bottom: 1rem;
}}

.hero h1 {{
    font-family: 'Playfair Display', serif;
    font-size: clamp(2.4rem, 5vw, 4.1rem);
    line-height: 1.15;
    margin: 0;
    color: var(--text);
}}

.hero h1 span {{
    color: var(--gold);
}}

.hero p {{
    color: var(--muted);
    font-size: 1.05rem;
    max-width: 650px;
    line-height: 1.8;
    margin-top: 1rem;
}}

.section-heading {{
    font-family: 'Playfair Display', serif;
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--text);
    margin-bottom: 0.3rem;
}}

.section-description {{
    color: var(--muted);
    font-size: 0.92rem;
    margin-bottom: 1rem;
}}

div[data-testid="stTextArea"] textarea {{
    background: var(--input-bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 14px;
    font-family: 'DM Sans', sans-serif;
    font-size: 1rem;
    padding: 1rem;
}}

div[data-testid="stTextArea"] textarea:focus {{
    border-color: var(--gold);
    box-shadow: 0 0 0 1px var(--gold);
}}

div.stButton > button {{
    border-radius: 12px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    font-weight: 600;
    transition: all 0.2s ease;
}}

div.stButton > button:hover {{
    border-color: var(--gold);
    color: var(--gold);
}}

div.stButton > button[kind="primary"] {{
    background: linear-gradient(110deg, #C9A45F, #E4C889);
    color: #171717;
    border: none;
    font-weight: 800;
    min-height: 3.2rem;
}}

div.stButton > button[kind="primary"]:hover {{
    background: linear-gradient(110deg, #E0BD79, #F0D99F);
    color: #171717;
    border: none;
}}

.sample-label {{
    color: var(--muted);
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin: 0.8rem 0;
}}

.result-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 1.8rem;
    margin-top: 1.2rem;
    box-shadow: 0 10px 30px var(--shadow);
}}

.result-label {{
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 2px;
    font-size: 0.75rem;
    font-weight: 700;
}}

.result-positive {{
    color: #20B981;
    font-family: 'Playfair Display', serif;
    font-size: 2.4rem;
    font-weight: 800;
    margin-top: 0.5rem;
}}

.result-negative {{
    color: #E16A69;
    font-family: 'Playfair Display', serif;
    font-size: 2.4rem;
    font-weight: 800;
    margin-top: 0.5rem;
}}

.metric-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.2rem;
    min-height: 115px;
    box-shadow: 0 6px 20px var(--shadow);
}}

.metric-label {{
    color: var(--muted);
    font-size: 0.78rem;
    font-weight: 600;
}}

.metric-value {{
    color: var(--gold);
    font-size: 1.8rem;
    font-weight: 800;
    margin-top: 0.5rem;
}}

.info-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.3rem;
    height: 100%;
}}

.info-card h4 {{
    color: var(--gold);
    margin-top: 0;
}}

.info-card p {{
    color: var(--muted);
    font-size: 0.9rem;
    line-height: 1.7;
}}

.footer {{
    border-top: 1px solid var(--border);
    margin-top: 3rem;
    padding-top: 1.5rem;
    text-align: center;
    color: var(--muted);
    font-size: 0.8rem;
    line-height: 2;
}}

div[data-testid="stExpander"] {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
}}

.stProgress > div > div > div > div {{
    background-color: var(--gold);
}}

@media (max-width: 700px) {{
    .hero {{
        padding: 2rem 1.3rem;
    }}

    .hero h1 {{
        font-size: 2.5rem;
    }}

    .hero::after {{
        font-size: 3.5rem;
    }}

    .block-container {{
        padding-left: 1rem;
        padding-right: 1rem;
    }}
}}

</style>
""", unsafe_allow_html=True)


# =====================================================
# HEADER
# =====================================================

header_left, header_right = st.columns([3, 1])

with header_left:
    st.markdown("""
    <div class="brand">
        <div class="brand-icon">🎬</div>
        <div>
            <div class="brand-name">CineSense AI</div>
            <div class="brand-sub">Intelligent Movie Insights</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

with header_right:
    st.radio(
        "Appearance",
        ["🌙 Dark", "☀️ Light"],
        horizontal=True,
        key="theme_choice",
        label_visibility="collapsed"
    )

# =====================================================
# HERO SECTION
# =====================================================

st.markdown("""
<div class="hero">
    <div class="eyebrow">AI-Powered Sentiment Analysis</div>
    <h1>Every movie has a story.<br>
    <span>What's the sentiment?</span></h1>
    <p>
        Discover the emotion behind movie reviews.
        Let artificial intelligence understand whether
        an audience experience is positive or negative.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# SAMPLE REVIEWS
# =====================================================

def set_sample(text):
    st.session_state.review_text = text


st.markdown(
    '<div class="section-heading">Explore the experience</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">Try a sample review or write your own.</div>',
    unsafe_allow_html=True
)

sample_col1, sample_col2 = st.columns(2)

with sample_col1:
    st.button(
        "😊  Positive sample",
        use_container_width=True,
        on_click=set_sample,
        args=("This movie was absolutely brilliant. "
              "The acting was outstanding and I loved every minute of it!",)
    )

with sample_col2:
    st.button(
        "😞  Negative sample",
        use_container_width=True,
        on_click=set_sample,
        args=("This movie was painfully boring. "
              "The plot made no sense and the acting was terrible.",)
    )


# =====================================================
# REVIEW ANALYZER
# =====================================================

st.markdown('<div class="sample-label">Your movie review</div>',
            unsafe_allow_html=True)

review = st.text_area(
    "Write your review",
    key="review_text",
    placeholder="Tell us what you thought about the movie...",
    height=190,
    max_chars=10000,
    label_visibility="collapsed"
)

analyze_button = st.button(
    "✦  Analyze Sentiment",
    type="primary",
    use_container_width=True
)


# =====================================================
# MODEL LOADING
# =====================================================

@st.cache_resource
def load_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


# =====================================================
# PREDICTION
# =====================================================

def predict_sentiment(text, tokenizer, model, device):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=512
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

    prediction = probabilities.argmax(dim=1).item()
    confidence = probabilities[0][prediction].item()

    return prediction, confidence


# =====================================================
# RESULT DISPLAY
# =====================================================

if analyze_button:

    if not review.strip():

        st.warning("Please enter a movie review before analyzing.")

    else:

        try:

            with st.spinner("Understanding the sentiment behind your review..."):

                tokenizer, model, device = load_model()

                prediction, confidence = predict_sentiment(
                    review,
                    tokenizer,
                    model,
                    device
                )

            st.markdown("---")

            result_left, result_right = st.columns([1.3, 1])

            if prediction == 1:

                sentiment = "Positive"
                emoji = "😊"
                result_class = "result-positive"
                result_message = "This review expresses a positive sentiment."

            else:

                sentiment = "Negative"
                emoji = "😞"
                result_class = "result-negative"
                result_message = "This review expresses a negative sentiment."

            with result_left:

                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">Predicted sentiment</div>
                    <div class="{result_class}">
                        {emoji} {sentiment}
                    </div>
                    <p style="color:var(--muted);margin-top:0.6rem;">
                        {result_message}
                    </p>
                </div>
                """, unsafe_allow_html=True)

            with result_right:

                st.markdown('<div class="result-card">',
                            unsafe_allow_html=True)

                st.markdown(
                    '<div class="result-label">Prediction confidence</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div class="metric-value">{confidence:.2%}</div>',
                    unsafe_allow_html=True
                )

                st.progress(confidence)

                st.markdown(
                    '<p style="color:var(--muted);font-size:0.8rem;">'
                    'Model probability for the predicted class.'
                    '</p>',
                    unsafe_allow_html=True
                )

                st.markdown('</div>', unsafe_allow_html=True)

            st.caption(
                "Confidence is the model's predicted probability, "
                "not a guarantee that the prediction is correct."
            )

        except Exception as error:

            st.error(f"An error occurred while analyzing the review: {error}")


# =====================================================
# MODEL PERFORMANCE
# =====================================================

st.markdown("---")

st.markdown(
    '<div class="section-heading">Model Performance</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'DistilBERT evaluation results on a held-out test subset.'
    '</div>',
    unsafe_allow_html=True
)

metric1, metric2, metric3 = st.columns(3)

metrics = [
    (metric1, "TEST ACCURACY", "92.20%"),
    (metric2, "TEST F1-SCORE", "92.09%"),
    (metric3, "ROC-AUC", "97.38%")
]

for column, label, value in metrics:

    with column:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)

st.caption(
    "Evaluation was performed on a balanced, 500-review held-out "
    "subset of the IMDB dataset, not the full dataset."
)


# =====================================================
# ABOUT SECTION
# =====================================================

st.markdown("---")

about_col1, about_col2 = st.columns(2)

with about_col1:

    st.markdown("""
    <div class="info-card">
        <h4>🧠 About the Model</h4>
        <p>
            CineSense AI uses DistilBERT, a transformer-based
            language model fine-tuned for binary sentiment
            classification.
        </p>
        <p>
            <b>Task:</b> Movie review sentiment analysis<br>
            <b>Architecture:</b> DistilBERT<br>
            <b>Classes:</b> Positive and Negative
        </p>
    </div>
    """, unsafe_allow_html=True)

with about_col2:

    st.markdown("""
    <div class="info-card">
        <h4>🎞️ Understanding the Results</h4>
        <p>
            The model predicts the overall sentiment expressed
            in a movie review.
        </p>
        <p>
            It may struggle with sarcasm, mixed opinions,
            negation, and context-dependent expressions.
            Predictions should be interpreted with care.
        </p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# MODEL INFORMATION
# =====================================================

with st.expander("Technical Details & Evaluation"):

    st.markdown("""
    **Model:** DistilBERT (distilbert-base-uncased)

    **Dataset:** IMDB movie reviews

    **Evaluation setup:**
    - Balanced held-out test subset: 500 reviews
    - 250 negative reviews
    - 250 positive reviews

    **Reported metrics:**
    - Accuracy: 92.20%
    - F1-score: 92.09%
    - ROC-AUC: 97.38%

    **Limitations:**

    The model was trained and evaluated on a limited subset
    of IMDB reviews. Its performance on other domains,
    languages, or writing styles may differ.
    """)

# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    <b style="color:var(--gold);">CineSense AI</b><br>
    Powered by PyTorch · Hugging Face Transformers · Streamlit<br>
    An NLP Sentiment Analysis Project
</div>
""", unsafe_allow_html=True)
