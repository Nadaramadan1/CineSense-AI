import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================================
# CONFIG
# ==========================================

st.set_page_config(
    page_title="CineSense AI",
    page_icon="🎬",
    layout="centered"
)

MODEL_ID = "Nadaramadan10/cinesense-distilbert"

# ==========================================
# THEME
# ==========================================

if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

if "review" not in st.session_state:
    st.session_state.review = ""

dark = st.session_state.theme == "Dark"

if dark:
    bg = "#0D111B"
    surface = "#171D2A"
    text = "#F5F1E9"
    muted = "#969EAD"
    gold = "#D8B56D"
    border = "#293142"
else:
    bg = "#F8F7F3"
    surface = "#FFFFFF"
    text = "#20283A"
    muted = "#858B98"
    gold = "#A67D38"
    border = "#E9E4DA"

# ==========================================
# STYLE
# ==========================================

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');

.stApp {{
    background: {bg};
    color: {text};
    font-family: 'DM Sans', sans-serif;
}}

#MainMenu, footer, header {{
    visibility: hidden;
}}

.block-container {{
    max-width: 760px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}}

.brand {{
    color: {text};
    font-size: 1.1rem;
    font-weight: 800;
    letter-spacing: 1px;
}}

.brand span {{
    color: {gold};
}}

.hero {{
    text-align: center;
    padding-top: 5rem;
    padding-bottom: 2.5rem;
}}

.hero-icon {{
    font-size: 2.2rem;
    margin-bottom: 1rem;
}}

.hero h1 {{
    font-family: 'Playfair Display', serif;
    color: {text};
    font-size: clamp(2.5rem, 6vw, 4rem);
    line-height: 1.15;
    margin: 0;
}}

.hero h1 span {{
    color: {gold};
}}

.hero p {{
    color: {muted};
    font-size: 1rem;
    margin-top: 1rem;
}}

div[data-testid="stTextArea"] textarea {{
    background: {surface};
    color: {text};
    border: 1px solid {border};
    border-radius: 16px;
    padding: 1.1rem;
    font-size: 1rem;
    line-height: 1.7;
}}

div[data-testid="stTextArea"] textarea:focus {{
    border-color: {gold};
    box-shadow: 0 0 0 1px {gold};
}}

div.stButton > button {{
    border-radius: 12px;
    min-height: 3.1rem;
    font-weight: 700;
    transition: 0.2s ease;
}}

div.stButton > button[kind="primary"] {{
    background: {gold};
    color: #171717;
    border: none;
}}

div.stButton > button[kind="primary"]:hover {{
    background: #E6C989;
    color: #171717;
    border: none;
}}

.result {{
    margin-top: 2rem;
    padding: 2rem 1rem;
    text-align: center;
    background: {surface};
    border: 1px solid {border};
    border-radius: 18px;
}}

.result-label {{
    color: {muted};
    font-size: 0.75rem;
    letter-spacing: 2px;
    text-transform: uppercase;
}}

.result-positive {{
    color: #22B982;
    font-family: 'Playfair Display', serif;
    font-size: 2.5rem;
    font-weight: 700;
    margin: 0.7rem 0;
}}

.result-negative {{
    color: #E16D6B;
    font-family: 'Playfair Display', serif;
    font-size: 2.5rem;
    font-weight: 700;
    margin: 0.7rem 0;
}}

.confidence {{
    color: {muted};
    font-size: 0.9rem;
}}

div[data-testid="stRadio"] > label {{
    display: none;
}}

div[data-testid="stRadio"] > div {{
    justify-content: flex-end;
    gap: 0.4rem;
}}

div[data-testid="stRadio"] label {{
    color: {muted};
    font-size: 0.8rem;
}}

.footer {{
    text-align: center;
    color: {muted};
    font-size: 0.75rem;
    margin-top: 4rem;
}}

@media(max-width: 600px) {{
    .hero {{
        padding-top: 3rem;
    }}
}}
</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================

left, right = st.columns([3, 1])

with left:
    st.markdown(
        f'<div class="brand">🎬 Cine<span>Sense</span> AI</div>',
        unsafe_allow_html=True
    )

with right:
    st.radio(
        "Theme",
        ["Dark", "Light"],
        horizontal=True,
        key="theme",
        label_visibility="collapsed"
    )

# ==========================================
# HERO
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-icon">✦</div>
    <h1>Feel the movie.<br><span>Read the sentiment.</span></h1>
    <p>Discover the emotion behind every movie review.</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# REVIEW INPUT
# ==========================================

review = st.text_area(
    "Movie review",
    key="review",
    placeholder="Write your movie review here...",
    height=190,
    max_chars=10000,
    label_visibility="collapsed"
)

# ==========================================
# ANALYZE BUTTON
# ==========================================

analyze = st.button(
    "✦  Analyze Sentiment",
    type="primary",
    use_container_width=True
)

# ==========================================
# MODEL
# ==========================================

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


def predict_sentiment(review, tokenizer, model, device):

    inputs = tokenizer(
        review,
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
        probabilities = torch.softmax(outputs.logits, dim=1)

    prediction = probabilities.argmax(dim=1).item()
    confidence = probabilities[0][prediction].item()

    return prediction, confidence

# ==========================================
# RESULT
# ==========================================

if analyze:

    if not review.strip():
        st.warning("Please write a movie review first.")

    else:
        try:
            with st.spinner("Analyzing your review..."):

                tokenizer, model, device = load_model()

                prediction, confidence = predict_sentiment(
                    review,
                    tokenizer,
                    model,
                    device
                )

            if prediction == 1:
                sentiment = "Positive"
                emoji = "😊"
                result_class = "result-positive"
            else:
                sentiment = "Negative"
                emoji = "😞"
                result_class = "result-negative"

            st.markdown(f"""
            <div class="result">
                <div class="result-label">Your review feels</div>
                <div class="{result_class}">
                    {emoji} {sentiment}
                </div>
                <div class="confidence">
                    Confidence · {confidence:.2%}
                </div>
            </div>
            """, unsafe_allow_html=True)

        except Exception as error:
            st.error(f"An error occurred: {error}")

# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    Crafted with intelligence. Powered by DistilBERT.
</div>
""", unsafe_allow_html=True)
