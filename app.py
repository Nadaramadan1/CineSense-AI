import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(page_title='CineSense AI', page_icon='🎬', layout='centered')

MODEL_ID = 'Nadaramadan10/cinesense-distilbert'

@st.cache_resource
def load_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).to(device)
    model.eval()
    return tokenizer, model, device

st.title('🎬 CineSense AI')
review = st.text_area('Enter your movie review:')
if st.button('Analyze Sentiment'):
    if review.strip():
        tokenizer, model, device = load_model()
        inputs = tokenizer(review, return_tensors='pt', truncation=True, padding='max_length', max_length=512).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
        pred = probs.argmax(dim=1).item()
        conf = probs[0][pred].item()
        sentiment = 'Positive 😊' if pred == 1 else 'Negative 😞'
        st.write(f'**Sentiment:** {sentiment}')
        st.write(f'**Confidence:** {conf:.2%}')
