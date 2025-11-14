import streamlit as st
from model_loader import load_model, predict_sentiment

# ----------------------------------------------------
# Page Config
# ----------------------------------------------------
st.set_page_config(
    page_title='Sentiment Analyzer',
    page_icon='💬',
    layout='wide',
    initial_sidebar_state='collapsed',
)


# Load model once and cache it
@st.cache_resource
def load_model_once():
    return load_model()


tokenizer, model = load_model_once()

# ----------------------------------------------------
# Custom Theme and Styling
# ----------------------------------------------------
st.markdown(
    """
<style>
    .main-title {
        font-size: 42px;
        font-weight: 800;
        text-align: center;
        color: #262730;
        padding-bottom: 10px;
    }
    .subtitle {
        text-align: center;
        font-size: 18px;
        color: #555;
        margin-top: -15px;
        padding-bottom: 20px;
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f7f7f9;
        border: 1px solid #e6e6ea;
        text-align: center;
        margin-top: 20px;
    }
    .sentiment-label {
        font-size: 36px;
        font-weight: 700;
        padding: 10px 20px;
        border-radius: 8px;
        display: inline-block;
        margin-top: 10px;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------
# Header
# ----------------------------------------------------
st.markdown(
    "<div class='main-title'>🔍 Sentiment Classification App</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='subtitle'>Analyze sentiment using your fine-tuned LoRA TinyLlama model</div>",
    unsafe_allow_html=True,
)

# ----------------------------------------------------
# Input Section
# ----------------------------------------------------
st.write('### 📝 Enter text to analyze sentiment')

text_input = st.text_area(
    ' ',
    height=150,
    placeholder='Type a review, comment, or sentence here...',
)

analyze = st.button('Analyze Sentiment', type='primary')

# ----------------------------------------------------
# Prediction
# ----------------------------------------------------
if analyze:
    if not text_input.strip():
        st.warning('Please enter some text before analyzing.')
    else:
        with st.spinner('Analyzing sentiment... ⏳'):
            prediction = predict_sentiment(text_input, tokenizer, model)

        # Color mapping for UI
        color_map = {
            'Positive': '#1BA22D',
            'Negative': '#D7263D',
            'Neutral': '#1F7A8C',
        }

        sentiment_color = color_map.get(prediction, '#444')

        st.markdown(
            f"""
        <div class="result-box">
            <h4>Predicted Sentiment</h4>
            <span class="sentiment-label" style="background-color:{sentiment_color}; color:white;">
                {prediction}
            </span>
        </div>
        """,
            unsafe_allow_html=True,
        )

# ----------------------------------------------------
# Footer
# ----------------------------------------------------
st.markdown('---')
st.markdown(
    "<p style='text-align:center; color:#888'>Made with ❤️ using Streamlit & LoRA-fine-tuned TinyLlama</p>",
    unsafe_allow_html=True,
)
