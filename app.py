import os
from pathlib import Path

import streamlit as st
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# ==========================================
# 1. 页面配置
# ==========================================

st.set_page_config(
    page_title="DistilBERT Sentiment Analysis",
    page_icon="🎬",
    layout="wide"
)

# 页面 CSS
st.markdown(
    """
    <style>

    .stApp {
        background-color: #0b0e19;
        color: #f5f5f5;
    }

    .block-container {
        max-width: 1200px;
        padding-top: 2rem;
    }

    h1 {
        color: #ffffff;
        font-weight: 700;
    }

    h2, h3 {
        color: #e5e7eb;
    }

    div.stButton > button {
        border-radius: 10px;
        height: 45px;
        font-weight: 600;
    }

    div[data-testid="stTextArea"] textarea {
        background-color: #263445;
        color: white;
        border-radius: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 2. 模型配置
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

LOCAL_MODEL_DIR = BASE_DIR / "saved_model"

# 云端模型仓库名称
HF_MODEL_ID = os.getenv(
    "HF_MODEL_ID",
    "odessyues/distilbert_sentiment_model"
)

# 优先加载本地模型
if LOCAL_MODEL_DIR.exists():
    MODEL_SOURCE = str(LOCAL_MODEL_DIR)
else:
    MODEL_SOURCE = HF_MODEL_ID

MAX_LENGTH = 128

LABELS = {
    0: "Negative",
    1: "Positive"
}

DEVICE = torch.device("cpu")

torch.set_num_threads(2)


# ==========================================
# 3. 加载模型
# ==========================================

@st.cache_resource(show_spinner=False)
def load_model(model_source):

    tokenizer = AutoTokenizer.from_pretrained(
        model_source
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_source
    )

    model.to(DEVICE)

    model.eval()

    return tokenizer, model


# ==========================================
# 4. 情感预测函数
# ==========================================

def predict_sentiment(text):

    tokenizer, model = load_model(MODEL_SOURCE)

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

    predicted_id = torch.argmax(
        probabilities
    ).item()

    result = {
        "label": LABELS[predicted_id],
        "confidence": probabilities[predicted_id].item(),
        "negative": probabilities[0].item(),
        "positive": probabilities[1].item()
    }

    return result


# ==========================================
# 5. 清空功能
# ==========================================

def clear_input():

    st.session_state.input_text = ""

    st.session_state.prediction = None


if "prediction" not in st.session_state:
    st.session_state.prediction = None


# ==========================================
# 6. 网页标题
# ==========================================

st.title("DistilBERT Sentiment Analysis")

st.subheader("English Text Sentiment Classification")

st.write(
    "Enter an English sentence or review below. "
    "The model will predict whether its sentiment "
    "is Positive or Negative."
)

st.divider()


# ==========================================
# 7. 输入与预测区域
# ==========================================

left_col, right_col = st.columns(
    [1.5, 1]
)


# 左侧：输入文本
with left_col:

    st.subheader("Input Text")

    text = st.text_area(
        "Enter your English text:",
        placeholder="Enter your English text here...",
        height=180,
        key="input_text",
        label_visibility="collapsed"
    )

    analyze_col, clear_col = st.columns(2)

    with analyze_col:

        analyze = st.button(
            "Analyze",
            type="primary",
            use_container_width=True
        )

    with clear_col:

        st.button(
            "Clear",
            use_container_width=True,
            on_click=clear_input
        )

    if analyze:

        if not text.strip():

            st.warning("Please enter some text.")

            st.session_state.prediction = None

        else:

            try:

                with st.spinner(
                    "Analyzing sentiment..."
                ):

                    st.session_state.prediction = (
                        predict_sentiment(text)
                    )

            except Exception as e:

                st.error(f"Prediction failed: {e}")

                st.session_state.prediction = None


# 右侧：预测结果
with right_col:

    st.subheader("Prediction")

    result = st.session_state.prediction

    if result is None:

        st.info(
            "Enter some English text and click Analyze."
        )

    else:

        label = result["label"]

        confidence = result["confidence"]

        if label == "Positive":

            st.success(
                f"Prediction: {label}"
            )

        else:

            st.error(
                f"Prediction: {label}"
            )

        st.metric(
            "Confidence",
            f"{confidence:.2%}"
        )

        st.divider()

        st.markdown("### Class Probabilities")

        st.write(
            f"Positive: {result['positive']:.2%}"
        )

        st.progress(
            result["positive"]
        )

        st.write(
            f"Negative: {result['negative']:.2%}"
        )

        st.progress(
            result["negative"]
        )


# ==========================================
# 8. 示例文本
# ==========================================

st.divider()

st.subheader("Examples")

examples = [
    "This movie is absolutely wonderful!",
    "The film was boring and disappointing.",
    "I really enjoyed every moment of it.",
    "The story was poorly written and predictable."
]

for example in examples:

    st.code(example)


# ==========================================
# 9. 模型信息
# ==========================================

st.divider()

st.subheader("Model Information")

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("**Model**")

    st.write("DistilBERT-base-uncased")

with col2:

    st.markdown("**Architecture**")

    st.write("Transformer Encoder")

with col3:

    st.markdown("**Task**")

    st.write("Binary Sentiment Classification")


col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("**Dataset**")

    st.write("SST-2")

with col2:

    st.markdown("**Training Samples**")

    st.write("5000")

with col3:

    st.markdown("**Max Length**")

    st.write("128 Tokens")


st.divider()

st.caption(
    "Powered by PyTorch, Hugging Face Transformers and Streamlit."
)
