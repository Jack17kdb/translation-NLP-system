import streamlit as st
import os

st.set_page_config(
    page_title="EN → FR Translator",
    page_icon="🌍",
    layout="centered",
)

st.markdown("""
<style>
.title    { font-size: 2.3rem; font-weight: 900; text-align: center; color: #34d399; }
.subtitle { text-align: center; color: #94a3b8; margin-bottom: 1.5rem; }
.trans-box {
    background: linear-gradient(135deg,#052e16,#064e3b);
    border: 1px solid #059669; border-radius: 12px;
    padding: 1.5rem 1.8rem; margin-top: 1rem;
    font-size: 1.2rem; color: #6ee7b7;
    font-style: italic; line-height: 1.7;
}
.label-en { color: #60a5fa; font-weight: 700; font-size: 0.82rem; letter-spacing:.06em; }
.label-fr { color: #34d399; font-weight: 700; font-size: 0.82rem; letter-spacing:.06em; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🌍 English → French Translator</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Fine-tuned <code>Helsinki-NLP/opus-mt-en-fr</code> · MarianMT</div>', unsafe_allow_html=True)

ROOT = os.path.dirname(__file__)

# Check for fine-tuned checkpoint saved by train.py
# train.py saves to models/translation/checkpoints/
FINETUNED_DIR = os.path.join(ROOT, "models", "translation", "checkpoints")
BASE_MODEL     = "Helsinki-NLP/opus-mt-en-fr"

@st.cache_resource(show_spinner="Loading translation model…")
def load_model():
    try:
        from transformers import MarianTokenizer, MarianMTModel
        # Prefer the fine-tuned local checkpoint if it exists
        if os.path.isdir(FINETUNED_DIR) and os.listdir(FINETUNED_DIR):
            src = FINETUNED_DIR
            label = "fine-tuned"
        else:
            src = BASE_MODEL
            label = "base pretrained"
        tokenizer = MarianTokenizer.from_pretrained(src)
        model     = MarianMTModel.from_pretrained(src)
        return tokenizer, model, label, None
    except Exception as e:
        return None, None, None, str(e)

def translate(text: str, tokenizer, model) -> str:
    import torch
    inputs = tokenizer(
        text, return_tensors="pt", padding=True,
        truncation=True, max_length=128
    )
    with torch.no_grad():
        out = model.generate(**inputs, num_beams=4, max_length=128, early_stopping=True)
    return tokenizer.decode(out[0], skip_special_tokens=True)

tokenizer, model, model_label, model_err = load_model()

if model_label:
    st.caption(f"✅ Using **{model_label}** model")

# ── Examples ──────────────────────────────────────────────────────────────────
examples = [
    "Hello, how are you today?",
    "The weather is beautiful in Paris this time of year.",
    "Machine learning is transforming the way we build software.",
    "I would like to book a table for two at 7 PM.",
    "Artificial intelligence has great potential in healthcare.",
    "She loves reading books and drinking coffee in the morning.",
]

st.subheader("Quick examples")
cols = st.columns(3)
for i, ex in enumerate(examples):
    with cols[i % 3]:
        label = ex[:36] + "…" if len(ex) > 36 else ex
        if st.button(label, key=f"ex_{i}", use_container_width=True):
            st.session_state["trans_input"] = ex

st.markdown("---")
st.markdown('<div class="label-en">ENGLISH</div>', unsafe_allow_html=True)
user_text = st.text_area(
    "",
    value=st.session_state.get("trans_input", ""),
    height=140,
    placeholder="Type or paste English text here…",
    label_visibility="collapsed",
    key="trans_input",
)

word_count = len(user_text.split()) if user_text.strip() else 0
st.caption(f"{word_count} word{'s' if word_count != 1 else ''} · max ~128 tokens per paragraph")

if st.button("🌍 Translate to French", type="primary", use_container_width=True):
    if not user_text.strip():
        st.warning("Please enter some text to translate.")
    elif model_err:
        st.error(f"Could not load model: {model_err}")
        st.code("pip install transformers torch sentencepiece", language="bash")
    else:
        with st.spinner("Translating…"):
            # Translate paragraph by paragraph to handle longer texts
            paragraphs = [p.strip() for p in user_text.split("\n") if p.strip()]
            translated = [translate(p, tokenizer, model) for p in paragraphs]
            result = "\n".join(translated)

        st.markdown('<div class="label-fr">FRENCH</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="trans-box">{result}</div>', unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        c1.metric("Input words",  word_count)
        c2.metric("Output words", len(result.split()))

        st.download_button(
            "⬇️ Download translation (.txt)",
            data=f"[EN]\n{user_text}\n\n[FR]\n{result}",
            file_name="translation.txt",
            mime="text/plain",
        )

with st.expander("ℹ️ About this model"):
    st.markdown(f"""
**Architecture:** MarianMT (transformer encoder-decoder for seq2seq translation)

**Base model:** `Helsinki-NLP/opus-mt-en-fr` — pre-trained on millions of EN→FR sentence pairs from the OPUS corpus

**Fine-tuning:** Additional training on a curated EN-FR dataset tracked with MLflow and DVC

**Current checkpoint:** `{model_label or 'not loaded'}` — {'local fine-tuned weights' if model_label == 'fine-tuned' else 'falls back to HuggingFace base model if no local checkpoint found'}

**Limitations:** Best on standard prose. May struggle with technical jargon, slang, or sentences over 128 tokens.
    """)

st.markdown("---")
st.markdown("**Tech:** HuggingFace Transformers · MarianMT · PyTorch · MLflow · DVC · Streamlit")
