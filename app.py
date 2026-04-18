import streamlit as st
import numpy as np
import pickle
import re
import json
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ================= LOAD =================
model = load_model("model.keras")

with open("tokenizer.pickle", "rb") as handle:
    tokenizer = pickle.load(handle)

# Load training history
try:
    with open("history.json", "r") as f:
        history = json.load(f)
except:
    history = None

# ================= CLEAN TEXT =================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

# ================= AUTOCOMPLETE =================
def autocomplete(prefix):
    prefix = prefix.lower()
    suggestions = [word for word in tokenizer.word_index.keys() if word.startswith(prefix)]
    return suggestions[:5]

# ================= PREDICT =================
def predict_next_words(text, top_n=3):
    text = clean_text(text)

    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) == 0:
        return []

    max_sequence_len = model.input_shape[1] + 1
    token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')

    predicted = model.predict(token_list, verbose=0)[0]
    top_indices = np.argsort(predicted)[-top_n:][::-1]

    results = []
    for index in top_indices:
        for word, idx in tokenizer.word_index.items():
            if idx == index:
                results.append((word, predicted[index]))
                break
    return results

# ================= PAGE =================
st.set_page_config(page_title="Next Word Predictor", layout="wide")

# ================= SIDEBAR =================
st.sidebar.title("⚙️ Settings")
top_n = st.sidebar.slider("Top Predictions", 1, 5, 3)

# ================= MAIN =================
st.title("🧠 Next Word Prediction using LSTM")
st.markdown("Enter a sentence and get predicted next words.")

input_text = st.text_input("✍️ Enter your sentence:", "to be or not to")

# ================= AUTOCOMPLETE =================
if input_text:
    last_word = input_text.split()[-1]
    suggestions = autocomplete(last_word)

    if suggestions:
        st.write("💡 Suggestions:", ", ".join(suggestions))

# ================= PREDICT =================
if st.button("🔍 Predict"):
    results = predict_next_words(input_text, top_n)

    if results:
        st.markdown("## 🔮 Predictions")

        cols = st.columns(len(results))

        for i, (word, prob) in enumerate(results):
            with cols[i]:
                st.markdown(f"""
                <div style="
                    background-color:#ffffff;
                    padding:20px;
                    border-radius:12px;
                    text-align:center;
                    color:#000000;
                    box-shadow:0 4px 10px rgba(0,0,0,0.1);
                ">
                    <h2>{word}</h2>
                    <p>{prob*100:.2f}%</p>
                </div>
                """, unsafe_allow_html=True)

    else:
        st.error("❌ No prediction possible")

# ================= GRAPH =================
st.markdown("---")
st.subheader("📈 Training Performance")

if history:
    fig = plt.figure()

    plt.plot(history['accuracy'], label='Train Accuracy')
    plt.plot(history['val_accuracy'], label='Validation Accuracy')

    plt.legend()
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.grid(True)

    st.pyplot(fig)
else:
    st.warning("⚠️ No training history found")

# ================= FOOTER =================
st.markdown("---")
st.caption("🚀 Built by Sumit | LSTM NLP Project")