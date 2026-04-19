import streamlit as st
import numpy as np
import pickle
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="Next Word Prediction", layout="centered")


model = load_model("model.keras")

with open("tokenizer.pickle", "rb") as handle:
    tokenizer = pickle.load(handle)

st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 1rem;
    max-width: 800px;
}
</style>
""", unsafe_allow_html=True)

st.title("🧠 Next Word Prediction using LSTM")
st.write("Enter a sentence and get predicted next words.")


input_text = st.text_input("✍️ Enter your sentence:", "to be or not to")

def predict_next_words(model, tokenizer, text, max_sequence_len, top_n=5):
    token_list = tokenizer.texts_to_sequences([text])[0]

    token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')

    predicted = model.predict(token_list, verbose=0)[0]

    top_indices = predicted.argsort()[-top_n:][::-1]

    words = []
    probs = []

    for idx in top_indices:
        for word, index in tokenizer.word_index.items():
            if index == idx:
                words.append(word)
                probs.append(predicted[idx])
                break

    return words, probs

if st.button("🔍 Predict"):

    max_sequence_len = model.input_shape[1] + 1

    top_words, top_probs = predict_next_words(
        model, tokenizer, input_text, max_sequence_len
    )

    st.subheader("🔮 Predictions")

    cols = st.columns(len(top_words))

    for i, (word, prob) in enumerate(zip(top_words, top_probs)):
        with cols[i]:
            st.markdown(f"""
            <div style="
                padding:10px;
                border-radius:10px;
                background:#f5f5f5;
                text-align:center;
                box-shadow:0px 2px 6px rgba(0,0,0,0.1);
            ">
                <h4 style="margin:0;">{word}</h4>
                <p style="margin:0; font-size:12px;">{prob:.2%}</p>
            </div>
            """, unsafe_allow_html=True)

st.markdown("---")
st.subheader("📈 Training Performance")

try:
    import json

    with open("history.json", "r") as file:
        history = json.load(file)

    fig = plt.figure(figsize=(6,3))  # 👈 compact size

    plt.plot(history['accuracy'], label='Train')
    plt.plot(history['val_accuracy'], label='Validation')

    plt.xlabel("Epochs", fontsize=10)
    plt.ylabel("Accuracy", fontsize=10)
    plt.legend(fontsize=8)
    plt.grid(True)

    st.pyplot(fig)

except:
    st.warning("⚠️ No training history found")