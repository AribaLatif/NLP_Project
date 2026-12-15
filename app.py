import joblib
import numpy as np
import pandas as pd
import streamlit as st
from utils import clean_text

st.set_page_config(page_title="Emotion Detector", page_icon="😊", layout="centered")


@st.cache_resource
def load_artifacts():
    return joblib.load("model.pkl"), joblib.load("vectorizer.pkl")


model, vectorizer = load_artifacts()

EMOJI = {"sadness": "😢", "joy": "😄", "love": "❤️", "anger": "😠", "fear": "😨", "surprise": "😲"}

st.title("😊 Emotion Detector")
st.write("Write a sentence and the model will predict the emotion behind it: "
         "**sadness, joy, love, anger, fear or surprise**.")

examples = {
    "-- choose an example --": "",
    "Joy": "i feel so happy and excited about my new job today",
    "Sadness": "i feel so lonely and miserable since he left me",
    "Anger": "i am so furious and irritated with the way they treated me",
    "Fear": "i feel terrified and anxious about the exam tomorrow",
    "Love": "i feel so much love and care for my family and my friends",
    "Surprise": "i am amazed and shocked by this unexpected news",
}
choice = st.selectbox("Try an example", list(examples.keys()))
text = st.text_area("Enter your sentence (English)", value=examples[choice], height=130,
                    placeholder="e.g. i feel so happy today")

if st.button("Predict", type="primary"):
    if len(text.split()) < 2:
        st.warning("Please enter a full sentence.")
    else:
        vec = vectorizer.transform([clean_text(text)])
        pred = model.predict(vec)[0]
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(vec)[0]
        else:  # LinearSVC has no probabilities -> softmax over decision scores
            s = model.decision_function(vec)[0]
            probs = np.exp(s - s.max()) / np.exp(s - s.max()).sum()

        st.success(f"Predicted emotion: {EMOJI.get(pred, '')} **{pred.upper()}**")
        st.metric("Confidence", f"{probs.max() * 100:.1f}%")
        chart = pd.DataFrame({"Emotion": model.classes_, "Probability": probs}).set_index("Emotion")
        st.bar_chart(chart)
        with st.expander("Show all probabilities"):
            st.dataframe(chart.sort_values("Probability", ascending=False).style.format("{:.2%}"))

st.caption("Trained on the Kaggle Emotion dataset (20,000 English sentences) using TF-IDF + ML.")
