import os
import joblib
import pandas as pd
import streamlit as st
from whatsapp_parser import parse_whatsapp_txt
from utils import top_keywords, repeated_questions, peak_activity, instructor_summary

st.set_page_config(page_title="WhatsApp Classroom Intelligence", page_icon="💬", layout="wide")
st.title("💬 WhatsApp-Based Classroom Communication Intelligence")
st.caption("NLP dashboard for classroom chat analysis")

@st.cache_resource
def load_models():
    intent = joblib.load("models/intent_model.joblib")
    sentiment = joblib.load("models/sentiment_model.joblib")
    return intent, sentiment

def enrich(df):
    intent, sentiment = load_models()
    df = df.copy()
    df["predicted_category"] = intent.predict(df["message"])
    df["predicted_sentiment"] = sentiment.predict(df["message"])
    df["assignment_flag"] = df["predicted_category"].isin(["Assignment","Practical","Project"]).astype(int)
    df["question_flag"] = df["message"].str.contains(r"\?", regex=True, na=False).astype(int)
    return df

uploaded = st.file_uploader("Upload a WhatsApp exported .txt chat", type=["txt"])

if uploaded:
    temp_path = "uploaded_chat.txt"
    with open(temp_path, "wb") as f:
        f.write(uploaded.getbuffer())

    chat = parse_whatsapp_txt(temp_path)
    if chat.empty:
        st.error("No WhatsApp messages were detected. Check the export format.")
        st.stop()

    chat = enrich(chat)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Messages", len(chat))
    c2.metric("Participants", chat["sender"].nunique())
    c3.metric("Questions", int(chat["question_flag"].sum()))
    c4.metric("Assignment/Project", int(chat["assignment_flag"].sum()))

    st.subheader("👥 Most Active Participants")
    st.bar_chart(chat["sender"].value_counts().head(10))

    st.subheader("📚 Most Discussed Topics")
    st.bar_chart(chat["predicted_category"].value_counts())

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("😊 Sentiment")
        st.bar_chart(chat["predicted_sentiment"].value_counts())
    with col2:
        st.subheader("⏰ Peak Activity")
        st.bar_chart(peak_activity(chat))

    st.subheader("🔑 Important Keywords")
    keywords = top_keywords(chat["message"], 20)
    st.write(", ".join([f"{w} ({c})" for w, c in keywords]))

    st.subheader("❓ Frequently Asked / Repeated Questions")
    rq = repeated_questions(chat)
    if rq.empty:
        st.info("No exact repeated questions found in this chat.")
    else:
        st.dataframe(rq, use_container_width=True)

    st.subheader("📝 Instructor Summary")
    st.info(instructor_summary(chat))

    st.subheader("🔎 Message-Level NLP Results")
    st.dataframe(
        chat[["date","time","sender","message","predicted_category","predicted_sentiment"]],
        use_container_width=True
    )

    csv = chat.to_csv(index=False).encode("utf-8")
    st.download_button("Download analyzed CSV", csv, "analyzed_whatsapp_chat.csv", "text/csv")
else:
    st.info("Upload a WhatsApp .txt export to start the analysis.")
    st.markdown("""
    **Features**
    - Most active participants
    - Most discussed topics
    - Frequently asked questions
    - Important keywords
    - Sentiment analysis
    - Peak activity times
    - Assignment/project discussions
    - Repeated questions
    - Instructor summary
    """)