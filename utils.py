import re
from collections import Counter
import pandas as pd

STOPWORDS = set("""
the a an and or is are was were to of in on for with from this that it i you we they
can could would should please what when where who how has have had do does did
""".split())

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def top_keywords(messages, n=15):
    words = []
    for msg in messages:
        for w in clean_text(msg).split():
            if len(w) > 2 and w not in STOPWORDS:
                words.append(w)
    return Counter(words).most_common(n)

def repeated_questions(df, min_count=2):
    q = df[df["message"].str.contains(r"\?", regex=True, na=False)].copy()
    if q.empty:
        return pd.DataFrame(columns=["message", "count"])
    result = q.groupby("message").size().reset_index(name="count")
    return result[result["count"] >= min_count].sort_values("count", ascending=False)

def peak_activity(df):
    d = df.copy()
    d["hour"] = pd.to_datetime(d["time"], format="%H:%M", errors="coerce").dt.hour
    return d.groupby("hour").size().sort_values(ascending=False)

def instructor_summary(df):
    top_sender = df["sender"].value_counts().idxmax() if not df.empty else "N/A"
    top_category = df["category"].value_counts().idxmax() if "category" in df and not df.empty else "N/A"
    return (
        f"Total messages: {len(df)}. "
        f"Most active participant: {top_sender}. "
        f"Most discussed category: {top_category}. "
        f"Assignment-related messages: {int(df.get('assignment_flag', pd.Series(dtype=int)).sum()) if not df.empty else 0}."
    )