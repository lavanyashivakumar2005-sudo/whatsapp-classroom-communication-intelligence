import os, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

DATA = "data/whatsapp_classroom_dataset.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(DATA)

# Intent/category model
X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["category"], test_size=0.2, random_state=42, stratify=df["category"]
)
intent_model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1,2), sublinear_tf=True)),
    ("clf", LogisticRegression(max_iter=2000))
])
intent_model.fit(X_train, y_train)
pred = intent_model.predict(X_test)
print("Intent accuracy:", round(accuracy_score(y_test, pred), 3))
print(classification_report(y_test, pred, zero_division=0))
joblib.dump(intent_model, f"{MODEL_DIR}/intent_model.joblib")

# Sentiment model
X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["sentiment"], test_size=0.2, random_state=42, stratify=df["sentiment"]
)
sentiment_model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1,2), sublinear_tf=True)),
    ("clf", LogisticRegression(max_iter=2000))
])
sentiment_model.fit(X_train, y_train)
pred = sentiment_model.predict(X_test)
print("Sentiment accuracy:", round(accuracy_score(y_test, pred), 3))
joblib.dump(sentiment_model, f"{MODEL_DIR}/sentiment_model.joblib")