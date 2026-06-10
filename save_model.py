"""
Save the trained XGBoost model, TF-IDF vectorizer, and Label Encoder
so the Flask app can load them without re-training.
"""
import pandas as pd
import numpy as np
import re
import tldextract
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix
from xgboost import XGBClassifier

# ── Load dataset ──────────────────────────────────────────
print("Loading dataset …")
df = pd.read_csv("malicious_phish.csv")
print(f"Dataset shape: {df.shape}")

# ── Encode labels ─────────────────────────────────────────
le = LabelEncoder()
df["type"] = le.fit_transform(df["type"])
print(f"Classes: {list(le.classes_)}")


# ── Feature extraction ────────────────────────────────────
def extract_features(url):
    ext = tldextract.extract(url)
    return [
        len(url),
        sum(c.isdigit() for c in url),
        len(re.findall(r"[?=.&@-]", url)),
        url.count("."),
        url.count("/"),
        url.count("-"),
        1 if "https" in url else 0,
        1 if re.search(r"\d+\.\d+\.\d+\.\d+", url) else 0,
        len(ext.subdomain.split(".")) if ext.subdomain else 0,
        len(ext.domain),
        1 if "@" in url else 0,
        1 if any(x in url for x in ["bit.ly", "tinyurl", "goo.gl"]) else 0,
        1 if any(
            word in url.lower()
            for word in ["login", "secure", "bank", "verify", "update", "account"]
        ) else 0,
    ]


print("Extracting hand-crafted features …")
X_features = np.array([extract_features(url) for url in df["url"]])

print("Generating TF-IDF features …")
tfidf = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=5000)
X_tfidf = tfidf.fit_transform(df["url"])

X_features_sparse = csr_matrix(X_features)
X_combined = hstack([X_tfidf, X_features_sparse])
y = df["type"]

# ── Train / test split ────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_combined, y, test_size=0.2, stratify=y, random_state=42
)

# ── Train XGBoost ─────────────────────────────────────────
print("Training XGBoost …")
xgb = XGBClassifier(
    n_estimators=250,
    max_depth=7,
    learning_rate=0.08,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="multi:softmax",
    num_class=len(le.classes_),
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1,
)
xgb.fit(X_train, y_train)

from sklearn.metrics import accuracy_score
acc = accuracy_score(y_test, xgb.predict(X_test))
print(f"XGBoost Accuracy: {acc:.4f}")

# ── Save artefacts ────────────────────────────────────────
joblib.dump(xgb, "xgb_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")
joblib.dump(le, "label_encoder.pkl")

print("\n✓ Saved xgb_model.pkl")
print("✓ Saved tfidf_vectorizer.pkl")
print("✓ Saved label_encoder.pkl")
print("\nDone!")
