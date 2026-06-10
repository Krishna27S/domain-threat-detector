import pandas as pd
import numpy as np
import re
import tldextract
import time
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix

from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

import seaborn as sns
import matplotlib
matplotlib.use("Agg")          # non-interactive backend so plt.show() won't block
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════
# 1. LOAD DATASET
# ═══════════════════════════════════════════════════════════
print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

df = pd.read_csv("malicious_phish.csv")
print(f"Dataset shape : {df.shape}")
print(f"Class distribution:\n{df['type'].value_counts()}\n")

le = LabelEncoder()
df["type"] = le.fit_transform(df["type"])
class_names = list(le.classes_)
print(f"Encoded classes: {class_names}\n")

# ═══════════════════════════════════════════════════════════
# 2. FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════
print("=" * 60)
print("EXTRACTING FEATURES")
print("=" * 60)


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
        1
        if any(
            word in url.lower()
            for word in ["login", "secure", "bank", "verify", "update", "account"]
        )
        else 0,
    ]


print("Extracting hand-crafted features …")
X_features = np.array([extract_features(url) for url in df["url"]])

print("Generating TF-IDF features …")
tfidf = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=5000)
X_tfidf = tfidf.fit_transform(df["url"])

X_features_sparse = csr_matrix(X_features)
X_combined = hstack([X_tfidf, X_features_sparse])

y = df["type"]

print(f"Combined feature matrix shape: {X_combined.shape}\n")

# ═══════════════════════════════════════════════════════════
# 3. TRAIN / TEST SPLIT
# ═══════════════════════════════════════════════════════════
X_train, X_test, y_train, y_test = train_test_split(
    X_combined, y, test_size=0.2, stratify=y, random_state=42
)
print(f"Train set size : {X_train.shape[0]}")
print(f"Test  set size : {X_test.shape[0]}\n")

# ═══════════════════════════════════════════════════════════
# 4. DEFINE THE 5 MODELS
# ═══════════════════════════════════════════════════════════
models = {
    "XGBoost": XGBClassifier(
        n_estimators=250,
        max_depth=7,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softmax",
        num_class=len(class_names),
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    ),
    "SVM": LinearSVC(max_iter=2000, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=15, random_state=42, n_jobs=-1
    ),
    "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    "Decision Tree": DecisionTreeClassifier(max_depth=15, random_state=42),
}

# ═══════════════════════════════════════════════════════════
# 5. TRAIN & EVALUATE EACH MODEL
# ═══════════════════════════════════════════════════════════
print("=" * 60)
print("TRAINING AND EVALUATING 5 MODELS")
print("=" * 60)

results = {}
predictions = {}

for model_name, model in models.items():
    print(f"\n▶ Training {model_name} …")
    start = time.time()

    model.fit(X_train, y_train)

    train_time = time.time() - start
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted"
    )

    results[model_name] = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "Training Time (s)": round(train_time, 2),
    }
    predictions[model_name] = y_pred

    print(
        f"  ✓ {model_name:15s} | Acc: {acc:.4f} | Prec: {prec:.4f} | "
        f"Rec: {rec:.4f} | F1: {f1:.4f} | Time: {train_time:.2f}s"
    )

# ═══════════════════════════════════════════════════════════
# 6. COMPARISON TABLE (printed + CSV)
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("MODEL COMPARISON SUMMARY TABLE")
print("=" * 80)

comparison_df = pd.DataFrame(results).T
comparison_df.index.name = "Model"
comparison_df = comparison_df.sort_values("Accuracy", ascending=False)
print(comparison_df.round(4).to_string())

comparison_df.to_csv("model_comparison_results.csv")
print("\n✓ Results saved to 'model_comparison_results.csv'")

best_model_name = comparison_df.index[0]
print(f"\n🏆 Best Model: {best_model_name} with Accuracy = "
      f"{comparison_df.loc[best_model_name, 'Accuracy']:.4f}")

# ═══════════════════════════════════════════════════════════
# 7. CLASSIFICATION REPORTS (per model)
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("DETAILED CLASSIFICATION REPORTS")
print("=" * 80)

for model_name in models:
    print(f"\n--- {model_name} ---")
    print(classification_report(y_test, predictions[model_name],
                                target_names=class_names))

# ═══════════════════════════════════════════════════════════
# 8. VISUALISATIONS
# ═══════════════════════════════════════════════════════════

model_names = list(results.keys())
palette = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"]

# ────── FIGURE 1: Bar-chart dashboard ──────
fig, axes = plt.subplots(2, 3, figsize=(20, 11))
fig.suptitle("Model Comparison Dashboard – Domain Detection",
             fontsize=18, fontweight="bold", y=1.01)

metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
for idx, metric in enumerate(metric_labels):
    ax = axes[idx // 3, idx % 3]
    values = [results[m][metric] for m in model_names]
    bars = ax.bar(model_names, values, color=palette, edgecolor="black", linewidth=0.5)
    ax.set_title(metric, fontweight="bold", fontsize=13)
    ax.set_ylim([min(values) - 0.05, 1.0])
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008,
                f"{v:.4f}", ha="center", fontweight="bold", fontsize=9)

# Training Time
ax = axes[1, 1]
times = [results[m]["Training Time (s)"] for m in model_names]
bars = ax.bar(model_names, times, color=palette, edgecolor="black", linewidth=0.5)
ax.set_title("Training Time (seconds)", fontweight="bold", fontsize=13)
ax.tick_params(axis="x", rotation=30)
ax.grid(axis="y", linestyle="--", alpha=0.4)
for bar, v in zip(bars, times):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3,
            f"{v:.2f}s", ha="center", fontweight="bold", fontsize=9)

# Radar / Spider chart (all models)
ax = axes[1, 2]
ax.remove()
ax = fig.add_subplot(2, 3, 6, polar=True)
metrics_radar = ["Accuracy", "Precision", "Recall", "F1-Score"]
angles = np.linspace(0, 2 * np.pi, len(metrics_radar), endpoint=False).tolist()
angles += angles[:1]

for i, m in enumerate(model_names):
    vals = [results[m][met] for met in metrics_radar] + \
           [results[m][metrics_radar[0]]]
    ax.plot(angles, vals, "o-", linewidth=2, label=m, color=palette[i])
    ax.fill(angles, vals, alpha=0.08, color=palette[i])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics_radar, fontsize=9)
ax.set_ylim([0, 1])
ax.set_title("All Models – Radar Chart", fontweight="bold", fontsize=13, pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=8)
ax.grid(True)

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=300, bbox_inches="tight")
print("\n✓ Figure 1 saved → model_comparison.png")

# ────── FIGURE 2: Confusion matrices (one per model) ──────
fig2, axes2 = plt.subplots(1, 5, figsize=(28, 5))
fig2.suptitle("Confusion Matrices – All 5 Models",
              fontsize=16, fontweight="bold", y=1.05)

for idx, model_name in enumerate(model_names):
    cm = confusion_matrix(y_test, predictions[model_name])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                ax=axes2[idx], cbar=False)
    axes2[idx].set_title(model_name, fontweight="bold", fontsize=12)
    axes2[idx].set_xlabel("Predicted")
    axes2[idx].set_ylabel("Actual" if idx == 0 else "")

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=300, bbox_inches="tight")
print("✓ Figure 2 saved → confusion_matrices.png")

# ────── FIGURE 3: Grouped bar chart ──────
fig3, ax3 = plt.subplots(figsize=(12, 6))
x = np.arange(len(model_names))
width = 0.2

for i, metric in enumerate(metric_labels):
    vals = [results[m][metric] for m in model_names]
    ax3.bar(x + i * width, vals, width, label=metric, edgecolor="black", linewidth=0.3)

ax3.set_xticks(x + width * 1.5)
ax3.set_xticklabels(model_names, fontsize=11)
ax3.set_ylim([0, 1.08])
ax3.set_ylabel("Score", fontsize=12)
ax3.set_title("Grouped Metric Comparison Across Models",
              fontsize=14, fontweight="bold")
ax3.legend(fontsize=10)
ax3.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("grouped_comparison.png", dpi=300, bbox_inches="tight")
print("✓ Figure 3 saved → grouped_comparison.png")

print("\n" + "=" * 60)
print("ALL DONE ✓")
print("=" * 60)