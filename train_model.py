"""
train_model.py
----------------
Trains and evaluates a phishing email detection model.

Pipeline:
    raw email text
        -> FeatureUnion(
               TF-IDF(text),
               EmailFeatureExtractor(hand-crafted URL/keyword features)
           )
        -> RandomForestClassifier
        -> Phishing (1) / Safe (0)

Usage:
    python train_model.py

Outputs:
    - Accuracy, Precision, Recall, F1 printed to console
    - Confusion matrix printed + saved as confusion_matrix.png
    - Trained model saved to models/phishing_model.joblib
"""

import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, ConfusionMatrixDisplay
)

from features import EmailFeatureExtractor, TextSelector

DATA_PATH = "data/emails.csv"
MODEL_PATH = "models/phishing_model.joblib"
CM_PLOT_PATH = "confusion_matrix.png"


def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run 'python data/generate_dataset.py' first, "
            f"or replace data/emails.csv with your own dataset (columns: text,label)."
        )
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])
    return df


def build_pipeline():
    combined_features = FeatureUnion([
        ("tfidf", Pipeline([
            ("selector", TextSelector()),
            ("vectorizer", TfidfVectorizer(
                max_features=3000,
                ngram_range=(1, 2),
                stop_words="english",
            )),
        ])),
        ("handcrafted", EmailFeatureExtractor()),
    ])

    pipeline = Pipeline([
        ("features", combined_features),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            random_state=42,
            n_jobs=-1,
        )),
    ])
    return pipeline


def main():
    print("Loading dataset...")
    df = load_data()
    X = df["text"].values
    y = df["label"].values
    print(f"Loaded {len(df)} emails "
          f"({(y == 1).sum()} phishing, {(y == 0).sum()} safe)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Building and training pipeline (TF-IDF + handcrafted features + RandomForest)...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    print("Evaluating on held-out test set...")
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n========== Model Performance ==========")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Safe", "Phishing"]))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(cm)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Safe", "Phishing"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Phishing Email Detection — Confusion Matrix")
    plt.tight_layout()
    plt.savefig(CM_PLOT_PATH, dpi=150)
    print(f"\nConfusion matrix plot saved to {CM_PLOT_PATH}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Trained model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
