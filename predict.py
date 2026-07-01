"""
predict.py
-----------
Load the trained model and classify new email text as Phishing or Safe.

Usage:
    python predict.py "Subject: Verify your account\nClick here: http://fake-bank.com/login"

Or run without arguments to enter interactive mode.
"""

import sys
import joblib

MODEL_PATH = "models/phishing_model.joblib"


def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print(f"Model not found at {MODEL_PATH}. Run 'python train_model.py' first.")
        sys.exit(1)


def classify(model, text):
    pred = model.predict([text])[0]
    proba = model.predict_proba([text])[0]
    label = "Phishing" if pred == 1 else "Safe"
    confidence = proba[pred]
    return label, confidence


def main():
    model = load_model()

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        label, confidence = classify(model, text)
        print(f"\nPrediction: {label}  (confidence: {confidence:.2%})")
        return

    print("Enter email text below (type 'END' on a new line when finished, or 'quit' to exit):\n")
    while True:
        lines = []
        while True:
            line = input()
            if line.strip().upper() == "END":
                break
            if line.strip().lower() == "quit":
                return
            lines.append(line)
        text = "\n".join(lines)
        if not text.strip():
            continue
        label, confidence = classify(model, text)
        print(f"\n>>> Prediction: {label}  (confidence: {confidence:.2%})\n")
        print("Enter another email (or 'quit' to exit):\n")


if __name__ == "__main__":
    main()
