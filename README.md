# 🛡️ Phishing Email Detection Model

A machine learning system built with **Scikit-learn** that classifies emails as
**Phishing** or **Safe** by combining text analysis (TF-IDF) with hand-crafted
URL and keyword-based features.

## 📌 Overview

Phishing emails often share common patterns — urgent language, suspicious
links, fake brand names, and pressure tactics. This project trains a
classifier that learns both the **wording patterns** of an email (via TF-IDF
on the email text) and **structural red flags** (via engineered features like
URL count, IP-based links, suspicious keyword hits, and uppercase ratio) to
detect phishing emails with high accuracy.

## ✨ Key Features

- 📊 **Synthetic dataset generator** — creates a labeled dataset of realistic
  phishing and legitimate emails (swap in your own CSV for real-world data).
- 🔍 **Feature engineering** — extracts URL count, IP-based URLs, suspicious
  keyword frequency, exclamation marks, uppercase ratio, and more.
- 📝 **TF-IDF text vectorization** — captures n-gram patterns in email wording.
- 🌲 **Random Forest classifier** — combines both feature sets via
  `FeatureUnion` inside a single Scikit-learn `Pipeline`.
- 📈 **Evaluation** — prints accuracy, precision, recall, F1-score, and a
  confusion matrix (saved as an image).
- 💻 **CLI prediction tool** — classify any new email text from the terminal.

## 🗂️ Project Structure

```
phishing-email-detector/
├── data/
│   ├── generate_dataset.py    # Creates the labeled email dataset
│   └── emails.csv             # Generated dataset (text, label)
├── features.py                 # Custom feature extraction (URLs, keywords, etc.)
├── train_model.py               # Trains the model and evaluates performance
├── predict.py                   # CLI tool to classify new emails
├── models/
│   └── phishing_model.joblib   # Saved trained model (after running train_model.py)
├── confusion_matrix.png         # Generated after training
├── requirements.txt
└── README.md
```

## ⚙️ Setup

```bash
# Clone the repo
git clone https://github.com/<your-username>/phishing-email-detector.git
cd phishing-email-detector

# Install dependencies
pip install -r requirements.txt
```

## 🚀 Usage

### 1. Generate the dataset
```bash
python data/generate_dataset.py
```
This creates `data/emails.csv` with 500 labeled sample emails (250 phishing,
250 safe). To use your own dataset instead, just replace this file — it only
needs `text` and `label` columns (`label`: 1 = Phishing, 0 = Safe).

### 2. Train and evaluate the model
```bash
python train_model.py
```
This will:
- Train a Random Forest classifier on TF-IDF + handcrafted features
- Print Accuracy, Precision, Recall, and F1-score
- Print and save a confusion matrix (`confusion_matrix.png`)
- Save the trained pipeline to `models/phishing_model.joblib`

**Example output:**
```
Accuracy : 0.97
Precision: 0.96
Recall   : 0.98
F1 Score : 0.97

Confusion Matrix:
[[48  2]
 [ 1 49]]
```

### 3. Classify a new email
```bash
python predict.py "Subject: Verify your account
Dear user, click here immediately to confirm your details: http://secure-bank-verify.com/login"
```
Output:
```
Prediction: Phishing  (confidence: 91.40%)
```

Or run `python predict.py` with no arguments for interactive mode.

## 🧠 How It Works

1. **Text features** — `TfidfVectorizer` converts email text into weighted
   word/bigram frequency vectors, capturing common phishing phrasing
   ("verify your account", "click here", "act now").
2. **Handcrafted features** — `EmailFeatureExtractor` (in `features.py`)
   computes:
   - Number of URLs in the email
   - Whether any URL uses a raw IP address (common phishing trick)
   - Count of suspicious/urgency keywords
   - Number of exclamation marks
   - Uppercase letter ratio
   - Email length and digit count
   - Whether the subject line itself contains urgency language
3. Both feature sets are merged with `FeatureUnion` and fed into a
   `RandomForestClassifier`, all wrapped in a single Scikit-learn `Pipeline`
   for easy reuse and saving.

## 📊 Using Your Own Dataset

To train on a real-world dataset (e.g. from Kaggle's "Phishing Email
Dataset" or "Spam/Ham" datasets), replace `data/emails.csv` with your data,
keeping the columns `text` and `label` (1 = phishing, 0 = safe), then re-run
`train_model.py`.

## 🛠️ Tech Stack

- Python 3
- Scikit-learn
- Pandas / NumPy
- Matplotlib

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for
details.

## 🙋 Author

Built as a cybersecurity portfolio project demonstrating applied machine
learning for email/threat detection (SOC analyst skill-building project).
