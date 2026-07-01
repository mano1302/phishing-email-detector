"""
features.py
------------
Feature engineering for phishing email detection.

Combines:
  1. TF-IDF features from the raw email text (captures wording patterns).
  2. Hand-crafted numeric features (URL count, suspicious keywords,
     exclamation marks, uppercase ratio, etc.) which are strong phishing
     signals on their own.

The FeatureUnion-style combination is implemented as a scikit-learn
custom Transformer so it plugs directly into a Pipeline.
"""

import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# Suspicious / urgency keywords commonly found in phishing emails
SUSPICIOUS_KEYWORDS = [
    "urgent", "verify", "suspended", "click here", "confirm", "password",
    "account locked", "act now", "limited time", "winner", "prize",
    "claim", "update your", "security alert", "bank account", "ssn",
    "social security", "credit card", "expire", "immediately",
    "final notice", "unusual activity", "login attempt", "free",
    "congratulations", "redeem", "gift card", "refund",
]

URL_REGEX = re.compile(r"https?://[^\s]+")
IP_URL_REGEX = re.compile(r"https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")


class EmailFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts hand-crafted numeric features from raw email text:
      - num_urls: total count of URLs found
      - has_ip_url: whether a URL uses a raw IP address (classic phishing trick)
      - num_suspicious_keywords: count of phishing-related keyword hits
      - num_exclamations: count of '!' characters
      - uppercase_ratio: fraction of uppercase letters (SHOUTING text)
      - text_length: number of characters in the email
      - num_digits: count of digit characters (often used in fake codes/links)
      - has_urgent_subject: whether the subject line contains urgency words
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        feats = []
        for text in X:
            text = text if isinstance(text, str) else ""
            lower = text.lower()

            urls = URL_REGEX.findall(text)
            num_urls = len(urls)
            has_ip_url = int(bool(IP_URL_REGEX.search(text)))

            num_keywords = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower)

            num_exclamations = text.count("!")

            letters = [c for c in text if c.isalpha()]
            uppercase_ratio = (
                sum(1 for c in letters if c.isupper()) / len(letters)
                if letters else 0.0
            )

            text_length = len(text)
            num_digits = sum(c.isdigit() for c in text)

            subject_line = text.split("\n")[0].lower() if "\n" in text else lower
            has_urgent_subject = int(
                any(w in subject_line for w in
                    ["urgent", "suspended", "verify", "final notice", "locked", "winner"])
            )

            feats.append([
                num_urls,
                has_ip_url,
                num_keywords,
                num_exclamations,
                uppercase_ratio,
                text_length,
                num_digits,
                has_urgent_subject,
            ])

        return np.array(feats, dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array([
            "num_urls", "has_ip_url", "num_suspicious_keywords",
            "num_exclamations", "uppercase_ratio", "text_length",
            "num_digits", "has_urgent_subject",
        ])


class TextSelector(BaseEstimator, TransformerMixin):
    """Passes the raw text column through unchanged (used inside FeatureUnion)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X
