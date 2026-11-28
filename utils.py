"""
utils.py
--------
Small helper functions: input validation, answer checking,
typo-tolerant search, expiry check and photo saving.
"""

import os
import re
import uuid
from datetime import datetime
from difflib import SequenceMatcher

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import EXPIRY_DAYS, TIME_SLOTS, UPLOAD_DIR


# ---------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------
PHONE_PATTERN = r"^[6-9]\d{9}$"                     # 10-digit Indian mobile number
EMAIL_PATTERN = r"^[\w.+-]+@[\w-]+\.[\w.-]+$"


def is_valid_contact(contact):
    """Contact must be a 10-digit mobile number OR an email address."""
    contact = contact.strip()
    return bool(re.match(PHONE_PATTERN, contact) or re.match(EMAIL_PATTERN, contact))


def validate_report(data, report_type):
    """Check a lost/found form. Returns a list of error messages (empty = OK)."""
    errors = []
    if len(data["item_name"].strip()) < 2:
        errors.append("Item name must have at least 2 characters.")
    if len(data["description"].strip()) < 10:
        errors.append("Description must have at least 10 characters - more detail gives better matches.")
    if len(data["description"]) > 500:
        errors.append("Description is too long (max 500 characters).")
    if len(data["reporter_name"].strip()) < 2:
        errors.append("Please enter your name.")
    if not is_valid_contact(data["contact"]):
        errors.append("Contact must be a valid 10-digit mobile number or email address.")
    if data["date_time"] > datetime.now():
        errors.append("Date and time cannot be in the future.")
    if report_type == "found":
        if len((data.get("kept_at") or "").strip()) < 3:
            errors.append("Please say where the item is kept now.")
        if len((data.get("verification_question") or "").strip()) < 5:
            errors.append("Please write a verification question for the owner.")
        if len((data.get("verification_answer") or "").strip()) < 1:
            errors.append("Please write the answer to your verification question.")
        answer = normalize_text(data.get("verification_answer") or "")
        if answer and answer in normalize_text(data["description"]):
            errors.append("Do not put the verification answer in the public description!")
    return errors


# ---------------------------------------------------------------
# Verification answer check
# ---------------------------------------------------------------
def normalize_text(text):
    """lower case, remove punctuation and extra spaces: ' Samsung!! ' -> 'samsung'"""
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return " ".join(text.split())


def check_answer(given, correct):
    """
    The answer is accepted if it is the same after normalising, or at least
    85% similar (so a small typo like 'samsng' is still accepted).
    """
    given, correct = normalize_text(given), normalize_text(correct)
    if not given:
        return False
    if given == correct:
        return True
    return SequenceMatcher(None, given, correct).ratio() >= 0.85


# ---------------------------------------------------------------
# Typo-tolerant keyword search
# ---------------------------------------------------------------
def keyword_search(df, query, threshold=0.15):
    """
    Search items by keyword even with spelling mistakes.

    We use TF-IDF on CHARACTER n-grams (pieces of 3-4 letters).
    'wallet' -> 'wal', 'all', 'lle', 'let' ...
    A typo like 'walet' still shares most of these pieces, so the
    cosine similarity stays high and the item is still found.
    """
    if not query.strip() or df.empty:
        return df.assign(search_score=1.0)

    texts = (df["item_name"] + " " + df["description"] + " " + df["color"].fillna("")
             + " " + df["category"]).str.lower()
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4))
    matrix = vectorizer.fit_transform(texts)
    query_vector = vectorizer.transform([query.lower()])
    scores = cosine_similarity(query_vector, matrix)[0]

    result = df.assign(search_score=scores)
    result = result[result["search_score"] >= threshold]
    return result.sort_values("search_score", ascending=False)


# ---------------------------------------------------------------
# Expiry and time helpers
# ---------------------------------------------------------------
def add_expiry_flag(df):
    """Item is expired if it is still open (Reported/Matched) after EXPIRY_DAYS."""
    df = df.copy()
    age_days = (pd.Timestamp.now() - df["date_time"]).dt.days
    df["days_open"] = age_days
    df["expired"] = df["status"].isin(["Reported", "Matched"]) & (age_days > EXPIRY_DAYS)
    return df


def get_time_slot(hour):
    """Convert an hour (0-23) to a named time slot like 'Lunch (12-14)'."""
    for name, start, end in TIME_SLOTS:
        h = hour if hour >= 6 else hour + 24   # night slot wraps past midnight
        if start <= h < end:
            return name
    return TIME_SLOTS[-1][0]


# ---------------------------------------------------------------
# Photo upload
# ---------------------------------------------------------------
def save_photo(uploaded_file):
    """Save an uploaded photo into the uploads folder and return its path."""
    if uploaded_file is None:
        return None
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    extension = os.path.splitext(uploaded_file.name)[1].lower()
    if extension not in [".jpg", ".jpeg", ".png"]:
        return None
    filename = f"{uuid.uuid4().hex}{extension}"
    path = os.path.join(UPLOAD_DIR, filename)
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path
