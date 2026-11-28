"""
utils.py
--------
Small helper functions: input validation, answer checking,
typo-tolerant search, expiry check, time slots and photo handling.
"""

import base64
import re
from datetime import datetime
from difflib import SequenceMatcher

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import EXPIRY_DAYS, MAX_PHOTO_BYTES, TIME_SLOTS

# ---------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------
PHONE_PATTERN = r"^[6-9]\d{9}$"                     # 10-digit Indian mobile number
EMAIL_PATTERN = r"^[\w.+-]+@[\w-]+\.[\w.-]+$"


def is_valid_contact(contact):
    """Contact must be a 10-digit mobile number OR an email address."""
    contact = (contact or "").strip()
    return bool(re.match(PHONE_PATTERN, contact) or re.match(EMAIL_PATTERN, contact))


def validate_report(data, report_type, categories, locations, colors):
    """Check a lost/found form. Returns a list of error messages (empty = OK)."""
    errors = []
    if len(data["item_name"]) < 2 or len(data["item_name"]) > 60:
        errors.append("Item name must have 2 to 60 characters.")
    if len(data["description"]) < 10:
        errors.append("Description must have at least 10 characters - more detail gives better matches.")
    if len(data["description"]) > 500:
        errors.append("Description is too long (max 500 characters).")
    if data["category"] not in categories:
        errors.append("Please choose a category from the list.")
    if data["location"] not in locations:
        errors.append("Please choose a location from the list.")
    if data["color"] not in colors:
        errors.append("Please choose a colour from the list.")
    if len(data["reporter_name"]) < 2:
        errors.append("Please enter your name.")
    if not is_valid_contact(data["contact"]):
        errors.append("Contact must be a valid 10-digit mobile number or email address.")
    if data["date_time"] is None:
        errors.append("Please enter a valid date and time.")
    elif data["date_time"] > datetime.now():
        errors.append("Date and time cannot be in the future.")
    if report_type == "found":
        if len(data.get("kept_at") or "") < 3:
            errors.append("Please say where the item is kept now.")
        if len(data.get("verification_question") or "") < 5:
            errors.append("Please write a verification question for the owner.")
        if not data.get("verification_answer"):
            errors.append("Please write the answer to your verification question.")
        answer = normalize_text(data.get("verification_answer") or "")
        if answer and answer in normalize_text(data["description"]):
            errors.append("Do not put the secret answer in the public description!")
    return errors


# ---------------------------------------------------------------
# Verification answer check
# ---------------------------------------------------------------
def normalize_text(text):
    """lower case, remove punctuation and extra spaces: ' Samsung!! ' -> 'samsung'"""
    text = (text or "").lower()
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
def keyword_search(items, query, threshold=0.15):
    """
    Search items by keyword even with spelling mistakes.

    We use TF-IDF on CHARACTER n-grams (pieces of 3-4 letters).
    'wallet' -> 'wal', 'all', 'lle', 'let' ...
    A typo like 'walet' still shares most of these pieces, so the
    cosine similarity stays high and the item is still found.
    """
    if not query.strip() or not items:
        return items
    texts = [f"{i['item_name']} {i['description']} {i['color'] or ''} {i['category']}".lower()
             for i in items]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4))
    matrix = vectorizer.fit_transform(texts)
    scores = cosine_similarity(vectorizer.transform([query.lower()]), matrix)[0]
    ranked = sorted(zip(scores, range(len(items))), reverse=True)
    return [items[i] for score, i in ranked if score >= threshold]


# ---------------------------------------------------------------
# Expiry and time helpers
# ---------------------------------------------------------------
def add_expiry_flag(items):
    """Item is expired if it is still open (Reported/Matched) after EXPIRY_DAYS."""
    now = datetime.now()
    for item in items:
        item["days_open"] = (now - item["date_time"]).days
        item["expired"] = item["status"] in ("Reported", "Matched") and item["days_open"] > EXPIRY_DAYS
    return items


def get_time_slot(hour):
    """Convert an hour (0-23) to a named time slot like 'Lunch (12-14)'."""
    h = hour if hour >= 6 else hour + 24   # night slot wraps past midnight
    for name, start, end in TIME_SLOTS:
        if start <= h < end:
            return name
    return TIME_SLOTS[-1][0]


def parse_datetime(date_text, time_text):
    """'2026-11-28' + '14:30' -> datetime, or None if the input is not valid."""
    try:
        return datetime.strptime(f"{date_text} {time_text}", "%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------
# Photo upload (stored inside the database as text, so it also works on Vercel)
# ---------------------------------------------------------------
def photo_to_data_url(file_storage):
    """
    Convert an uploaded JPG/PNG into a 'data URL' text.
    Returns (data_url, error_message).
    """
    if file_storage is None or not file_storage.filename:
        return None, None
    data = file_storage.read()
    if len(data) > MAX_PHOTO_BYTES:
        return None, "Photo is too large (max 1.5 MB)."
    # check the first bytes of the file ("magic numbers"), not just the file name
    if data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif data.startswith(b"\x89PNG"):
        mime = "image/png"
    else:
        return None, "Photo must be a JPG or PNG image."
    return f"data:{mime};base64,{base64.b64encode(data).decode()}", None


def data_url_to_bytes(data_url):
    """Opposite of photo_to_data_url: returns (bytes, mime type)."""
    header, encoded = data_url.split(",", 1)
    mime = header.split(":")[1].split(";")[0]
    return base64.b64decode(encoded), mime
