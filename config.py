"""
config.py
---------
All the settings of the project live in ONE place, so they are easy to find,
explain in the viva, and change.
"""

import os

# ---------------------------------------------------------------
# Where are we running?
#   * on your laptop      -> SQLite file in the data/ folder
#   * on Vercel           -> the project folder is READ-ONLY, only /tmp can be written
#   * DATABASE_URL is set -> use that PostgreSQL database (data is kept forever)
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ON_VERCEL = bool(os.environ.get("VERCEL"))
WRITABLE_DIR = "/tmp" if ON_VERCEL else BASE_DIR

DATABASE_URL = os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL")
DB_PATH = os.path.join(WRITABLE_DIR, "data", "lost_found.db")
CSV_PATH = os.path.join(WRITABLE_DIR, "data", "synthetic_records.csv")
MODEL_PATH = os.path.join(WRITABLE_DIR, "models", "category_model.pkl")
REPORT_PATH = os.path.join(WRITABLE_DIR, "reports", "evaluation_report.txt")

# Secret key signs the login cookie. Set SECRET_KEY on Vercel for a real deployment.
SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-change-me")
MAX_PHOTO_BYTES = 1_500_000      # 1.5 MB photo limit

# ---------------------------------------------------------------
# Item categories
# ---------------------------------------------------------------
CATEGORIES = [
    "Electronics",
    "Books & Stationery",
    "ID & Cards",
    "Bags",
    "Clothing",
    "Accessories",
    "Keys",
    "Water Bottles",
    "Wallets",
    "Sports Items",
]

# ---------------------------------------------------------------
# Campus locations with (x, y) position in metres on a simple
# imaginary campus map. These positions are used to measure how
# CLOSE two locations are (location closeness score).
# ---------------------------------------------------------------
LOCATIONS = {
    "Main Gate":         (0, 400),
    "Bus Stop":          (60, 470),
    "Parking Area":      (120, 300),
    "Admin Office":      (250, 420),
    "Library":           (400, 450),
    "Classroom Block A": (450, 300),
    "Classroom Block B": (560, 320),
    "Computer Lab":      (520, 460),
    "Auditorium":        (350, 600),
    "Canteen":           (650, 500),
    "Sports Ground":     (800, 250),
    "Boys Hostel":       (900, 550),
    "Girls Hostel":      (850, 700),
}
LOCATION_NAMES = list(LOCATIONS.keys())

# ---------------------------------------------------------------
# Colours. Colours in the same "family" are treated as similar
# (a finder may call navy blue just "blue").
# ---------------------------------------------------------------
COLOR_FAMILIES = {
    "Black": "dark",
    "Grey": "dark",
    "White": "light",
    "Silver": "light",
    "Blue": "blue",
    "Navy Blue": "blue",
    "Sky Blue": "blue",
    "Red": "red",
    "Maroon": "red",
    "Pink": "red",
    "Green": "green",
    "Olive Green": "green",
    "Yellow": "yellow",
    "Orange": "yellow",
    "Brown": "brown",
    "Beige": "brown",
    "Purple": "purple",
    "Multicolor": "multi",
}
COLORS = list(COLOR_FAMILIES.keys())

# ---------------------------------------------------------------
# SMART MATCH SCORE WEIGHTS  (the most important tuning knobs)
#
#   final score = 0.45 * text_similarity
#               + 0.10 * category_match
#               + 0.15 * location_closeness
#               + 0.15 * color_match
#               + 0.15 * time_gap_score
#
# Every factor is a number between 0 and 1, and the weights add up
# to 1, so the final score is also between 0 and 1 (shown as %).
# These values were chosen by testing on the synthetic data
# (see "Model Evaluation" in the admin dashboard / evaluate.py).
# Text gets the biggest weight because the description carries the
# most information. Category is low because the text already contains
# category words (it would be counted twice).
# ---------------------------------------------------------------
MATCH_WEIGHTS = {
    "text": 0.45,       # TF-IDF cosine similarity of name + description
    "category": 0.10,   # 1 if same category, else 0
    "location": 0.15,   # 1 = same place, goes down with distance
    "color": 0.15,      # 1 = same colour, 0.5 = similar colour, 0 = different
    "time": 0.15,       # 1 = found right after lost, 0 = 30+ days gap
}

MAX_TIME_GAP_DAYS = 30      # after this gap the time score becomes 0
AUTO_MATCH_THRESHOLD = 0.70 # score >= 70% -> status automatically becomes "Matched"
TOP_N_MATCHES = 3           # how many suggestions we show

# ---------------------------------------------------------------
# Status flow and expiry
# ---------------------------------------------------------------
STATUSES = ["Reported", "Matched", "Claimed", "Returned"]
EXPIRY_DAYS = 30            # unclaimed for 30 days -> flagged as expired
MAX_CLAIM_ATTEMPTS = 3      # wrong answers allowed per item per session

# ---------------------------------------------------------------
# Admin login (demo only - in a real system use proper accounts)
# ---------------------------------------------------------------
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin123")

# ---------------------------------------------------------------
# Time slots used in the hotspot analysis
# ---------------------------------------------------------------
TIME_SLOTS = [
    ("Early Morning (6-9)", 6, 9),
    ("Morning (9-12)", 9, 12),
    ("Lunch (12-14)", 12, 14),
    ("Afternoon (14-17)", 14, 17),
    ("Evening (17-20)", 17, 20),
    ("Night (20-6)", 20, 30),   # 20:00 to 06:00 next day
]
