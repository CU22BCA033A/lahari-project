"""
matching.py
-----------
SMART MATCHING: for a lost item, find the most likely found items
(and the other way round).

Final match score (all parts are between 0 and 1):

    score = w_text     * text_similarity      (TF-IDF + cosine similarity)
          + w_category * category_match       (1 or 0)
          + w_location * location_closeness   (1 = same place)
          + w_color    * color_match          (1 / 0.5 / 0)
          + w_time     * time_gap_score       (1 = same day, 0 = 30+ days)

The weights are in config.MATCH_WEIGHTS.
"""

import math

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import (COLOR_FAMILIES, LOCATIONS, MATCH_WEIGHTS,
                    MAX_TIME_GAP_DAYS, TOP_N_MATCHES)

FACTORS = ["text", "category", "location", "color", "time"]


# ---------------------------------------------------------------
# Factor 1: TEXT SIMILARITY (TF-IDF + cosine similarity)
# ---------------------------------------------------------------
def item_text(row):
    """The text we compare = item name + description."""
    return f"{row['item_name']} {row['description']}"


def build_vectorizer(items_df):
    """
    TF-IDF turns every description into a vector of numbers.
      TF  (term frequency)  = how often a word appears in this description
      IDF (inverse doc freq) = rare words (like 'Samsung', 'cracked') get a
                               higher weight than common words (like 'found')
    ngram_range=(1, 2) also uses word pairs such as 'cracked screen'.
    """
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                 sublinear_tf=True)
    vectorizer.fit(items_df.apply(item_text, axis=1))
    return vectorizer


# ---------------------------------------------------------------
# Factors 2-5: simple rule based scores
# ---------------------------------------------------------------
def category_score(cat_a, cat_b):
    return 1.0 if cat_a == cat_b else 0.0


# Largest possible distance on our campus map (used to scale 0..1)
_points = list(LOCATIONS.values())
MAX_DISTANCE = max(math.dist(p, q) for p in _points for q in _points)


def location_score(loc_a, loc_b):
    """1.0 for the same place, smaller the further apart the two places are."""
    if loc_a == loc_b:
        return 1.0
    if loc_a not in LOCATIONS or loc_b not in LOCATIONS:
        return 0.0
    distance = math.dist(LOCATIONS[loc_a], LOCATIONS[loc_b])
    return round(1 - distance / MAX_DISTANCE, 3)


def color_score(color_a, color_b):
    """Same colour = 1, same colour family (e.g. Blue / Navy Blue) = 0.5, else 0."""
    if not color_a or not color_b:
        return 0.0
    if color_a == color_b:
        return 1.0
    if COLOR_FAMILIES.get(color_a) == COLOR_FAMILIES.get(color_b):
        return 0.5
    return 0.0


def time_score(lost_time, found_time):
    """
    An item can only be found AFTER it was lost.
    gap = found_time - lost_time (in days)
      gap < 0 (found before lost)   -> 0  (we allow 12 hours of mistake in the time)
      gap = 0                       -> 1
      gap = 15 days                 -> 0.5
      gap >= 30 days                -> 0
    """
    gap_days = (found_time - lost_time).total_seconds() / 86400
    if gap_days < -0.5:
        return 0.0
    gap_days = max(gap_days, 0)
    return max(0.0, 1 - gap_days / MAX_TIME_GAP_DAYS)


# ---------------------------------------------------------------
# Combine everything
# ---------------------------------------------------------------
def score_candidates(query, candidates, vectorizer, weights=None, candidate_vectors=None):
    """
    query      : one report (a dict or pandas Series)
    candidates : DataFrame of reports of the OPPOSITE type
    returns    : candidates with one '<factor>_score' column per factor + 'match_score'
    """
    weights = weights or MATCH_WEIGHTS   # (candidate_vectors: optional, pre-computed for speed)
    if candidates.empty:
        return candidates.assign(match_score=[])

    result = candidates.copy()

    # 1. text similarity
    query_vector = vectorizer.transform([item_text(query)])
    if candidate_vectors is None:
        candidate_vectors = vectorizer.transform(candidates.apply(item_text, axis=1))
    result["text_score"] = cosine_similarity(query_vector, candidate_vectors)[0]

    # 2-5. the other factors
    result["category_score"] = [category_score(query["category"], c) for c in candidates["category"]]
    result["location_score"] = [location_score(query["location"], l) for l in candidates["location"]]
    result["color_score"] = [color_score(query["color"], c) for c in candidates["color"]]

    query_time = pd.Timestamp(query["date_time"])
    if query["report_type"] == "lost":
        result["time_score"] = [time_score(query_time, t) for t in candidates["date_time"]]
    else:
        result["time_score"] = [time_score(t, query_time) for t in candidates["date_time"]]

    # weighted sum (divide by total weight so the score stays 0..1 when sliders change)
    total_weight = sum(weights.values()) or 1
    result["match_score"] = sum(weights[f] * result[f + "_score"] for f in FACTORS) / total_weight
    return result.sort_values("match_score", ascending=False)


def find_top_matches(query, items_df, top_n=TOP_N_MATCHES, weights=None, only_open=True):
    """
    Return the top N matches for one report.
    Lost report  -> search in found reports, and the other way round.
    only_open=True skips items that are already Claimed/Returned.
    """
    opposite = "found" if query["report_type"] == "lost" else "lost"
    candidates = items_df[(items_df["report_type"] == opposite) & (items_df["id"] != query["id"])]
    if only_open:
        candidates = candidates[candidates["status"].isin(["Reported", "Matched"])]
    if candidates.empty:
        return candidates

    vectorizer = build_vectorizer(items_df)
    scored = score_candidates(query, candidates, vectorizer, weights)
    return scored.head(top_n)


def weights_table(weights=None):
    """Small table that explains the weights (for showing in the app)."""
    weights = weights or MATCH_WEIGHTS
    explanations = {
        "text": "TF-IDF cosine similarity of item name + description",
        "category": "1 if both reports have the same category, else 0",
        "location": "1 for same place, decreases with distance on campus map",
        "color": "1 same colour, 0.5 similar colour family, 0 otherwise",
        "time": "1 if found right after lost, falls to 0 at a 30-day gap",
    }
    total = sum(weights.values()) or 1
    return pd.DataFrame({
        "Factor": FACTORS,
        "Weight": [round(weights[f] / total, 3) for f in FACTORS],
        "How it is calculated": [explanations[f] for f in FACTORS],
    })
