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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import (COLOR_FAMILIES, LOCATIONS, MATCH_WEIGHTS,
                    MAX_TIME_GAP_DAYS, TOP_N_MATCHES)

FACTORS = ["text", "category", "location", "color", "time"]

FACTOR_EXPLANATIONS = {
    "text": "TF-IDF cosine similarity of item name + description",
    "category": "1 if both reports have the same category, else 0",
    "location": "1 for same place, decreases with distance on the campus map",
    "color": "1 same colour, 0.5 similar colour family, 0 otherwise",
    "time": "1 if found right after lost, falls to 0 at a 30-day gap",
}


# ---------------------------------------------------------------
# Factor 1: TEXT SIMILARITY (TF-IDF + cosine similarity)
# ---------------------------------------------------------------
def item_text(item):
    """The text we compare = item name + description."""
    return f"{item['item_name']} {item['description']}"


def build_vectorizer(items):
    """
    TF-IDF turns every description into a vector of numbers.
      TF  (term frequency)   = how often a word appears in this description
      IDF (inverse doc freq) = rare words (like 'Samsung', 'cracked') get a
                               higher weight than common words (like 'found')
    ngram_range=(1, 2) also uses word pairs such as 'cracked screen'.
    """
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    vectorizer.fit([item_text(i) for i in items])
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
    return max(0.0, 1 - max(gap_days, 0) / MAX_TIME_GAP_DAYS)


def factor_scores(query, candidate, text_sim):
    """All five factor scores for one pair of reports, as a dictionary."""
    if query["report_type"] == "lost":
        t = time_score(query["date_time"], candidate["date_time"])
    else:
        t = time_score(candidate["date_time"], query["date_time"])
    return {
        "text": float(text_sim),
        "category": category_score(query["category"], candidate["category"]),
        "location": location_score(query["location"], candidate["location"]),
        "color": color_score(query["color"], candidate["color"]),
        "time": t,
    }


def combine(scores, weights):
    """Weighted sum, divided by the total weight so the result stays between 0 and 1."""
    total = sum(weights.values()) or 1
    return sum(weights[f] * scores[f] for f in FACTORS) / total


# ---------------------------------------------------------------
# Find the best matches for one report
# ---------------------------------------------------------------
def find_top_matches(query, items, top_n=TOP_N_MATCHES, weights=None, only_open=True):
    """
    Return the top N matches for one report, best first.
    Lost report  -> search in found reports, and the other way round.
    only_open=True skips items that are already Claimed/Returned.
    Each result is a dict: {"item": ..., "scores": {...}, "match_score": 0.83}
    """
    weights = weights or MATCH_WEIGHTS
    opposite = "found" if query["report_type"] == "lost" else "lost"
    candidates = [i for i in items if i["report_type"] == opposite and i["id"] != query["id"]]
    if only_open:
        candidates = [i for i in candidates if i["status"] in ("Reported", "Matched")]
    if not candidates:
        return []

    vectorizer = build_vectorizer(items)
    query_vector = vectorizer.transform([item_text(query)])
    candidate_vectors = vectorizer.transform([item_text(c) for c in candidates])
    text_sims = cosine_similarity(query_vector, candidate_vectors)[0]

    results = []
    for candidate, text_sim in zip(candidates, text_sims):
        scores = factor_scores(query, candidate, text_sim)
        results.append({"item": candidate, "scores": scores,
                        "match_score": combine(scores, weights)})
    results.sort(key=lambda r: r["match_score"], reverse=True)
    return results[:top_n]


# ---------------------------------------------------------------
# Score MATRICES (used for evaluation and weight tuning)
# ---------------------------------------------------------------
def factor_matrices(lost_items, found_items, all_items):
    """
    Compute every factor for EVERY (lost, found) pair once.
    Result: {"text": matrix, "category": matrix, ...}, each matrix has
    one row per lost item and one column per found item.
    Changing the weights afterwards is then just a weighted sum of matrices,
    which is very fast.
    """
    vectorizer = build_vectorizer(all_items)
    lost_vectors = vectorizer.transform([item_text(i) for i in lost_items])
    found_vectors = vectorizer.transform([item_text(i) for i in found_items])
    matrices = {"text": cosine_similarity(lost_vectors, found_vectors)}
    for factor in ["category", "location", "color", "time"]:
        matrices[factor] = np.zeros((len(lost_items), len(found_items)))
    for r, lost in enumerate(lost_items):
        for c, found in enumerate(found_items):
            matrices["category"][r, c] = category_score(lost["category"], found["category"])
            matrices["location"][r, c] = location_score(lost["location"], found["location"])
            matrices["color"][r, c] = color_score(lost["color"], found["color"])
            matrices["time"][r, c] = time_score(lost["date_time"], found["date_time"])
    return matrices


def weights_table(weights=None):
    """Rows that explain the weights (shown in the admin pages)."""
    weights = weights or MATCH_WEIGHTS
    total = sum(weights.values()) or 1
    return [{"factor": f, "weight": round(weights[f] / total, 3),
             "how": FACTOR_EXPLANATIONS[f]} for f in FACTORS]
