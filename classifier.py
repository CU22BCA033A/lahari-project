"""
classifier.py
-------------
AUTO-CATEGORISATION: predict the category of an item from its name + description.

Pipeline:  text  ->  TF-IDF vector  ->  classifier  ->  category
We train TWO classic models and keep the better one:
  1. Multinomial Naive Bayes   (fast, works well for word counts)
  2. Logistic Regression       (usually a little more accurate)

Run:  python classifier.py     (trains and saves models/category_model.pkl)
"""

import os
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from config import CATEGORIES, MODEL_PATH


def make_text(items):
    return [(i["item_name"] + " " + i["description"]).lower() for i in items]


def build_models():
    """Both models use the same TF-IDF step, only the classifier differs."""
    return {
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
            ("model", MultinomialNB(alpha=0.3)),
        ]),
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
            ("model", LogisticRegression(max_iter=1000, C=5)),
        ]),
    }


def train_and_evaluate(items, test_size=0.2):
    """
    Split data 80% train / 20% test, train both models,
    and return their scores on the TEST set (data the model never saw).
    """
    X = make_text(items)
    y = [i["category"] for i in items]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y)

    results = {}
    for name, pipeline in build_models().items():
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        labels = [c for c in CATEGORIES if c in set(y)]
        results[name] = {
            "model": pipeline,
            "accuracy": accuracy_score(y_test, predictions),
            "report": classification_report(y_test, predictions, labels=labels,
                                            output_dict=True, zero_division=0),
            "report_text": classification_report(y_test, predictions, labels=labels,
                                                 zero_division=0),
            "labels": labels,
            "confusion": confusion_matrix(y_test, predictions, labels=labels).tolist(),
        }
    best_name = max(results, key=lambda n: results[n]["accuracy"])
    return results, best_name, len(X_train), len(X_test)


_cached_model = None   # the model is kept in memory after the first load


def train_and_save(items):
    """Pick the best model, re-train it on ALL data and save it to disk."""
    global _cached_model
    results, best_name, _, _ = train_and_evaluate(items)
    final_model = build_models()[best_name]
    final_model.fit(make_text(items), [i["category"] for i in items])
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"name": best_name, "pipeline": final_model}, f)
    _cached_model = {"name": best_name, "pipeline": final_model}
    return results, best_name


def load_model():
    global _cached_model
    if _cached_model is None and os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            _cached_model = pickle.load(f)
    return _cached_model


def predict_category(item_name, description, saved=None):
    """Return (predicted_category, confidence between 0 and 1)."""
    saved = saved or load_model()
    if saved is None or len((item_name + " " + description).strip()) < 3:
        return None, 0.0
    pipeline = saved["pipeline"]
    text = (item_name + " " + description).lower()
    probabilities = pipeline.predict_proba([text])[0]
    best = probabilities.argmax()
    return pipeline.classes_[best], float(probabilities[best])


if __name__ == "__main__":
    import database as db
    items = db.get_all_items()
    results, best = train_and_save(items)
    for name, r in results.items():
        print(f"{name:20s} test accuracy = {r['accuracy']:.3f}")
    print(f"Best model: {best}  -> saved to {MODEL_PATH}")
