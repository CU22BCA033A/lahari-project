"""
evaluate.py
-----------
EVALUATION of the two machine learning parts.

1. Matching accuracy (uses the synthetic TRUE PAIRS):
   For every lost item that has a true partner, we rank ALL found items.
     Top-1 accuracy = % of times the true partner is ranked #1
     Top-3 accuracy = % of times the true partner is in the top 3
   We compare:
     - text only (TF-IDF)   <- baseline
     - full multi-factor score
     - each factor removed  <- "ablation": shows how much each factor helps

2. Classifier accuracy: accuracy, precision, recall, F1, confusion matrix.

Run:  python evaluate.py      (prints results and saves reports/evaluation_report.txt)
"""

import os

import pandas as pd

from classifier import train_and_evaluate
from config import MATCH_WEIGHTS, REPORT_PATH
from matching import FACTORS, build_vectorizer, item_text, score_candidates


def evaluate_matching(items_df, weights=None):
    """Return a dict with top-1 / top-3 accuracy and the rank for every query."""
    weights = weights or MATCH_WEIGHTS
    paired = items_df[items_df["pair_id"].notna()]
    lost_queries = paired[paired["report_type"] == "lost"]
    found_items = items_df[items_df["report_type"] == "found"]
    vectorizer = build_vectorizer(items_df)
    found_vectors = vectorizer.transform(found_items.apply(item_text, axis=1))  # compute once

    ranks = []
    for _, query in lost_queries.iterrows():
        scored = score_candidates(query, found_items, vectorizer, weights, found_vectors)
        ranked_pairs = list(scored["pair_id"])
        rank = ranked_pairs.index(query["pair_id"]) + 1   # position of the true partner
        ranks.append({"lost_id": query["id"], "item_name": query["item_name"], "rank": rank,
                      "top_score": scored["match_score"].iloc[0]})

    ranks_df = pd.DataFrame(ranks)
    n = len(ranks_df)
    return {
        "queries": n,
        "top1": (ranks_df["rank"] == 1).mean() if n else 0,
        "top3": (ranks_df["rank"] <= 3).mean() if n else 0,
        "mrr": (1 / ranks_df["rank"]).mean() if n else 0,   # mean reciprocal rank
        "ranks": ranks_df,
    }


def text_only_weights():
    return {f: (1.0 if f == "text" else 0.0) for f in FACTORS}


def ablation_study(items_df, weights=None):
    """Remove one factor at a time and see how much accuracy drops."""
    weights = weights or MATCH_WEIGHTS
    rows = []
    full = evaluate_matching(items_df, weights)
    rows.append({"Setting": "All factors (our model)", "Top-1": full["top1"], "Top-3": full["top3"]})
    base = evaluate_matching(items_df, text_only_weights())
    rows.append({"Setting": "Text only (baseline)", "Top-1": base["top1"], "Top-3": base["top3"]})
    for factor in FACTORS:
        w = dict(weights)
        w[factor] = 0.0
        r = evaluate_matching(items_df, w)
        rows.append({"Setting": f"Without {factor}", "Top-1": r["top1"], "Top-3": r["top3"]})
    return pd.DataFrame(rows)


def main():
    import database as db
    items = db.get_all_items()
    lines = []

    lines.append("=" * 60)
    lines.append("SMART MATCHING EVALUATION")
    lines.append("=" * 60)
    lines.append(f"Weights: {MATCH_WEIGHTS}")
    ablation = ablation_study(items)
    table = ablation.copy()
    table["Top-1"] = (table["Top-1"] * 100).round(1).astype(str) + " %"
    table["Top-3"] = (table["Top-3"] * 100).round(1).astype(str) + " %"
    lines.append(table.to_string(index=False))

    lines.append("")
    lines.append("=" * 60)
    lines.append("AUTO-CATEGORISATION CLASSIFIER EVALUATION")
    lines.append("=" * 60)
    results, best, n_train, n_test = train_and_evaluate(items)
    lines.append(f"Train size = {n_train}, Test size = {n_test}")
    for name, r in results.items():
        lines.append(f"\n--- {name}: accuracy = {r['accuracy'] * 100:.1f} % ---")
        lines.append(r["report_text"])
    lines.append(f"Best model: {best}")
    lines.append("\nConfusion matrix (rows = true, columns = predicted):")
    lines.append(results[best]["confusion"].to_string())

    report = "\n".join(lines)
    print(report)
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        f.write(report)
    print(f"\nSaved to {REPORT_PATH}")


if __name__ == "__main__":
    main()
