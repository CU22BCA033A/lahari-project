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

import numpy as np

from classifier import train_and_evaluate
from config import MATCH_WEIGHTS, REPORT_PATH
from matching import FACTORS, factor_matrices


def prepare(items):
    """
    Pick the lost items that have a true partner, and all found items.
    Then compute the factor score matrices ONCE.
    """
    lost = [i for i in items if i["report_type"] == "lost" and i["pair_id"]]
    found = [i for i in items if i["report_type"] == "found"]
    matrices = factor_matrices(lost, found, items)
    # column index of the true partner for every lost item
    column_of_pair = {f["pair_id"]: c for c, f in enumerate(found) if f["pair_id"]}
    true_columns = np.array([column_of_pair[l["pair_id"]] for l in lost])
    return matrices, true_columns


def accuracy_for_weights(prepared, weights):
    """Top-1 / Top-3 accuracy and mean reciprocal rank for one set of weights."""
    matrices, true_columns = prepared
    total = sum(weights.values()) or 1
    final = sum(weights[f] * matrices[f] for f in FACTORS) / total   # weighted sum of matrices
    if len(true_columns) == 0:
        return {"queries": 0, "top1": 0, "top3": 0, "mrr": 0}
    rows = np.arange(len(true_columns))
    true_scores = final[rows, true_columns]
    # rank = 1 + number of found items with a HIGHER score than the true partner
    ranks = 1 + (final > true_scores[:, None]).sum(axis=1)
    return {
        "queries": int(len(ranks)),
        "top1": float((ranks == 1).mean()),
        "top3": float((ranks <= 3).mean()),
        "mrr": float((1 / ranks).mean()),     # mean reciprocal rank
    }


def evaluate_matching(items, weights=None):
    return accuracy_for_weights(prepare(items), weights or MATCH_WEIGHTS)


def ablation_study(items, weights=None, prepared=None):
    """Remove one factor at a time and see how much accuracy drops."""
    weights = weights or MATCH_WEIGHTS
    prepared = prepared or prepare(items)
    settings = [("All factors (our model)", weights),
                ("Text only (baseline)", {f: (1.0 if f == "text" else 0.0) for f in FACTORS})]
    for factor in FACTORS:
        settings.append((f"Without {factor}", {**weights, factor: 0.0}))
    rows = []
    for name, w in settings:
        result = accuracy_for_weights(prepared, w)
        rows.append({"setting": name, "top1": result["top1"], "top3": result["top3"]})
    return rows


def main():
    import database as db
    items = db.get_all_items()
    lines = ["=" * 60, "SMART MATCHING EVALUATION", "=" * 60, f"Weights: {MATCH_WEIGHTS}",
             f"{'Setting':28s} {'Top-1':>8s} {'Top-3':>8s}"]
    for row in ablation_study(items):
        lines.append(f"{row['setting']:28s} {row['top1'] * 100:7.1f}% {row['top3'] * 100:7.1f}%")

    lines += ["", "=" * 60, "AUTO-CATEGORISATION CLASSIFIER EVALUATION", "=" * 60]
    results, best, n_train, n_test = train_and_evaluate(items)
    lines.append(f"Train size = {n_train}, Test size = {n_test}")
    for name, r in results.items():
        lines.append(f"\n--- {name}: accuracy = {r['accuracy'] * 100:.1f} % ---")
        lines.append(r["report_text"])
    lines.append(f"Best model: {best}")
    lines.append("\nConfusion matrix (rows = true, columns = predicted):")
    labels = results[best]["labels"]
    lines.append(" " * 20 + " ".join(f"{l[:5]:>5s}" for l in labels))
    for label, row in zip(labels, results[best]["confusion"]):
        lines.append(f"{label[:19]:20s}" + " ".join(f"{v:5d}" for v in row))

    report = "\n".join(lines)
    print(report)
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        f.write(report)
    print(f"\nSaved to {REPORT_PATH}")


if __name__ == "__main__":
    main()
