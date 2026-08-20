"""Evaluate a leak-free decision tree against held-out ground-truth labels.

This is the reusable scoring path for:
- NBA team win classification (``WIN`` vs leakage-safe form features)
- Any multi-parameter mapping onto discrete labels (diagnostic scores → class)

Usage
-----
    python scripts/evaluate_decision_tree.py
    python scripts/evaluate_decision_tree.py --synthetic
    python scripts/evaluate_decision_tree.py --param-search
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from scripts.evaluation import (
    compare_baseline_vs_tree,
    evaluate_decision_tree_against_labels,
    format_confusion_matrix,
    make_synthetic_labeled_cases,
    nba_tree_feature_columns,
)


PROCESSED_PATH = "data/processed/games_with_features.csv"


def _print_holdout(title: str, payload: dict) -> None:
    metrics = payload.get("holdout") or payload
    print(title)
    print(f"  split: {payload.get('split', 'n/a')}")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss", "brier_score"):
        if key in metrics:
            print(f"  {key}: {metrics[key]}")
    if "confusion_matrix" in metrics:
        print(format_confusion_matrix(metrics))
    elif all(k in metrics for k in ("tn", "fp", "fn", "tp")):
        print(
            "  confusion matrix (tn, fp, fn, tp): "
            f"{metrics['tn']}, {metrics['fp']}, {metrics['fn']}, {metrics['tp']}"
        )


def run_synthetic(param_search: bool) -> dict:
    frame = make_synthetic_labeled_cases(n_samples=450, n_features=5, n_classes=3, n_groups=45)
    features = [c for c in frame.columns if c.startswith("param_")]
    grid = None
    if param_search:
        grid = {"max_depth": [2, 4, None], "min_samples_leaf": [1, 5]}
    result = evaluate_decision_tree_against_labels(
        frame,
        features,
        "label",
        date_col="event_date",
        group_col="group_id",
        param_grid=grid,
        cv_splits=3,
        min_train_dates=15,
        class_names=["class_0", "class_1", "class_2"],
    )
    _print_holdout("Decision tree vs synthetic ground-truth labels (5 parameters)", result)
    comparison = compare_baseline_vs_tree(
        frame,
        features,
        "label",
        date_col="event_date",
        group_col="group_id",
        class_names=["class_0", "class_1", "class_2"],
    )
    print("Baseline vs tree vs (optional) XGBoost on the same leak-free split:")
    for row in comparison["leaderboard"]:
        m = row["metrics"]
        print(
            f"  {row['model_name']}: accuracy={m['accuracy']:.3f} "
            f"precision={m['precision']:.3f} recall={m['recall']:.3f} f1={m['f1']:.3f}"
        )
    return {"decision_tree": result["holdout"], "leaderboard": comparison["leaderboard"]}


def run_nba(param_search: bool) -> dict:
    import pandas as pd

    if not os.path.exists(PROCESSED_PATH):
        raise FileNotFoundError(
            f"{PROCESSED_PATH} not found. Run the feature pipeline, or pass --synthetic."
        )
    df = pd.read_csv(PROCESSED_PATH)
    if "WIN" not in df.columns:
        raise ValueError("Processed dataset must contain WIN.")
    features = nba_tree_feature_columns(df)
    if not features:
        raise ValueError("No leakage-safe numeric features available.")
    grid = {"max_depth": [3, 6], "min_samples_leaf": [5, 20]} if param_search else None
    result = evaluate_decision_tree_against_labels(
        df.dropna(subset=["WIN"]),
        features,
        "WIN",
        date_col="GAME_DATE" if "GAME_DATE" in df.columns else None,
        cv_splits=4,
        min_train_dates=20,
        param_grid=grid,
        class_names=["loss", "win"],
    )
    _print_holdout("Decision tree vs NBA WIN labels (leakage-safe features)", result)
    return {"decision_tree": result["holdout"]}


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return None
    return value


def parse_args():
    parser = argparse.ArgumentParser(description="Leak-free decision-tree evaluation.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Score a 5-parameter synthetic classification task (no NBA artifacts required).",
    )
    parser.add_argument(
        "--param-search",
        action="store_true",
        help="Grid-search max_depth / min_samples_leaf with leak-free CV.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the holdout metric dict as JSON after the human-readable report.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.synthetic or not os.path.exists(PROCESSED_PATH):
        if not args.synthetic and not os.path.exists(PROCESSED_PATH):
            print(f"{PROCESSED_PATH} missing; falling back to synthetic 5-parameter labels.")
        payload = run_synthetic(args.param_search)
    else:
        payload = run_nba(args.param_search)
    if args.json:
        print(json.dumps(_json_safe(payload), default=str, indent=2))


if __name__ == "__main__":
    main()
