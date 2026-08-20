"""Unit tests for leak-free splits, diagnostic metrics, and decision-tree eval."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from scripts.evaluation import (
    LeakageError,
    assert_no_group_overlap,
    assert_no_temporal_leakage,
    audit_feature_leakage,
    compare_baseline_vs_tree,
    diagnostic_classification_metrics,
    evaluate_decision_tree_against_labels,
    fit_evaluate_classifier,
    leak_free_train_test_split,
    make_classifier_pipeline,
    make_synthetic_labeled_cases,
    purged_walk_forward_splits,
    shifted_rolling_mean,
)
from scripts.model_utils import classification_metrics, rolling_time_splits, time_aware_train_test_split


def _dated_frame(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    # Shuffle row order so a naive iloc split would leak future dates into train.
    order = rng.permutation(n)
    return pd.DataFrame({
        "GAME_DATE": dates[order],
        "WIN": rng.integers(0, 2, size=n),
        "pts_last5": rng.normal(110, 5, size=n),
        "PTS": rng.normal(110, 8, size=n),
        "group_id": np.repeat(np.arange(n // 2), 2)[order] if n % 2 == 0 else np.arange(n)[order],
    })


class ShiftedRollingTests(unittest.TestCase):
    def test_current_row_is_excluded(self):
        series = pd.Series([10.0, 20.0, 30.0, 40.0])
        rolled = shifted_rolling_mean(series, window=2)
        self.assertTrue(pd.isna(rolled.iloc[0]))
        self.assertAlmostEqual(rolled.iloc[1], 10.0)
        self.assertAlmostEqual(rolled.iloc[2], 15.0)
        self.assertAlmostEqual(rolled.iloc[3], 25.0)
        # A same-row rolling mean would equal 10, 15, 25, 35 — that leaks y's generator.
        leaky = series.rolling(2, min_periods=1).mean()
        self.assertNotAlmostEqual(float(rolled.iloc[2]), float(leaky.iloc[2]))


class SplitLeakageTests(unittest.TestCase):
    def test_time_split_sorts_shuffled_dates(self):
        df = _dated_frame(50)
        train, test, desc = time_aware_train_test_split(df, date_col="GAME_DATE", test_size=0.2)
        self.assertIn("time-based", desc)
        assert_no_temporal_leakage(train, test, "GAME_DATE")
        self.assertLess(pd.to_datetime(train["GAME_DATE"]).max(), pd.to_datetime(test["GAME_DATE"]).min())

    def test_refuses_random_row_split(self):
        df = pd.DataFrame({"x": [1, 2, 3, 4], "label": [0, 1, 0, 1]})
        with self.assertRaises(LeakageError):
            leak_free_train_test_split(df, label_col="label")

    def test_group_split_has_no_overlap(self):
        df = _dated_frame(40).drop(columns=["GAME_DATE"])
        train, test, desc = leak_free_train_test_split(
            df, group_col="group_id", label_col="WIN", test_size=0.25
        )
        self.assertIn("group-aware", desc)
        assert_no_group_overlap(train["group_id"], test["group_id"], group_name="group_id")

    def test_group_overlap_helper_raises(self):
        with self.assertRaises(LeakageError):
            assert_no_group_overlap([1, 2, 3], [3, 4], group_name="patient_id")

    def test_purged_folds_are_non_overlapping_and_ordered(self):
        df = pd.DataFrame({
            "GAME_DATE": pd.date_range("2023-01-01", periods=80, freq="D"),
            "WIN": [0, 1] * 40,
            "x": np.arange(80),
        })
        folds = purged_walk_forward_splits(df, "GAME_DATE", n_splits=4, min_train_dates=10)
        self.assertGreaterEqual(len(folds), 3)
        seen_test = set()
        for train_idx, test_idx, _label in folds:
            self.assertEqual(len(set(train_idx) & set(test_idx)), 0)
            train_dates = df.loc[train_idx, "GAME_DATE"]
            test_dates = df.loc[test_idx, "GAME_DATE"]
            self.assertLess(train_dates.max(), test_dates.min())
            overlap = seen_test & set(test_idx)
            self.assertEqual(len(overlap), 0, "test windows must not share rows")
            seen_test.update(test_idx)

    def test_embargo_inserts_a_date_gap(self):
        df = pd.DataFrame({
            "GAME_DATE": pd.date_range("2023-01-01", periods=60, freq="D"),
            "x": np.arange(60),
        })
        folds = purged_walk_forward_splits(
            df, "GAME_DATE", n_splits=3, min_train_dates=10, embargo_dates=2
        )
        self.assertTrue(folds)
        for train_idx, test_idx, _label in folds:
            gap = (df.loc[test_idx, "GAME_DATE"].min() - df.loc[train_idx, "GAME_DATE"].max()).days
            self.assertGreaterEqual(gap, 3)

    def test_rolling_time_splits_default_is_non_overlapping(self):
        df = pd.DataFrame({
            "GAME_DATE": pd.date_range("2023-01-01", periods=80, freq="D"),
            "WIN": [0, 1] * 40,
        })
        folds = rolling_time_splits(df, n_splits=4, min_train_dates=10)
        seen = set()
        for _tr, te, _label in folds:
            self.assertEqual(len(seen & set(te)), 0)
            seen.update(te)


class ScalerFitTests(unittest.TestCase):
    def test_pipeline_scaler_matches_train_not_full_frame(self):
        rng = np.random.default_rng(1)
        n = 100
        df = pd.DataFrame({
            "event_date": pd.date_range("2024-01-01", periods=n, freq="D"),
            "feat": np.concatenate([rng.normal(0, 1, 80), rng.normal(10, 1, 20)]),
            "label": rng.integers(0, 2, size=n),
        })
        train, test, _ = leak_free_train_test_split(df, date_col="event_date", label_col="label")
        pipe = make_classifier_pipeline(
            LogisticRegression(max_iter=2000, random_state=0),
            scale=True,
        )
        result = fit_evaluate_classifier(pipe, train, test, ["feat"], "label")
        scaler = result["model"].named_steps["scaler"]
        train_mean = float(train["feat"].mean())
        full_mean = float(df["feat"].mean())
        self.assertAlmostEqual(float(scaler.mean_[0]), train_mean, places=6)
        self.assertNotAlmostEqual(float(scaler.mean_[0]), full_mean, places=2)


class MetricTests(unittest.TestCase):
    def test_precision_recall_confusion_binary(self):
        y_true = [0, 0, 1, 1, 1, 0]
        y_pred = [0, 1, 1, 1, 0, 0]
        metrics = diagnostic_classification_metrics(y_true, y_pred, y_score=[0.1, 0.6, 0.9, 0.7, 0.4, 0.2])
        self.assertIn("precision", metrics)
        self.assertIn("recall", metrics)
        self.assertIn("f1", metrics)
        self.assertEqual(metrics["confusion_matrix"], [[2, 1], [1, 2]])
        self.assertEqual(metrics["tn"], 2)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["tp"], 2)

    def test_macro_averages_for_multiclass(self):
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 1, 0, 2, 2]
        metrics = classification_metrics(y_true, y_pred)
        self.assertEqual(metrics["n_classes"], 3)
        self.assertGreaterEqual(metrics["precision"], 0.0)
        self.assertLessEqual(metrics["precision"], 1.0)
        self.assertTrue(np.isnan(metrics["log_loss"]))

    def test_audit_flags_same_event_stats(self):
        audit = audit_feature_leakage(
            ["pts_last5", "PTS", "WIN", "REST_DAYS"],
            label_col="WIN",
        )
        self.assertIn("PTS", audit["leaked"])
        self.assertIn("WIN", audit["leaked"])
        self.assertIn("pts_last5", audit["safe"])
        self.assertIn("REST_DAYS", audit["safe"])


class DecisionTreeEvalTests(unittest.TestCase):
    def test_tree_recovers_synthetic_five_parameter_mapping(self):
        frame = make_synthetic_labeled_cases(
            n_samples=360, n_features=5, n_classes=3, n_groups=36, random_state=7
        )
        features = [c for c in frame.columns if c.startswith("param_")]
        result = evaluate_decision_tree_against_labels(
            frame,
            features,
            "label",
            date_col="event_date",
            group_col="group_id",
            cv_splits=3,
            min_train_dates=12,
            class_names=["class_0", "class_1", "class_2"],
        )
        holdout = result["holdout"]
        self.assertIn("confusion_matrix", holdout)
        self.assertEqual(len(holdout["confusion_matrix"]), 3)
        self.assertGreaterEqual(holdout["accuracy"], 0.55)
        self.assertGreaterEqual(holdout["f1"], 0.45)
        self.assertGreater(result["n_test"], 0)
        self.assertIn("classification_report", holdout)

    def test_rejects_leaky_feature_set(self):
        frame = make_synthetic_labeled_cases(n_samples=80, n_features=5)
        with self.assertRaises(LeakageError):
            evaluate_decision_tree_against_labels(
                frame,
                ["param_1", "label"],
                "label",
                group_col="group_id",
            )

    def test_param_search_uses_leak_free_cv(self):
        frame = make_synthetic_labeled_cases(n_samples=300, n_features=5, n_classes=3, n_groups=30)
        features = [c for c in frame.columns if c.startswith("param_")]
        result = evaluate_decision_tree_against_labels(
            frame,
            features,
            "label",
            date_col="event_date",
            param_grid={"max_depth": [2, 4], "min_samples_leaf": [1, 4]},
            cv_splits=3,
            min_train_dates=12,
        )
        self.assertIsNotNone(result["param_search"])
        self.assertIn("model__max_depth", result["param_search"]["best_params"])

    def test_compare_baseline_vs_tree_leaderboard(self):
        frame = make_synthetic_labeled_cases(n_samples=200, n_features=5, n_classes=2, n_groups=20)
        # Binarize labels already 0/1 clipped. compare needs both classes in train.
        features = [c for c in frame.columns if c.startswith("param_")]
        payload = compare_baseline_vs_tree(
            frame, features, "label", date_col="event_date", group_col="group_id"
        )
        names = {row["model_name"] for row in payload["leaderboard"]}
        self.assertIn("logreg", names)
        self.assertIn("decision_tree", names)
        for row in payload["leaderboard"]:
            self.assertIn("precision", row["metrics"])
            self.assertIn("recall", row["metrics"])
            self.assertIn("confusion_matrix", row["metrics"])

    def test_pipeline_is_sklearn_pipeline(self):
        pipe = make_classifier_pipeline(DecisionTreeClassifier(random_state=0), scale=False)
        self.assertIsInstance(pipe, Pipeline)
        self.assertNotIn("scaler", pipe.named_steps)


if __name__ == "__main__":
    unittest.main()
