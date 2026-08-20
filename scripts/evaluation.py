"""Leak-free evaluation pipelines for classification models.

This module is the reusable validation layer for the NBA trainers and for any
multi-parameter decision tree scored against ground-truth class labels.

Design rules
------------
1. Chronological or group-aware splits only. A silent random shuffle of
   time-ordered records is treated as leakage and is refused.
2. Imputers, scalers, and encoders live inside an sklearn ``Pipeline`` so they
   are fit on the training fold alone.
3. Walk-forward folds use expanding train windows and **non-overlapping**
   test windows, with an optional embargo gap between train and test.
4. Reported metrics include accuracy plus the diagnostic set needed to compare
   predicted classes to held-out labels: precision, recall, F1, and a confusion
   matrix.

The decision-tree helper is intentionally domain-agnostic: pass five diagnostic
parameters and a clinician/outcome label column, or pass NBA form features and
``WIN``. The split, fit, and scoring path is the same.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:  # pragma: no cover - optional runtime dep
    HAS_XGB = False

from scripts.model_utils import (
    LEAKAGE_EXACT_COLUMNS,
    LEAKAGE_PREFIXES,
    classification_metrics,
    leakage_safe_team_features,
    time_aware_train_test_split,
)


EstimatorLike = Union[BaseEstimator, Pipeline]
SplitTriple = Tuple[pd.DataFrame, pd.DataFrame, str]


class LeakageError(ValueError):
    """Raised when a split or feature set would leak evaluation information."""


def diagnostic_classification_metrics(
    y_true,
    y_pred,
    y_score=None,
    *,
    labels: Optional[Sequence] = None,
    target_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Accuracy, precision, recall, F1, and a confusion matrix.

    Binary tasks use the positive class (label ``1`` when present). Multiclass
    tasks use macro-averaged precision/recall/F1 so each ground-truth class
    contributes equally — the right default when comparing predicted
    prescriptions / outcome classes against clinician-assigned labels.
    """
    y_true_s = pd.Series(y_true).reset_index(drop=True)
    y_pred_s = pd.Series(y_pred).reset_index(drop=True)
    metrics = classification_metrics(y_true_s, y_pred_s, y_score)

    if labels is None:
        labels = sorted(pd.unique(pd.concat([y_true_s, y_pred_s], ignore_index=True)))
    cm = confusion_matrix(y_true_s, y_pred_s, labels=labels)
    metrics["labels"] = [ _jsonable(v) for v in labels ]
    metrics["confusion_matrix"] = cm.astype(int).tolist()
    metrics["classification_report"] = classification_report(
        y_true_s,
        y_pred_s,
        labels=labels,
        target_names=list(target_names) if target_names is not None else None,
        zero_division=0,
        output_dict=True,
    )
    return metrics


def _jsonable(value):
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def shifted_rolling_mean(series: pd.Series, window: int, min_periods: int = 1) -> pd.Series:
    """Rolling mean that uses **prior** rows only (``shift(1)`` then roll).

    Computing a rolling statistic on the full frame *before* a time split is
    safe **only** when the current row is excluded this way. Including the
    current row (or future rows) leaks the label's generating process into X.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.shift(1).rolling(window=window, min_periods=min_periods).mean()


def assert_no_temporal_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    date_col: str,
) -> None:
    """Refuse a split where any train timestamp is on or after the first test timestamp."""
    if date_col not in train_df.columns or date_col not in test_df.columns:
        raise LeakageError(f"Missing date column {date_col!r} for temporal leakage check.")
    train_dates = pd.to_datetime(train_df[date_col], errors="coerce").dropna()
    test_dates = pd.to_datetime(test_df[date_col], errors="coerce").dropna()
    if train_dates.empty or test_dates.empty:
        raise LeakageError("Train or test split has no valid dates.")
    if train_dates.max() >= test_dates.min():
        raise LeakageError(
            "Temporal leakage: a training date is on or after the first test date "
            f"({train_dates.max()} >= {test_dates.min()})."
        )


def assert_no_group_overlap(
    train_groups: Iterable,
    test_groups: Iterable,
    *,
    group_name: str = "group",
) -> None:
    """Refuse a split that places the same entity in both train and test."""
    overlap = set(pd.Series(list(train_groups)).dropna()) & set(pd.Series(list(test_groups)).dropna())
    if overlap:
        sample = list(overlap)[:8]
        raise LeakageError(
            f"{group_name} leakage: {len(overlap)} ids appear in both train and test "
            f"(sample={sample}). Keep entire groups on one side of the split."
        )


def leak_free_train_test_split(
    df: pd.DataFrame,
    *,
    date_col: Optional[str] = None,
    group_col: Optional[str] = None,
    label_col: Optional[str] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    min_unique_dates: int = 10,
) -> SplitTriple:
    """Hold out unseen cases without shuffling time or splitting groups.

    Priority:
    1. ``date_col`` — chronological split (future never trains the past).
    2. ``group_col`` — whole groups (patient / game / device serial) stay together.
    3. Otherwise raise. A stratified random row split is **not** offered; that
       is the usual accidental-leakage path for longitudinal records.
    """
    if df is None or df.empty:
        raise ValueError("Cannot split an empty frame.")

    if date_col and date_col in df.columns:
        train_df, test_df, desc = time_aware_train_test_split(
            df,
            date_col=date_col,
            test_size=test_size,
            min_unique_dates=min_unique_dates,
        )
        if train_df.empty or test_df.empty:
            raise LeakageError("Time-aware split produced an empty fold.")
        assert_no_temporal_leakage(train_df, test_df, date_col)
        if group_col and group_col in df.columns:
            # Time split can still leak if the same group spans the cut. Drop
            # overlapping groups from *test* so train stays the historical set.
            train_df, test_df = _drop_group_overlap(train_df, test_df, group_col)
            desc = f"{desc}; dropped overlapping {group_col} from test"
        return train_df, test_df, desc

    if group_col and group_col in df.columns:
        return group_aware_train_test_split(
            df,
            group_col=group_col,
            test_size=test_size,
            stratify_col=label_col,
            random_state=random_state,
        )

    raise LeakageError(
        "Refusing a random row split. Pass date_col (longitudinal / time-series) "
        "or group_col (patient, game, device) so held-out cases are truly unseen."
    )


def _drop_group_overlap(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_col: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_ids = set(train_df[group_col].dropna())
    cleaned_test = test_df[~test_df[group_col].isin(train_ids)].copy()
    if cleaned_test.empty:
        raise LeakageError(
            f"Every test {group_col} already appeared in train; cannot form a "
            "group-disjoint holdout from this time cut. Use a later split date "
            "or split on groups directly."
        )
    return train_df, cleaned_test


def group_aware_train_test_split(
    df: pd.DataFrame,
    group_col: str,
    *,
    test_size: float = 0.2,
    stratify_col: Optional[str] = None,
    random_state: int = 42,
) -> SplitTriple:
    """Put each group entirely in train or entirely in test.

    This is the medical-records analogue of not letting the same patient
    contribute encounters to both sides of the split.
    """
    if group_col not in df.columns:
        raise LeakageError(f"Missing group column {group_col!r}.")
    work = df.copy()
    groups = work[group_col]
    if groups.nunique(dropna=True) < 2:
        raise LeakageError("Need at least two groups to form a group-aware split.")

    y = None
    if stratify_col and stratify_col in work.columns:
        # GroupShuffleSplit does not stratify; we approximate by preferring a
        # split whose label mix is defined, then verify no overlap.
        y = work[stratify_col]

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    X_placeholder = np.zeros((len(work), 1))
    train_idx, test_idx = next(splitter.split(X_placeholder, y, groups))
    train_df = work.iloc[train_idx].copy()
    test_df = work.iloc[test_idx].copy()
    assert_no_group_overlap(train_df[group_col], test_df[group_col], group_name=group_col)
    desc = f"group-aware split on {group_col} (test_size={test_size})"
    return train_df, test_df, desc


def purged_walk_forward_splits(
    df: pd.DataFrame,
    date_col: str,
    *,
    n_splits: int = 4,
    min_train_dates: int = 20,
    embargo_dates: int = 0,
) -> List[Tuple[np.ndarray, np.ndarray, str]]:
    """Expanding-window CV with non-overlapping test slices and an optional gap.

    Unlike a "train on the past, test on *all remaining future*" loop, each
    fold's test window is the next chronological slice only. ``embargo_dates``
    drops that many unique dates at the train/test boundary so adjacent
    observations cannot leak across the cut.
    """
    if date_col not in df.columns:
        return []
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col]).sort_values(date_col)
    if work.empty:
        return []

    unique_dates = work[date_col].drop_duplicates().sort_values().reset_index(drop=True)
    if len(unique_dates) < max(min_train_dates + n_splits, n_splits + 1):
        return []

    splitter = TimeSeriesSplit(n_splits=n_splits)
    date_positions = np.arange(len(unique_dates))
    folds: List[Tuple[np.ndarray, np.ndarray, str]] = []
    for fold_i, (train_pos, test_pos) in enumerate(splitter.split(date_positions), start=1):
        if len(train_pos) < min_train_dates:
            continue
        if embargo_dates:
            cutoff = int(train_pos.max())
            train_pos = train_pos[train_pos <= cutoff - embargo_dates]
            test_pos = test_pos[test_pos >= cutoff + 1 + embargo_dates]
        if len(train_pos) == 0 or len(test_pos) == 0:
            continue
        train_dates = set(unique_dates.iloc[train_pos])
        test_dates = set(unique_dates.iloc[test_pos])
        train_idx = work.index[work[date_col].isin(train_dates)].to_numpy()
        test_idx = work.index[work[date_col].isin(test_dates)].to_numpy()
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        start = unique_dates.iloc[int(test_pos.min())]
        end = unique_dates.iloc[int(test_pos.max())]
        label = f"fold_{fold_i}_{pd.Timestamp(start).date()}_to_{pd.Timestamp(end).date()}"
        folds.append((train_idx, test_idx, label))
    return folds


def audit_feature_leakage(
    columns: Sequence[str],
    *,
    label_col: str,
    extra_forbidden: Optional[Iterable[str]] = None,
    extra_prefixes: Optional[Iterable[str]] = None,
) -> Dict[str, List[str]]:
    """Flag columns that must not be used as predictors.

    Same-event outcomes (box-score stats, the label itself, post-treatment
    measurements) belong in ``y``, never in ``X``.
    """
    forbidden = set(LEAKAGE_EXACT_COLUMNS)
    forbidden.add(label_col)
    if extra_forbidden:
        forbidden.update(extra_forbidden)
    prefixes = tuple(LEAKAGE_PREFIXES) + tuple(extra_prefixes or ())

    leaked = []
    safe = []
    for col in columns:
        if col == label_col or col in forbidden:
            leaked.append(col)
            continue
        if any(col.startswith(prefix) for prefix in prefixes):
            leaked.append(col)
            continue
        safe.append(col)
    return {"safe": safe, "leaked": leaked}


def make_classifier_pipeline(
    estimator: BaseEstimator,
    *,
    scale: bool,
    impute: bool = True,
) -> Pipeline:
    """Train-only preprocessing + estimator.

    Trees do not need scaling. Linear models do. Either way the transformer
    is fitted inside ``pipeline.fit(X_train, y_train)``, never on the full
    frame before the split.
    """
    steps: List[Tuple[str, Any]] = []
    if impute:
        steps.append(("imputer", SimpleImputer(strategy="median")))
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def _predict_score(estimator: EstimatorLike, X: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    y_pred = np.asarray(estimator.predict(X))
    y_score = None
    if hasattr(estimator, "predict_proba"):
        proba = np.asarray(estimator.predict_proba(X))
        if proba.ndim == 2 and proba.shape[1] == 2:
            y_score = proba[:, 1]
        else:
            y_score = proba
    return y_pred, y_score


def fit_evaluate_classifier(
    estimator: EstimatorLike,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: Sequence[str],
    label_col: str,
    *,
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Fit on train only, then score predicted labels vs held-out ground truth."""
    missing = [c for c in list(feature_columns) + [label_col] if c not in train_df.columns or c not in test_df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    X_train = train_df.loc[:, list(feature_columns)]
    y_train = train_df[label_col]
    X_test = test_df.loc[:, list(feature_columns)]
    y_test = test_df[label_col]

    model = clone(estimator)
    model.fit(X_train, y_train)
    y_pred, y_score = _predict_score(model, X_test)
    metrics = diagnostic_classification_metrics(
        y_test,
        y_pred,
        y_score,
        target_names=class_names,
    )
    return {
        "model": model,
        "metrics": metrics,
        "y_true": np.asarray(y_test),
        "y_pred": y_pred,
        "y_score": y_score,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "feature_columns": list(feature_columns),
        "label_col": label_col,
    }


def evaluate_decision_tree_against_labels(
    frame: pd.DataFrame,
    feature_columns: Sequence[str],
    label_col: str,
    *,
    date_col: Optional[str] = None,
    group_col: Optional[str] = None,
    test_size: float = 0.2,
    param_grid: Optional[Mapping[str, Sequence]] = None,
    cv_splits: int = 4,
    min_train_dates: int = 20,
    embargo_dates: int = 0,
    class_names: Optional[Sequence[str]] = None,
    tree_kwargs: Optional[Mapping[str, Any]] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Leak-free DecisionTree evaluation against ground-truth class labels.

    Parameters
    ----------
    frame:
        One row per labeled case.
    feature_columns:
        Diagnostic parameters used as X (for example five clinical scores, or
        NBA rolling-form features). Same-event outcomes must not appear here.
    label_col:
        Ground-truth class — clinician-assigned prescription, device-output
        bin, or ``WIN``.
    date_col / group_col:
        How to hold out unseen cases. Prefer a date for longitudinal data;
        prefer a group id so the same patient/device never sits in both folds.
    param_grid:
        Optional ``GridSearchCV`` space on the tree. Cross-validation uses
        purged walk-forward splits when ``date_col`` is set, otherwise a
        group-aware split iterator. Default KFold is never used.
    """
    audit = audit_feature_leakage(feature_columns, label_col=label_col)
    if audit["leaked"]:
        raise LeakageError(
            "Feature set includes same-event / label columns: "
            f"{audit['leaked']}. Remove them before fitting."
        )
    if not feature_columns:
        raise ValueError("feature_columns must be non-empty.")

    train_df, test_df, split_desc = leak_free_train_test_split(
        frame,
        date_col=date_col,
        group_col=group_col,
        label_col=label_col,
        test_size=test_size,
        random_state=random_state,
    )

    tree_params = dict(tree_kwargs or {})
    tree_params.setdefault("random_state", random_state)
    tree = DecisionTreeClassifier(**tree_params)
    pipeline = make_classifier_pipeline(tree, scale=False, impute=True)

    search_report = None
    estimator: EstimatorLike = pipeline
    if param_grid:
        cv_iter = _cv_iterator_for_search(
            train_df,
            date_col=date_col,
            group_col=group_col,
            n_splits=cv_splits,
            min_train_dates=min_train_dates,
            embargo_dates=embargo_dates,
        )
        grid = { _prefix_model_keys(k): v for k, v in param_grid.items() }
        search = GridSearchCV(
            pipeline,
            param_grid=grid,
            cv=cv_iter,
            scoring="f1_macro",
            n_jobs=1,
            refit=True,
        )
        search.fit(train_df.loc[:, list(feature_columns)], train_df[label_col])
        estimator = search.best_estimator_
        search_report = {
            "best_params": search.best_params_,
            "best_cv_score": float(search.best_score_),
            "n_candidates": int(len(search.cv_results_.get("params", []))),
        }

    holdout = fit_evaluate_classifier(
        estimator,
        train_df,
        test_df,
        feature_columns,
        label_col,
        class_names=class_names,
    )

    cv_metrics: List[Dict[str, Any]] = []
    if date_col and date_col in frame.columns:
        folds = purged_walk_forward_splits(
            frame,
            date_col,
            n_splits=cv_splits,
            min_train_dates=min_train_dates,
            embargo_dates=embargo_dates,
        )
        for train_idx, test_idx, fold_label in folds:
            fold_est = clone(pipeline)
            fold_result = fit_evaluate_classifier(
                fold_est,
                frame.loc[train_idx],
                frame.loc[test_idx],
                feature_columns,
                label_col,
                class_names=class_names,
            )
            fold_metrics = dict(fold_result["metrics"])
            fold_metrics["fold"] = fold_label
            cv_metrics.append(fold_metrics)

    return {
        "split": split_desc,
        "holdout": holdout["metrics"],
        "model": holdout["model"],
        "y_true": holdout["y_true"],
        "y_pred": holdout["y_pred"],
        "n_train": holdout["n_train"],
        "n_test": holdout["n_test"],
        "feature_columns": list(feature_columns),
        "label_col": label_col,
        "param_search": search_report,
        "walk_forward": cv_metrics,
        "leakage_audit": audit,
    }


def compare_baseline_vs_tree(
    frame: pd.DataFrame,
    feature_columns: Sequence[str],
    label_col: str,
    *,
    date_col: Optional[str] = None,
    group_col: Optional[str] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Fit logistic regression (scaled) and a decision tree on the same split.

    Mirrors the repo's baseline-vs-tree training flow, but with shared
    leak-free splitting and a full diagnostic metric set.
    """
    train_df, test_df, split_desc = leak_free_train_test_split(
        frame,
        date_col=date_col,
        group_col=group_col,
        label_col=label_col,
        test_size=test_size,
        random_state=random_state,
    )
    candidates = {
        "logreg": make_classifier_pipeline(
            LogisticRegression(max_iter=5000, solver="lbfgs", random_state=random_state),
            scale=True,
        ),
        "decision_tree": make_classifier_pipeline(
            DecisionTreeClassifier(random_state=random_state),
            scale=False,
        ),
    }
    if HAS_XGB:
        n_classes = pd.Series(train_df[label_col]).nunique()
        xgb_kwargs: Dict[str, Any] = {
            "eval_metric": "mlogloss" if n_classes > 2 else "logloss",
            "random_state": random_state,
            "n_jobs": 1,
        }
        candidates["xgboost"] = make_classifier_pipeline(
            XGBClassifier(**xgb_kwargs),
            scale=False,
        )

    leaderboard = []
    fitted = {}
    for name, pipe in candidates.items():
        result = fit_evaluate_classifier(
            pipe,
            train_df,
            test_df,
            feature_columns,
            label_col,
            class_names=class_names,
        )
        fitted[name] = result["model"]
        leaderboard.append({"model_name": name, "metrics": result["metrics"]})

    return {
        "split": split_desc,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "feature_columns": list(feature_columns),
        "leaderboard": leaderboard,
        "models": fitted,
    }


def make_synthetic_labeled_cases(
    *,
    n_samples: int = 400,
    n_features: int = 5,
    n_classes: int = 3,
    n_groups: int = 40,
    random_state: int = 42,
) -> pd.DataFrame:
    """Toy dataset: N diagnostic parameters → a ground-truth class label.

    Used by unit tests and as a stand-in when NBA artifacts are not present.
    The generating process is a shallow tree over the first features so a
    ``DecisionTreeClassifier`` can recover the mapping on a held-out group.
    """
    rng = np.random.default_rng(random_state)
    X = rng.normal(size=(n_samples, n_features))
    # Piecewise rule over the first three parameters → class in 0..n_classes-1
    score = (X[:, 0] > 0).astype(int) + (X[:, 1] > 0.25).astype(int)
    if n_features >= 3:
        score = score + (X[:, 2] > -0.1).astype(int)
    y = np.clip(score, 0, n_classes - 1)
    start = pd.Timestamp("2024-01-01")
    dates = pd.to_datetime(start) + pd.to_timedelta(
        np.sort(rng.integers(0, 180, size=n_samples)), unit="D"
    )
    frame = pd.DataFrame(X, columns=[f"param_{i+1}" for i in range(n_features)])
    frame["label"] = y
    frame["event_date"] = dates
    # Groups occupy contiguous time blocks so a chronological cut is also
    # group-disjoint except possibly one boundary group.
    frame = frame.sort_values("event_date").reset_index(drop=True)
    group_size = max(1, int(np.ceil(n_samples / max(n_groups, 1))))
    frame["group_id"] = (np.arange(n_samples) // group_size).astype(int)
    return frame


def nba_tree_feature_columns(df: pd.DataFrame) -> List[str]:
    """Numeric predictors with same-game box-score / label columns removed."""
    return leakage_safe_team_features(df)


def _prefix_model_keys(key: str) -> str:
    if key.startswith("model__") or key.startswith("imputer__") or key.startswith("scaler__"):
        return key
    return f"model__{key}"


def _cv_iterator_for_search(
    train_df: pd.DataFrame,
    *,
    date_col: Optional[str],
    group_col: Optional[str],
    n_splits: int,
    min_train_dates: int,
    embargo_dates: int,
):
    """Yield (train_iloc, test_iloc) aligned to a *reset* training frame."""
    work = train_df.reset_index(drop=True)
    if date_col and date_col in work.columns:
        folds = purged_walk_forward_splits(
            work,
            date_col,
            n_splits=n_splits,
            min_train_dates=min(min_train_dates, max(5, len(work) // (n_splits + 2))),
            embargo_dates=embargo_dates,
        )
        if folds:
            return [(tr, te) for tr, te, _ in folds]

    if group_col and group_col in work.columns:
        from sklearn.model_selection import GroupKFold

        n_groups = work[group_col].nunique()
        splits = min(n_splits, max(2, n_groups))
        gkf = GroupKFold(n_splits=splits)
        X_placeholder = np.zeros((len(work), 1))
        return list(gkf.split(X_placeholder, work.iloc[:, 0], work[group_col]))

    raise LeakageError(
        "Cannot run GridSearchCV without a time-aware or group-aware CV iterator."
    )


def format_confusion_matrix(metrics: Mapping[str, Any]) -> str:
    """Pretty-print a confusion matrix from ``diagnostic_classification_metrics``."""
    labels = metrics.get("labels") or []
    cm = metrics.get("confusion_matrix")
    if not cm:
        return "confusion matrix unavailable"
    header = "pred→  " + "  ".join(f"{lbl:>8}" for lbl in labels)
    rows = [header, "true↓"]
    for label, row in zip(labels, cm):
        cells = "  ".join(f"{int(v):>8}" for v in row)
        rows.append(f"{label:>8}  {cells}")
    return "\n".join(rows)
