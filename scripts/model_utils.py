import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit


REGISTRY_DIR = "models/registry"
REGISTRY_INDEX_PATH = os.path.join(REGISTRY_DIR, "index.json")

LEAKAGE_EXACT_COLUMNS = {
    "WIN",
    "WL",
    "PTS",
    "REB",
    "AST",
    "FGM",
    "FGA",
    "FG_PCT",
    "FG3M",
    "FG3A",
    "FG3_PCT",
    "FTM",
    "FTA",
    "FT_PCT",
    "PLUS_MINUS",
    "OREB",
    "DREB",
    "STL",
    "BLK",
    "TOV",
    "PF",
    "MIN",
}
LEAKAGE_PREFIXES = (
    "TEAM_",
    "OPPONENT_",
    "HOME_TEAM_",
    "AWAY_TEAM_",
    "CURRENT_",
    "PREV_GAME_",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_float(value, default=0.0) -> float:
    try:
        if pd.isna(value):
            return float(default)
    except Exception:
        pass
    try:
        return float(value)
    except Exception:
        return float(default)


def time_aware_train_test_split(
    df: pd.DataFrame,
    date_col: str = "GAME_DATE",
    test_size: float = 0.2,
    min_unique_dates: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Chronological holdout. Future dates never appear in train.

    When a date column exists, rows are always sorted by that date before the
    cut — including the low-unique-date fallback. An unsorted row-order cut
    would leak later games of early-sorted teams into train.
    """
    if date_col in df.columns:
        dated = df.copy()
        dated[date_col] = pd.to_datetime(dated[date_col], errors="coerce")
        dated = dated.dropna(subset=[date_col]).sort_values([date_col])
        unique_dates = dated[date_col].drop_duplicates().sort_values().tolist()
        if len(unique_dates) >= min_unique_dates:
            split_idx = max(1, int(len(unique_dates) * (1 - test_size)))
            split_idx = min(split_idx, len(unique_dates) - 1)
            split_date = unique_dates[split_idx]
            train_df = dated[dated[date_col] < split_date]
            test_df = dated[dated[date_col] >= split_date]
            if not train_df.empty and not test_df.empty:
                return train_df, test_df, f"time-based split at {split_date.date()}"
        if not dated.empty and len(dated) >= 2:
            split_idx = max(1, int(len(dated) * (1 - test_size)))
            split_idx = min(split_idx, len(dated) - 1)
            return (
                dated.iloc[:split_idx].copy(),
                dated.iloc[split_idx:].copy(),
                "sorted row-order split (few unique dates)",
            )

    split_idx = max(1, int(len(df) * (1 - test_size)))
    split_idx = min(split_idx, len(df) - 1)
    if split_idx <= 0:
        split_idx = 1
    return (
        df.iloc[:split_idx].copy(),
        df.iloc[split_idx:].copy(),
        "row-order split fallback",
    )


def rolling_time_splits(
    df: pd.DataFrame,
    date_col: str = "GAME_DATE",
    n_splits: int = 4,
    min_train_dates: int = 20,
    embargo_dates: int = 0,
    overlap_test: bool = False,
) -> List[Tuple[np.ndarray, np.ndarray, str]]:
    """Walk-forward folds at the unique-date grain.

    Default (``overlap_test=False``): expanding train window and a
    **non-overlapping** next-slice test window via ``TimeSeriesSplit``.
    The previous behaviour scored *all remaining future dates* in every fold,
    so later-season games were counted four times in the CV average.

    ``embargo_dates`` leaves a gap of that many unique dates between train
    and test so boundary-adjacent observations cannot leak across the cut.
    """
    if date_col not in df.columns:
        return []

    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col]).sort_values(date_col)
    if work.empty:
        return []

    unique_dates = work[date_col].drop_duplicates().sort_values().reset_index(drop=True)
    if len(unique_dates) < max(min_train_dates + n_splits, min_train_dates + 1):
        return []

    if overlap_test:
        split_points = np.linspace(min_train_dates, len(unique_dates) - 1, n_splits + 1, dtype=int)[1:]
        folds = []
        for idx, point in enumerate(split_points, start=1):
            split_date = unique_dates.iloc[int(point)]
            train_mask = work[date_col] < split_date
            test_mask = work[date_col] >= split_date
            if embargo_dates:
                cutoff_pos = int(point)
                embargo_cut = unique_dates.iloc[max(0, cutoff_pos - embargo_dates)]
                resume_at = unique_dates.iloc[min(len(unique_dates) - 1, cutoff_pos + embargo_dates)]
                train_mask = work[date_col] < embargo_cut
                test_mask = work[date_col] >= resume_at
            train_idx = work.index[train_mask].to_numpy()
            test_idx = work.index[test_mask].to_numpy()
            if len(train_idx) == 0 or len(test_idx) == 0:
                continue
            label = f"fold_{idx}_split_{pd.Timestamp(split_date).date()}"
            folds.append((train_idx, test_idx, label))
        return folds

    splitter = TimeSeriesSplit(n_splits=n_splits)
    date_positions = np.arange(len(unique_dates))
    folds = []
    for idx, (train_pos, test_pos) in enumerate(splitter.split(date_positions), start=1):
        if len(train_pos) < min_train_dates:
            continue
        if embargo_dates:
            cutoff = int(train_pos.max())
            train_pos = train_pos[train_pos <= cutoff - embargo_dates]
            test_pos = test_pos[test_pos >= cutoff + 1 + embargo_dates]
        if len(train_pos) == 0 or len(test_pos) == 0:
            continue
        train_dates = set(unique_dates.iloc[list(train_pos)])
        test_dates = set(unique_dates.iloc[list(test_pos)])
        train_idx = work.index[work[date_col].isin(train_dates)].to_numpy()
        test_idx = work.index[work[date_col].isin(test_dates)].to_numpy()
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        start = unique_dates.iloc[int(test_pos.min())]
        end = unique_dates.iloc[int(test_pos.max())]
        label = f"fold_{idx}_{pd.Timestamp(start).date()}_to_{pd.Timestamp(end).date()}"
        folds.append((train_idx, test_idx, label))
    return folds


def classification_metrics(y_true, y_pred, y_score=None) -> Dict[str, Any]:
    """Holdout diagnostics for predicted vs ground-truth labels.

    Always reports accuracy / precision / recall / F1. Probabilistic scores
    (log loss, Brier, ROC-AUC) are filled when ``y_score`` is provided.
    Binary tasks use the positive class; multiclass uses macro averages.
    """
    y_true = pd.Series(y_true).reset_index(drop=True)
    y_pred = pd.Series(y_pred).reset_index(drop=True)
    y_true_num = pd.to_numeric(y_true, errors="coerce")
    y_pred_num = pd.to_numeric(y_pred, errors="coerce")
    if y_true_num.notna().all() and y_pred_num.notna().all():
        y_true = y_true_num
        y_pred = y_pred_num

    n_classes = int(pd.Series(y_true).nunique())
    average = "binary" if n_classes <= 2 else "macro"
    precision_kwargs: Dict[str, Any] = {"average": average, "zero_division": 0}
    if average == "binary":
        observed = sorted(pd.unique(pd.concat([y_true, y_pred], ignore_index=True)))
        if 1 in list(observed):
            precision_kwargs["pos_label"] = 1
        elif len(observed) >= 1:
            precision_kwargs["pos_label"] = observed[-1]

    out: Dict[str, Any] = {
        "accuracy": safe_float(accuracy_score(y_true, y_pred)),
        "precision": safe_float(precision_score(y_true, y_pred, **precision_kwargs)),
        "recall": safe_float(recall_score(y_true, y_pred, **precision_kwargs)),
        "f1": safe_float(f1_score(y_true, y_pred, **precision_kwargs)),
        "n_classes": n_classes,
    }

    label_values = sorted(pd.unique(pd.concat([y_true, y_pred], ignore_index=True)))
    if n_classes <= 2 and len(label_values) <= 2:
        cm = confusion_matrix(y_true, y_pred, labels=label_values if label_values else None)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            out["tn"] = int(tn)
            out["fp"] = int(fp)
            out["fn"] = int(fn)
            out["tp"] = int(tp)

    if y_score is None:
        out["log_loss"] = float("nan")
        out["brier_score"] = float("nan")
        out["roc_auc"] = float("nan")
        return out

    y_score_arr = np.asarray(y_score)
    class_labels = sorted(pd.unique(y_true))
    try:
        if y_score_arr.ndim == 1:
            out["log_loss"] = safe_float(log_loss(y_true, y_score_arr, labels=class_labels))
            if n_classes <= 2:
                out["brier_score"] = safe_float(brier_score_loss(y_true.astype(int), y_score_arr))
            else:
                out["brier_score"] = float("nan")
            out["roc_auc"] = (
                safe_float(roc_auc_score(y_true, y_score_arr))
                if n_classes > 1
                else float("nan")
            )
        else:
            out["log_loss"] = safe_float(log_loss(y_true, y_score_arr, labels=class_labels))
            out["brier_score"] = float("nan")
            out["roc_auc"] = (
                safe_float(roc_auc_score(y_true, y_score_arr, multi_class="ovr", average="macro"))
                if n_classes > 1
                else float("nan")
            )
    except Exception:
        out["log_loss"] = float("nan")
        out["brier_score"] = float("nan")
        out["roc_auc"] = float("nan")
    return out


def select_game_level_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse paired home/away team-rows to one evaluation row per game.

    Team-centric feature tables intentionally store two rows per GAME_ID.
    For holdout/CV metrics we evaluate once per game (home perspective) so
    anti-correlated labels are not double-counted. Training can still use
    both rows. Falls back to the input frame when GAME_ID is unavailable.
    """
    if df is None or getattr(df, "empty", True):
        return df
    if "GAME_ID" not in df.columns:
        return df

    work = df.copy()
    # Guard against duplicate column labels (e.g. HOME selected twice).
    if not work.columns.is_unique:
        work = work.loc[:, ~work.columns.duplicated()].copy()
    work["GAME_ID"] = work["GAME_ID"].astype(str)
    if "HOME" in work.columns:
        home_series = work["HOME"]
        if isinstance(home_series, pd.DataFrame):
            home_series = home_series.iloc[:, 0]
        home_mask = pd.to_numeric(home_series, errors="coerce") == 1
        home = work.loc[home_mask]
        if not home.empty:
            return home.drop_duplicates(subset=["GAME_ID"], keep="first")
    return work.drop_duplicates(subset=["GAME_ID"], keep="first")


def classification_metrics_game_level(
    frame: pd.DataFrame,
    y_pred,
    y_score,
    label_col: str = "WIN",
) -> Dict[str, float]:
    """Score predictions after collapsing to one row per GAME_ID when possible."""
    scored = frame.copy()
    scored["_y_pred"] = np.asarray(y_pred)
    scored["_y_score"] = np.asarray(y_score)
    eval_frame = select_game_level_rows(scored)
    metrics = classification_metrics(
        eval_frame[label_col],
        eval_frame["_y_pred"],
        eval_frame["_y_score"],
    )
    metrics["eval_rows"] = int(len(eval_frame))
    metrics["eval_unit"] = "game" if "GAME_ID" in frame.columns else "row"
    return metrics


def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    mae = safe_float(mean_absolute_error(y_true, y_pred))
    rmse = safe_float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {"mae": mae, "rmse": rmse}


def write_registry_entry(
    model_name: str,
    model_path: str,
    task_type: str,
    dataset_path: str,
    feature_columns: List[str],
    metrics: Dict,
    split_description: str,
    extra: Dict = None,
) -> str:
    os.makedirs(REGISTRY_DIR, exist_ok=True)
    entry = {
        "model_name": model_name,
        "model_path": model_path,
        "task_type": task_type,
        "dataset_path": dataset_path,
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "metrics": metrics,
        "split": split_description,
        "trained_at": utc_now_iso(),
    }
    if extra:
        entry.update(extra)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    entry_path = os.path.join(REGISTRY_DIR, f"{model_name}_{stamp}.json")
    with open(entry_path, "w", encoding="utf-8") as fh:
        json.dump(entry, fh, indent=2)

    index = {"updated_at": utc_now_iso(), "entries": []}
    if os.path.exists(REGISTRY_INDEX_PATH):
        try:
            with open(REGISTRY_INDEX_PATH, "r", encoding="utf-8") as fh:
                index = json.load(fh)
        except Exception:
            index = {"updated_at": utc_now_iso(), "entries": []}

    entries = index.get("entries", [])
    entries = [e for e in entries if e.get("model_name") != model_name]
    entries.insert(0, {"model_name": model_name, "entry_path": entry_path, "updated_at": utc_now_iso()})
    index["entries"] = entries[:50]
    index["updated_at"] = utc_now_iso()

    with open(REGISTRY_INDEX_PATH, "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2)

    return entry_path


def leakage_safe_team_features(df: pd.DataFrame) -> List[str]:
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in LEAKAGE_EXACT_COLUMNS]
    safe_cols = []
    for col in numeric_cols:
        if col in LEAKAGE_EXACT_COLUMNS:
            continue
        if any(col.startswith(prefix) for prefix in LEAKAGE_PREFIXES):
            continue
        safe_cols.append(col)
    return safe_cols


def calibration_table(y_true, y_score, n_bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({
        "y_true": pd.Series(y_true).astype(float),
        "y_score": pd.Series(y_score).astype(float).clip(lower=0.0, upper=1.0),
    }).dropna()
    if frame.empty:
        return pd.DataFrame(columns=["bin", "count", "predicted_mean", "observed_rate", "abs_gap"])

    # rank-based bins are robust when probabilities are concentrated
    frame["bin"] = pd.qcut(frame["y_score"], q=min(n_bins, max(2, frame["y_score"].nunique())), duplicates="drop")
    grouped = frame.groupby("bin", observed=False).agg(
        count=("y_true", "size"),
        predicted_mean=("y_score", "mean"),
        observed_rate=("y_true", "mean"),
    ).reset_index()
    grouped["abs_gap"] = (grouped["predicted_mean"] - grouped["observed_rate"]).abs()
    return grouped


def write_calibration_report(
    model_name: str,
    y_true,
    y_score,
    out_dir: str = "reports",
    n_bins: int = 10,
) -> Dict[str, object]:
    os.makedirs(out_dir, exist_ok=True)
    table = calibration_table(y_true, y_score, n_bins=n_bins)
    csv_path = os.path.join(out_dir, f"calibration_{model_name}.csv")
    table.to_csv(csv_path, index=False)
    if table.empty:
        ece = float("nan")
    else:
        ece = float((table["abs_gap"] * table["count"]).sum() / max(float(table["count"].sum()), 1.0))
    return {"path": csv_path, "ece": ece, "bins": int(len(table))}
