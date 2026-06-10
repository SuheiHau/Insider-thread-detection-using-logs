"""Detection-quality metrics. Recall is the primary number we care about."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def threshold_metrics(
    y_true: np.ndarray, score: np.ndarray, threshold: float
) -> dict[str, float]:
    """Precision / Recall / F1 / confusion-matrix counts at one threshold."""
    y_pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "alert_rate": float(y_pred.mean()),
    }


def threshold_sweep(
    y_true: np.ndarray,
    score: np.ndarray,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Compute metrics across a default set of thresholds suited to 0-100 risk."""
    if thresholds is None:
        thresholds = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    return pd.DataFrame(
        [threshold_metrics(y_true, score, t) for t in thresholds]
    )


def best_threshold(sweep_df: pd.DataFrame, optimize: str = "recall") -> dict:
    """Pick the threshold that maximises the requested metric (tie-break on F1)."""
    if sweep_df.empty:
        return {}
    sorted_df = sweep_df.sort_values([optimize, "f1"], ascending=False)
    return sorted_df.iloc[0].to_dict()


def roc_auc(y_true: np.ndarray, score: np.ndarray) -> float | None:
    """Return ROC-AUC if both classes are present; None otherwise."""
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, score))


def roc_curve_df(y_true: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    """Full ROC curve as a DataFrame[fpr, tpr, threshold] for plotting."""
    if len(np.unique(y_true)) < 2:
        return pd.DataFrame(columns=["fpr", "tpr", "threshold"])
    fpr, tpr, thr = roc_curve(y_true, score)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thr})


def pr_curve_df(y_true: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    """Full precision-recall curve as a DataFrame[recall, precision, threshold]."""
    if len(np.unique(y_true)) < 2:
        return pd.DataFrame(columns=["recall", "precision", "threshold"])
    p, r, thr = precision_recall_curve(y_true, score)
    # precision_recall_curve returns one extra precision/recall (corresponding
    # to the no-threshold baseline); pad thresholds with +inf so columns align.
    thr_full = np.concatenate([thr, [np.inf]])
    return pd.DataFrame({"recall": r, "precision": p, "threshold": thr_full})


def average_precision(y_true: np.ndarray, score: np.ndarray) -> float | None:
    """PR-AUC (more informative than ROC-AUC on heavily imbalanced data)."""
    if len(np.unique(y_true)) < 2:
        return None
    return float(average_precision_score(y_true, score))


def top_n_metrics(
    y_true: np.ndarray, score: np.ndarray, ks: list[int] | None = None
) -> pd.DataFrame:
    """Precision@K and Recall@K for fixed alert budgets — what an SOC actually cares about."""
    if ks is None:
        ks = [50, 100, 250, 500, 1000, 2500]
    n_pos = int(y_true.sum())
    order = np.argsort(-score)
    rows = []
    for k in ks:
        if k > len(score):
            continue
        top = order[:k]
        tp = int(y_true[top].sum())
        rows.append({
            "k": k,
            "precision_at_k": tp / k if k else 0.0,
            "recall_at_k": tp / n_pos if n_pos else 0.0,
            "tp": tp,
            "fp": k - tp,
        })
    return pd.DataFrame(rows)


def per_user_evaluation(
    merged: pd.DataFrame, threshold: float
) -> dict[str, float]:
    """Roll up day-level scores to user-level: did we flag the user at all?

    A user is 'caught' if any of their day-level risk scores >= threshold.
    A user is 'malicious' if they appear in the labels at least once.
    """
    flagged = merged["risk_score"] >= threshold
    user_flagged = merged.groupby("user")[flagged.name].any() if hasattr(flagged, "name") and flagged.name else None
    # Robust: compute via groupby on a tagged column
    work = merged.assign(_flag=flagged.astype(int), _mal=merged["is_malicious"])
    per_user = work.groupby("user").agg(
        flagged=("_flag", "max"),
        malicious=("_mal", "max"),
    )
    y_true = per_user["malicious"].to_numpy()
    y_pred = per_user["flagged"].to_numpy()
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "user_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "user_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "user_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "users_total": int(len(per_user)),
        "users_malicious": int(per_user["malicious"].sum()),
        "users_flagged": int(per_user["flagged"].sum()),
        "users_caught_tp": int(tp),
        "users_missed_fn": int(fn),
        "users_false_alarm_fp": int(fp),
    }
