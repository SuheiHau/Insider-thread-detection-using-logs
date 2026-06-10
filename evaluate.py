"""Score the trained model against CERT r4.2 ground-truth labels.

Run AFTER train.py. Reads data/processed/results.parquet and computes:
  - Day-level: Precision / Recall / F1 across a threshold sweep, ROC-AUC, PR-AUC
  - User-level: did we flag each malicious user at all? (the operator's question)
  - Top-N: Precision@K / Recall@K for fixed alert budgets (50, 100, ..., 2500)
  - Full ROC + PR curves written to reports/ as CSV for plotting

Labels live under data/r4.2/answers/. If missing, prints clear download steps
and exits 0 so CI stays green until labels are provided.
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from src.config import settings
from src.evaluation.labels import (
    ANSWERS_DIR,
    attach_labels,
    labels_available,
    load_malicious_user_days,
)
from src.evaluation.metrics import (
    average_precision,
    best_threshold,
    per_user_evaluation,
    pr_curve_df,
    roc_auc,
    roc_curve_df,
    threshold_sweep,
    top_n_metrics,
)


def _missing_labels_help() -> None:
    print()
    print("[!] No ground-truth labels found.")
    print(f"    Expected location: {ANSWERS_DIR}")
    print()
    print("    The CERT r4.2 ground-truth ships separately from the raw logs.")
    print("    Download steps:")
    print("      1. Open https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247")
    print("      2. Download 'answers.tar.bz2' (small, < 1 MB)")
    print("      3. Extract it so the folder structure looks like:")
    print("           data/r4.2/answers/r4.2-1/<malicious-user>.csv")
    print("           data/r4.2/answers/r4.2-2/<malicious-user>.csv")
    print("           data/r4.2/answers/r4.2-3/<malicious-user>.csv")
    print("      4. Re-run: python evaluate.py")
    print()
    print("    Evaluation skipped — exiting cleanly.")


def main() -> int:
    print("=" * 70)
    print("INSIDER THREAT DETECTION — EVALUATION")
    print("=" * 70)

    results_path = settings.PROCESSED_DIR / "results.parquet"
    if not results_path.exists():
        print(f"[ERROR] {results_path} not found. Run train.py first.")
        return 1
    results = pd.read_parquet(results_path)
    print(f"  Loaded {len(results):,} scored user-days for "
          f"{results['user'].nunique()} users")

    if not labels_available():
        _missing_labels_help()
        return 0

    print(f"\n  Loading labels from {ANSWERS_DIR}...")
    labels = load_malicious_user_days()
    print(f"  Found {len(labels):,} malicious user-days across "
          f"{labels['user'].nunique()} users, "
          f"{labels['scenario'].nunique()} scenarios")

    merged = attach_labels(results, labels)
    y_true = merged["is_malicious"].to_numpy()
    score = merged["risk_score"].to_numpy()

    # --- day-level metrics ----------------------------------------------- #
    auc = roc_auc(y_true, score)
    ap = average_precision(y_true, score)
    sweep = threshold_sweep(y_true, score)
    best_recall = best_threshold(sweep, optimize="recall")
    best_f1 = best_threshold(sweep, optimize="f1")
    topn = top_n_metrics(y_true, score)
    roc_df = roc_curve_df(y_true, score)
    pr_df = pr_curve_df(y_true, score)

    # --- user-level rollup at best-f1 threshold ------------------------- #
    user_eval = per_user_evaluation(merged, threshold=best_f1["threshold"])

    # --- print ----------------------------------------------------------- #
    print("\n" + "=" * 70)
    print("DAY-LEVEL METRICS")
    print("=" * 70)
    print(f"  ROC-AUC:           {auc:.4f}" if auc is not None
          else "  ROC-AUC:           n/a (one class only)")
    print(f"  PR-AUC (avg prec): {ap:.4f}" if ap is not None
          else "  PR-AUC:            n/a")
    print(f"  Positives:         {int(y_true.sum()):,} / {len(y_true):,} "
          f"({y_true.mean() * 100:.4f}%)")
    print("\n  Threshold sweep:")
    print(sweep.to_string(index=False))
    print("\n  Best by recall: "
          f"t={best_recall['threshold']:.0f}  "
          f"r={best_recall['recall']:.3f} "
          f"p={best_recall['precision']:.3f} "
          f"f1={best_recall['f1']:.3f}  "
          f"alerts={best_recall['tp'] + best_recall['fp']:,}")
    print("  Best by F1:     "
          f"t={best_f1['threshold']:.0f}  "
          f"r={best_f1['recall']:.3f} "
          f"p={best_f1['precision']:.3f} "
          f"f1={best_f1['f1']:.3f}  "
          f"alerts={best_f1['tp'] + best_f1['fp']:,}")

    print("\n" + "=" * 70)
    print("TOP-N ALERTS (operator view: fixed alert budget)")
    print("=" * 70)
    print(topn.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n" + "=" * 70)
    print(f"USER-LEVEL EVALUATION (at threshold {user_eval['threshold']:.0f})")
    print("=" * 70)
    print(f"  Users malicious:   {user_eval['users_malicious']:>6,}")
    print(f"  Users flagged:     {user_eval['users_flagged']:>6,}")
    print(f"  TP (caught):       {user_eval['users_caught_tp']:>6,}")
    print(f"  FN (missed):       {user_eval['users_missed_fn']:>6,}")
    print(f"  FP (false alarm):  {user_eval['users_false_alarm_fp']:>6,}")
    print(f"  User precision:    {user_eval['user_precision']:>6.3f}")
    print(f"  User recall:       {user_eval['user_recall']:>6.3f}  "
          "<-- primary number we optimize")
    print(f"  User F1:           {user_eval['user_f1']:>6.3f}")

    # --- write artefacts ------------------------------------------------- #
    rep = settings.REPORTS_DIR
    sweep.to_csv(rep / "evaluation_sweep.csv", index=False)
    topn.to_csv(rep / "evaluation_topn.csv", index=False)
    roc_df.to_csv(rep / "roc_curve.csv", index=False)
    pr_df.to_csv(rep / "pr_curve.csv", index=False)
    merged.to_parquet(settings.PROCESSED_DIR / "results_labeled.parquet",
                      index=False)
    full = {
        "roc_auc": auc,
        "pr_auc": ap,
        "positives": int(y_true.sum()),
        "total": int(len(y_true)),
        "best_recall": best_recall,
        "best_f1": best_f1,
        "user_eval_at_best_f1": user_eval,
    }
    (rep / "evaluation_summary.json").write_text(
        json.dumps(full, indent=2, default=str)
    )
    print(f"\n  Reports written to {rep}/")
    print("    evaluation_sweep.csv     - per-threshold metrics")
    print("    evaluation_topn.csv      - precision/recall at K alerts")
    print("    roc_curve.csv            - full ROC curve data for plotting")
    print("    pr_curve.csv             - full PR curve data for plotting")
    print("    evaluation_summary.json  - everything above as one JSON")
    return 0


if __name__ == "__main__":
    sys.exit(main())
