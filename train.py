"""End-to-end training entry point: build profiles -> train -> score -> save."""
from __future__ import annotations

import joblib
import pandas as pd

from src.config import settings
from src.detection.model import InsiderThreatDetector
from src.evaluation.labels import load_malicious_users
from src.feature_engineering.builder import build_daily_profiles
from src.scoring.scorer import RiskScorer
from src.sequences.detector import detect_all as detect_sequences


def main() -> None:
    print("=" * 70)
    print("INSIDER THREAT DETECTION — TRAINING PIPELINE")
    print("=" * 70)

    print("\n[1/6] Building daily behavioral profiles...")
    build_daily_profiles()

    profiles = pd.read_parquet(settings.PROCESSED_DIR / "daily_profiles.parquet")
    print(
        f"  Loaded {len(profiles):,} user-days for "
        f"{profiles['user'].nunique()} users"
    )

    print("\n[2/6] Training Isolation Forest...")
    # PROJECT.md design principle #1: train on normal users only.
    # If labels are present, exclude r4.2-labeled malicious users from the fit.
    malicious_users = load_malicious_users("r4.2")
    if malicious_users:
        normal_mask = ~profiles["user"].isin(malicious_users)
        normal_profiles = profiles[normal_mask]
        excluded_users = profiles["user"].isin(malicious_users).any()
        n_excluded = int(profiles["user"].isin(malicious_users).sum())
        print(
            f"  Excluding {len(malicious_users)} labeled malicious users "
            f"({n_excluded:,} user-days) from training set."
        )
    else:
        normal_profiles = profiles
        print("  No labels found — falling back to unsupervised fit on all data.")

    detector = InsiderThreatDetector(contamination=settings.CONTAMINATION)
    detector.train(normal_profiles)

    print("\n[3/6] Scoring anomalies (all users, including malicious)...")
    components = detector.score_components(profiles)
    anomaly_scores = components["ensemble"]
    if_scores = components["iforest"]
    lof_scores = components["lof"]

    joblib.dump(detector.iforest, settings.MODELS_DIR / "isolation_forest.joblib")
    joblib.dump(detector.lof, settings.MODELS_DIR / "lof.joblib")
    joblib.dump(detector.scaler, settings.MODELS_DIR / "scaler.joblib")
    joblib.dump(detector.feature_names, settings.MODELS_DIR / "feature_names.joblib")
    print(f"  Model saved to {settings.MODELS_DIR}")

    print("\n[3.5/6] Detecting suspicious action sequences...")
    sequences = detect_sequences()
    seq_path = settings.PROCESSED_DIR / "sequences.parquet"
    sequences.to_parquet(seq_path, index=False)
    print(f"  Found {len(sequences):,} sequence matches across "
          f"{sequences['user'].nunique() if len(sequences) else 0} users; "
          f"saved to {seq_path}")

    # Each distinct pattern contributes its severity once per (user, day),
    # regardless of how many times it fires — prevents the broad off-hours-USB
    # pattern from drowning out the more specific high-fidelity patterns.
    # Final cap to 25 applied in the scorer.
    if len(sequences):
        deduped = sequences.drop_duplicates(["user", "day", "pattern"])
        seq_severity = (
            deduped.groupby(["user", "day"])["severity_boost"]
            .sum()
            .reset_index(name="sequence_severity")
        )
        seq_severity["day"] = pd.to_datetime(seq_severity["day"])
        profiles["day"] = pd.to_datetime(profiles["day"])
        profiles = profiles.merge(seq_severity, on=["user", "day"], how="left")
        profiles["sequence_severity"] = profiles["sequence_severity"].fillna(0)
    else:
        profiles["sequence_severity"] = 0

    print("\n[4/6] Computing risk scores...")
    scorer = RiskScorer()
    risk_scores = scorer.score(profiles, anomaly_scores)
    threat_levels = scorer.threat_level(risk_scores)

    results = profiles[["user", "day"]].copy()
    results["anomaly_score"] = anomaly_scores
    results["iforest_score"] = if_scores
    results["lof_score"] = lof_scores
    results["sequence_severity"] = profiles["sequence_severity"].to_numpy()
    results["risk_score"] = risk_scores.to_numpy()
    results["threat_level"] = threat_levels.astype(str)

    print("\n[5/6] Saving results...")
    out_path = settings.PROCESSED_DIR / "results.parquet"
    results.to_parquet(out_path, index=False)
    print(f"  Wrote {out_path}")

    print("\n[6/6] Summary")
    print("=" * 70)
    print(f"Total user-days analyzed: {len(results):,}")
    print(f"Unique users:             {results['user'].nunique()}")
    print(f"Date range:               {profiles['day'].min()} -> {profiles['day'].max()}")
    print("\nRisk distribution:")
    print(results["threat_level"].value_counts().to_string())
    print("\nTop 20 risky users (by average risk score):")
    top_users = results.groupby("user")["risk_score"].mean().nlargest(20)
    for user, avg_risk in top_users.items():
        if avg_risk > 80:
            level = "Critical"
        elif avg_risk > 60:
            level = "High"
        elif avg_risk > 30:
            level = "Medium"
        else:
            level = "Low"
        print(f"  {user:15s} avg risk: {avg_risk:6.1f}  [{level}]")

    print("\nPipeline complete.")
    print(f"Results: {out_path}")
    print(f"Model:   {settings.MODELS_DIR}")


if __name__ == "__main__":
    main()
