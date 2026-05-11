"""
evaluate.py — READ-ONLY EVALUATION UTILITIES
=============================================
Part of: Wang_Yanghui-Yu_Zhengyun_PS9

WARNING: READ-ONLY. The autonomous agent must not modify this file.

Provides standalone evaluation functions that can be called from train.py
or run directly on saved predictions in outputs/.

Usage (standalone):
    python evaluate.py --predictions outputs/exp_001_preds.csv
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd

# Re-export from prepare so train.py only needs to import from one place
from prepare import mse, mae, r2, evaluate_split, PRIMARY_METRIC, TARGET_COL


def load_predictions(pred_path: str) -> pd.DataFrame:
    """Load a predictions CSV with columns: y_true, y_pred, split."""
    df = pd.read_csv(pred_path)
    required = {"y_true", "y_pred", "split"}
    if not required.issubset(df.columns):
        raise ValueError(f"Predictions file must have columns: {required}. Got: {set(df.columns)}")
    return df


def full_report(pred_df: pd.DataFrame) -> dict:
    """Compute metrics for each split found in predictions file."""
    results = {}
    for split in pred_df["split"].unique():
        sub = pred_df[pred_df["split"] == split]
        results[split] = evaluate_split(
            sub["y_true"].values,
            sub["y_pred"].values,
            split_name=split,
        )
    return results


def print_report(results: dict):
    """Pretty-print the evaluation report."""
    print("\n── Evaluation Report ──")
    for split, metrics in results.items():
        print(f"\n  Split: {split}")
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"    {k:20s}: {v:.6f}")
            else:
                print(f"    {k:20s}: {v}")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate saved predictions")
    parser.add_argument("--predictions", required=True, help="Path to predictions CSV")
    args = parser.parse_args()

    if not os.path.exists(args.predictions):
        print(f"ERROR: {args.predictions} not found.")
        sys.exit(1)

    pred_df = load_predictions(args.predictions)
    results = full_report(pred_df)
    print_report(results)

    # Print primary metric
    if "val" in results:
        val_mse = results["val"].get("val_mse", None)
        if val_mse is not None:
            print(f"Primary metric ({PRIMARY_METRIC}): {val_mse:.6f}")
