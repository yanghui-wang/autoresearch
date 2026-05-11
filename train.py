"""
train.py — EXPERIMENT FILE (agent-editable)
============================================
Part of: Wang_Yanghui-Yu_Zhengyun_PS9

This is the ONLY file the autonomous agent may modify.
prepare.py, evaluate.py, and data/ are strictly read-only.

Experiment mode is controlled by the EXPERIMENT_MODE environment variable
(or can be set below). This allows run_agent_loop.py to select experiments
without rewriting this file each time; the loop *can* also directly patch
the EXPERIMENT_MODE line below.

Experiment modes (populated by agent loop):
  "baseline"         — lagged weights only
  "add_returns"      — lagged weights + asset return + market factor
  "add_sentiment"    — + news sentiment score
  "add_uncertainty"  — + news uncertainty + materiality
  "add_interaction"  — + sentiment × materiality interaction
  "add_sector_fe"    — + sector one-hot dummies
  "ridge_strong"     — increase Ridge alpha (more regularisation)
  "ridge_weak"       — decrease Ridge alpha (less regularisation)
  "random_forest"    — RandomForestRegressor
  "mlp"              — MLPRegressor (neural net)
  "simplify"         — remove noisy features, return to parsimonious model

Output contract (train.py MUST always produce):
  - Prints "VAL_MSE=<float>" on a line by itself
  - Prints "TEST_MSE=<float>" on a line by itself
  - Saves outputs/<experiment_id>_preds.csv  (y_true, y_pred, split)
  - Saves outputs/<experiment_id>_meta.txt   (human-readable summary)
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

# ── Read-only infrastructure (DO NOT IMPORT MUTABLE STATE FROM HERE) ────────
from prepare import (
    load_splits,
    mse, mae, r2,
    TARGET_COL,
    OUTPUT_DIR,
    ALL_FEATURE_COLS,
    RANDOM_SEED,
)

# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT CONFIGURATION  ← agent edits only this section
# ─────────────────────────────────────────────────────────────────────────────

# The agent loop may set this via env var OR by patching this line directly.
EXPERIMENT_MODE = os.environ.get("EXPERIMENT_MODE", "baseline")

# Unique experiment id passed via env; defaults to mode name
EXPERIMENT_ID = os.environ.get("EXPERIMENT_ID", EXPERIMENT_MODE)

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE SETS PER MODE
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_SETS = {
    "baseline":         ["w_lag"],
    "add_returns":      ["w_lag", "ret", "market_factor"],
    "add_sentiment":    ["w_lag", "ret", "market_factor", "sentiment"],
    "add_uncertainty":  ["w_lag", "ret", "market_factor", "sentiment", "uncertainty", "materiality"],
    "add_interaction":  ["w_lag", "ret", "market_factor", "sentiment", "uncertainty", "materiality", "sentiment_x_materiality"],
    "add_sector_fe":    ["w_lag", "ret", "market_factor", "sentiment", "uncertainty", "materiality", "sentiment_x_materiality", "sector_factor"],
    "ridge_strong":     ["w_lag", "ret", "market_factor", "sentiment", "uncertainty", "materiality", "sentiment_x_materiality"],
    "ridge_weak":       ["w_lag", "ret", "market_factor", "sentiment", "uncertainty", "materiality", "sentiment_x_materiality"],
    "random_forest":    ["w_lag", "ret", "market_factor", "sentiment", "uncertainty", "materiality", "sentiment_x_materiality"],
    "mlp":              ["w_lag", "ret", "market_factor", "sentiment", "uncertainty", "materiality", "sentiment_x_materiality"],
    "simplify":         ["w_lag", "ret", "sentiment"],
}

MODEL_CONFIGS = {
    "baseline":        {"model": "ridge", "alpha": 1.0},
    "add_returns":     {"model": "ridge", "alpha": 1.0},
    "add_sentiment":   {"model": "ridge", "alpha": 1.0},
    "add_uncertainty": {"model": "ridge", "alpha": 1.0},
    "add_interaction": {"model": "ridge", "alpha": 1.0},
    "add_sector_fe":   {"model": "ridge", "alpha": 1.0},
    "ridge_strong":    {"model": "ridge", "alpha": 10.0},
    "ridge_weak":      {"model": "ridge", "alpha": 0.01},
    "random_forest":   {"model": "rf",    "n_estimators": 50, "max_depth": 5},
    "mlp":             {"model": "mlp",   "hidden_layer_sizes": (64, 32), "max_iter": 200},
    "simplify":        {"model": "ridge", "alpha": 1.0},
}

# Complexity delta relative to baseline (used by keep/discard rule)
COMPLEXITY_DELTA = {
    "baseline":        0,
    "add_returns":     1,
    "add_sentiment":   2,
    "add_uncertainty": 3,
    "add_interaction": 4,
    "add_sector_fe":   5,
    "ridge_strong":    0,
    "ridge_weak":      0,
    "random_forest":   6,
    "mlp":             8,
    "simplify":       -2,
}


# ─────────────────────────────────────────────────────────────────────────────
# MODEL BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_model(config: dict):
    model_type = config["model"]
    if model_type == "ridge":
        return Ridge(alpha=config.get("alpha", 1.0), fit_intercept=True)
    elif model_type == "rf":
        return RandomForestRegressor(
            n_estimators=config.get("n_estimators", 50),
            max_depth=config.get("max_depth", 5),
            random_state=RANDOM_SEED,
            n_jobs=1,
        )
    elif model_type == "mlp":
        return MLPRegressor(
            hidden_layer_sizes=config.get("hidden_layer_sizes", (64,)),
            max_iter=config.get("max_iter", 200),
            random_state=RANDOM_SEED,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING ROUTINE
# ─────────────────────────────────────────────────────────────────────────────

def run_experiment():
    t0 = time.time()

    mode = EXPERIMENT_MODE
    exp_id = EXPERIMENT_ID

    if mode not in FEATURE_SETS:
        print(f"ERROR: Unknown EXPERIMENT_MODE '{mode}'")
        sys.exit(1)

    feature_cols = FEATURE_SETS[mode]
    config = MODEL_CONFIGS[mode]
    complexity = COMPLEXITY_DELTA.get(mode, 0)

    print(f"\n{'='*55}")
    print(f"  Experiment : {exp_id}")
    print(f"  Mode       : {mode}")
    print(f"  Features   : {feature_cols}")
    print(f"  Model      : {config}")
    print(f"{'='*55}")

    # ── Load data ──
    train_df, val_df, test_df = load_splits()

    X_train = train_df[feature_cols].values
    y_train = train_df[TARGET_COL].values
    X_val   = val_df[feature_cols].values
    y_val   = val_df[TARGET_COL].values
    X_test  = test_df[feature_cols].values
    y_test  = test_df[TARGET_COL].values

    # ── Feature scaling (always applied) ──
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    # ── Train ──
    model = build_model(config)
    model.fit(X_train, y_train)

    # ── Predict ──
    pred_train = model.predict(X_train)
    pred_val   = model.predict(X_val)
    pred_test  = model.predict(X_test)

    # ── Metrics ──
    val_mse  = mse(y_val,   pred_val)
    test_mse = mse(y_test,  pred_test)
    val_mae  = mae(y_val,   pred_val)
    val_r2   = r2(y_val,    pred_val)
    train_mse = mse(y_train, pred_train)

    elapsed = time.time() - t0

    # ── Print required contract lines ──
    print(f"\nTrain MSE  : {train_mse:.6f}")
    print(f"Val MAE    : {val_mae:.6f}")
    print(f"Val R²     : {val_r2:.6f}")
    print(f"Runtime    : {elapsed:.2f}s")
    print()
    print(f"VAL_MSE={val_mse:.8f}")
    print(f"TEST_MSE={test_mse:.8f}")

    # ── Save predictions ──
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    preds_rows = []
    for yt, yp in zip(y_val, pred_val):
        preds_rows.append({"y_true": yt, "y_pred": yp, "split": "val"})
    for yt, yp in zip(y_test, pred_test):
        preds_rows.append({"y_true": yt, "y_pred": yp, "split": "test"})

    pred_path = os.path.join(OUTPUT_DIR, f"{exp_id}_preds.csv")
    pd.DataFrame(preds_rows).to_csv(pred_path, index=False)

    # ── Save meta ──
    meta = {
        "experiment_id": exp_id,
        "mode": mode,
        "features": feature_cols,
        "model_config": config,
        "complexity_delta": complexity,
        "val_mse": val_mse,
        "test_mse": test_mse,
        "val_mae": val_mae,
        "val_r2": val_r2,
        "train_mse": train_mse,
        "runtime_seconds": round(elapsed, 3),
    }
    meta_path = os.path.join(OUTPUT_DIR, f"{exp_id}_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved: {pred_path}")
    print(f"Saved: {meta_path}")


if __name__ == "__main__":
    run_experiment()
