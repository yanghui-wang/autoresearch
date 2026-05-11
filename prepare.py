"""
prepare.py — READ-ONLY DATA PREPARATION AND EVALUATION INFRASTRUCTURE
======================================================================
Part of: Wang_Yanghui-Yu_Zhengyun_PS9
Course: DOTE 6635 Autonomous Research Workflow

WARNING: This file is READ-ONLY. The autonomous agent MUST NOT modify it.
         Any modification here invalidates the experiment log and breaks
         comparability across iterations. Treat it like a locked lab setup.

Responsibilities:
  - Set global random seed (reproducibility).
  - Generate synthetic but economically interpretable panel data (DGP).
  - Save train/validation/test splits to data/.
  - Expose shared constants.
  - Expose evaluation helpers: mse(), mae(), evaluate_split().
  - Expose data-loading helper: load_splits().

DGP (Data Generating Process):
  Simulates N_FUNDS mutual funds × N_ASSETS assets × T_PERIODS months.
  Target portfolio weight w_{a,i,t} depends weakly on:
    - Lagged weight w_{a,i,t-1}           (persistence)
    - Asset return r_{i,t}                (chasing / contrarian)
    - News sentiment score s_{i,t}        (positive sentiment → weight up)
    - News uncertainty score u_{i,t}      (high uncertainty → weight down)
    - News materiality score m_{i,t}      (material news amplifies sentiment)
    - Sector factor                       (within-sector correlation)
    - Market factor                       (common factor)
    - idiosyncratic noise

  The relationships are weak (low SNR) so that ablation experiments produce
  meaningful but non-trivial improvements.
"""

import os
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CONSTANTS — DO NOT CHANGE
# ─────────────────────────────────────────────────────────────────────────────
RANDOM_SEED: int = 42
N_FUNDS: int = 10          # number of simulated mutual funds
N_ASSETS: int = 20         # number of assets in the universe
T_PERIODS: int = 60        # months of data
N_SECTORS: int = 4         # asset sectors

TRAIN_FRAC: float = 0.60
VAL_FRAC: float = 0.20
# TEST_FRAC = 1 - TRAIN_FRAC - VAL_FRAC = 0.20

PRIMARY_METRIC: str = "val_mse"   # lower is better — NEVER CHANGE AFTER BASELINE
DATA_DIR: str = "data"
OUTPUT_DIR: str = "outputs"
TIMEOUT_SECONDS: int = 60         # per-experiment wall-clock budget

# True DGP coefficients — agent cannot see these (treat as oracle)
_BETA_LAG: float = 0.45
_BETA_RETURN: float = 0.08
_BETA_SENTIMENT: float = 0.06
_BETA_UNCERTAINTY: float = -0.04
_BETA_MATERIALITY_X_SENTIMENT: float = 0.05
_BETA_SECTOR: float = 0.03
_BETA_MARKET: float = 0.02
_NOISE_STD: float = 0.12


# ─────────────────────────────────────────────────────────────────────────────
# DATA GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def generate_dataset() -> pd.DataFrame:
    """
    Generate the synthetic panel dataset.
    Returns a DataFrame with one row per (fund, asset, period).
    """
    rng = np.random.default_rng(RANDOM_SEED)

    # Sector assignments (fixed across time)
    sector_of_asset = rng.integers(0, N_SECTORS, size=N_ASSETS)

    rows = []
    for fund_id in range(N_FUNDS):
        # Initialise portfolio weights (Dirichlet, sum-to-one per fund-period)
        weights = rng.dirichlet(np.ones(N_ASSETS) * 2.0)

        for t in range(T_PERIODS):
            # Market factor shock (common to all assets this period)
            market_factor = rng.normal(0, 0.02)

            # Asset-level features
            returns = rng.normal(0.005, 0.04, size=N_ASSETS) + _BETA_MARKET * market_factor
            sentiment = rng.normal(0.0, 1.0, size=N_ASSETS)          # standardised
            uncertainty = rng.uniform(0.1, 1.0, size=N_ASSETS)       # [0,1]
            materiality = rng.uniform(0.0, 1.0, size=N_ASSETS)       # [0,1]
            sector_factor = np.array(
                [rng.normal(0, 0.01) for _ in range(N_SECTORS)]
            )[sector_of_asset]

            # Next-period weight (DGP)
            noise = rng.normal(0, _NOISE_STD, size=N_ASSETS)
            raw_next = (
                _BETA_LAG * weights
                + _BETA_RETURN * returns
                + _BETA_SENTIMENT * sentiment
                + _BETA_UNCERTAINTY * uncertainty
                + _BETA_MATERIALITY_X_SENTIMENT * materiality * sentiment
                + _BETA_SECTOR * sector_factor
                + noise
            )
            # Project to simplex (softmax normalisation → sum-to-one, all positive)
            raw_next = np.exp(raw_next - raw_next.max())
            next_weights = raw_next / raw_next.sum()

            for asset_id in range(N_ASSETS):
                rows.append({
                    "fund_id": fund_id,
                    "period": t,
                    "asset_id": asset_id,
                    "sector": int(sector_of_asset[asset_id]),
                    "w_lag": float(weights[asset_id]),
                    "ret": float(returns[asset_id]),
                    "market_factor": float(market_factor),
                    "sentiment": float(sentiment[asset_id]),
                    "uncertainty": float(uncertainty[asset_id]),
                    "materiality": float(materiality[asset_id]),
                    "sentiment_x_materiality": float(sentiment[asset_id] * materiality[asset_id]),
                    "sector_factor": float(sector_factor[asset_id]),
                    "w_target": float(next_weights[asset_id]),
                })

            weights = next_weights   # advance state

    df = pd.DataFrame(rows)
    return df


def _time_split(df: pd.DataFrame):
    """
    Split data by period (time-based, no look-ahead).
    Returns (train_df, val_df, test_df).
    """
    periods = sorted(df["period"].unique())
    n = len(periods)
    train_end = int(n * TRAIN_FRAC)
    val_end = int(n * (TRAIN_FRAC + VAL_FRAC))

    train_periods = set(periods[:train_end])
    val_periods = set(periods[train_end:val_end])
    test_periods = set(periods[val_end:])

    train = df[df["period"].isin(train_periods)].copy()
    val = df[df["period"].isin(val_periods)].copy()
    test = df[df["period"].isin(test_periods)].copy()
    return train, val, test


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION HELPERS  (used by train.py and evaluate.py)
# ─────────────────────────────────────────────────────────────────────────────

def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Squared Error."""
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R-squared."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def evaluate_split(y_true: np.ndarray, y_pred: np.ndarray, split_name: str = "") -> dict:
    """Return a dict of all secondary metrics for a given split."""
    prefix = f"{split_name}_" if split_name else ""
    return {
        f"{prefix}mse": mse(y_true, y_pred),
        f"{prefix}mae": mae(y_true, y_pred),
        f"{prefix}r2": r2(y_true, y_pred),
        f"{prefix}n": int(len(y_true)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING HELPER  (called by train.py at the top of every run)
# ─────────────────────────────────────────────────────────────────────────────

def load_splits() -> tuple:
    """
    Load pre-generated train/val/test CSVs from data/.
    Returns (train_df, val_df, test_df).
    Raises FileNotFoundError if prepare.py has not been run yet.
    """
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    val = pd.read_csv(os.path.join(DATA_DIR, "val.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    return train, val, test


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE COLUMN CATALOGUE  (reference for train.py)
# ─────────────────────────────────────────────────────────────────────────────

# All feature columns available in the panel
ALL_FEATURE_COLS = [
    "w_lag",
    "ret",
    "market_factor",
    "sentiment",
    "uncertainty",
    "materiality",
    "sentiment_x_materiality",
    "sector_factor",
]

SECTOR_DUMMIES_PREFIX = "sector"  # if train.py wants one-hot sector

TARGET_COL = "w_target"


# ─────────────────────────────────────────────────────────────────────────────
# MAIN — run once to generate and save data
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("prepare.py  —  Generating synthetic panel dataset")
    print("=" * 60)

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"  Random seed  : {RANDOM_SEED}")
    print(f"  Funds        : {N_FUNDS}")
    print(f"  Assets       : {N_ASSETS}")
    print(f"  Periods      : {T_PERIODS}")
    print(f"  Sectors      : {N_SECTORS}")

    df = generate_dataset()
    print(f"\n  Total rows   : {len(df):,}")
    print(f"  Columns      : {list(df.columns)}")

    train_df, val_df, test_df = _time_split(df)
    print(f"\n  Train rows   : {len(train_df):,}  (periods 0–{int(T_PERIODS*TRAIN_FRAC)-1})")
    print(f"  Val rows     : {len(val_df):,}  (periods {int(T_PERIODS*TRAIN_FRAC)}–{int(T_PERIODS*(TRAIN_FRAC+VAL_FRAC))-1})")
    print(f"  Test rows    : {len(test_df):,}  (periods {int(T_PERIODS*(TRAIN_FRAC+VAL_FRAC))}–{T_PERIODS-1})")

    # Save full panel and splits
    df.to_csv(os.path.join(DATA_DIR, "panel.csv"), index=False)
    train_df.to_csv(os.path.join(DATA_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(DATA_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(DATA_DIR, "test.csv"), index=False)

    print(f"\n  Saved: data/panel.csv, data/train.csv, data/val.csv, data/test.csv")

    # ── Dataset validity checks ──
    print("\n── Dataset Validity Check ──")
    assert train_df["period"].max() < val_df["period"].min(), "LEAK: train/val periods overlap"
    assert val_df["period"].max() < test_df["period"].min(), "LEAK: val/test periods overlap"
    print("  [PASS] No period overlap between splits")

    mean_w = df["w_target"].mean()
    assert abs(mean_w - 1.0 / N_ASSETS) < 0.01, f"DGP error: mean weight off: {mean_w}"
    print(f"  [PASS] Mean target weight ≈ {mean_w:.5f}  (expected ≈ {1/N_ASSETS:.5f})")

    print(f"  [PASS] w_target range: [{df['w_target'].min():.5f}, {df['w_target'].max():.5f}]")
    print(f"  [INFO] Primary metric : {PRIMARY_METRIC}  (lower is better)")
    print(f"  [INFO] Timeout budget : {TIMEOUT_SECONDS}s per experiment")
    print("\nprepare.py complete. ✓  Human: please inspect data/panel.csv before proceeding.")
