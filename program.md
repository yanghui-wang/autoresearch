# program.md — Research Organisation Code
## Autonomous News-Aware Portfolio Prediction
### Wang_Yanghui-Yu_Zhengyun_PS9 · DOTE 6635 Spring 2026

> **This file is the "research org code" for the autonomous agent.**
> It defines mission, constraints, file boundaries, metric, loop logic,
> and stop-check protocols. An LLM coding agent should read this file
> before taking any action. Treat every section as a hard constraint.

---

## 1. Mission

Autonomously explore whether LLM-inspired financial news features
(sentiment, uncertainty, materiality, and their interactions) improve
one-step-ahead portfolio weight prediction over holdings-only and
market-only baselines.

The agent must: propose ideas, run experiments, log results, keep
improvements, discard failures, and repeat — without human intervention
between iterations.

The agent must never: fabricate results, modify read-only files,
change the validation/test split, or change the primary metric after
the first run.

---

## 2. Research Question

> **Can simple LLM-inspired financial news features improve one-step-ahead
> portfolio weight prediction compared with lagged-holdings-only or
> market-only baselines?**

Specifically:
- Does adding news sentiment reduce validation MSE versus a lagged-weight-only ridge baseline?
- Does adding news uncertainty and materiality further reduce MSE?
- Does a sentiment × materiality interaction term capture amplification effects?
- Do complex nonlinear models (RF, MLP) outperform linear models given the sample size?

---

## 3. Files and Boundaries

```
Wang_Yanghui-Yu_Zhengyun_PS9/
├── prepare.py          ← READ-ONLY. Never touch.
├── evaluate.py         ← READ-ONLY. Never touch.
├── data/               ← READ-ONLY. Never touch files here.
│   ├── panel.csv
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── train.py            ← ONLY EDITABLE FILE. Agent modifies this.
├── run_agent_loop.py   ← Agent orchestration. Read-only after setup.
├── results.tsv         ← APPEND-ONLY. Never overwrite or delete rows.
├── logs/
│   └── execution_log.md ← APPEND-ONLY. Never delete entries.
├── outputs/            ← Written by train.py. OK to accumulate files.
├── program.md          ← READ-ONLY. This file. Agent reads but does not edit.
└── solutions/
    └── PS9_solution.md ← Human-written final report.
```

---

## 4. Read-Only Files

The following are **infrastructure**. They define the experiment environment
and must never be modified by the agent:

| File | Why read-only |
|------|---------------|
| `prepare.py` | Sets random seed, generates data, defines constants and evaluation helpers. Any change invalidates comparability across all experiments. |
| `evaluate.py` | Shared metric logic. Must be identical for all runs. |
| `data/*.csv` | Pre-generated with fixed seed. Changing splits = look-ahead bias. |
| `program.md` | Agent instructions. Changing them mid-run is self-defeating. |
| `run_agent_loop.py` | Loop orchestration. Should not be modified during a run. |

---

## 5. Editable File

**`train.py` is the only file the agent may modify.**

`train.py` must always:
1. Import from `prepare.py` only (never re-implement eval functions).
2. Call `load_splits()` to get train/val/test DataFrames.
3. Use only columns defined in `prepare.ALL_FEATURE_COLS` or sector dummies derived from `sector` column.
4. Print exactly two required lines to stdout:
   ```
   VAL_MSE=<float>
   TEST_MSE=<float>
   ```
5. Save predictions to `outputs/<experiment_id>_preds.csv`.
6. Save metadata JSON to `outputs/<experiment_id>_meta.json`.
7. Complete within the fixed time budget (see §7).

The agent may change:
- Feature columns selected from `ALL_FEATURE_COLS`
- Model class (Ridge, RandomForest, MLP, etc.)
- Model hyperparameters (alpha, n_estimators, etc.)
- Preprocessing (StandardScaler, optional log-transform)

The agent must not change:
- The train/val/test split logic
- The primary metric definition
- Import of evaluation functions from prepare.py
- The output contract (VAL_MSE, TEST_MSE print lines)

---

## 6. Metric to Optimise

**Primary metric: `val_mse` — Validation Mean Squared Error. Lower is better.**

This metric is fixed from the first experiment. The agent must never:
- Switch to a different primary metric after baseline.
- Report test_mse as primary.
- Report a metric computed on a different validation set.

Secondary metrics (val_mae, val_r2, test_mse) may be logged but cannot
determine the keep/discard decision.

---

## 7. Fixed Resource Budget

**Each experiment must complete within 60 seconds of wall-clock time
on a single CPU core.** The loop enforces this via `subprocess.run(timeout=60)`.

Experiments that exceed 60 seconds are logged as `FAILED: timeout` and
automatically discarded.

Rationale:
- All experiments are evaluated on the same hardware under the same budget.
- This prevents large models from winning simply by training longer.
- It approximates a fair "compute cost" comparison.

Agent guidance:
- Prefer sklearn linear models (fast) before neural networks (slow).
- If a model takes >30 seconds on one run, flag it as a risk.
- Never increase max_iter or n_estimators to the point of timeout.

---

## 8. Experimentation Principles

1. **One change at a time.** Each iteration changes exactly one component
   of train.py (features OR model OR hyperparameter). Do not bundle
   multiple changes in one step.

2. **Ablation-first.** Add features incrementally before switching models.
   This makes the source of improvement attributable.

3. **Log everything.** Even failed or discarded experiments must appear in
   results.tsv and execution_log.md. Do not delete rows.

4. **No internet access.** The agent must not make HTTP requests during
   experiments. All data is local.

5. **Reproducibility.** Use RANDOM_SEED = 42 for any random component.
   Never set random seeds inside train.py that differ from prepare.RANDOM_SEED.

6. **Honesty.** If a run fails, log the error. If a model is worse, log
   the loss. Never round numbers to make them look better.

---

## 9. Simplicity Criterion

**Prefer a simpler model if it performs comparably to a complex one.**

Complexity is tracked via `complexity_delta` (relative to baseline):

| Mode | Complexity delta |
|------|-----------------|
| baseline (w_lag only) | 0 |
| +returns | +1 |
| +sentiment | +2 |
| +uncertainty, materiality | +3 |
| +interaction term | +4 |
| +sector fixed effects | +5 |
| RandomForestRegressor | +6 |
| MLPRegressor | +8 |
| simplify (remove features) | -2 |

A complexity jump > 6 requires at least 5% relative improvement in val_mse
to be accepted (see §11). A simplification that stays within 0.1% of best
val_mse is always kept.

---

## 10. Experiment Loop

```
LOOP:
  1. Read best_val_mse from results.tsv (rows where decision=KEEP).
  2. Select next experiment from proposal library.
  3. Set EXPERIMENT_MODE and EXPERIMENT_ID env vars.
  4. Run: python train.py  [with timeout=60s]
  5. Parse VAL_MSE and TEST_MSE from stdout.
  6. Apply keep/discard rule (see §11).
  7. Append row to results.tsv.
  8. Append summary to logs/execution_log.md.
  9. If KEEP: update best_val_mse.
 10. Advance to next iteration.
END LOOP after N iterations or when proposal library is exhausted.
```

The loop does NOT stop early upon finding a good result. It continues
exploring to ensure the full proposal space is searched.

---

## 11. Keep/Discard Decision Rule

```python
relative_improvement = (best_val_mse - new_val_mse) / best_val_mse

if new_val_mse >= best_val_mse:
    DISCARD  # no improvement at all

elif relative_improvement < 0.001:
    DISCARD  # improvement < 0.1% threshold (noise)

elif complexity_delta > 6 and relative_improvement < 0.05:
    DISCARD  # large model, insufficient gain

elif complexity_delta < 0 and relative_improvement > -0.001:
    KEEP     # simplification without meaningful loss

else:
    KEEP
```

The decision is final and logged. A discarded experiment is never
resurrected in the same run.

---

## 12. Failure Handling

| Failure type | Action |
|---|---|
| Subprocess timeout (>60s) | Log as FAILED/DISCARD. Continue loop. |
| Missing VAL_MSE in stdout | Log as FAILED/DISCARD. Continue loop. |
| Import error / crash | Log stderr. Log as FAILED/DISCARD. Continue loop. |
| val_mse = NaN or inf | Log as FAILED/DISCARD. Continue loop. |
| Consecutive failures ≥3 | Pause loop. Emit warning. Human stop-check triggered. |

The loop never aborts on a single failure. Results.tsv must always contain
a row for the failed experiment.

---

## 13. results.tsv Format

Tab-separated. One header row. One row per experiment (including failures).

| Column | Type | Description |
|--------|------|-------------|
| experiment_id | str | `exp_NNN_<mode>` |
| timestamp | ISO8601 | UTC datetime of run start |
| idea | str | Human-readable description of what was tried |
| changed_component | str | What specifically changed in train.py |
| val_mse | float or "ERROR" | Primary metric (validation MSE) |
| test_mse | float or "ERROR" | Secondary metric (test MSE) |
| runtime_seconds | float | Wall-clock time in seconds |
| complexity_delta | int | Relative complexity vs baseline |
| decision | KEEP or DISCARD | Agent decision |
| reason | str | One-sentence explanation |

Do not rewrite or delete rows. Only append.

---

## 14. Human Stop-and-Check Points

The agent must pause and emit a clear message at each of the following
checkpoints. The human must inspect and approve before the loop resumes.

### Check 1 — Dataset Validity (after `python prepare.py`)

**What to review:**
- Does `data/panel.csv` have the expected shape (12,000 rows, 13 columns)?
- Are train/val/test periods strictly non-overlapping?
- Is mean `w_target` ≈ 1/20 = 0.05?
- Is `w_target` always in (0, 1)?

**Success criteria:** All four pass.
**If it fails:** Re-run `prepare.py`. If it still fails, the DGP has a bug — fix prepare.py (which requires a full rerun and log reset).

---

### Check 2 — Metric Validity / Leakage (after exp_001_baseline)

**What to review:**
- Does baseline val_mse make sense? (Should be ~same order as variance of w_target.)
- Is val_mse ≤ train_mse × 2? (If val >> train, suspect leakage or bug.)
- Does baseline beat a naive mean-prediction benchmark?

**Success criteria:** val_mse is finite, positive, and plausible (0 < val_mse < 1).
**If it fails:** Do not continue the loop. Inspect train.py for data leakage (e.g. target in features, val data in training).

---

### Check 3 — Complex Model Acceptance (before keeping any exp with complexity_delta > 5)

**What to review:**
- Is the val_mse improvement ≥ 5% over the previous best?
- Does the test_mse also improve (i.e., not just overfitting to val)?
- Is the runtime well within budget?
- Can the improvement be explained (which feature drives it)?

**Success criteria:** All four above are true.
**If it fails:** Discard the complex model regardless of val_mse, and note this in the log.

---

### Check 4 — Scientific Claim That News Helps (before writing any finding)

**What to review:**
- Does the best model include at least one news feature?
- Is the improvement in val_mse from news features ≥ 1% relative?
- Is the improvement consistent on the test set?
- Is the data synthetic (which means the DGP encodes the relationship by construction)?

**Success criteria:** All four above are confirmed.
**If it fails:** State only: "On synthetic data, news features were included in the best model but the improvement was marginal." Do not claim news helps in real markets.

---

## 15. Never Fabricate Results

The agent must never:
- Invent or modify val_mse / test_mse values.
- Report numbers not actually produced by train.py.
- Retroactively change a DISCARD to KEEP.
- Omit failed experiments from results.tsv.

If an experiment cannot run, log it as FAILED with the actual error.
The human will inspect results.tsv and logs/execution_log.md.

---

## 16. Final Reporting Requirements

After all iterations complete, produce a summary in logs/execution_log.md:

1. Total experiments run.
2. Number KEPT vs DISCARDED.
3. Best val_mse and corresponding experiment_id.
4. Best test_mse.
5. Which features were in the best model.
6. Any surprising findings (e.g., RF worse than Ridge, MLP badly over-fitting).
7. A one-paragraph limitation statement about the synthetic data.

The agent must not make causal claims about news and real portfolio returns.
It must clearly state that data is synthetic and results apply only to the DGP.
