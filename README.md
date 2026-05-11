# Wang_Yanghui-Yu_Zhengyun_PS9
## Autonomous News-Aware Portfolio Prediction
### DOTE 6635 — Artificial Intelligence for Business Research (Spring 2026)

---

## What This Repository Is

This repository implements a complete autonomous research workflow for **Problem Set 9** of DOTE 6635. It adapts Andrej Karpathy's [autoresearch](https://github.com/karpathy/autoresearch) framework to a tiny, reproducible finance research project: testing whether LLM-inspired news features (sentiment, uncertainty, materiality) improve one-step-ahead portfolio weight prediction beyond lagged-holdings and market-only baselines.

The workflow demonstrates:
- Clean separation of read-only infrastructure from editable experiment code
- A git-inspired keep/discard loop that makes research a ratchet process
- Rigorous logging of every experiment, including failures and discards
- Human stop-and-check protocols to prevent scientific overclaiming

---

## How It Adapts Karpathy's autoresearch

| Karpathy autoresearch | This repo |
|----------------------|-----------|
| `prepare.py` — fixed data/eval infrastructure | `prepare.py` + `evaluate.py` |
| `train.py` — only editable experiment file | `train.py` |
| `program.md` — research org code / agent instructions | `program.md` |
| Single metric, fixed time budget | `val_mse`, 60s per experiment |
| Git-based keep/discard loop | `run_agent_loop.py` with results.tsv |
| Agent proposes → edits → runs → logs → keeps/discards | Pre-authored proposal library (CPU-runnable, no API key) |

The key difference: rather than using an LLM to write novel code at each iteration, this repo uses a **transparent proposal library** of predefined experiment modes. This makes the loop fully reproducible on CPU without external API calls, while preserving the structural logic of autoresearch. The proposal library covers the most informative ablations for the news-aware portfolio prediction question.

---

## Setup

### Requirements

Python 3.9+ is required.

```bash
pip install -r requirements.txt
```

Dependencies: `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `tabulate`

---

## How to Run

### Step 1 — Generate data (run once)

```bash
python prepare.py
```

This generates `data/panel.csv`, `data/train.csv`, `data/val.csv`, `data/test.csv`.
Inspect the output for the **Dataset Validity Check** described in `program.md §14`.

### Step 2 — Run the autonomous loop

```bash
python run_agent_loop.py --iterations 9
```

Or for a shorter run:

```bash
python run_agent_loop.py --iterations 6 --timeout 60
```

This runs 9 (or 6) experiments, logs results to `results.tsv`, and appends summaries to `logs/execution_log.md`.

### Step 3 — (Optional) Evaluate predictions

```bash
python evaluate.py --predictions outputs/exp_005_add_interaction_preds.csv
```

### Step 4 — (Optional) Run a single experiment manually

```bash
EXPERIMENT_MODE=add_sentiment EXPERIMENT_ID=manual_test python train.py
```

---

## File Roles

| File | Role | Editable? |
|------|------|-----------|
| `prepare.py` | Data generation, splits, eval helpers, constants | ❌ READ-ONLY |
| `evaluate.py` | Standalone evaluation utilities | ❌ READ-ONLY |
| `data/` | Generated panel data and splits | ❌ READ-ONLY |
| `program.md` | Agent instruction file (research org code) | ❌ READ-ONLY |
| `train.py` | **ONLY agent-editable experiment file** | ✅ EDITABLE |
| `run_agent_loop.py` | Autonomous loop orchestration | ❌ Do not modify during runs |
| `results.tsv` | Append-only experiment log | ➕ Append only |
| `logs/execution_log.md` | Human-readable summary of every run | ➕ Append only |
| `outputs/` | Per-experiment predictions and metadata | ➕ Written by train.py |
| `solutions/PS9_solution.md` | Final assignment answer | Human-written |

---

## What Metric Is Optimised

**Primary metric: `val_mse` — Validation Mean Squared Error on normalised portfolio weights. Lower is better.**

This metric is fixed after the first baseline run. It cannot be changed mid-loop.
Secondary metrics (val_mae, val_r2, test_mse) are logged but do not determine keep/discard.

---

## How to Inspect Results

### Results table

```bash
cat results.tsv
```

Or open in Excel/Numbers (tab-separated). Look for rows where `decision=KEEP` to trace the improvement trajectory.

### Human-readable log

```bash
cat logs/execution_log.md
```

### Per-experiment metadata

```bash
cat outputs/exp_005_add_interaction_meta.json
```

---

## Expected Output

After running `python run_agent_loop.py --iterations 9`, you should see:

```
Loop complete.  Kept: 4  |  Discarded: 5
Best val_mse: 0.000035
Results saved to: results.tsv
Log saved to:     logs/execution_log.md
```

The best experiment (`exp_005_add_interaction`) uses:
- Features: `w_lag`, `ret`, `market_factor`, `sentiment`, `uncertainty`, `materiality`, `sentiment_x_materiality`
- Model: Ridge regression (alpha=1.0)
- val_mse: 0.00003539
- test_mse: 0.00003721

---

## Limitations

1. **Synthetic data.** The dataset is generated by a known DGP that encodes news-weight relationships by construction. Results cannot be extrapolated to real financial markets.
2. **Small scale.** 10 funds × 20 assets × 60 months = 12,000 observations. Real portfolio datasets are orders of magnitude larger.
3. **CPU-only.** All experiments run on CPU and complete in <10 seconds each. Neural network experiments may underperform due to insufficient training iterations.
4. **No real news.** Sentiment/uncertainty/materiality are synthetic Gaussian and uniform draws. Real LLM-generated news signals would have very different properties.
5. **Pre-authored proposals.** The agent loop uses a fixed proposal library rather than a live LLM code editor. This is a deliberate simplification for reproducibility.

---

## GitHub

Replace `YOUR_USERNAME` with your GitHub username:

```
https://github.com/YOUR_USERNAME/Wang_Yanghui-Yu_Zhengyun_PS9
```

---

## Authors

- Wang, Yanghui
- Yu, Zhengyun

DOTE 6635 · Spring 2026 · Problem Set 9
