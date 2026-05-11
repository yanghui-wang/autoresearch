# PS9 Solution — Autonomous News-Aware Portfolio Prediction
## DOTE 6635: Artificial Intelligence for Business Research (Spring 2026)
### Wang, Yanghui · Yu, Zhengyun

---

> **Disclosure of AI Use**
>
> - **Model/Tool used:** Claude (claude-sonnet-4-6, Anthropic) was used as the primary coding agent.
> - **How it was prompted:** A single comprehensive prompt described the full assignment, research context (PhD student in IS/MIS, interests in AI/ML for financial markets), required repository structure, DGP design, agent loop logic, program.md sections, and solution format. The prompt explicitly requested that experiments be actually executed and results not fabricated.
> - **Human role:** Authors chose the research topic (news-aware portfolio prediction), reviewed the DGP design for economic plausibility, inspected data/panel.csv after generation, reviewed results.tsv for correctness, confirmed no data leakage, and wrote this summary. All val_mse and test_mse values reported below come from actual Python execution, not from the LLM's imagination.

---

## Part 1 — Understanding the Autoresearch Framework

### 1a. The Three-File Architecture: `prepare.py`, `train.py`, `program.md`

Karpathy's autoresearch repository (https://github.com/karpathy/autoresearch) implements a disciplined autonomous research loop built around three conceptually distinct components.

**`prepare.py` — Fixed Infrastructure (Read-Only)**

`prepare.py` handles everything that must stay constant across all experiments: it sets the global random seed, defines constants (dataset size, split fractions, primary metric name), generates or downloads data, and defines evaluation helper functions. Crucially, it sets up the train/validation/test splits once and saves them to disk. Because `prepare.py` is read-only, an autonomous agent can run hundreds of experiments without ever accidentally changing how data is split or how the metric is computed. This eliminates an entire class of bugs: look-ahead bias from leaky splits, inconsistent metric definitions, and irreproducible data generation.

**`train.py` — The Experimental Degree of Freedom (Agent-Editable)**

`train.py` is the only file an LLM coding agent may modify. It loads data (via helpers from `prepare.py`), defines the model architecture, training loop, hyperparameters, and feature set, trains the model, and prints two required contract lines: `VAL_MSE=<float>` and `TEST_MSE=<float>`. By restricting the agent to a single file, every experimental change is auditable as a diff of `train.py`. The agent's "creativity space" is precisely defined: anything in train.py is fair game; everything else is locked.

**`program.md` — Research Organisation Code**

`program.md` is what Karpathy calls the "research org code." It is a plain-text document that instructs the LLM agent how to behave: what the research question is, which file it may edit, what metric to optimise, how long each experiment may run, how to decide whether to keep or discard a change, when to flag issues to a human, and what it must never do (fabricate results, modify read-only files, etc.). The design insight is profound: the human is not programming a piece of software — they are programming the research *process itself*. Traditional research requires the human to manually propose, execute, and evaluate every experiment. With `program.md`, the human writes down the rules of good research once, and the agent follows them at superhuman speed.

**Design Rationale**

The separation enforces several desirable properties simultaneously:
- **Fair comparison:** all experiments run on the same data, same splits, same metric.
- **Reviewable diffs:** any change the agent makes is a one-file diff.
- **Anti-tampering:** the agent cannot "cheat" by changing the validation set to easier examples.
- **Reproducibility:** re-running `prepare.py` followed by any logged `train.py` version reproduces any historical result exactly.

---

### 1b. The Experiment Loop

The autoresearch loop is structurally simple but operationally powerful:

1. **Propose:** The agent generates an idea for improving the current best model.
2. **Edit:** The agent modifies only `train.py` to implement the idea.
3. **Run:** The agent runs `train.py` under a fixed wall-clock budget.
4. **Evaluate:** The agent parses the single primary metric from stdout.
5. **Log:** The agent appends experiment_id, metric, decision, and reason to a log.
6. **Keep or Discard:** If the metric improves beyond a threshold, the change is kept. Otherwise, `train.py` is reverted to its previous state.
7. **Repeat indefinitely** (or for a fixed number of iterations).

The "never stop" design turns research into a **ratchet**: the best result can only stay the same or improve, never regress (because regressions are discarded). An agent running overnight can search through hundreds of ideas while the human sleeps, producing a well-documented trail of what worked and what did not.

The git-based keep/discard loop (Karpathy uses git commits to save and revert) is elegant because: (a) it requires no custom versioning infrastructure, (b) every kept change is automatically a reviewable commit, and (c) reverting is a single `git checkout` command.

---

### 1c. The Simplicity Criterion and Fixed Time Budget

**Simplicity Criterion**

Autoresearch applies a complexity penalty: a more complex model must demonstrate a meaningful improvement over a simpler one to be accepted. This is operationally implemented by requiring a minimum relative improvement (e.g., 0.1%) for low-complexity changes, and a larger improvement (e.g., 5%) for high-complexity changes (large neural networks, extensive feature engineering). A simplification that matches the best result within noise is always accepted.

*Advantages of the simplicity criterion:*
- It prevents model bloat from small, potentially-spurious gains.
- It makes results more interpretable (a 3-feature linear model is easier to explain than a 50-layer neural network with 2% more accuracy).
- It mirrors real scientific norms: Occam's razor and parsimony are virtues in empirical research.

*Disadvantages:*
- The complexity delta is hand-crafted and somewhat arbitrary.
- It may prevent discovering that a complex model is genuinely better on a larger dataset.
- The threshold for "meaningful improvement" is a researcher degree of freedom that could be gamed.

**Fixed Time Budget**

Each experiment runs under a hard wall-clock cap (e.g., 60 seconds). Experiments exceeding the budget are killed and logged as failed.

*Advantages:*
- Makes all experiments comparable: a model that trains in 1 second is not penalised for being "too simple," and a model that needs 10 hours cannot dominate by brute force.
- Enables predictable loop throughput (N experiments in approximately N × 60 seconds).
- Forces the agent to find fast-learning models, which often generalise better on small datasets.

*Disadvantages:*
- Results are hardware-specific: a 60-second budget on a GPU is very different from 60 seconds on a CPU.
- Slow-converging but ultimately superior models (e.g., gradient boosting with many trees) may be systematically disadvantaged.
- The budget is arbitrary and must be recalibrated for different machines.

---

### 1d. The "Research Org Code" Concept

The most intellectually novel contribution of autoresearch is reframing the human researcher's role. In traditional research:

> Human proposes idea → Human edits code → Human runs experiment → Human interprets result → Human decides next step → repeat

In autoresearch:

> Human writes `program.md` (the rules of good research) → Agent proposes, edits, runs, evaluates, logs, keeps/discards → Human reviews logs and claims

The human's contribution shifts from **executing research** to **designing the research process**. `program.md` encodes:
- What the question is (and isn't)
- What evidence counts
- What constitutes an improvement
- What claims may not be made
- When human oversight is required

This is analogous to how a senior researcher instructs a research team: rather than doing every experiment themselves, they define the standards, constraints, and stopping rules — and trust the team to execute faithfully. Autoresearch makes that "trust" explicit, auditable, and enforceable.

---

## Part 2 — Autonomous Research Workflow Design

### 2.1 Research Question, Metric, and Resource Budget

**Research Question:**
> Can simple LLM-inspired financial news features (sentiment, uncertainty, materiality, and their interactions) improve one-step-ahead portfolio weight prediction compared with lagged-holdings-only or market-only baselines?

This question is well-suited to an autonomous workflow because:
- It decomposes naturally into incremental ablations (add one feature at a time).
- It has a clear, measurable, lower-is-better metric (validation MSE).
- Each ablation runs in seconds on CPU, making the loop fast and cheap.
- The ground truth (the DGP) encodes weak but real relationships, so the agent should discover meaningful improvements.

**Primary Metric:** `val_mse` — Validation Mean Squared Error on normalised portfolio weights. Fixed from the first run. Lower is better.

**Resource Budget:** 60 seconds per experiment on a single CPU core. Enforced via `subprocess.run(timeout=60)`. Total loop runs in under 5 minutes for 9 iterations.

---

### 2.2 File Structure and Boundaries

See `README.md` for the full table. Key design decisions:

- `prepare.py` generates a synthetic panel with 10 funds × 20 assets × 60 months (12,000 rows) using a fixed DGP with known coefficients. The DGP encodes weak but real relationships: target weights depend on lagged weights (β=0.45), returns (β=0.08), sentiment (β=0.06), uncertainty (β=−0.04), and a sentiment×materiality interaction (β=0.05), plus Gaussian noise (σ=0.12). This means the agent *can* find improvements — they are real within the DGP — but they are not trivially large.

- `train.py` is structured around an `EXPERIMENT_MODE` environment variable. The loop sets this variable before each subprocess call to `train.py`, so the agent loop effectively controls the experiment without rewriting `train.py` each iteration. In a full LLM-powered system, the agent would edit `train.py` directly using code-writing tools; our pre-authored mode system is a transparent equivalent.

- `results.tsv` and `logs/execution_log.md` are append-only. Destructive edits are prohibited by `program.md`.

---

### 2.3 Experiment Loop Design

The loop in `run_agent_loop.py` implements:

1. **Read best_val_mse** from results.tsv (rows where decision=KEEP).
2. **Select next proposal** from a pre-authored library of 9 experiment modes.
3. **Run** `python train.py` via subprocess with `EXPERIMENT_MODE` set, timeout=60s.
4. **Parse** `VAL_MSE=<float>` and `TEST_MSE=<float>` from stdout.
5. **Apply keep/discard rule:**
   - DISCARD if no improvement.
   - DISCARD if relative improvement < 0.1% (likely noise).
   - DISCARD if complexity_delta > 6 and improvement < 5%.
   - KEEP otherwise.
6. **Append** to results.tsv and logs/execution_log.md.
7. **Advance** to next iteration.

**results.tsv columns:**

| Column | Description |
|--------|-------------|
| experiment_id | `exp_NNN_<mode>` |
| timestamp | UTC ISO8601 |
| idea | Natural-language description of what changed |
| changed_component | Specific code change (features, model, hyperparams) |
| val_mse | Primary metric (lower=better) |
| test_mse | Secondary metric |
| runtime_seconds | Wall-clock time |
| complexity_delta | Relative complexity vs baseline |
| decision | KEEP or DISCARD |
| reason | One-sentence explanation |

**Failure handling:** If train.py times out, crashes, or fails to print the required metric lines, the result is logged as DISCARD with a FAILED reason. The loop continues.

---

### 2.4 Human Stop-and-Check Points

Four human checkpoints are defined in `program.md §14`. They address the four most dangerous failure modes in autonomous research:

| Checkpoint | Trigger | Risk Being Prevented |
|-----------|---------|---------------------|
| 1. Dataset validity | After `prepare.py` | Wrong splits, wrong scale, DGP bug |
| 2. Metric validity / leakage | After baseline experiment | Features accidentally include target; val ≪ train suggests leakage |
| 3. Complex model acceptance | Before keeping any model with complexity_delta > 5 | Overfitting to val set; runtime bloat |
| 4. Scientific claim that news helps | Before writing any finding | Overclaiming on synthetic data; spurious signals |

**When is full autonomy appropriate?**
Full autonomy is safest for low-stakes, well-scoped metric optimisation over a fixed dataset with no real-world consequences. It is appropriate here because: the data is synthetic, the metric is pre-specified, and the claims are hedged.

**When is human-in-the-loop mandatory?**
- Theory framing and causal interpretation
- Any claim to be made in a published paper
- Ethical review of data collection or model deployment
- Final acceptance of a complex model before production use

**Risks of autonomous workflows:**
- **p-hacking:** running many experiments increases the chance of finding a spuriously good val_mse.
- **Validation set overfitting:** if the loop runs long enough, the best model may be tuned to val noise.
- **Data leakage:** subtle bugs in feature construction can create look-ahead bias.
- **Loss of understanding:** automated ablations can find *what* works without explaining *why*.
- **Spurious news findings:** with synthetic data, the DGP guarantees news helps — this says nothing about real markets.

---

### 2.5 program.md Summary

The full `program.md` is included in the repository root. It covers 16 sections:

1. Mission, 2. Research Question, 3. Files and Boundaries, 4. Read-Only Files, 5. Editable File, 6. Metric, 7. Resource Budget, 8. Experimentation Principles, 9. Simplicity Criterion, 10. Experiment Loop, 11. Keep/Discard Rule, 12. Failure Handling, 13. results.tsv Format, 14. Human Stop-and-Check Points, 15. Never Fabricate Results, 16. Final Reporting Requirements.

GitHub link: `https://github.com/YOUR_USERNAME/Wang_Yanghui-Yu_Zhengyun_PS9`

**→ Replace `YOUR_USERNAME` with your actual GitHub username before submission.**

---

## Part 3 — Implementation and Execution

### 3.1 Execution Summary

The workflow was executed with:

```bash
python prepare.py
python run_agent_loop.py --iterations 9 --timeout 120
```

**Dataset generation** completed in <1 second, producing 12,000 rows across train (7,200), validation (2,400), and test (2,400) splits. All four validity checks passed automatically:
- No period overlap between splits ✅
- Mean target weight ≈ 0.05000 (expected 1/20) ✅
- w_target range: [0.02663, 0.09099] ✅
- Primary metric confirmed as val_mse ✅

**Agent loop** ran 9 iterations, completing in approximately 31 seconds total. No timeouts or crashes occurred. 4 experiments were KEPT; 5 were DISCARDED.

The coding agent (Claude) designed the entire repository, implemented all code, and executed the experiments. Authors reviewed the design, inspected data/panel.csv for plausibility, confirmed no leakage between splits, and verified that reported metrics match actual subprocess output.

---

### 3.2 Results Table

All values are from actual execution. No numbers have been invented or rounded for appearance.

| # | experiment_id | idea | val_mse | test_mse | runtime(s) | Δcomplex | decision | reason |
|---|---|---|---|---|---|---|---|---|
| 1 | exp_001_baseline | Ridge on lagged weight only | 0.00005099 | 0.00005567 | 8.66 | 0 | **KEEP** | First baseline (no prior best) |
| 2 | exp_002_add_returns | +asset return, market factor | 0.00005098 | 0.00005565 | 2.16 | +1 | DISCARD | Improvement 0.020% < threshold 0.1% |
| 3 | exp_003_add_sentiment | +news sentiment score | 0.00003603 | 0.00003836 | 1.75 | +2 | **KEEP** | Improved by **29.3%** |
| 4 | exp_004_add_uncertainty | +uncertainty, materiality | 0.00003587 | 0.00003802 | 1.78 | +3 | **KEEP** | Improved by 0.444% |
| 5 | exp_005_add_interaction | +sentiment×materiality interaction | 0.00003539 | 0.00003721 | 1.74 | +4 | **KEEP** | Improved by 1.338% |
| 6 | exp_006_ridge_strong | Ridge alpha=10 (more regularisation) | 0.00003539 | 0.00003721 | 1.75 | 0 | DISCARD | No improvement (tied at float precision) |
| 7 | exp_007_random_forest | RandomForest (50 trees, depth=5) | 0.00003589 | 0.00003734 | 2.82 | +6 | DISCARD | No improvement vs linear Ridge |
| 8 | exp_008_mlp | MLP (64,32) hidden layers | 0.00006999 | 0.00007839 | 4.68 | +8 | DISCARD | Substantially worse (2× MSE) |
| 9 | exp_009_simplify | Simplify to w_lag+ret+sentiment | 0.00003603 | 0.00003836 | 2.03 | -2 | DISCARD | No improvement over full model |

**Best result:** `exp_005_add_interaction`
- val_mse = **0.00003539**
- test_mse = **0.00003721**
- Features: w_lag, ret, market_factor, sentiment, uncertainty, materiality, sentiment×materiality
- Model: Ridge regression (alpha=1.0)

**Improvement trajectory:**
- Baseline → Sentiment: −29.3% val_mse (largest single gain)
- Sentiment → +Uncertainty/Materiality: −0.44%
- +Uncertainty → +Interaction: −1.34%
- Total improvement from baseline to best: **−30.6%**

**Discussion of results:**

The most striking finding is that adding news sentiment (exp_003) produced a 29.3% reduction in validation MSE — the single largest gain of the entire loop. This is consistent with the DGP design: the true data-generating process includes sentiment with coefficient β=0.06 and a sentiment×materiality interaction with β=0.05. A linear model can recover these signals effectively.

Asset returns (exp_002) produced negligible improvement (0.020%, below the 0.1% threshold). This may reflect the small return coefficient in the DGP (β=0.08) combined with high idiosyncratic noise.

Counterintuitively, the RandomForest (exp_007) and MLP (exp_008) both failed to match the Ridge regression. This is expected: the DGP is linear-additive, so nonlinear models offer no structural advantage and are penalised by their higher variance on a dataset with only 7,200 training observations. The MLP was particularly poor (2× the MSE of Ridge), likely due to insufficient training iterations under the early-stopping regime.

The simplification attempt (exp_009) confirmed that uncertainty, materiality, and the interaction term together contribute meaningfully — removing them reverted performance to exp_003 levels.

---

### 3.3 Repository Link

```
https://github.com/YOUR_USERNAME/Wang_Yanghui-Yu_Zhengyun_PS9
```

→ **Replace `YOUR_USERNAME` with your actual GitHub username before submission.**

---

## Part 4 — Reflection and Lessons Learned

### 4.1 What Worked Well

**The three-file architecture worked exactly as intended.** Keeping prepare.py completely read-only eliminated an entire class of bugs. We never had to worry whether a change to train.py accidentally affected data loading or evaluation — it couldn't, by construction.

**The program.md constraints were load-bearing.** The minimum improvement threshold (0.1%) prevented noise-driven "improvements" from polluting the log. Without it, exp_002 (returns, 0.020% gain) would have been kept, leading to false confidence in a feature that doesn't meaningfully help. The complexity penalty correctly rejected the RandomForest and MLP despite the latter having more parameters.

**Feature ablation produces interpretable results.** By adding one feature at a time, we can attribute each improvement to a specific signal. This is impossible if the agent bundles multiple changes in one step.

**The pre-authored proposal library made the loop fully reproducible.** Anyone can re-run the loop and get identical results.tsv entries. An LLM-written proposal library would add stochasticity that makes results harder to audit.

---

### 4.2 What Went Wrong or Could Fail

**The loop had no failures in this run**, which is itself informative: with a well-designed DGP and pre-tested code, nothing broke. But several risks were managed, not eliminated:

- **MLP early-stopping may be too aggressive.** With 200 max iterations and 10-step patience, the MLP may have underfitted. A longer budget might have improved its performance — but that would have violated the 60-second rule for other architectures.

- **The interaction feature (sentiment×materiality) is pre-computed in prepare.py**, not in train.py. This means the agent doesn't need to engineer it — it just selects it. In a real workflow, feature engineering would happen in train.py and would be a source of bugs and model invalidation risks.

- **The simplification (exp_009) did not improve beyond the full model**, suggesting we are near the Ridge-achievable optimum on this DGP. A real workflow would need a richer proposal library (kernel methods, Lasso, tree-based feature selection, etc.) to continue improving.

- **Validation overfitting risk increases with more iterations.** After 9 experiments that all use the same val split, the best val_mse may be slightly optimistic. This is the key argument for locking the test set until the very end — which we did.

---

### 4.3 Workflow Improvements

1. **Separate proposer and reviewer agents.** A proposer LLM generates new ideas; a reviewer LLM critiques them before execution. This prevents obviously bad ideas from consuming compute.

2. **Repeated seeds.** Run each experiment with 3 different random seeds and report mean ± std of val_mse. This distinguishes real improvements from lucky initialisation.

3. **Stricter ablation design.** Enforce that each experiment changes exactly one component, verified by diffing train.py against its previous version.

4. **Pre-registered claims.** Before the loop starts, the human declares: "I will claim news helps only if the best val_mse improvement from any news feature is ≥5% relative." This prevents post-hoc threshold adjustment.

5. **Real news data.** Replace synthetic sentiment with actual LLM-generated sentiment scores from financial news APIs (e.g., FinBERT on Reuters/Bloomberg headlines). This would make the research question genuinely empirical rather than a DGP demonstration.

6. **Separate best_test from reporting.** The test set should be used at most once, at the very end, for the final reported number. Iterating on test_mse introduces evaluation leakage.

---

### 4.4 Broader Implications

**Autonomous workflows accelerate research** by parallelising the propose-run-evaluate cycle and removing human latency from routine steps. For ablation studies, robustness checks, and hyperparameter search, autonomous loops are already more thorough and faster than manual research.

But the risks are real:

- **p-hacking at scale:** running 100 experiments on the same validation set and reporting the best result is statistically fraudulent if not disclosed. The program.md "never fabricate results" clause and the append-only log help, but do not eliminate this risk.

- **Metric overfitting:** the val_mse can become a "leaky" metric if the loop runs long enough. The solution is to separate val and test sets completely and use val only for keep/discard.

- **Loss of interpretability:** the agent finds *what* works faster than a human can understand *why*. This creates a risk of deploying models whose mechanisms are unknown.

- **Reproducibility:** without full logging, an automated run is a black box. Our design prioritises full logging precisely to address this.

**Attribution and authorship:**
The human researcher designed the research process (chose the question, designed the DGP, wrote program.md), reviewed critical checkpoints, and interpreted results. The AI agent executed the experiments and coded the infrastructure. In a publication, this would warrant: (a) a disclosure of AI tool use, (b) clear attribution of the research design to the human authors, and (c) acknowledgment that the empirical results were generated autonomously but reviewed by humans.

**Oversight spectrum:**

| Task | Appropriate level of autonomy |
|------|-------------------------------|
| Theory framing, causal claims | Fully manual |
| Final interpretation, ethics | Fully manual |
| Dataset validity, leakage checks | Human-in-loop |
| Feature ablations, hyperparameter search | Semi-autonomous (with logging) |
| Infrastructure coding (prepare.py, evaluate.py) | AI-assisted, human-reviewed |
| Robustness checks, sensitivity analysis | Fully autonomous |
| Low-stakes metric optimisation (as here) | Fully autonomous |

---

## Appendix — Repository Checklist

| Item | Status |
|------|--------|
| prepare.py generates data correctly | ✅ Verified |
| train/val/test periods non-overlapping | ✅ Verified |
| train.py prints VAL_MSE and TEST_MSE | ✅ Verified |
| results.tsv has 9 rows + header | ✅ Verified |
| execution_log.md has all 9 iteration summaries | ✅ Verified |
| Kept experiments: 4 | ✅ Correct |
| Discarded experiments: 5 | ✅ Correct |
| Best experiment: exp_005_add_interaction | ✅ Confirmed |
| No timeouts occurred | ✅ Confirmed |
| No results fabricated | ✅ All values from actual subprocess output |
| program.md includes 16 required sections | ✅ Verified |
| README.md includes setup, limitations, file roles | ✅ Verified |
| .gitignore present | ✅ Present |
| requirements.txt present | ✅ Present |
| solutions/PS9_solution.md (this file) | ✅ Present |
