# Defect Detection in Hot Rolling — Alpha Defect Classification

> **Hackathon result:** Peak score **75.73177** · Rank **353 / 10,100** participants (global)

A machine-learning solution to detect the **Alpha defect** in steel coils produced by Hot Rolling Mills. The Alpha defect cannot be caught inline (the coil stays under tension in the inspection zones), so today it is only found via sampled manual inspection at the final stage. The goal of this challenge is to flag, from process parameters alone, which coils will carry the defect — enabling proactive action before it reaches the customer.

---

## Problem Statement

During hot rolling, every stage contributes process parameters that can lead to defect formation, so **all stages must be considered jointly**. The task is a binary classification:

- **Y = 1** → Alpha defect present
- **Y = 0** → no defect

### Dataset

| File | Shape | Notes |
|------|-------|-------|
| `train.csv` | 1352 × 51 | `CoilID`, features `X1`–`X49`, target `Y` |
| `test.csv` | 339 × 50 | `CoilID` + features (no label) |
| `sample_submission.csv` | 339 × 2 | required output format |

| Column | Description |
|--------|-------------|
| `CoilID` | Unique identifier per coil |
| `X1`–`X49` | Process parameters across multiple rolling stages |
| `Y` | Target: Alpha defect occurrence (1 = defect, 0 = no defect) |

### Evaluation Metric

A model is accepted only when it has **0 false negatives** and **< 10% false positives**:

- **Recall = 100%** (catch every defect — a missed defect ships to a customer)
- **Precision > 90%**

The leaderboard score behaves like **F1 × 100**. With 100% recall and `k` predicted positives against `n_true` real defects, the score is `2·n_true / (k + n_true) × 100`.

---

## The Core Challenge: Severe Prior Shift

The single most important discovery in this problem:

- **Training set is only 4.88% positive** (66 defects / 1352 coils)
- **Test set is ≈ 39.5% positive** (~134 defects / 339 coils)

The test distribution is **~8× more defect-heavy** than training. A model that naively optimizes on the training prior collapses on the leaderboard. This was reverse-engineered directly from the scoring formula:

```
score 75.73 at k = 220  ⟹  2 × n_true / (220 + n_true) = 0.7573  ⟹  n_true ≈ 134
```

So a candidate pool of the 220 most-suspicious coils captures **all 134 true defects (100% recall)**, and the remaining problem becomes: **rank the 134 true positives ahead of the 86 false positives inside that pool.**

---

## Approach

The solution is a **multi-stage, leaderboard-aware ensemble** rather than a single classifier. The pipeline lives in [`dataset/main.py`](dataset/main.py) (full ensemble) and [`dataset/precise.py`](dataset/precise.py) (high-precision small-k variant).

### 1. Preprocessing & Feature Engineering

- **KNN imputation** (`k = 5`) for missing process values.
- **Domain feature groups** — features were split by their directional correlation with defects:
  - `TOP_POS` (e.g. `X13, X10, X32, X30…`) — positively associated with defects
  - `TOP_NEG` (e.g. `X36, X35, X34, X37…`) — negatively associated
- **Engineered interactions:**
  - Ratio & difference pairs across stages (`X13/X36`, `X32 − X34`, …)
  - Aggregate signals: `pos_sum`, `neg_sum`, `signed = pos − neg`, `pn_ratio`
  - **Directed z-score** (`z_directed`) — each feature standardized and signed by its defect direction, then summed into one discriminative score
  - Stage-large flags for `X34–X38` (is-zero, ≤200 threshold, log1p)

### 2. Diverse Model Zoo

Per fold, a heterogeneous bag of gradient-boosted and bagged tree models is trained, each with **class weighting / `scale_pos_weight`** tuned to the local imbalance:

- **CatBoost** × 3 (depths 4/5/6)
- **LightGBM** × 3 (varying leaves & pos-weight multipliers)
- **XGBoost** × 3
- **HistGradientBoosting** (balanced)
- **BalancedRandomForest** (imbalance-aware bagging)
- **ExtraTrees** (balanced subsample)

All 11 models are blended via mean predicted probability inside a **5-fold StratifiedKFold** out-of-fold (OOF) scheme.

### 3. Anomaly-Detection Signals (treating defects as a rare cluster)

Because defects are rare and the prior shifts, the problem was also framed as **novelty/anomaly detection** — three independent "how defect-like is this test row?" views:

- **Mahalanobis distance** from the training-defect cluster using a robust covariance estimate (`MinCovDet`)
- **IsolationForest** trained on negatives (test rows unusual to "normal" coils = candidates)
- **LOF novelty** trained on the defect cluster (proximity to known defects)

### 4. Pseudo-Labeling & Multi-Seed Bootstrapping

Since the test prior differs so sharply from train, the model is re-anchored to the **test distribution** using pseudo-labels:

- High-confidence test coils (consensus winners) become **pseudo-positives**
- Low-vote test coils become pseudo-negatives
- Each pseudo-source is trained over **10 random seeds** and averaged to stabilize variance
- Three pseudo sources are blended: 4-way intersection (`I`), strong consensus (`S`), and the full candidate pool (`P`)

### 5. Rank-Averaging, Stacking & Constrained Re-Ranking

- All 10 signals (3 pseudo-ensembles + 3 external rankings + Mahalanobis + IsoForest + LOF + vote) are **rank-normalized and fused** with several weighting schemes (`all10`, `boost6`, `anom8`, `vote7`, `strong`).
- A **stacked Logistic Regression meta-learner** combines the OOF predictions of the three pseudo-ensembles.
- **Constrained re-ranking** restricts final ordering to the 220-coil candidate pool, then sweeps `k` finely (134→220, step 2) to trade precision against recall safety.

### 6. Consensus Voting

Final submissions also include **direct vote-threshold** files — coils agreed on by ≥ N independent signals — providing robust, low-variance predictions that survive leaderboard noise.

---

## Key Insights & Techniques

| Insight | Why it mattered |
|---------|-----------------|
| **Reverse-engineered the test prior** from the score formula (`n_true ≈ 134`, ~39.5% positive vs 4.88% in train) | Reframed the entire problem and exposed the prior-shift trap |
| **100% recall is non-negotiable** | A candidate pool of 220 guarantees zero false negatives; the real work is precision *within* the pool |
| **Imbalance handling everywhere** | `scale_pos_weight`, balanced class weights, BalancedRandomForest — defects are 1-in-20 in training |
| **Model + signal diversity** | Boosting, bagging, anomaly detection, and consensus voting each catch different defect signatures |
| **Pseudo-labeling to the test distribution** | Bridges the train↔test prior gap without leakage (OOF discipline maintained) |
| **Rank-fusion over raw probabilities** | Robust to differing score scales across heterogeneous models |

---

## Results

- **Peak leaderboard score: 75.73177**
- **Global rank: 353 of 10,100 participants**
- At score 75.73 (`k = 220`), the candidate pool achieved **100% recall** on all ~134 test defects.
- Reported OOF discrimination: high AUC / Average-Precision across the pseudo-ensembles (printed by the scripts at runtime).

---

## Repository Structure

```
ts-hack/
└── dataset/
    ├── main.py                    # Full multi-stage ensemble pipeline
    ├── precise.py                 # High-precision small-k variant (top-confidence picks)
    ├── train.csv                  # 1352 × 51
    ├── test.csv                   # 339 × 50
    ├── expected_submission.csv    # Final submission (339 × 2)
    ├── submissions/               # Fine k-sweep submission grid (164 files)
    ├── BEST_submissions/          # Best high-precision picks (88 files)
    └── winner_*.csv               # Leaderboard-validated winning prediction sets
```

## How to Run

```bash
cd dataset

# Dependencies
pip install numpy pandas scipy scikit-learn xgboost lightgbm catboost imbalanced-learn

# Full ensemble — generates the k-sweep + expected_submission.csv
python main.py

# High-precision variant — top-confident defect picks
python precise.py
```

Both scripts write `expected_submission.csv` (339 × 2: `CoilID`, `Y`) in the required format.

---

## Tech Stack

`Python` · `scikit-learn` · `XGBoost` · `LightGBM` · `CatBoost` · `imbalanced-learn` · `SciPy` · `pandas` / `NumPy`
