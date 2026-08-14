# Contextual Bandit OPE

An offline contextual-bandit policy selection system built on the real-world
[Open Bandit Dataset](https://research.zozo.com/data.html). It trains a LightGBM reward
oracle, evaluates Epsilon-Greedy and SquareCB with matched exploration, and selects a
challenger using off-policy evaluation before testing it on an untouched holdout set.

![Contextual Bandit OPE system design](assets/system-design.png)

## Dataset

The project uses real logged bandit feedback from ZOZOTOWN's `all` campaign. Each row
contains context, the displayed action and position, its logging propensity, and a
binary click reward. The 1,374,327 Random-policy interactions are used for training,
selection, and final holdout evaluation. Separate Bernoulli Thompson Sampling logs
provide on-policy ground truth for validating the OPE estimators; they are not used to
train or select SquareCB.

## Method

1. Split logged interactions chronologically into 60% train, 20% selection, and 20%
   final holdout.
2. Train a LightGBM reward oracle to score every available action for each context.
3. Compare Epsilon-Greedy and SquareCB at matched 1%, 4%, and 6% effective exploration.
4. Estimate policy values with DM, IPS, SNIPS, and Doubly Robust through OBP.
5. Select the policy with the strongest conservative paired IPS/SNIPS confidence bound.
6. Retrain on train + selection data, recalibrate exploration, and evaluate once on the
   untouched final holdout with 95% confidence intervals and time-block bootstrap.

## Results

The experiment uses all **1,374,327** logged interactions. Off-policy policy selection
chooses **SquareCB at approximately 4% exploration** against the matched
Epsilon-Greedy 4% baseline.

| Final-holdout estimator | Relative uplift | 95% confidence interval |
| --- | ---: | ---: |
| IPS | **+1.30%** | +0.47% to +2.13% |
| SNIPS | **+1.20%** | +0.38% to +2.01% |
| Doubly Robust | **+1.04%** | +0.09% to +1.99% |

The offline conclusion is **recommend for online A/B testing**. It is not a claim of
production uplift.

## Project structure

```text
src/bandit_engine/
├── contextual.py          # reward oracle, SquareCB, matched evaluation and selection
├── ope.py                 # DM, IPS, SNIPS and Doubly Robust via OBP
├── confidence.py          # paired confidence intervals and time-block bootstrap
└── experimentation.py     # principal-challenger assignment and outcome analysis

artifacts/
├── models/                # selected SquareCB model bundle
└── results/               # official OPE and final-holdout results
```

## Setup and verification

Python 3.10 and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync --extra offline --extra dev
uv run pytest -q
uv run ruff check src tests
```

The dataset is intentionally excluded from Git. Place the converted Parquet files at:

```text
data/parquet/open_bandit_dataset/
```

The Open Bandit Dataset is released under CC BY 4.0.
