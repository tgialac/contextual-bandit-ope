# Contextual Bandit OPE

An offline contextual-bandit policy selection system built on the real-world
[Open Bandit Dataset](https://research.zozo.com/data.html). It trains a LightGBM reward
model, evaluates Epsilon-Greedy and SquareCB with matched exploration, and selects a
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
2. Train a LightGBM reward model to score every available action for each context.
3. Compare Epsilon-Greedy and SquareCB at matched 1%, 4%, and 6% effective exploration.
4. Estimate policy values with DM, IPS, SNIPS, and Doubly Robust through OBP.
5. Select the policy with the strongest conservative paired IPS/SNIPS confidence bound.
6. Retrain on train + selection data, recalibrate exploration, and evaluate once on the
   untouched final holdout with 95% confidence intervals and time-block bootstrap.
7. Reject a challenger only when policy selection or diagnostics fail, or when the
   principal comparison shows evidence of harm. Use a guarded A/B test when the
   principal comparison is inconclusive or temporal drift is present, and a standard
   A/B test after clean non-inferiority evidence.

The production-safety check follows high-confidence policy-improvement practice: use
the lower confidence bound of challenger minus principal, rather than the point
estimate alone. A configurable non-inferiority margin represents the largest acceptable
absolute click-rate loss and must be chosen before inspecting the final holdout. Its
default is zero. Both the ordinary paired interval and the time-block bootstrap interval
must pass for a standard test. Inconclusive evidence is not treated as proof of harm:
it triggers a guarded test with limited exposure, pre-declared online guardrails, and a
kill switch. Temporal drift also routes the decision to this guarded mode by default.

This design is motivated by
[High-Confidence Off-Policy Evaluation](https://doi.org/10.1609/aaai.v29i1.9541),
[Safe Policy Improvement with Baseline Bootstrapping](https://proceedings.mlr.press/v97/laroche19a.html),
and the general requirement that a non-inferiority margin be justified before testing
described in the
[FDA non-inferiority guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/non-inferiority-clinical-trials).

## Results

The experiment uses all **1,374,327** logged interactions. Policy selection chooses
**SquareCB at approximately 4% exploration**. It passes the matched Epsilon-Greedy
comparison:

| Final-holdout estimator | Relative uplift | 95% confidence interval |
| --- | ---: | ---: |
| IPS | **+1.30%** | +0.47% to +2.13% |
| SNIPS | **+1.20%** | +0.38% to +2.01% |
| Doubly Robust | **+1.04%** | +0.09% to +1.99% |

The production-principal comparison is positive at the point estimate but does not pass
the zero-loss non-inferiority gate:

| Estimator | Absolute uplift vs principal | Paired 95% CI | Time-block 95% CI |
| --- | ---: | ---: | ---: |
| IPS | +0.00223 | -0.00070 to +0.00517 | -0.00146 to +0.00607 |
| SNIPS | +0.00235 | -0.00062 to +0.00532 | -0.00129 to +0.00612 |

Temporal drift is also detected: the final reward rate shifts by **19.0%** relative to
selection and the final reward-model mean has **15.0%** relative bias. The offline
decision is therefore **recommend a guarded online A/B test**, not unrestricted rollout:
start with limited exposure, monitor a pre-declared principal-relative guardrail, and
stop automatically on evidence of harm. The available logs support testing SquareCB but
do not yet support claiming it is non-inferior to the production principal.

## Project structure

```text
src/bandit_engine/
├── contextual.py          # reward model, SquareCB, matched evaluation and selection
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
