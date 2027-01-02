# leakgap: design

Status: approved 2026-12-24. `leakgap` is a working name; it was unclaimed on PyPI on 2026-12-24.

## Purpose

`leakgap` is a Python library that measures how much each kind of data leakage inflates a model's score. It retrains the user's own model with and without each leak and reports the difference:

```text
leak             clean   leaky   gap      95% interval     result
groups           0.72    0.95    +0.23    +0.18 to +0.28   INFLATED
scale            0.72    0.72    +0.00    -0.01 to +0.01   NO EFFECT SEEN
smote            0.72    0.79    +0.07    +0.03 to +0.11   INFLATED
temporal         -       -       -        -                NOT TESTED: pass time=
```

(Example numbers.)

The user asked for a library that covers leakage across machine learning, including computer vision, and is useful in research. They also want it to be downloaded more than mlbench-lite. Our reading, still to be confirmed, is that they want researchers to cite it too.

Existing leakage tools mostly look for warning signs. Of the five we read, `leakage-check` measures inflation, for shared groups only, and `Leakly` tests a whole pipeline by shuffling labels.

## Goals

- Measure the 12 leaks listed below, always by comparing scores on the same test rows.
- Work with any model: scikit-learn pipelines directly, and anything else (PyTorch, Keras) through one function.
- Say which leaks were not tested and why.
- Produce a table that can go into a paper.

## Non-goals

- Scanning source code or notebooks. Several tools already do this.
- Detecting LLM benchmark contamination or overlap with a pretraining set. Users cannot retrain those models, so there is nothing to measure.
- A command line tool. The input is a model, which is easiest to pass in Python.
- Fixing the user's split or pipeline for them.

## Failure conditions

- It reports a leak in clean data more often than its 95% interval implies.
- A user reads "not tested" or "no effect seen" as "leak-free".
- It compares scores from different test rows, so the gap reflects an easier test set.

## Approaches considered

| Approach | Trade-off |
|---|---|
| Scanner: look for warning signs | Fast, but close to what already exists |
| Measurer: retrain with and without each leak | Strong evidence, but slow for large models |
| Audit: scan everything, measure where possible | Broadest, and the most work |

The user chose the measurer.

## How the measurement works

Each repeat picks one set of test rows. Every version of the model is scored on those same rows, so only the training data or the fitting procedure changes.

### Leaks caused by the split

1. Pick test rows. When rows are related (same patient, for example), take about half of each chosen group and leave the rest as related rows. A row with no relatives goes straight to the test set.
2. The clean pool is every other row that breaks none of the rules the user supplied. Train the clean model on all `n` rows in it.
3. For each leak, take the rows whose only problem is that leak. Add them to the clean pool and draw `n` rows at random. This imitates a careless random split at the same training size. Train the leaky model on it.
4. The gap is the leaky score minus the clean score.

One clean model is shared by all these comparisons, so the cost is `repeats x (1 + number of leaks)` fits.

Spatial test rows come from one connected area (the rows nearest a random point), of which about half are tested. Scattered test squares were tried first: with 2,000 or more points and a radius of 0.5 on a 10 x 10 map, they ruled out so many rows that no split was usable.

### Leaks caused by the pipeline

The training and test rows stay the same. One step (a scaler, imputer, feature selector or resampler) is fitted on training and test rows together, while every other step is fitted correctly. A resampler can create synthetic rows from test rows; the original test rows are then removed from training, and training is cut to the clean model's class counts.

### Uncertainty

Repeats share data, so an ordinary t-interval would be too narrow. We use the corrected resampled t-interval from Nadeau and Bengio, "Inference for the Generalization Error" (2003, doi:10.1023/a:1024068626366), with variance `(1/J + n_test/n_train) * S^2` over `J` paired gaps. It is an approximation for this design, so the test suite checks its false alarm rate directly. A trial simulation on 2026-12-24 (300 rows, 10 repeats) gave at most 0.5% false alarms over 200 clean datasets per model. It flagged strong planted leaks in 98% to 100% of runs, but a mean gap of 0.11 with logistic regression in only 34%. The interval is cautious, so `NO EFFECT SEEN` can hide a real leak in small datasets.

## Leaks covered

Codes are from Kapoor and Narayanan (2023), PMC10499856. The report prints them.

| Leak | Code | What the user supplies |
|---|---|---|
| No separate test set | L1.1 | nothing |
| Exact duplicates | L1.4 | nothing |
| Near-duplicates | L1.4 | `embeddings=` |
| Preprocessing on all data | L1.2 | a pipeline |
| Resampling before the split | L1.2 | a pipeline with a resampler |
| Feature selection on all data | L1.3 | a pipeline with a selector |
| Tuning on the test set | none | `param_grid=` |
| Suspect features | L2 | `suspect=["column"]` |
| Training on the future | L3.1 | `time=` |
| Overlapping windows | L3.1 | `time=` and `gap=` |
| Shared patient, user or device | L3.2 | `groups=` |
| Nearby locations | L3.3 | `coords=` and `radius=` |

`groups=` also covers augmented copies (pass the source image ID), similar proteins or molecules (pass cluster IDs) and crops or slices of one scan. Recommender timelines use `time=`.

For suspect features, the gap is the score with the columns minus the score after shuffling them. Shuffling removes their information but keeps the table's shape, so pipelines that name columns still run. A legitimate strong feature also produces a gap, so the result is always `REVIEW`.

Graph link prediction is left for version 2. It needs access to the message-passing graph, which this interface does not have.

## Interface

```python
from leakgap import measure

# scikit-learn or imbalanced-learn pipeline
report = measure(pipe, X, y, scoring="roc_auc", groups=patient_id)

# any other model: return predictions for X_test
def fit_predict(X_train, y_train, X_test): ...
report = measure(fit_predict, X, y, scoring=accuracy_score, groups=patient_id)

print(report)
report.to_frame()   # pandas DataFrame, which already exports to LaTeX and CSV
```

- `X` can be a DataFrame or any array that accepts integer indexing, including an array of image paths.
- With a function, `scoring` is a callable taking `(y_true, y_pred)`, where higher is better. Pipeline steps, tuning and suspect features are reported as `NOT TESTED`, because the library cannot see inside the function.
- `leaks=` limits which leaks run. `repeats=` defaults to 10. `random_state=` makes a run repeatable.
- The planned number of fits is shown before training starts.

## Results

| Result | Meaning |
|---|---|
| `INFLATED` | The whole interval is above zero |
| `LOWERED` | The whole interval is below zero |
| `NO EFFECT SEEN` | The interval includes zero |
| `NONE FOUND` | No related rows exist, for example no duplicates |
| `REVIEW` | A person has to decide |
| `NOT TESTED` | An input is missing or too few rows remain; the reason is printed |

`INFLATED` describes what a leak would do to this model on this data. It does not say the user's own split or pipeline has that leak. The report prints this above its closing line.

The report always ends with a line saying that leaks marked `NOT TESTED`, and leaks nobody described to the tool, may still be present.

Mismatched lengths, missing values in `groups`, `time` or `coords`, and unknown leak names raise an error before any training. An exception inside the user's model is passed through unchanged.

## How we will know it works

1. Planted leaks: for each leak, a synthetic dataset where it is known to matter must return `INFLATED`.
2. False alarms: across 200 synthetic datasets with no leak, at most 10% may return `INFLATED` or `LOWERED`.
3. Same test rows: a test asserts that both models in every split and pipeline comparison are scored on identical rows.
4. Real data: on the 3,064-slice, 233-patient brain tumor MRI set, shared patients must show clear inflation. The `leakage-check` README reports 0.72 against 0.95 there. Our design differs, so the numbers need not match. Status: skipped, not run on the real data. `benchmarks/real_data.py` covers five other public datasets, including one with several recordings per person.

## Settled by us, open to change

- The library gets its own repository, separate from the portfolio and from mlbench-lite.
- Python 3.10 or later, with numpy, pandas, scipy and scikit-learn. imbalanced-learn is needed only if the user's pipeline already uses it.
- MIT license, matching mlbench-lite.
- When `time=` is given, the test rows come from a window in the middle of the timeline, so that there are future rows to leak.
- Tuning compares settings chosen on held-out training rows with settings chosen by test score. The held-out rows are drawn three times under the same rules as the main split, so duplicates, groups, time and location cannot leak into the choice. Both settings are scored on the same test rows.
- When `groups=` is combined with `time=` or `coords=`, at most half of the groups in the test area are tested. Otherwise repeated visits leave no unseen groups to train on.
- Taking half of each group leaves fewer related rows in training than an 80/20 random split would, so group gaps will usually be understated. The documentation will say so.

## Left to the builder

File layout, how near-duplicate search is done, the default similarity threshold, and the wording of messages.

## Afterwards

Running `leakgap` on well-known public datasets could become a paper. That is a separate project with its own research plan.
