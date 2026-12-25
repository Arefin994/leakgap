# leakgap

leakgap measures how much each kind of data leakage inflates your model's score. It retrains your own model with and without each leak, scores both versions on the same test rows, and reports the difference with a 95% interval.

## Example

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from leakgap import measure

# 60 patients with 5 scans each. Scans of one patient look alike and share a label.
rng = np.random.default_rng(0)
patient = np.repeat(np.arange(60), 5)
label = rng.integers(0, 2, 60)
X = rng.normal(size=(60, 10))[patient] + 0.3 * rng.normal(size=(300, 10))
X[:, 0] += label[patient]
y = label[patient]

model = make_pipeline(StandardScaler(), KNeighborsClassifier(3))
report = measure(model, X, y, scoring="accuracy", groups=patient, random_state=0)
print(report)
```

```text
leak                            code  clean  leaky     gap  95% interval      result
no_test_set                     L1.1  0.582  0.933  +0.352  +0.231 to +0.472  INFLATED
exact_duplicates                L1.4      -      -       -  -                 NONE FOUND
near_duplicates                 L1.4      -      -       -  -                 NOT TESTED: pass embeddings=
preprocessing (standardscaler)  L1.2  0.582  0.593  +0.012  -0.020 to +0.044  NO EFFECT SEEN
resampling                      L1.2      -      -       -  -                 NOT TESTED: no such step in the pipeline
selection                       L1.3      -      -       -  -                 NOT TESTED: no such step in the pipeline
tuning                          -         -      -       -  -                 NOT TESTED: pass param_grid=
suspect                         L2        -      -       -  -                 NOT TESTED: pass suspect=
temporal                        L3.1      -      -       -  -                 NOT TESTED: pass time=
windows                         L3.1      -      -       -  -                 NOT TESTED: pass time= and gap=
groups                          L3.2  0.582  0.905  +0.323  +0.238 to +0.408  INFLATED
spatial                         L3.3      -      -       -  -                 NOT TESTED: pass coords= and radius=

INFLATED means this leak would raise this model's score. It does not mean your own split or pipeline has it.
Leaks marked NOT TESTED, and leaks nobody described to leakgap, may still be present.
```

This model scores 0.90 if scans of the same patient sit in both training and test data. On patients it has never seen, it scores 0.58.

## Install

```
pip install leakgap
```

It needs Python 3.10 or later.

## What it measures

Codes are from Kapoor and Narayanan, [Leakage and the reproducibility crisis in machine-learning-based science](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/) (2023).

| Leak | Code | What you pass |
|---|---|---|
| `no_test_set` | L1.1 | nothing |
| `exact_duplicates` | L1.4 | nothing |
| `near_duplicates` | L1.4 | `embeddings=`, and optionally `similarity=` (cosine, 0.95 by default) |
| `preprocessing` | L1.2 | a pipeline with scalers, imputers or encoders |
| `resampling` | L1.2 | an imbalanced-learn pipeline with SMOTE or similar |
| `selection` | L1.3 | a pipeline with a feature selector |
| `tuning` | none | `param_grid=` |
| `suspect` | L2 | `suspect=["column"]` for features that may give away the answer |
| `temporal` | L3.1 | `time=` |
| `windows` | L3.1 | `time=` and `gap=`, for example `gap="7D"` |
| `groups` | L3.2 | `groups=` |
| `spatial` | L3.3 | `coords=` and `radius=`, in the same units |

`groups=` handles any rows that belong together: patients, users, devices, slices of one scan, augmented copies of one image, or clusters of similar proteins.

## PyTorch, Keras and other models

Pass a function that trains on the first two arguments and returns predictions for the third. `scoring` is then a function of the true and predicted values, where higher is better.

```python
from sklearn.metrics import accuracy_score

def fit_predict(X_train, y_train, X_test):
    net = train_my_network(X_train, y_train)
    return net.predict(X_test)

measure(fit_predict, image_paths, labels, scoring=accuracy_score, groups=patient, repeats=5)
```

`X` can be an array of file paths. leakgap cannot see inside a function, so it skips preprocessing, resampling, selection, tuning and suspect features.

## Reading the results

| Result | Meaning |
|---|---|
| `INFLATED` | The leak raises the score: the whole interval is above zero |
| `LOWERED` | The leak lowers the score: the whole interval is below zero |
| `NO EFFECT SEEN` | The interval includes zero |
| `NONE FOUND` | Your data has no rows with this problem |
| `REVIEW` | You decide whether the feature is legitimate |
| `NOT TESTED` | Something was missing; the reason is printed |

`report.to_frame()` returns a pandas DataFrame, so `report.to_frame().to_latex()` gives you a table for a paper. LaTeX export needs Jinja2: `pip install leakgap[latex]`.

## Limits

- leakgap has only been checked on synthetic data so far, not on a published dataset.
- `INFLATED` tells you what a leak would do to this model. It does not tell you that your own split or pipeline has the leak.
- `NO EFFECT SEEN` can hide a real leak in a small dataset. The interval is cautious: checking `groups` and `preprocessing` with logistic regression on 200 clean datasets gave no false alarms, and the price is that it misses small effects.
- Gaps for groups are usually understated, because about half of each test group is used for testing. An 80/20 random split leaves more of the group in training.
- The tuning gap can never be negative, since it compares the best test score with the score of the setting chosen on held-out training rows.
- The `no_test_set` gap is understated too. The leaky model trains on most of the test rows, not all of them, because both models get the same number of rows.
- `random_state` fixes leakgap's own choices. Set the seed of your model as well if you need identical numbers on every run.
- With `groups=` plus `time=` or `coords=`, only about 10% of rows are tested, so that enough unseen groups remain for training.
- For image files, `exact_duplicates` compares paths. Pass `embeddings=` to compare the images themselves.
- Split and pipeline leaks need `repeats x (1 + number of leaks)` training runs, and tuning needs `repeats x 4` runs per setting. leakgap prints the total before it starts. Use `leaks=[...]` or a lower `repeats=` for slow models.
- It does not cover graph link prediction, or test data that was in a pretrained model's training set.

## How it works

Each repeat picks test rows, then sorts every other row by which leaks it would cause. The clean model trains on rows that cause none. The leaky model trains on the same number of rows, drawn at random from the clean rows plus the rows that cause one leak. For pipeline leaks the rows stay the same, and one step is fitted on training and test rows together.

Intervals use the corrected resampled t-test of Nadeau and Bengio, [Inference for the generalization error](https://doi.org/10.1023/a:1024068626366) (2003).

## Related tools

[leakage-check](https://github.com/rkparikh77/leakage-check) also measures inflation, for shared groups. [Leakly](https://github.com/DeMONLab-BioFINDER/Leakly) tests a whole pipeline by shuffling labels. [leaklens](https://github.com/eyadstein/leaklens) scans data and code for warning signs without training a model.

## License

MIT
