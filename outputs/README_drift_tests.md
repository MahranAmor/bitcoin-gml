# Bitcoin GML: drift tests (reference for notebook 06)

Quick scripts Adam ran on 2026-11-29. Use them as the baseline to compare notebook 06 against.
Protocol: temporal split (train steps 1-34, test 35-49), StandardScaler fit on train only, RF(500, random_state=42), F1 on the illicit class.

## Run
From the repo root (needs `data/` with the Elliptic CSVs):

    .venv/Scripts/python.exe path/to/rf_grid.py "$(pwd)"
    .venv/Scripts/python.exe path/to/drift_test.py "$(pwd)"
    .venv/Scripts/python.exe path/to/self_train.py "$(pwd)"

Full printed results are in `outputs/`.

## Results (F1 illicit)

| Test | All test | Steps 35-42 | Steps 43-49 |
|---|---|---|---|
| Baseline RF AF | 0.830 | 0.915 | 0.033 |
| Grid search (27 combos + threshold, val on 30-34) | 0.830 (best = defaults) | 0.915 | 0.033 |
| IsolationForest alone (licit-only training) | 0.000 | 0.000 | 0.000 |
| RF OR IsolationForest (top 1%) | 0.602 | 0.758 | 0.011 |
| RF retrained before every test step | 0.835 | 0.914 | 0.099 |
| Self-training on train-period unknowns (best) | 0.831 | 0.915 | 0.034 |

- IsolationForest AUC: 0.127 on 35-42 (illicit looks MORE normal than licit), 0.482 on 43-49 (chance). Catches 0 of the 166 illicit missed by RF after step 43.
- Self-training adds 17k to 92k pseudo-labels, mostly licit: no gain (confirmation bias, old patterns only).

Conclusion: the limit is concept drift after step 43, not the model or its settings. The fix is fresh labels (regular retraining, active learning).
