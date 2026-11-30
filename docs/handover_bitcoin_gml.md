# Handover: Bitcoin GML project (branch `mahran`)

**Repo:** https://github.com/ademghorbel/bitcoin-gml (branch `mahran`, created from `main`)
**Local folder:** `D:\GML-Bitcoin`
**Period covered:** 28 to 30 November 2026

---

## 1. Environment set up

| Item | State |
|---|---|
| Branch | `mahran`, created from `main` and pushed. Last pushed commit: `afa0f5e` |
| Python env | `D:\GML-Bitcoin\.venv` (Python 3.12, PyTorch 2.5.1 CUDA 12.1, PyTorch Geometric 2.8.1, scikit-learn, networkx, gensim, jupyter). Ignored by git |
| GPU | RTX 4050 Laptop (6 GB), detected by PyTorch |
| Jupyter kernel | **"GML-Bitcoin (.venv)"** (`gml-bitcoin`). Select it in VS Code. The default `python3` kernel points to the system Python, not the venv |
| Data | Elliptic dataset downloaded from Kaggle into `data/elliptic_bitcoin_dataset/` (ignored by git) |

Run a notebook from the command line:
```
cd notebooks
..\.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=gml-bitcoin <notebook>.ipynb
```

---

## 2. Work done

### 2.1 Notebook 04: GNN depth test (new Phase E) and local re-run
- **Phase E** compares 1, 2 and 3 GNN layers (GCN, GraphSAGE, GAT, AF features, 5 seeds, same protocol as Phase C). Results in `results/profondeur_gnn.csv`.
- The whole notebook was **re-run locally on GPU**. The results match the Kaggle run within one standard deviation, with the same ranking.

| Model | 1 layer (test F1) | 2 layers | 3 layers |
|---|---|---|---|
| GCN | 0.303 | **0.636** | 0.576 |
| GraphSAGE | 0.343 | **0.685** | 0.687 |
| GAT | 0.328 | **0.598** | 0.592 |

**Conclusion:** 2 layers is the right choice. A 3rd layer brings nothing and hurts GCN (over-smoothing). With 1 layer the model is almost linear (no hidden layer) and underfits.

New Phase C results (local re-run): GraphSAGE AF 0.692 ± 0.018 (Kaggle 0.679), GCN AF 0.650 (0.648), GAT AF 0.592 (0.603), GraphSAGE LF 0.624 (0.659), GAT LF 0.549 (0.553), GCN LF 0.486 (0.470).

### 2.2 Overfitting check (`overfit_check.py`)
F1 on train, OOB (out-of-bag), validation (steps 30–34) and test, for the hybrid model and its baselines. Output: `outputs/overfit_check.txt`, `results/overfit_check.csv`.

| Model | Train | OOB | Val | Test 35–42 | Test 43–49 |
|---|---|---|---|---|---|
| RF on AF | 1.000 | 0.959 | 0.971 | 0.914 | 0.033 |
| RF on centralities only | 0.974 | 0.680 | 0.077 | 0.019 | 0.018 |
| RF on GraphSAGE embedding only | 1.000 | 0.932 | 0.953 | 0.680 | 0.012 |
| Hybrid: RF on AF + embedding | 1.000 | 0.954 | 0.973 | 0.912 | 0.033 |

- The hybrid model **does not overfit** (same gaps as RF on AF).
- **Centralities alone overfit clearly.**
- **Small leak:** the GraphSAGE embedding was trained with the labels of steps 1–34, validation included, so its validation score is optimistic.
- **The collapse after step 43 is concept drift, not overfitting:** all models fail at the same step, and simpler models do not fail less.

### 2.3 Label propagation, overfitting check
The harmonic function has no learned parameters, so it cannot overfit. With 50% of each step's labels revealed (3 seeds), F1 on hidden labels: steps 1–34 **0.713**, 35–42 **0.578**, 43–49 **0.546**, stable across seeds (± 0.01–0.03). It does not collapse after step 43 because it uses labels from the same step. The script `harmonic_check.py` was a temporary file and is **not in the repo**; notebook 06 now covers this.

### 2.4 Report v2
- `bitcoin_gml_report_v2.pdf` (4 pages): the original report plus a new **section 5** (depth test, overfitting check, drift tests, label propagation), and updated limits and conclusion. The original `bitcoin_gml_report.pdf` is unchanged.
- The Word source was not available, so the report was rebuilt in HTML with the same style. Source: `report_src/report.html` and figures. To regenerate it, print the HTML to PDF with Edge headless.

### 2.5 Graph explorer
`explorer.html` + `data.js` (from `Elliptic Explorer.zip`) show each time step, true labels vs Random Forest results, and per-step stats. Serve it locally:
```
.venv\Scripts\python -m http.server 8765 --bind 127.0.0.1
```
Then open http://127.0.0.1:8765/explorer.html. Worth looking at: steps 42 vs 43 in "RF result" mode (the drift is visible).

### 2.6 Notebook 06: label propagation (requested by the professor)
`notebooks/06_propagation_labels.ipynb`, built by `tools/build_nb06.py` and executed. Also sent separately as `label_propagation_elliptic.md`.

- **Part 0:** a 4-node example. **0 edges connect two time steps**, so label propagation alone can never reach the future (F1 = 0). Our implementation matches NetworkX on 99.7% of nodes.
- **Part A, no test labels:** RF on AF + label propagation smoothing (Correct & Smooth), α = 0.1 chosen on validation: F1 **0.832** vs 0.830. Minimal gain.
- **Part B, labelling budget** (F1 on steps 43–49):

| Model | 10% revealed | 30% | 50% |
|---|---|---|---|
| Label propagation alone | 0.025 | 0.477 | 0.492 |
| RF on AF (past labels only) | 0.028 | 0.021 | 0.040 |
| RF on AF + label propagation | 0.029 | 0.021 | 0.040 |
| **RF on AF retrained** | **0.417** | **0.533** | **0.553** |
| RF on AF retrained + label propagation | 0.373 | 0.514 | 0.530 |

- **Part C:** final benchmark of all models, saved in `results/tableau_final_06.csv`.

**Conclusion:** label propagation works but does not beat a Random Forest on neighbour features. Against the drift after step 43, **fresh labels** are what helps (10% of labels: 0.03 → 0.42 with a retrained RF).

---

## 3. Key answers from the discussion

- **Task type:** node classification (each transaction = a node; illicit vs licit), binary and inductive (test steps never seen).
- **Why a Random Forest baseline:** it is the course's TP pipeline and the reference in the Elliptic paper. It is strong on tabular features and works with default settings (the grid search found the defaults best). Keeping the same model while changing only the features measures exactly what each use of the graph adds.
- **Direct vs indirect neighbours:** the project uses both. AF uses 1 hop, GNNs 2 hops, DeepWalk/node2vec up to about 5 hops, global centralities the whole step. **Direct neighbours help most** (AF: 0.796 → 0.830). Indirect ones add little or nothing.
- **Local propagation:** the GNNs propagate locally (2 hops). Label propagation runs until convergence over the whole time step. Nothing ever crosses time steps.
- **Mixing time steps in train/test:** a random split across all steps would be **data leakage** (training on the future). The honest version is a **labelling budget**, done in notebook 06 Part B.

---

## 4. Recommendation: labelling the unknown transactions (77%)

Not implemented yet. Proposed as **notebook 07**:
1. **Main classifier:** RF on AF trained on all labelled transactions (steps 1–49). There is no drift problem, because the unknowns are in the same steps as the labelled ones. Estimate its quality with 5-fold cross-validation stratified by step.
2. **Second opinion:** label propagation from the known labels of the same step. RF and label propagation agreeing = more trust.
3. **Three output classes:** illicit (confident), licit (confident), **uncertain**. Choose the thresholds so the confident classes have high precision (≥ 0.95).
4. **Adversarial validation:** check whether labelled and unknown transactions can be told apart. If they can, the unknowns are different and the labels deserve less trust.
5. **Do not** retrain on these pseudo-labels (self-training gave no gain: 0.831 vs 0.830), and **do not** present them as true labels. The best use is to **rank unknown transactions for analyst review** (active learning).

---

## 5. Repository state

**Committed and pushed on `mahran` (`afa0f5e`):**
- notebook 04 (Phase E + re-run) and `results/res_*.csv`, `results/profondeur_gnn.csv`, `results/overfit_check.csv` ;
- `overfit_check.py`, Adam's drift scripts (`drift_test.py`, `rf_grid.py`, `self_train.py`) and `outputs/` ;
- `bitcoin_gml_report.pdf`, `bitcoin_gml_report_v2.pdf`, `report_src/`.

**Not committed yet:**
- `notebooks/06_propagation_labels.ipynb`, `tools/build_nb06.py` ;
- `results/propagation_budget.csv`, `results/tableau_final_06.csv`, `results/res_rf_af_lp_lissage.csv` ;
- `data.js`, `explorer.html`, `Elliptic Explorer.zip`, `bitcoin_gml_drift_tests.zip` (zips can stay out).

---

## 6. Things to watch

1. **README:** unzipping `bitcoin_gml_drift_tests.zip` overwrites the main `README.md` with the drift-test README. It was restored; the drift README is kept as `outputs/README_drift_tests.md`. Be careful if you unzip it again.
2. **Notebook builder:** notebooks 01–05 are generated by `tools/build_notebooks.py`. **Phase E was added directly in notebook 04, not in the builder.** Regenerating with the builder would remove it.
3. **Notebook 05:** not re-run. On its next run, its final table will include the new `res_rf_af_lp_lissage.csv` row, filed under "1. Classique" (notebook 05 doesn't know the label propagation family).
4. **Table 1 of the report** keeps the Kaggle GNN numbers, to stay consistent with notebook 05 and Figure 2.
5. **Local web server** for the explorer: started during the session. Stop it when no longer needed.

---

## 7. Suggested next steps
1. Commit and push notebook 06 and its results to `mahran`.
2. Build notebook 07 (labelling the unknowns, section 4).
3. Optionally add a ranking test: how many illicit transactions are in the top 1% of label propagation scores vs random, to measure its value for analyst review.
4. Re-run notebook 05 so its final table includes the new results, or add the label propagation family to it.
5. Add Phase E to `tools/build_notebooks.py` so it survives a rebuild.
