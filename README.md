# Bitcoin GML: illicit transaction detection, from centralities to GNNs

Graph Machine Learning course project on the [Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) (203,769 Bitcoin transactions, 234,355 flows, 49 time steps). Node classification (illicit vs licit) with a time split: train on steps 1 to 34, test on steps 35 to 49. Score: F1 of the illicit class.

## Notebook
Everything is in one executed notebook (in French): [`notebooks/00_projet_complet.ipynb`](notebooks/00_projet_complet.ipynb).

| Part | Content |
|---|---|
| 1 | Exploration of the graph |
| 2 | Centralities and Random Forest |
| 3 | DeepWalk and node2vec |
| 4 | GCN, GraphSAGE, GAT |
| 5 | Hybrid: GNN embedding and Random Forest |
| 6 | Label propagation |
| 7 | Label propagation against GNN, edge direction |
| 8 | Retraining and cutoff after step 43 |
| 9 | Labelling the unknown transactions |

Parts 1 to 7 were run on Kaggle (GPU), parts 8 and 9 locally (CPU).

## Main results
No test label used:

| Method | Illicit F1 |
|---|---|
| Centralities alone | 0.020 |
| DeepWalk / node2vec alone | 0.000 |
| Label propagation alone | 0.000 |
| Best GNN (GraphSAGE AF, 5 seeds) | 0.690 ± 0.014 |
| RF on the transaction's own features (LF) | 0.794 |
| RF on own and neighbour features (AF) | 0.827 |
| RF AF + label propagation smoothing | 0.829 |
| Hybrid: RF AF + GraphSAGE embedding | 0.830 |

- The signal is mostly in the transaction itself. Neighbour features add +0.033; the last two rows are too close to RF AF to count as gains.
- No edge links two time steps, so embeddings and label propagation alone cannot reach the test steps.
- A model trained once on steps 1 to 34 fails after the dark market shutdown (step 43): RF AF goes from 0.914 to 0.032. Retraining before each step with a cutoff picked on recent steps recovers 0.55 to 0.60 on steps 43 to 49, mostly on steps 48 and 49. The cutoff windows were compared after seeing the results.
- When part of the test labels is revealed (10, 30, 50%), the order is RF > GNN > label propagation over steps 35 to 49. Those scores do not compare with the table above.

## 3D demo
Open `viz/explorer3d.html` in a browser (works offline). It shows one step or all 49 stacked, coloured by the truth, by a model never updated, or by a model kept up to date. It needs `viz/data.js`, `viz/extra.js` and `viz/layout3d.js`, which are built from the dataset:
```
.venv\Scripts\python tools\export_viz.py
.venv\Scripts\python tools\export_extra.py
npm install d3-force-3d
node tools\layout3d.mjs viz
```
`viz/three.bundle.js` is [three.js](https://threejs.org) (MIT) with its orbit controls.

## Run
```
python -m venv .venv && .venv\Scripts\pip install pandas numpy scipy networkx scikit-learn matplotlib gensim torch torch_geometric jupyter kaggle
.venv\Scripts\kaggle datasets download -d ellipticco/elliptic-data-set -p data --unzip
```
To run the notebook on Kaggle: `python kaggle/make_runner.py notebooks/00_projet_complet.ipynb`, then `kaggle kernels push -p kaggle/run`.

The dataset is CC BY-NC-ND and is not in this repository. `viz/data.js` holds only its transaction ids, labels and links, for the demo: do not redistribute it.

Authors: Mohamed Adam Ghorbel, Mahran Amor
