# Bitcoin GML: illicit transaction detection, from centralities to GNNs

Graph Machine Learning course project on the [Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) (203k Bitcoin transactions, 49 time steps). Node classification (illicit vs licit) with a temporal split: train on steps 1-34, test on steps 35-49.

| Notebook | Method | Best illicit F1 |
|---|---|---|
| 01_exploration | graph stats, homophily, visualisation | |
| 02_classique_centralites | centralities + Random Forest, label propagation | RF all features 0.830 |
| 03_embeddings_node2vec | DeepWalk / node2vec + RF | LF + DeepWalk 0.802 |
| 04_gnn_gcn_sage_gat | GCN, GraphSAGE, GAT (5 seeds, Kaggle GPU) | GraphSAGE 0.679 ± 0.009 |
| 05_hybride_final | GNN embeddings + RF, final comparison | LF + GraphSAGE emb 0.818 |

Defense notes and expected questions: [SOUTENANCE.md](SOUTENANCE.md).

## Run
```
python -m venv .venv && .venv\Scripts\pip install pandas numpy networkx scikit-learn matplotlib gensim torch torch_geometric jupyter kaggle
.venv\Scripts\kaggle datasets download -d ellipticco/elliptic-data-set -p data --unzip
```
Then open the notebooks in order. Notebook 04 runs on Kaggle GPU via `python kaggle/make_runner.py notebooks/04_gnn_gcn_sage_gat.ipynb` and `kaggle kernels push -p kaggle/run`.

Authors: Mohamed Adam Ghorbel, Mahran Amor
