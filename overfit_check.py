"""Overfitting check for notebook 05 (hybrid RF + GNN embeddings) and its baselines.

For each feature set, same RF as the notebooks (500 trees, random_state=42, StandardScaler fit on train only):
  - train  : F1 on the training steps 1-34 (resubstitution, a fully grown RF is always close to 1.0)
  - OOB    : out-of-bag F1 on steps 1-34 (each tree scored on the rows it did NOT see: honest in-sample estimate)
  - val    : fit on steps 1-29, score on steps 30-34 (unseen, near-future)
  - test   : fit on steps 1-34, score on 35-49, split into 35-42 and 43-49 (dark market shutdown)
Gaps: train-OOB = memorisation, OOB-val = time shift, val-test(35-42) = generalisation, 35-42 vs 43-49 = concept drift.

Usage (repo root):  .venv/Scripts/python.exe overfit_check.py "$(pwd)"
"""
import sys, glob, os, time, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
DATA = os.path.dirname(glob.glob(f'{ROOT}/data/**/elliptic_txs_features.csv', recursive=True)[0])
RES = f'{ROOT}/results'

f = pd.read_csv(f'{DATA}/elliptic_txs_features.csv', header=None)
f.columns = ['txId', 't'] + [f'l{i}' for i in range(93)] + [f'a{i}' for i in range(72)]
c = pd.read_csv(f'{DATA}/elliptic_txs_classes.csv')
df = f.merge(c, on='txId', how='left')               # keep original row order = order of emb_gnn_best.npy
df['y'] = df['class'].astype(str).map({'1': 1, '2': 0, 'unknown': -1})
LF = [f'l{i}' for i in range(93)]
AF = LF + [f'a{i}' for i in range(72)]

H = np.load(f'{RES}/emb_gnn_best.npy')
gnn = open(f'{RES}/emb_gnn_best.txt').read().strip()
cent = df[['txId']].merge(pd.read_csv(f'{RES}/centralites.csv'), on='txId', how='left').drop(columns='txId').values

lab = df.y.values != -1
t, y = df.t.values, df.y.values
m_tr, m_fit, m_val = lab & (t <= 34), lab & (t <= 29), lab & (t >= 30) & (t <= 34)
m_te, m_pre, m_post = lab & (t >= 35), lab & (t >= 35) & (t < 43), lab & (t >= 43)

SETS = {
    'RF LF': df[LF].values,
    'RF AF': df[AF].values,
    'RF centralites seules': cent,
    f'RF emb {gnn} seul': H,
    f'RF LF + emb {gnn}': np.hstack([df[LF].values, H]),
    f'RF AF + emb {gnn}': np.hstack([df[AF].values, H]),
}

def rf(X, m, oob=False):
    sc = StandardScaler().fit(X[m])
    model = RandomForestClassifier(500, n_jobs=-1, random_state=42, oob_score=oob).fit(sc.transform(X[m]), y[m])
    return model, sc

rows = []
for name, X in SETS.items():
    t0 = time.time()
    X = np.asarray(X, dtype=np.float32)
    model, sc = rf(X, m_tr, oob=True)
    pred = model.predict(sc.transform(X))
    oob_pred = model.oob_decision_function_.argmax(1)
    m_v, sc_v = rf(X, m_fit)
    val_pred = m_v.predict(sc_v.transform(X[m_val]))
    r = dict(modele=name,
             train=f1_score(y[m_tr], pred[m_tr]),
             oob=f1_score(y[m_tr], oob_pred),
             val_30_34=f1_score(y[m_val], val_pred),
             test=f1_score(y[m_te], pred[m_te]),
             test_35_42=f1_score(y[m_pre], pred[m_pre]),
             test_43_49=f1_score(y[m_post], pred[m_post], zero_division=0))
    if 'emb' in name:   # share of the RF importance that goes to the 64 GNN dimensions
        r['importance_emb'] = model.feature_importances_[-H.shape[1]:].sum()
    rows.append(r)
    print(f"{name:28s} train {r['train']:.3f} | OOB {r['oob']:.3f} | val {r['val_30_34']:.3f} | "
          f"test {r['test']:.3f} (35-42 {r['test_35_42']:.3f}, 43-49 {r['test_43_49']:.3f})  {time.time() - t0:.0f}s", flush=True)

R = pd.DataFrame(rows).round(3)
R['ecart_train_oob'] = (R.train - R.oob).round(3)
R['ecart_val_test35_42'] = (R.val_30_34 - R.test_35_42).round(3)
R['ecart_35_42_vs_43_49'] = (R.test_35_42 - R.test_43_49).round(3)
print('\n' + R.to_string(index=False))
R.to_csv(f'{RES}/overfit_check.csv', index=False)   # no res_ prefix: stays out of notebook 05's final table

# GNNs (notebook 04): validation 30-34 vs test, from the saved results
print('\nGNN (notebook 04), F1 validation 30-34 vs test 35-49:')
for fpath in sorted(glob.glob(f'{RES}/res_g*_*.csv')):
    g = pd.read_csv(fpath).iloc[0]
    if 'f1_val' in g:
        pre = np.mean([g[f'f1_t{s}'] for s in range(35, 43)]); post = np.mean([g[f'f1_t{s}'] for s in range(43, 50)])
        print(f"  {g.modele:14s} val {g.f1_val:.3f} | test {g.f1_illicite:.3f} | mean per-step F1 35-42 {pre:.3f}, 43-49 {post:.3f}")
