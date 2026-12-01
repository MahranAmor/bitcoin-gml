"""Scores for the explorer (viz/extra.js): fixed RF, RF retrained before each step, LP and RF labels.
Needs viz/data.js (tools/export_viz.py). Values are probabilities x1000, in data.js node order."""
import glob, json, os
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score as AP, f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.dirname(glob.glob(f'{ROOT}/data/**/elliptic_txs_features.csv', recursive=True)[0])
f = pd.read_csv(f'{D}/elliptic_txs_features.csv', header=None, dtype={i: np.float32 for i in range(2, 167)})
c = pd.read_csv(f'{D}/elliptic_txs_classes.csv'); c.columns = ['txId', 'class']
df = f[[0, 1]].rename(columns={0: 'txId', 1: 't'}).merge(c, on='txId', how='left')
assert (df.txId.values == f[0].values).all()
Y = df['class'].astype(str).map({'1': 1, '2': 0, 'unknown': -1}).values; t = df.t.values
X = f.iloc[:, 2:].values; del f
N, lab = len(Y), Y != -1
e = pd.read_csv(f'{D}/elliptic_txs_edgelist.csv'); ix = dict(zip(df.txId, range(N)))
s, d = e.iloc[:, 0].map(ix).values, e.iloc[:, 1].map(ix).values
A = sp.coo_matrix((np.ones(2 * len(s)), (np.r_[s, d], np.r_[d, s])), shape=(N, N)).tocsr(); A.data[:] = 1
P = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
SEEDS = [0, 1, 2]

def proba(m, on, seeds=SEEDS):
    return np.mean([RandomForestClassifier(300, n_jobs=4, random_state=k).fit(X[m], Y[m]).predict_proba(X[on])[:, 1] for k in seeds], 0)
def lp(known, iters=3000):
    g = np.where(known, Y, 0).astype(float)
    for _ in range(iters):
        h = P @ g; h[known] = Y[known]
        stop = np.abs(h - g).max() < 1e-5; g = h
        if stop: break
    return g

fixed, roll, lps, rfs = (np.full(N, -1.) for _ in range(4))
te = t >= 35
fixed[te] = proba(lab & (t <= 34), te); print('fixed done', flush=True)
for k in range(30, 50): roll[t == k] = proba(lab & (t < k), t == k)
print('rolling done', flush=True)
# LP / RF labels: labelled nodes scored while hidden (5 folds), unknown nodes scored with every label known
li = np.where(lab)[0]
for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(li, t[li] * 2 + Y[li]):
    kn = np.zeros(N, bool); kn[li[a]] = True; h = li[b]
    lps[h] = lp(kn)[h]; rfs[h] = proba(kn, h, [42])
u = ~lab; lps[u] = lp(lab)[u]; rfs[u] = proba(lab, u, [42]); print('LP/RF labels done', flush=True)

TH = np.arange(.02, .97, .02)
def best(m): return float(max(TH, key=lambda q: f1_score(Y[m], roll[m] > q, zero_division=0)))
info, acc = {}, {k: np.zeros(N, bool) for k in ['fixed', 'roll', 'rec']}
for k in range(35, 50):
    m = lab & (t == k)
    past = lab & ((t >= 43) & (t < k) if k > 43 else (t >= k - 3) & (t < k))
    q = best(past); acc['fixed'][m] = fixed[m] > .5; acc['roll'][m] = roll[m] > .5; acc['rec'][m] = roll[m] > q
    info[k] = {'ill': int(Y[m].sum()), 'cut': round(q, 2), 'apFixed': round(AP(Y[m], fixed[m]), 3), 'apRoll': round(AP(Y[m], roll[m]), 3),
               **{f'f1{n}': round(f1_score(Y[m], v[m], zero_division=0), 3) for n, v in acc.items()}}
pool = {p: {n: round(f1_score(Y[m], v[m]), 3) for n, v in acc.items()} for p, m in
        {'35-42': lab & (t >= 35) & (t < 43), '43-49': lab & (t >= 43), '35-49': lab & te}.items()}
print(json.dumps(pool)); [print(k, v) for k, v in info.items()]
q = lambda v: [int(round(1000 * x)) if x >= 0 else -1 for x in v]
out = {'info': info, 'pool': pool, 'steps': {}}
for k in range(1, 50):
    m = t == k; o = {'lp': q(lps[m]), 'rf': q(rfs[m])}
    if k >= 35: o.update(fixed=q(fixed[m]), roll=q(roll[m]))
    out['steps'][k] = o
out['cross'] = int((t[s] != t[d]).sum())
open(f'{ROOT}/viz/extra.js', 'w').write('const EXTRA=' + json.dumps(out, separators=(',', ':')) + ';')
print('wrote', os.path.getsize(f'{ROOT}/viz/extra.js') // 1024, 'KB')
