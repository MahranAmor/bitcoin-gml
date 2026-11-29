import sys, numpy as np, pandas as pd, glob, os
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support as prf, roc_auc_score

ROOT = sys.argv[1]
DATA = os.path.dirname(glob.glob(f'{ROOT}/data/**/elliptic_txs_features.csv', recursive=True)[0])
f = pd.read_csv(f'{DATA}/elliptic_txs_features.csv', header=None)
f.columns = ['txId', 't'] + [f'l{i}' for i in range(93)] + [f'a{i}' for i in range(72)]
c = pd.read_csv(f'{DATA}/elliptic_txs_classes.csv')
df = f.merge(c, on='txId')
df['y'] = df['class'].astype(str).map({'1': 1, '2': 0, 'unknown': -1})
df = df[df.y != -1].reset_index(drop=True)
X = df.iloc[:, 2:167].values.astype(np.float32); y = df.y.values; t = df.t.values
tr, te = t <= 34, t >= 35
pre, post = te & (t < 43), te & (t >= 43)

def rep(name, pred):
    out = [name]
    for m, lab in [(te, 'all'), (pre, '35-42'), (post, '43-49')]:
        p, r, f1, _ = prf(y[m], pred[m], average='binary', zero_division=0)
        out.append(f'{lab}: P {p:.3f} R {r:.3f} F1 {f1:.3f}')
    print(' | '.join(out), flush=True)

sc = StandardScaler().fit(X[tr]); Xs = sc.transform(X)
rf = RandomForestClassifier(500, n_jobs=4, random_state=42).fit(Xs[tr], y[tr])
p_rf = rf.predict_proba(Xs)[:, 1]
a = (p_rf >= 0.5).astype(int); rep('A  RF AF (baseline)', a)

# B: anomaly detector trained on LICIT train transactions only
iso = IsolationForest(n_estimators=300, random_state=42, n_jobs=4).fit(Xs[tr & (y == 0)])
s = -iso.score_samples(Xs)  # higher = weirder
print(f'IsoForest AUC illicit vs licit: 35-42 {roc_auc_score(y[pre], s[pre]):.3f} | 43-49 {roc_auc_score(y[post], s[post]):.3f}')
for q in [0.99, 0.98, 0.95]:
    thr = np.quantile(s[tr & (y == 0)], q)  # threshold fixed on train licit only (no peeking at test)
    b = (s >= thr).astype(int)
    rep(f'B  IsoF alone (top {100-q*100:.0f}% weird)', b)
    rep(f'A or B (top {100-q*100:.0f}%)', a | b)
    miss = te & (y == 1) & (a == 0)
    print(f'   illicit missed by RF on test: {miss.sum()}, caught by B: {(miss & (b == 1)).sum()} '
          f'(post-43: {(miss & post).sum()} missed, {(miss & post & (b == 1)).sum()} caught)', flush=True)

# C: realistic retraining, before each test step train on all labelled steps before it
pred_c = np.zeros_like(y)
for step in range(35, 50):
    m_tr = t < step
    sc2 = StandardScaler().fit(X[m_tr])
    r2 = RandomForestClassifier(200, n_jobs=4, random_state=42).fit(sc2.transform(X[m_tr]), y[m_tr])
    pred_c[t == step] = r2.predict(sc2.transform(X[t == step]))
rep('C  RF retrained every step', pred_c)
