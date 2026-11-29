import sys, glob, os, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support as prf

ROOT = sys.argv[1]
DATA = os.path.dirname(glob.glob(f'{ROOT}/data/**/elliptic_txs_features.csv', recursive=True)[0])
f = pd.read_csv(f'{DATA}/elliptic_txs_features.csv', header=None).rename(columns={0: 'txId', 1: 't'})
c = pd.read_csv(f'{DATA}/elliptic_txs_classes.csv'); c.columns = ['txId', 'class']
df = f.merge(c, on='txId'); df['y'] = df['class'].astype(str).map({'1': 1, '2': 0, 'unknown': -1})
X = df.iloc[:, 2:167].values.astype(np.float32); y = df.y.values; t = df.t.values
lab = y != -1
tr, te = lab & (t <= 34), lab & (t >= 35)
unk_tr = (~lab) & (t <= 34)                      # unknowns from the TRAIN period only
pre, post = te & (t < 43), te & (t >= 43)
sc = StandardScaler().fit(X[tr]); Xs = sc.transform(X)

def rep(name, pred):
    out = [name]
    for m, l in [(te, 'all'), (pre, '35-42'), (post, '43-49')]:
        P, R, F, _ = prf(y[m], pred[m], average='binary', zero_division=0)
        out.append(f'{l}: P {P:.3f} R {R:.3f} F1 {F:.3f}')
    print(' | '.join(out), flush=True)

def rf(): return RandomForestClassifier(500, n_jobs=4, random_state=42)
base = rf().fit(Xs[tr], y[tr]); rep('Baseline RF AF', base.predict(Xs))
p_unk = base.predict_proba(Xs[unk_tr])[:, 1]

for conf in [0.99, 0.95, 0.90]:
    for rounds in [1, 2]:
        Xa, ya = Xs[tr], y[tr]; model = base; idx = np.where(unk_tr)[0]
        for _ in range(rounds):
            p = model.predict_proba(Xs[idx])[:, 1]
            keep = (p >= conf) | (p <= 1 - conf)
            Xa = np.vstack([Xs[tr], Xs[idx[keep]]]); ya = np.concatenate([y[tr], (p[keep] >= 0.5).astype(int)])
            model = rf().fit(Xa, ya)
        n1 = int(ya[len(y[tr]):].sum()); n = len(ya) - tr.sum()
        rep(f'Self-train conf {conf} x{rounds} (+{n} pseudo, {n1} illicit)', model.predict(Xs))
