import sys, glob, os, itertools, time, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support as prf, f1_score

ROOT = sys.argv[1]
DATA = os.path.dirname(glob.glob(f'{ROOT}/data/**/elliptic_txs_features.csv', recursive=True)[0])
f = pd.read_csv(f'{DATA}/elliptic_txs_features.csv', header=None)
c = pd.read_csv(f'{DATA}/elliptic_txs_classes.csv'); c.columns = ['txId', 'class']
f = f.rename(columns={0: 'txId', 1: 't'})
df = f.merge(c, on='txId'); df['y'] = df['class'].astype(str).map({'1': 1, '2': 0, 'unknown': -1})
df = df[df.y != -1].reset_index(drop=True)
X = df.iloc[:, 2:167].values.astype(np.float32); y = df.y.values; t = df.t.values

fit_m, val_m = t <= 29, (t >= 30) & (t <= 34)     # tuning: train 1-29, validate 30-34
tr, te = t <= 34, t >= 35                          # final: train 1-34, test 35-49 ONCE
pre, post = te & (t < 43), te & (t >= 43)

grid = dict(max_depth=[None, 20, 10], max_features=['sqrt', 0.3, 'log2'],
            class_weight=[None, 'balanced', 'balanced_subsample'])
sc = StandardScaler().fit(X[fit_m]); Xf, Xv = sc.transform(X[fit_m]), sc.transform(X[val_m])
rows = []
for md, mf, cw in itertools.product(*grid.values()):
    t0 = time.time()
    rf = RandomForestClassifier(300, max_depth=md, max_features=mf, class_weight=cw, n_jobs=4, random_state=42)
    p = rf.fit(Xf, y[fit_m]).predict_proba(Xv)[:, 1]
    # also tune the decision threshold on validation
    best_thr, best_f = max(((th, f1_score(y[val_m], p >= th)) for th in np.arange(0.2, 0.81, 0.05)), key=lambda z: z[1])
    rows.append(dict(max_depth=md, max_features=mf, class_weight=cw, val_f1_at_05=round(f1_score(y[val_m], p >= 0.5), 3),
                     best_thr=round(best_thr, 2), val_f1_best_thr=round(best_f, 3)))
    print(rows[-1], f'{time.time()-t0:.0f}s', flush=True)

R = pd.DataFrame(rows).sort_values('val_f1_best_thr', ascending=False)
print('\nTOP 5 on validation:\n', R.head().to_string(index=False))
R.to_csv(f'{ROOT}/results/rf_grid_validation.csv', index=False)
b = R.iloc[0]

def test(name, **kw):
    thr = kw.pop('thr', 0.5)
    s = StandardScaler().fit(X[tr])
    rf = RandomForestClassifier(500, n_jobs=4, random_state=42, **kw).fit(s.transform(X[tr]), y[tr])
    pred = (rf.predict_proba(s.transform(X))[:, 1] >= thr).astype(int)
    out = [name]
    for m, lab in [(te, 'all'), (pre, '35-42'), (post, '43-49')]:
        P, Rc, F, _ = prf(y[m], pred[m], average='binary', zero_division=0)
        out.append(f'{lab}: P {P:.3f} R {Rc:.3f} F1 {F:.3f}')
    print(' | '.join(out), flush=True)

print('\nTEST (train 1-34, test 35-49):')
test('Baseline RF default')
md = None if pd.isna(b.max_depth) else int(b.max_depth)
cw = None if pd.isna(b.class_weight) else b.class_weight
test('Tuned RF, thr 0.5', max_depth=md, max_features=b.max_features, class_weight=cw)
test(f'Tuned RF, thr {b.best_thr}', max_depth=md, max_features=b.max_features, class_weight=cw, thr=b.best_thr)
