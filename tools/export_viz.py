"""Export Elliptic per time step + RF (AF) test predictions to viz/data.js for the interactive explorer."""
import json, os, glob
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.dirname(glob.glob(f'{ROOT}/data/**/elliptic_txs_features.csv', recursive=True)[0])

feat = pd.read_csv(f'{DATA}/elliptic_txs_features.csv', header=None)
feat.columns = ['txId', 'time_step'] + [f'local_{i}' for i in range(93)] + [f'agg_{i}' for i in range(72)]
cls = pd.read_csv(f'{DATA}/elliptic_txs_classes.csv')
edges = pd.read_csv(f'{DATA}/elliptic_txs_edgelist.csv')
df = feat.merge(cls, on='txId')
df['y'] = df['class'].map({'1': 1, '2': 0, 'unknown': -1}).astype(int)
AF = [c for c in df.columns if c.startswith(('local_', 'agg_'))]

# RF on AF, same split as notebook 02 (train 1-34, test 35-49, labelled only)
lab = df.y >= 0
tr, te = lab & (df.time_step <= 34), lab & (df.time_step >= 35)
rf = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=42).fit(df.loc[tr, AF], df.loc[tr, 'y'])
df['p'] = -1
df.loc[te, 'p'] = rf.predict(df.loc[te, AF])
from sklearn.metrics import f1_score
print('RF AF test F1 illicit:', round(f1_score(df.loc[te, 'y'], df.loc[te, 'p']), 3))

out = {}
step_of = dict(zip(df.txId, df.time_step))
edges['s'] = edges.txId1.map(step_of)
for t, g in df.groupby('time_step'):
    idx = {tx: i for i, tx in enumerate(g.txId)}
    e = edges[edges.s == t]
    out[int(t)] = {'id': g.txId.tolist(), 'y': g.y.tolist(), 'p': g.p.tolist(),
                   'e': np.column_stack([e.txId1.map(idx), e.txId2.map(idx)]).ravel().tolist()}

os.makedirs(f'{ROOT}/viz', exist_ok=True)
with open(f'{ROOT}/viz/data.js', 'w') as f:
    f.write('const DATA=' + json.dumps(out, separators=(',', ':')) + ';')
print('wrote', os.path.getsize(f'{ROOT}/viz/data.js') // 1024, 'KB')
