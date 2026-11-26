"""Builds the Bitcoin GML notebooks. Usage: python build_nb.py <notebooks_dir>"""
import sys, nbformat as nbf

OUT = sys.argv[1]

SETUP = r'''import os, re, glob, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_fscore_support, ConfusionMatrixDisplay)
warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)

# Chemin des données : Kaggle (/kaggle/input) ou local (../data)
cands = (glob.glob('/kaggle/input/**/elliptic_txs_features.csv', recursive=True)
         + glob.glob('../data/**/elliptic_txs_features.csv', recursive=True))
DATA = os.path.dirname(cands[0])
RESULTS = '/kaggle/working' if os.path.exists('/kaggle/working') else '../results'
os.makedirs(RESULTS, exist_ok=True)

features = pd.read_csv(f'{DATA}/elliptic_txs_features.csv', header=None)
classes  = pd.read_csv(f'{DATA}/elliptic_txs_classes.csv')
edges    = pd.read_csv(f'{DATA}/elliptic_txs_edgelist.csv')

features.columns = (['txId', 'time_step'] + [f'local_{i}' for i in range(93)]
                    + [f'agg_{i}' for i in range(72)])
df = features.merge(classes, on='txId', how='left')
df['y'] = df['class'].astype(str).map({'1': 1, '2': 0, 'unknown': -1})  # 1 illicite, 0 licite, -1 inconnu
LF = [c for c in df.columns if c.startswith('local_')]           # 93 features locales (la transaction seule)
AF = LF + [c for c in df.columns if c.startswith('agg_')]        # + 72 agrégées sur les voisins (1 saut)

# Découpage TEMPOREL : on apprend sur le passé, on teste sur le futur
TRAIN_STEPS, TEST_STEPS = range(1, 35), range(35, 50)
labeled    = df['y'] != -1
train_mask = labeled & df.time_step.isin(TRAIN_STEPS)
test_mask  = labeled & df.time_step.isin(TEST_STEPS)
print(f"{len(df)} transactions | {len(edges)} arêtes | train étiquetées : {train_mask.sum()} | test étiquetées : {test_mask.sum()}")'''

EVAL = r'''def slug(s):
    return re.sub(r'[^a-z0-9]+', '_', s.lower()).strip('_')

def evaluate(name, y_true, y_pred, steps, show=True):
    """Métriques sur la classe ILLICITE + F1 par pas de temps, sauvegardées dans results/."""
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', pos_label=1, zero_division=0)
    per_step = {t: precision_recall_fscore_support(y_true[steps == t], y_pred[steps == t], average='binary',
                                                   pos_label=1, zero_division=0)[2] for t in sorted(set(steps))}
    if show:
        print(f'=== {name} ===')
        print(classification_report(y_true, y_pred, target_names=['licite', 'illicite'], digits=3))
        ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=['licite', 'illicite']).plot(cmap='Blues')
        plt.title(name); plt.show()
    row = {'modele': name, 'precision': round(p, 3), 'rappel': round(r, 3), 'f1_illicite': round(f, 3),
           **{f'f1_t{t}': round(v, 3) for t, v in per_step.items()}}
    pd.DataFrame([row]).to_csv(f'{RESULTS}/res_{slug(name)}.csv', index=False)
    return row'''

RF = r'''from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

def run_rf(name, X, show=True):
    """Pipeline du TP : StandardScaler (fit sur le train SEULEMENT) -> RandomForest(500) -> évaluation."""
    X = np.asarray(X, dtype=np.float32)
    Xtr, Xte = X[train_mask.values], X[test_mask.values]
    ytr, yte = df.y[train_mask].values, df.y[test_mask].values
    scaler = StandardScaler().fit(Xtr)
    rf = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=SEED)
    rf.fit(scaler.transform(Xtr), ytr)
    pred = rf.predict(scaler.transform(Xte))
    return evaluate(name, yte, pred, df.time_step[test_mask].values, show), rf'''


def nb(cells, name):
    if sys.argv[2:] and not any(name.startswith(a) for a in sys.argv[2:]): return
    n = nbf.v4.new_notebook()
    n.metadata['kernelspec'] = {'name': 'bitcoin-gml', 'display_name': 'Bitcoin GML (.venv)', 'language': 'python'}
    n.cells = [nbf.v4.new_markdown_cell(t) if k == 'md' else nbf.v4.new_code_cell(t) for k, t in cells]
    nbf.write(n, f'{OUT}/{name}')
    print('wrote', name)


SETUP_CELLS = [('md', '# Chargement des données\nMême cellule dans tous les notebooks : même découpage, mêmes métriques, résultats comparables.'),
               ('code', SETUP), ('code', EVAL)]

# ---------------------------------------------------------------- 01
nb([
 ('md', r'''# 01 · Exploration du graphe Elliptic
**Projet :** Détection de transactions Bitcoin illicites par Graph Machine Learning, des centralités aux GNN.

**Le graphe :** chaque nœud est une transaction Bitcoin, chaque arête orientée est un flux de bitcoins d'une transaction vers une autre.
Une partie des nœuds est étiquetée *illicite* (rançongiciels, darknet, arnaques...) ou *licite* (exchanges, wallets...), le reste est *inconnu*.

**Tâche :** classification de nœuds (illicite vs licite).'''),
 *SETUP_CELLS,
 ('md', '# Phase A : Construction et propriétés du graphe'),
 ('code', r'''import networkx as nx
G = nx.from_pandas_edgelist(edges, 'txId1', 'txId2', create_using=nx.DiGraph)
G.add_nodes_from(df.txId)
print("Nombre de noeuds :", G.number_of_nodes())
print("Nombre d'arêtes  :", G.number_of_edges())
print("Graphe orienté   :", G.is_directed())
print("Densité          :", f"{nx.density(G):.2e}")
print("Composantes faiblement connexes :", nx.number_weakly_connected_components(G))'''),
 ('md', r'''### Observation clé : les pas de temps ne sont jamais reliés
Chaque transaction appartient à un pas de temps (1 à 49, environ 2 semaines chacun). On vérifie si une arête relie deux pas de temps différents.'''),
 ('code', r'''ts = dict(zip(df.txId, df.time_step))
same = (edges.txId1.map(ts) == edges.txId2.map(ts)).mean()
print(f"Arêtes à l'intérieur d'un même pas de temps : {same:.1%}")
nodes_per_step = df.time_step.value_counts().sort_index()
print(f"Noeuds par pas de temps : min {nodes_per_step.min()}, max {nodes_per_step.max()}")'''),
 ('md', r'''**100 % des arêtes restent dans le même pas de temps** : le graphe est en réalité **49 sous-graphes indépendants** (de 1 000 à 8 000 nœuds). Et il y a exactement **49 composantes connexes** : chaque pas de temps forme **un seul** graphe connexe.
Conséquences pour tout le projet :
1. Les centralités coûteuses (intermédiarité, proximité) deviennent calculables, pas de temps par pas de temps.
2. Avec un découpage temporel (train = pas 1 à 34, test = pas 35 à 49), les nœuds de test sont dans des graphes **jamais vus** à l'entraînement : c'est le cadre **inductif** du cours (Part 4, « Inductive capability »).'''),
 ('md', '# Phase B : Distribution des classes'),
 ('code', r'''counts = df['class'].astype(str).map({'1': 'illicite', '2': 'licite', 'unknown': 'inconnu'}).value_counts()
print(counts, '\n'); print((counts / counts.sum()).round(3))
tab = pd.crosstab(df.time_step, df.y.map({1: 'illicite', 0: 'licite', -1: 'inconnu'}))
tab[['illicite', 'licite']].plot(kind='bar', stacked=True, figsize=(14, 4), color=['tab:red', 'tab:green'])
plt.axvline(34 - 0.5 + 0.5, color='k', ls='--'); plt.text(34.5, tab[['illicite','licite']].sum(1).max()*0.9, ' test →')
plt.title("Transactions étiquetées par pas de temps (ligne : début du test)"); plt.xlabel('pas de temps'); plt.show()'''),
 ('md', r'''**Déséquilibre fort :** 2 % illicite, 21 % licite, 77 % inconnu. L'*accuracy* serait trompeuse (prédire « licite » partout donne environ 90 %).
On mesure donc **précision, rappel et F1 de la classe illicite**.'''),
 ('md', '# Phase C : Distribution des degrés'),
 ('code', r'''deg_in  = pd.Series(dict(G.in_degree()));  deg_out = pd.Series(dict(G.out_degree()))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a, d, t in [(ax[0], deg_in, 'degré entrant'), (ax[1], deg_out, 'degré sortant')]:
    vc = d.value_counts().sort_index(); vc = vc[vc.index > 0]
    a.loglog(vc.index, vc.values, 'o', ms=3); a.set_title(f'Distribution du {t} (log-log)'); a.set_xlabel('degré'); a.set_ylabel('nb de noeuds')
plt.show()
print("Degré moyen :", round(2 * G.number_of_edges() / G.number_of_nodes(), 2), "| max entrant :", deg_in.max(), "| max sortant :", deg_out.max())'''),
 ('md', 'Distribution à **queue lourde** (quasi-linéaire en log-log) : la plupart des transactions ont 1 ou 2 voisins, quelques « hubs » en ont des centaines.'),
 ('md', r'''# Phase D : Homophilie
Les GNN supposent que *qui se ressemble s'assemble* : les voisins d'un nœud illicite sont-ils illicites ?'''),
 ('code', r'''lab = dict(zip(df.txId, df.y))
l1, l2 = edges.txId1.map(lab).values, edges.txId2.map(lab).values
rows = {}
for c, name in [(1, 'illicite'), (0, 'licite')]:
    m = (l1 == c) | (l2 == c)
    other = np.where(l1[m] == c, l2[m], l1[m])
    rows[name] = pd.Series(other).map({1: 'illicite', 0: 'licite', -1: 'inconnu'}).value_counts(normalize=True)
homo = pd.DataFrame(rows).T.round(3); display(homo)
labeled_nb = homo[['illicite', 'licite']]
print("Parmi les voisins ÉTIQUETÉS d'un noeud illicite, part illicite :",
      round(labeled_nb.loc['illicite', 'illicite'] / labeled_nb.loc['illicite'].sum(), 3))'''),
 ('md', r'''**Lecture :** un voisin d'une transaction illicite est illicite dans environ 12 % des cas, contre 2 % en moyenne (**6 fois plus**), donc la structure contient du signal.
Mais 2/3 des voisins sont *inconnus* et l'homophilie reste **faible** : un GNN qui « moyenne » ses voisins dilue le signal illicite. C'est l'explication attendue si un GCN simple fait moins bien qu'un Random Forest (notebook 04).'''),
 ('md', '# Phase E : Visualisation (voisinage d\'une transaction illicite)'),
 ('code', r'''U = G.to_undirected()
rng = np.random.default_rng(SEED)
color = {1: 'tab:red', 0: 'tab:green', -1: 'lightgrey'}
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for ax, c, title in [(axes[0], 1, 'illicite'), (axes[1], 0, 'licite')]:
    cands = [n for n in df.txId[df.y == c] if 30 <= len(nx.ego_graph(U, n, radius=3)) <= 150]
    center = cands[rng.integers(len(cands))]
    ego = nx.ego_graph(U, center, radius=3)
    pos = nx.spring_layout(ego, seed=69)
    nx.draw(ego, pos, ax=ax, node_size=[250 if n == center else 60 for n in ego],
            node_color=[color[lab[n]] for n in ego], edge_color='#bbb')
    ax.set_title(f'Voisinage (3 sauts) d\'une transaction {title}\nrouge = illicite, vert = licite, gris = inconnu')
plt.show()'''),
 ('md', r'''**Motif typique :** des dizaines de transactions illicites convergent vers **un même hub** (motif en éventail). Deux transactions illicites ne sont donc pas voisines directes, elles sont à **2 sauts**, via le hub.
C'est pourquoi on utilisera des GNN à **2 couches** : la 2e couche fait remonter l'information des « cousins » à travers le hub.'''),
 ('md', r'''# À retenir
- 203 769 transactions, 234 355 flux, **49 sous-graphes indépendants** (un par pas de temps), donc un découpage temporel et un cadre inductif.
- 2 % illicite : on évalue sur le **F1 de la classe illicite**.
- Degrés à queue lourde et **homophilie faible mais réelle** (×6) : la structure aide un peu, et le moyennage des voisins peut nuire.
- Les 72 features *agrégées* résument déjà le voisinage à 1 saut (une forme de *message passing* fait à la main) : la vraie question est « que **gagne-t-on** au-delà des 93 features **locales** ? »'''),
], '01_exploration.ipynb')

# ---------------------------------------------------------------- 02
nb([
 ('md', r'''# 02 · Méthodes classiques : centralités + Random Forest (Cours Part 1)
Même pipeline que le TP Karate Club : **centralités → DataFrame → StandardScaler → RandomForest(500) → évaluation + importance des variables**,
appliqué à 200 000 transactions avec un découpage temporel.'''),
 *SETUP_CELLS, ('code', RF),
 ('md', r'''# Phase A : Calcul des centralités, pas de temps par pas de temps
Les 49 pas de temps sont des graphes indépendants, donc on calcule les centralités **sur chaque sous-graphe** (le calcul global serait faux et trop lent).

| Mesure | Rôle topologique |
|---|---|
| Degré (entrant, sortant, total) | nombre de flux directs : nœud « sociable » vs périphérique |
| Proximité (closeness) | inverse des distances aux autres : diffuse vite l'information |
| Intermédiarité (betweenness) | présence sur les plus courts chemins : nœud **pont** (typique du blanchiment : mélangeurs, relais) |
| Vecteur propre / PageRank | importance via l'importance des voisins |
| Coefficient de clustering | les voisins sont-ils reliés entre eux ? |

*Coût :* intermédiarité et proximité exactes sont en O(n·m). Pour l'intermédiarité on utilise l'**approximation par échantillonnage** de NetworkX (k = 300 pivots). La proximité exacte est calculée avec des parcours en largeur en C (`scipy`), vérifiés contre `nx.closeness_centrality`.'''),
 ('code', r'''import networkx as nx, scipy.sparse as sp, time
from scipy.sparse.csgraph import shortest_path

def closeness_fast(U):
    """Proximité exacte (formule NetworkX wf_improved) via BFS en C, par blocs de sources."""
    nodes = list(U.nodes()); n = len(nodes)
    A = nx.to_scipy_sparse_array(U, nodelist=nodes, format='csr')
    out = np.zeros(n)
    for s in range(0, n, 1000):
        D = shortest_path(A, method='D', unweighted=True, directed=False, indices=np.arange(s, min(n, s + 1000)))
        D[np.isinf(D)] = 0
        reach = (D > 0).sum(1); tot = D.sum(1)
        with np.errstate(divide='ignore', invalid='ignore'):
            c = np.where(tot > 0, reach / tot, 0) * (reach / max(n - 1, 1))
        out[s:s + len(c)] = c
    return dict(zip(nodes, out))

# Vérification sur le plus petit pas de temps : notre proximité = celle de NetworkX
t_small = df.time_step.value_counts().idxmin()
ids = set(df.txId[df.time_step == t_small])
Us = nx.Graph(); Us.add_nodes_from(ids)
Us.add_edges_from(edges[edges.txId1.isin(ids)].itertuples(index=False, name=None))
ref, ours = nx.closeness_centrality(Us), closeness_fast(Us)
print("écart max vs NetworkX :", max(abs(ref[k] - ours[k]) for k in ref))'''),
 ('code', r'''CACHE = f'{RESULTS}/centralites.csv'
if os.path.exists(CACHE):
    cent = pd.read_csv(CACHE)
else:
    parts, t0 = [], time.time()
    for t in range(1, 50):
        ids = df.txId[df.time_step == t].values
        Gt = nx.DiGraph(); Gt.add_nodes_from(ids)
        Gt.add_edges_from(edges[edges.txId1.isin(set(ids))].itertuples(index=False, name=None))
        Ut = Gt.to_undirected()
        try:
            eig = nx.eigenvector_centrality(Ut, max_iter=2000, tol=1e-6)
        except nx.PowerIterationFailedConvergence:
            eig = dict.fromkeys(Ut, 0.0)
        parts.append(pd.DataFrame({
            'txId': ids,
            'degre': pd.Series(nx.degree_centrality(Ut)).reindex(ids).values,
            'degre_entrant': pd.Series(nx.in_degree_centrality(Gt)).reindex(ids).values,
            'degre_sortant': pd.Series(nx.out_degree_centrality(Gt)).reindex(ids).values,
            'proximite': pd.Series(closeness_fast(Ut)).reindex(ids).values,
            'intermediarite': pd.Series(nx.betweenness_centrality(Ut, k=min(300, len(ids)), seed=SEED)).reindex(ids).values,
            'vecteur_propre': pd.Series(eig).reindex(ids).values,
            'pagerank': pd.Series(nx.pagerank(Gt)).reindex(ids).values,
            'clustering': pd.Series(nx.clustering(Ut)).reindex(ids).values,
        }))
        print(f'pas {t:2d} : {len(ids)} noeuds, {time.time() - t0:.0f}s', end='\r')
    cent = pd.concat(parts); cent.to_csv(CACHE, index=False)
CENT = [c for c in cent.columns if c != 'txId']
df = df.drop(columns=CENT, errors='ignore').merge(cent, on='txId', how='left')
display(df[CENT].describe().T.round(4))'''),
 ('md', '### Les centralités distinguent-elles les classes ?'),
 ('code', r'''cmp = df[labeled].groupby(df.y[labeled].map({1: 'illicite', 0: 'licite'}))[CENT].median().T
display(cmp.round(5))
fig, axes = plt.subplots(2, 4, figsize=(16, 6))
for ax, c in zip(axes.ravel(), CENT):
    for v, col, lbl in [(0, 'tab:green', 'licite'), (1, 'tab:red', 'illicite')]:
        x = df.loc[df.y == v, c]; ax.hist(np.log10(x + 1e-6), bins=40, alpha=.5, color=col, density=True, label=lbl)
    ax.set_title(c)
axes[0, 0].legend(); plt.suptitle('Distribution des centralités (log10) par classe'); plt.tight_layout(); plt.show()'''),
 ('md', r'''# Phase B : Classification, quelles features aident ?
On compare 5 jeux de variables avec **exactement le même** Random Forest et le même découpage temporel :
1. **Centralités seules** : la structure pure, sans rien savoir du contenu de la transaction.
2. **LF** : les 93 features locales (montants, frais, nb d'entrées/sorties...), sans graphe.
3. **LF + centralités** : la question centrale, la structure ajoute-t-elle quelque chose ?
4. **AF** : LF + les 72 features agrégées par Elliptic (voisinage à 1 saut, fait à la main).
5. **AF + centralités**.'''),
 ('code', r'''results = []
results.append(run_rf('RF centralites seules', df[CENT], show=True)[0])
results.append(run_rf('RF LF', df[LF], show=False)[0])
r, rf_lfc = run_rf('RF LF + centralites', df[LF + CENT], show=False); results.append(r)
r, rf_af = run_rf('RF AF', df[AF], show=True); results.append(r)
results.append(run_rf('RF AF + centralites', df[AF + CENT], show=False)[0])
display(pd.DataFrame(results)[['modele', 'precision', 'rappel', 'f1_illicite']].set_index('modele'))'''),
 ('md', '# Phase C : Importance des variables'),
 ('code', r'''imp = pd.Series(rf_lfc.feature_importances_, index=LF + CENT).sort_values()
top = imp.tail(20)
top.plot(kind='barh', figsize=(8, 7), color=['tab:orange' if c in CENT else 'tab:blue' for c in top.index])
plt.title('Top 20 importances, RF LF + centralités (orange = centralité)'); plt.show()
print("Rang de chaque centralité sur", len(imp), "variables :")
print((imp.rank(ascending=False)[CENT]).astype(int).sort_values())'''),
 ('md', r'''# Phase D : Propagation de labels (structure pure, autre protocole)
La propagation de labels (fonction harmonique) colore un nœud d'après les labels de ses voisins. **Elle ne s'applique pas au découpage temporel** : les pas de test n'ont aucun nœud étiqueté et aucune arête vers le passé.
On l'évalue donc dans un cadre **transductif** : dans chaque pas de test, on révèle 50 % des labels et on prédit les 50 % cachés. Les chiffres ne sont **pas comparables** au tableau ci-dessus ; c'est une mesure du signal porté par l'homophilie seule.'''),
 ('code', r'''from networkx.algorithms.node_classification import harmonic_function
rng = np.random.default_rng(SEED); yt, yp = [], []
for t in TEST_STEPS:
    sub = df[(df.time_step == t)]
    ids = set(sub.txId)
    Ut = nx.Graph(); Ut.add_nodes_from(ids)
    Ut.add_edges_from(edges[edges.txId1.isin(ids)].itertuples(index=False, name=None))
    lab_nodes = sub.txId[sub.y != -1].values
    reveal = set(rng.choice(lab_nodes, len(lab_nodes) // 2, replace=False))
    y_of = dict(zip(sub.txId, sub.y))
    for n in reveal: Ut.nodes[n]['label'] = y_of[n]
    pred = dict(zip(Ut.nodes(), harmonic_function(Ut)))
    hidden = [n for n in lab_nodes if n not in reveal]
    yt += [y_of[n] for n in hidden]; yp += [pred[n] for n in hidden]
p, r, f, _ = precision_recall_fscore_support(yt, yp, average='binary', zero_division=0)
print(f"Propagation de labels (50 % révélés, intra-pas) : précision {p:.3f} | rappel {r:.3f} | F1 illicite {f:.3f}")'''),
 ('md', r'''# À retenir
- Le pipeline du TP passe à l'échelle : centralités calculées **par pas de temps** (49 graphes indépendants).
- Comparer *centralités seules*, *LF* et *LF + centralités* répond à la question du projet pour les méthodes classiques (voir le tableau).
- Les features **agrégées** (AF) sont un *message passing* fait à la main : si AF > LF, le voisinage aide ; les notebooks 03 et 04 apprennent ce voisinage **automatiquement**.
- La propagation de labels montre l'apport de la structure seule, mais elle exige des labels dans le même graphe : inutilisable pour prédire le **futur**.'''),
], '02_classique_centralites.ipynb')

# ---------------------------------------------------------------- 03
nb([
 ('md', r'''# 03 · Plongements non supervisés : DeepWalk et node2vec (Cours Part 2)
**Idée :** au lieu de *choisir* les features (centralités), on les **apprend**. Chaque nœud devient un vecteur $z_v \in \mathbb{R}^{64}$ tel que des nœuds proches dans le graphe aient des vecteurs proches.

Recette du cours (encodeur shallow + similarité par marches aléatoires + décodeur produit scalaire) :
1. **Marches aléatoires** depuis chaque nœud : une marche est une « phrase », un nœud est un « mot ».
2. **Skip-gram** (Word2Vec) : prédire les nœuds du contexte à partir du nœud central, ce qui donne la matrice d'embeddings $Z$.
3. Les embeddings deviennent des features pour le Random Forest.

- **DeepWalk** : marches uniformes.
- **node2vec** : marches biaisées par $p$ (retour) et $q$ (exploration). $q<1$ explore loin (type DFS : *communautés*), $q>1$ reste local (type BFS : *rôle structurel*).'''),
 *SETUP_CELLS, ('code', RF),
 ('md', '# Phase A : Graphe non orienté en format CSR (pour des marches rapides)'),
 ('code', r'''import scipy.sparse as sp, time, tempfile
idx = {tx: i for i, tx in enumerate(df.txId)}
N = len(df)
src, dst = edges.txId1.map(idx).values, edges.txId2.map(idx).values
A = sp.coo_matrix((np.ones(2 * len(src)), (np.r_[src, dst], np.r_[dst, src])), shape=(N, N)).tocsr()
A.sum_duplicates(); A.sort_indices(); A.data[:] = 1
indptr, indices = A.indptr, A.indices
deg = np.diff(indptr)
edge_keys = np.repeat(np.arange(N, dtype=np.int64), deg) * N + indices   # triées : test d'arête par recherche binaire
print("noeuds :", N, "| arêtes non orientées :", A.nnz // 2, "| noeuds isolés :", (deg == 0).sum())'''),
 ('md', r'''# Phase B : Marches aléatoires (vectorisées)
Toutes les marches avancent **en même temps** (un pas = une opération numpy sur 2 millions de marcheurs).
Pour node2vec, la probabilité de passer de $v$ à $x$ (en venant de $t$) vaut $1/p$ si $x=t$, $1$ si $x$ est voisin de $t$, $1/q$ sinon. On l'échantillonne par **rejet** : on propose un voisin uniforme et on l'accepte avec la probabilité $w/w_{max}$.'''),
 ('code', r'''def has_edge(a, b):
    k = a.astype(np.int64) * N + b
    pos = np.minimum(np.searchsorted(edge_keys, k), len(edge_keys) - 1)
    return edge_keys[pos] == k

def uniform_step(cur, rng):
    d = deg[cur]
    off = (rng.random(len(cur)) * np.maximum(d, 1)).astype(np.int64)
    nxt = indices[np.minimum(indptr[cur] + off, len(indices) - 1)]
    return np.where(d > 0, nxt, cur)          # noeud isolé : on reste sur place

def random_walks(num_walks=10, length=20, p=1.0, q=1.0, seed=SEED):
    rng = np.random.default_rng(seed)
    W = np.empty((N * num_walks, length), dtype=np.int64)
    W[:, 0] = np.tile(np.arange(N), num_walks)
    W[:, 1] = uniform_step(W[:, 0], rng)
    wmax = max(1 / p, 1, 1 / q)
    for k in range(2, length):
        prev, cur = W[:, k - 2], W[:, k - 1]
        if p == 1 and q == 1:                        # DeepWalk
            W[:, k] = uniform_step(cur, rng); continue
        nxt, todo = np.empty_like(cur), np.arange(len(cur))
        while len(todo):                             # node2vec : échantillonnage par rejet
            cand = uniform_step(cur[todo], rng)
            w = np.where(cand == prev[todo], 1 / p, np.where(has_edge(prev[todo], cand), 1.0, 1 / q))
            ok = rng.random(len(todo)) < w / wmax
            nxt[todo[ok]] = cand[ok]; todo = todo[~ok]
        W[:, k] = nxt
    return W

W = random_walks(num_walks=1, length=8)
print("Exemple de marche (indices de noeuds) :", W[0])'''),
 ('md', '# Phase C : Skip-gram sur les marches → embeddings'),
 ('code', r'''from gensim.models import Word2Vec

def embed(p, q, dim=64, num_walks=10, length=20):
    cache = f'{RESULTS}/emb_p{p}_q{q}.npy'
    if os.path.exists(cache):                          # déjà calculé : on recharge
        return np.load(cache)
    t0 = time.time()
    W = random_walks(num_walks, length, p, q)
    path = os.path.join(tempfile.gettempdir(), f'walks_p{p}_q{q}.txt')
    np.savetxt(path, W, fmt='%d')                     # 1 marche = 1 phrase
    model = Word2Vec(corpus_file=path, vector_size=dim, window=5, sg=1, negative=5,
                     min_count=1, workers=os.cpu_count(), epochs=3, seed=SEED)
    Z = np.vstack([model.wv[str(i)] for i in range(N)])
    os.remove(path)
    print(f'p={p}, q={q} : {W.shape[0]} marches, embeddings {Z.shape}, {time.time() - t0:.0f}s')
    np.save(cache, Z)
    return Z

EMB = {'DeepWalk': embed(1, 1), 'node2vec q=0.5 (DFS)': embed(1, 0.5), 'node2vec q=2 (BFS)': embed(1, 2)}'''),
 ('md', '# Phase D : Visualisation des embeddings (t-SNE, nœuds étiquetés)'),
 ('code', r'''from sklearn.manifold import TSNE
rng = np.random.default_rng(SEED)
sample = rng.choice(np.where(labeled)[0], 5000, replace=False)
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for ax, (k, Z) in zip(axes, EMB.items()):
    P = TSNE(n_components=2, random_state=SEED, init='pca').fit_transform(Z[sample])
    yy = df.y.values[sample]
    ax.scatter(*P[yy == 0].T, s=3, c='tab:green', alpha=.4, label='licite')
    ax.scatter(*P[yy == 1].T, s=5, c='tab:red', alpha=.7, label='illicite')
    ax.set_title(k); ax.set_xticks([]); ax.set_yticks([])
axes[0].legend(markerscale=4); plt.suptitle('t-SNE des embeddings (5 000 transactions étiquetées)'); plt.show()'''),
 ('md', r'''# Phase E : Classification avec les embeddings
Les embeddings sont appris **sans labels** (non supervisé) sur tout le graphe : aucune fuite d'étiquettes. Ensuite, le même Random Forest qu'au notebook 02.'''),
 ('code', r'''results = []
for k, Z in EMB.items():
    results.append(run_rf(f'RF {k}', Z, show=False)[0])
    results.append(run_rf(f'RF LF + {k}', np.hstack([df[LF].values, Z]), show=False)[0])
display(pd.DataFrame(results)[['modele', 'precision', 'rappel', 'f1_illicite']].set_index('modele'))'''),
 ('md', r'''### Les embeddings seuls donnent F1 = 0 sur le test : pourquoi ?
Hypothèse : chaque pas de temps est une **composante connexe séparée**. Aucune marche ne passe d'un pas à l'autre, donc skip-gram place chaque pas dans **sa propre région** de l'espace, avec une orientation arbitraire.
Un Random Forest appris sur les régions des pas 1 à 34 ne sait rien des régions des pas 35 à 49.

**Contrôle 1 :** même embeddings, mais découpage **aléatoire à l'intérieur des pas 1 à 34** (train et test dans les mêmes graphes).'''),
 ('code', r'''from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
ids = np.where(train_mask)[0]
tr, te = train_test_split(ids, test_size=0.3, random_state=SEED, stratify=df.y.values[ids])
for k, Z in EMB.items():
    rf = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=SEED).fit(Z[tr], df.y.values[tr])
    p, r, f, _ = precision_recall_fscore_support(df.y.values[te], rf.predict(Z[te]), average='binary', zero_division=0)
    print(f'{k:22s} | split aléatoire, mêmes graphes : précision {p:.3f}  rappel {r:.3f}  F1 {f:.3f}')'''),
 ('md', r'''**Contrôle 2 :** t-SNE de DeepWalk coloré par **pas de temps**. Si l'hypothèse est juste, chaque pas forme des îlots séparés.'''),
 ('code', r'''P = TSNE(n_components=2, random_state=SEED, init='pca').fit_transform(EMB['DeepWalk'][sample])
sc = plt.scatter(*P.T, s=3, c=df.time_step.values[sample], cmap='turbo')
plt.colorbar(sc, label='pas de temps'); plt.xticks([]); plt.yticks([])
plt.title('DeepWalk : t-SNE coloré par pas de temps'); plt.show()'''),
 ('md', r'''# À retenir
- **Résultat clé :** les embeddings shallow contiennent du signal (îlots illicites dans le t-SNE, bon F1 en split aléatoire), mais **ne se transfèrent pas** à des graphes jamais vus : F1 = 0 sur les pas futurs. C'est la limite **transductive** du cours, observée en vrai.
- Les embeddings shallow apprennent automatiquement ce que les centralités codaient à la main, mais restent **transductifs** : une matrice $Z$ avec une colonne par nœud. Un nouveau nœud n'a pas d'embedding sans réentraîner.
- Ils ignorent les features des transactions : seuls, ils ne voient que la forme du graphe.
- Limites du cours (Part 4, « naïve approach ») : $O(|V|)$ paramètres, pas de partage de poids, pas d'utilisation des attributs. C'est ce que résolvent les **GNN**.'''),
], '03_embeddings_node2vec.ipynb')

# ---------------------------------------------------------------- 04
nb([
 ('md', r'''# 04 · Graph Neural Networks : GCN, GraphSAGE, GAT (Cours Part 4)
Un GNN combine **les features du nœud** et **la structure** : à chaque couche, un nœud agrège les messages de ses voisins.

$$h_v^{(k+1)} = \sigma\Big(W_k \sum_{u \in N(v)} \frac{h_u^{(k)}}{|N(v)|} + B_k h_v^{(k)}\Big)$$

| Modèle | « Ce qu'il y a dans la boîte » (agrégation) |
|---|---|
| **GCN** | moyenne normalisée par les degrés, $H^{(k+1)} = \sigma(\tilde{A} H^{(k)} W_k)$ |
| **GraphSAGE** | moyenne des voisins **concaténée** à soi-même, donc garde son identité (inductif) |
| **GAT** | moyenne **pondérée par attention** : le modèle apprend quels voisins comptent |

Cadre en 5 étapes du cours : (1) message, (2) agrégation, (3) 2 couches empilées, (4) graphe non orienté, (5) objectif supervisé = entropie croisée pondérée (classes déséquilibrées).'''),
 ('code', r'''# Sur Kaggle : installer PyTorch Geometric si absent
import importlib.util, subprocess, sys
if importlib.util.find_spec('torch_geometric') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'torch_geometric'], check=True)'''),
 *SETUP_CELLS,
 ('md', '# Phase A : Données au format PyTorch Geometric'),
 ('code', r'''import torch, torch.nn.functional as F, time
from torch_geometric.nn import GCNConv, SAGEConv, GATConv
from torch_geometric.utils import to_undirected
from sklearn.preprocessing import StandardScaler
torch.manual_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('device :', device)

idx = {tx: i for i, tx in enumerate(df.txId)}
edge_index = to_undirected(torch.tensor(np.vstack([edges.txId1.map(idx).values, edges.txId2.map(idx).values]))).to(device)
y = torch.tensor(df.y.values.clip(min=0)).to(device)      # inconnus jamais utilisés dans la loss
step = df.time_step.values

def features(cols):
    sc = StandardScaler().fit(df.loc[train_mask, cols])        # règle anti-fuite du TP : fit sur train seulement
    return torch.tensor(sc.transform(df[cols]), dtype=torch.float32).to(device)

def mask(steps):
    return torch.tensor((labeled & df.time_step.isin(steps)).values).to(device)

M_fit, M_val = mask(range(1, 30)), mask(range(30, 35))     # sélection du nb d'époques
M_train, M_test = mask(TRAIN_STEPS), mask(TEST_STEPS)       # entraînement final / test
print("arêtes non orientées :", edge_index.shape[1] // 2)'''),
 ('md', '# Phase B : Les trois architectures'),
 ('code', r'''class GNN(torch.nn.Module):
    def __init__(self, kind, in_dim, hid=64, heads=4, dropout=0.3):
        super().__init__()
        if kind == 'GCN':
            self.c1, self.c2 = GCNConv(in_dim, hid), GCNConv(hid, 2)
        elif kind == 'GraphSAGE':
            self.c1, self.c2 = SAGEConv(in_dim, hid), SAGEConv(hid, 2)
        elif kind == 'GAT':
            self.c1, self.c2 = GATConv(in_dim, hid // heads, heads=heads), GATConv(hid, 2, heads=1)
        self.dropout = dropout

    def forward(self, x, edge_index):
        h = F.relu(self.c1(x, edge_index))           # couche 1 : embedding 64-d de chaque transaction
        out = self.c2(F.dropout(h, self.dropout, self.training), edge_index)
        return out, h

CLASS_W = torch.tensor([0.3, 0.7]).to(device)       # pondération des classes (illicite rare)

def f1_illicit(logits, m):
    pred = logits[m].argmax(1).cpu().numpy()
    return precision_recall_fscore_support(y[m].cpu().numpy(), pred, average='binary', zero_division=0)[2]

def train(kind, x, m_train, epochs, m_val=None):
    model = GNN(kind, x.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    best = (0, 0); curve = []
    for ep in range(1, epochs + 1):
        model.train(); opt.zero_grad()
        out, _ = model(x, edge_index)
        loss = F.cross_entropy(out[m_train], y[m_train], weight=CLASS_W)
        loss.backward(); opt.step()
        if m_val is not None and ep % 10 == 0:
            model.eval()
            with torch.no_grad():
                f = f1_illicit(model(x, edge_index)[0], m_val)
            curve.append((ep, loss.item(), f))
            if f > best[1]: best = (ep, f)
    return model, best, curve'''),
 ('md', r'''# Phase C : Entraînement
Protocole honnête en 2 temps :
1. Entraîner sur les pas 1 à 29, choisir le **nombre d'époques** qui maximise le F1 illicite sur les pas 30 à 34 (validation).
2. Réentraîner sur les pas 1 à 34 avec ce nombre d'époques, puis évaluer **une seule fois** sur le test (35 à 49).

Chaque modèle est entraîné avec les features **LF** puis **AF**, sur **5 graines aléatoires** : un GNN varie d'un entraînement à l'autre (initialisation, dropout, calcul GPU), donc on rapporte **moyenne ± écart-type** et non un seul tirage chanceux.'''),
 ('code', r'''SEEDS = [0, 1, 2, 3, 4]
FEATS = {'LF': features(LF), 'AF': features(AF)}
y_test, step_test = y[M_test].cpu().numpy(), step[M_test.cpu().numpy()]
results, curves, models = [], {}, {}
for fname, x in FEATS.items():
    for kind in ['GCN', 'GraphSAGE', 'GAT']:
        name, t0, runs = f'{kind} {fname}', time.time(), []
        for s in SEEDS:
            torch.manual_seed(s)
            _, (best_ep, best_f), curve = train(kind, x, M_fit, 300, M_val)
            torch.manual_seed(s)
            model, _, _ = train(kind, x, M_train, best_ep)
            model.eval()
            with torch.no_grad():
                out, h = model(x, edge_index)
            r = evaluate(name, y_test, out[M_test].argmax(1).cpu().numpy(), step_test, show=False)
            r['f1_val'], r['epoques'] = best_f, best_ep
            runs.append(r)
            if s == SEEDS[0]:
                curves[name], h0 = curve, h.cpu().numpy()
        R = pd.DataFrame(runs)
        row = {'modele': name, **R.drop(columns='modele').mean().round(3).to_dict(),
               'f1_std': round(R.f1_illicite.std(), 3)}
        pd.DataFrame([row]).to_csv(f'{RESULTS}/res_{slug(name)}.csv', index=False)   # remplace le fichier d'un seul tirage
        results.append(row); models[name] = (row['f1_val'], h0)
        print(f"{name:14s} F1 val={row['f1_val']:.3f} | F1 test={row['f1_illicite']:.3f} ± {row['f1_std']:.3f}  "
              f"(min {R.f1_illicite.min():.3f}, max {R.f1_illicite.max():.3f})  {time.time() - t0:.0f}s")
display(pd.DataFrame(results)[['modele', 'f1_val', 'precision', 'rappel', 'f1_illicite', 'f1_std']].set_index('modele'))'''),
 ('code', r'''res_df = pd.DataFrame(results)
plt.figure(figsize=(9, 4))
plt.barh(res_df.modele, res_df.f1_illicite, xerr=res_df.f1_std, color=['tab:blue' if 'LF' in m else 'tab:orange' for m in res_df.modele], capsize=4)
plt.axvline(0.796, color='k', ls='--'); plt.text(0.80, 0.2, 'RF LF\n(notebook 02)', fontsize=8)
plt.xlabel('F1 illicite (test), moyenne ± écart-type sur 5 graines'); plt.title('GNN : bleu = LF, orange = AF'); plt.show()'''),
 ('code', r'''fig, ax = plt.subplots(1, 2, figsize=(14, 4))
for name, c in curves.items():
    c = np.array(c); ax[0].plot(c[:, 0], c[:, 1], label=name); ax[1].plot(c[:, 0], c[:, 2], label=name)
ax[0].set_title('Loss d\'entraînement (graine 0)'); ax[1].set_title('F1 illicite, validation (pas 30 à 34)')
ax[1].legend(fontsize=8); [a.set_xlabel('époque') for a in ax]; plt.show()'''),
 ('md', r'''# Phase D : Embeddings pour le modèle hybride
On garde la couche cachée (64-d) du **meilleur GNN selon la validation** (jamais selon le test), graine 0. Le notebook 05 la donne à un Random Forest.'''),
 ('code', r'''best_name = max(models, key=lambda k: models[k][0])
np.save(f'{RESULTS}/emb_gnn_best.npy', models[best_name][1])
with open(f'{RESULTS}/emb_gnn_best.txt', 'w') as fh: fh.write(best_name)
print('Meilleur GNN en validation :', best_name)'''),
 ('md', r'''# À retenir
- Les GNN apprennent **en même temps** des features et de la structure, avec des poids **partagés** entre nœuds : ils fonctionnent donc sur des pas de temps jamais vus (inductif).
- Sur Elliptic, un GNN seul ne bat pas forcément le Random Forest : peu d'homophilie (notebook 01), et l'agrégation par moyenne **dilue** le signal rare d'un nœud illicite parmi des voisins licites ou inconnus.
- GraphSAGE et GAT protègent mieux l'identité du nœud (concaténation de soi, attention) que GCN.'''),
], '04_gnn_gcn_sage_gat.ipynb')

# ---------------------------------------------------------------- 05
nb([
 ('md', r'''# 05 · Modèle hybride et comparaison finale
**Idée :** combiner le meilleur des deux mondes. Le GNN apprend une représentation du **voisinage** (embedding 64-d), et le Random Forest, très fort sur les features tabulaires, prend la décision.
Ensuite : le tableau final de toutes les approches et l'analyse temporelle (fermeture du marché noir au pas 43).'''),
 *SETUP_CELLS, ('code', RF),
 ('md', '# Phase A : Random Forest + embeddings GNN'),
 ('code', r'''H = np.load(f'{RESULTS}/emb_gnn_best.npy'); gnn_name = open(f'{RESULTS}/emb_gnn_best.txt').read()
print('Embeddings de :', gnn_name, H.shape)
r1, _ = run_rf(f'RF LF + emb {gnn_name}', np.hstack([df[LF].values, H]), show=False)
r2, rf_hyb = run_rf(f'RF AF + emb {gnn_name}', np.hstack([df[AF].values, H]), show=True)
display(pd.DataFrame([r1, r2])[['modele', 'precision', 'rappel', 'f1_illicite']].set_index('modele'))'''),
 ('md', '# Phase B : Tableau final, de la centralité aux GNN'),
 ('code', r'''res = pd.concat([pd.read_csv(f) for f in glob.glob(f'{RESULTS}/res_*.csv')], ignore_index=True).drop_duplicates('modele')
def family(m):
    if 'emb gnn' in m.lower() or ('emb ' in m and 'RF' in m): return '4. Hybride'
    if m.startswith(('GCN', 'GraphSAGE', 'GAT')): return '3. GNN'
    if 'DeepWalk' in m or 'node2vec' in m: return '2. Embeddings'
    return '1. Classique'
res['famille'] = res.modele.map(family)
final = res[['famille', 'modele', 'precision', 'rappel', 'f1_illicite']].sort_values(['famille', 'f1_illicite'], ascending=[True, False])
display(final.set_index(['famille', 'modele']))
final.to_csv(f'{RESULTS}/tableau_final.csv', index=False)'''),
 ('code', r'''ax =final.sort_values('f1_illicite').plot.barh(x='modele', y='f1_illicite', figsize=(9, 8), legend=False,
        color=final.sort_values('f1_illicite').famille.map({'1. Classique': 'tab:blue', '2. Embeddings': 'tab:purple', '3. GNN': 'tab:orange', '4. Hybride': 'tab:red'}))
ax.set_xlabel('F1 classe illicite (test, pas 35 à 49)'); ax.set_title('Toutes les approches (bleu classique, violet embeddings, orange GNN, rouge hybride)')
plt.show()'''),
 ('md', r'''# Phase C : Robustesse dans le temps
Le F1 par pas de temps montre si un modèle reste fiable dans le futur. Vers le **pas 43**, un grand marché noir du darknet a fermé : les comportements illicites changent (*concept drift*).'''),
 ('code', r'''top = final.groupby('famille').head(1).modele.tolist()
cols = [f'f1_t{t}' for t in TEST_STEPS]
fig, ax = plt.subplots(figsize=(12, 4.5))
cnt = df[test_mask & (df.y == 1)].time_step.value_counts().sort_index()
ax2 = ax.twinx(); ax2.bar(cnt.index, cnt.values, alpha=.15, color='grey'); ax2.set_ylabel('nb illicites (gris)')
ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
for m in top:
    ax.plot(list(TEST_STEPS), res.set_index('modele').loc[m, cols].values, marker='o', label=m)
ax.axvline(43, color='k', ls='--'); ax.text(43.2, 0.92, 'fermeture du\nmarché noir', fontsize=9)
ax.set_xlabel('pas de temps'); ax.set_ylabel('F1 illicite')
ax.set_title('F1 illicite par pas de temps, meilleur modèle de chaque famille'); ax.legend(loc='center right', fontsize=8)
plt.show()'''),
 ('md', r'''# Conclusion
**Question :** que gagne-t-on à exploiter la structure du graphe, au-delà des features de la transaction (LF, F1 = 0,796) ?

| Famille | Meilleur résultat (F1 illicite) | Ce qu'on apprend |
|---|---|---|
| 1. Classique | RF AF **0,830** ; centralités seules 0,019 | Le voisinage aide (+0,034 avec les agrégats faits main), mais les centralités globales n'apportent rien (rang 59 à 99 sur 101). |
| 2. Embeddings | RF LF + DeepWalk 0,802 ; seuls **0,000** | Signal réel (F1 ≈ 0,6 en split aléatoire), mais **transductifs** : chaque pas de temps est une île de l'espace, rien ne se transfère au futur. |
| 3. GNN | GraphSAGE AF **0,679 ± 0,009** | Inductifs, mais seuls ils perdent face au RF : homophilie faible, le moyennage dilue le signal. GraphSAGE (concaténation de soi) est le meilleur et le plus stable ; GCN est le pire. |
| 4. Hybride | RF LF + emb GraphSAGE **0,818** | Le GNN apprend **automatiquement** environ 2/3 du gain des agrégats faits main (+0,022 sur +0,034). Ajouté à AF (0,827), il n'apporte rien de plus : redondant. |

**Réponse :** oui, la structure aide, mais **localement** (voisinage à 1-2 sauts), pas via des centralités globales. Le meilleur moyen de l'exploiter reste un Random Forest sur des features de voisinage ; un GNN sert à **apprendre** ces features quand on ne les a pas.

**Limite majeure :** après la fermeture du marché noir (pas 43), **tous** les modèles s'effondrent à F1 ≈ 0. Le modèle détecte les fraudes qu'il a déjà vues, pas les nouvelles : c'est une dérive de concept (*concept drift*).

**Perspectives :** modèles temporels (EvolveGCN), réentraînement continu, réglage du seuil de décision, explicabilité (GNNExplainer).'''),
], '05_hybride_final.ipynb')
