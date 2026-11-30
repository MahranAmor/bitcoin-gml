"""Builds notebooks/06_propagation_labels.ipynb.
The shared loading / evaluation cells are copied from notebook 05 so every notebook uses the same split and metrics.
Usage (repo root): .venv/Scripts/python.exe tools/build_nb06.py notebooks"""
import sys, os, nbformat as nbf

OUT = sys.argv[1] if len(sys.argv) > 1 else 'notebooks'
nb05 = nbf.read(os.path.join(OUT, '05_hybride_final.ipynb'), as_version=4)
shared = [c.source for c in nb05.cells if c.cell_type == 'code'][:3]   # SETUP, EVAL, RF (identical in all notebooks)

# Written from the executed results (run of 30 Nov 2026); update it if the numbers change.
CONCLUSION = r'''# Conclusion : ce que la propagation de labels apporte (et n'apporte pas)
**1. Seule, elle ne peut pas prédire le futur.** Aucune arête ne relie deux pas de temps : les labels du passé n'atteignent jamais une transaction future (score maximal reçu = 0, F1 = 0). Ce n'est pas un défaut de réglage, c'est la structure du graphe Elliptic.

**2. Sans label de test, on peut propager les scores du RF (lissage).** La validation choisit un lissage très faible ($\alpha = 0{,}1$) : F1 **0,832** contre **0,830** pour le RF AF (la précision passe de 0,971 à 0,981, le rappel ne bouge pas). Le gain est minime, car les features AF contiennent déjà la moyenne des voisins à 1 saut : propager à nouveau ajoute peu. Après le pas 43, rien ne change (0,033).

**3. Avec des labels récents, la propagation fonctionne, mais le RF réentraîné fait mieux.**

| Budget révélé par pas | LP seule : F1 43-49 | RF AF (passé seulement) : F1 43-49 | RF réentraîné : F1 43-49 |
|---|---|---|---|
| 10 % | 0,025 | 0,028 | **0,417** |
| 30 % | 0,477 | 0,021 | **0,533** |
| 50 % | 0,492 | 0,040 | **0,553** |

- La LP seule a besoin d'assez de labels (≥ 30 %) pour atteindre F1 ≈ 0,5 ; à 10 %, trop peu de nœuds révélés pour colorer leurs voisins (homophilie faible : 12 % de voisins illicites).
- Ajouter la propagation au RF (B3, B5) ne change presque rien, voire baisse un peu (B5 < B4) : le RF exploite déjà le voisinage via AF.
- Ce qui sauve la période 43-49, ce sont les **labels récents donnés au modèle** : avec seulement 10 % des labels de chaque pas, le RF réentraîné passe de 0,03 à 0,42.

**Réponse au professeur :** la propagation de labels est implémentée et vérifiée (identique à NetworkX à 99,7 %). Elle confirme qu'il existe un signal dans le graphe, mais sur Elliptic elle ne bat pas le Random Forest sur les features de voisinage, et elle ne peut pas fonctionner sans labels dans le même pas de temps. Sa vraie leçon est ailleurs : contre la dérive après le pas 43, il faut **des labels frais** (budget d'étiquetage, apprentissage actif), et c'est un modèle réentraîné qui en tire le meilleur parti.

*Note :* dans le tableau 1, « F1 moyen par pas » est la moyenne des F1 de chaque pas (0,086 pour RF AF sur 43-49), alors que les autres tableaux calculent un F1 global sur toute la période (0,033) : les deux mesurent la même chute.'''

cells = [
('md', r'''# 06 · Propagation de labels : comment l'utiliser sur Elliptic
**Question du professeur :** utiliser l'approche *label propagation* (propagation de labels) pour détecter les transactions illicites.

**L'idée (cours, méthodes semi-supervisées) :** des nœuds dont on connaît le label « colorent » leurs voisins. Chaque nœud inconnu prend la **moyenne** des labels de ses voisins, et on répète jusqu'à stabilité (fonction harmonique) :

$$f(i) = \frac{1}{\deg(i)} \sum_{j \in N(i)} f(j) \quad \text{pour les nœuds inconnus,} \qquad f(i) = y_i \text{ pour les nœuds étiquetés.}$$

Si $f(i) > 0{,}5$ : illicite, sinon licite. Elle repose sur l'**homophilie** (des nœuds reliés se ressemblent) et n'utilise **que le graphe**, aucune feature.

**Plan du notebook**

| Partie | Question | Protocole |
|---|---|---|
| 0 | Pourquoi la propagation seule ne peut pas prédire le futur ? (preuve chiffrée) | temporel |
| A | Propagation **sans aucun label de test** : lisser les scores du Random Forest sur le graphe | temporel strict, **comparable** aux notebooks 02 à 05 |
| B | Propagation **avec quelques labels récents** (budget d'étiquetage de 10 %, 30 %, 50 % par pas) | temporel + labels du présent, **tableau séparé** |
| C | Benchmark final et conclusion | |'''),
('md', '# Chargement des données\nMême cellule dans tous les notebooks : même découpage, mêmes métriques, résultats comparables.'),
('code', shared[0]),
('code', shared[1]),
('code', shared[2]),

('md', r'''# Partie 0 : Comprendre la propagation sur un petit exemple
Chaîne de 4 transactions : `I — A — B — L`, où **I** est illicite (1) et **L** licite (0) sont connues, **A** et **B** inconnues.
À chaque itération, A et B prennent la moyenne de leurs voisins. Résultat attendu : A = 2/3 (plutôt illicite), B = 1/3 (plutôt licite).'''),
('code', r'''import scipy.sparse as sp, time
# Petit exemple : I - A - B - L
A_toy = np.array([[0,1,0,0],[1,0,1,0],[0,1,0,1],[0,0,1,0]], float)
P_toy = A_toy / A_toy.sum(1, keepdims=True)              # matrice de transition : "moyenne des voisins"
f = np.array([1., 0., 0., 0.]); known = [0, 3]; y_known = [1., 0.]
for it in range(1, 31):
    f = P_toy @ f; f[known] = y_known                     # propager puis remettre les labels connus
    if it in (1, 2, 5, 30): print(f"itération {it:2d} : I={f[0]:.2f}  A={f[1]:.2f}  B={f[2]:.2f}  L={f[3]:.2f}")
print("=> A est classée illicite (0,67 > 0,5), B licite (0,33 < 0,5)")'''),

('md', r'''# Partie 0 : Le graphe Elliptic et la propagation
On construit la matrice de transition $P = D^{-1}A$ (graphe non orienté) sur les 203 769 transactions.
Une seule fonction `propagate` sert à **toutes** les méthodes du notebook :

$$f \leftarrow (1-\alpha)\, f_0 + \alpha\, P f, \qquad f_i = y_i \text{ pour les nœuds dont le label est révélé}$$

- $\alpha = 1$, $f_0 = 0$ : **propagation de labels pure** (fonction harmonique, comme `nx.harmonic_function`).
- $\alpha < 1$, $f_0$ = probabilité du Random Forest : **lissage** des prédictions du RF par le graphe (étape *Smooth* de *Correct & Smooth*, Huang et al. 2021). $\alpha$ règle la confiance donnée aux voisins.'''),
('code', r'''idx = {tx: i for i, tx in enumerate(df.txId)}
N = len(df)
src, dst = edges.txId1.map(idx).values, edges.txId2.map(idx).values
Adj = sp.coo_matrix((np.ones(2 * len(src)), (np.r_[src, dst], np.r_[dst, src])), shape=(N, N)).tocsr()
Adj.data[:] = 1
deg = np.asarray(Adj.sum(1)).ravel()
P = (sp.diags(1 / np.maximum(deg, 1)) @ Adj).tocsr()
step, y = df.time_step.values, df.y.values
lab = y != -1

def propagate(f0, rev_idx, alpha, n_iter=None):
    """Propagation sur le graphe. rev_idx : nœuds dont le label est révélé (gardent leur vrai label)."""
    n_iter = n_iter or (300 if alpha == 1 else 50)
    f = f0.astype(float).copy(); f[rev_idx] = y[rev_idx]
    for _ in range(n_iter):
        f = (1 - alpha) * f0 + alpha * (P @ f)
        f[rev_idx] = y[rev_idx]
    return f

print(f"arêtes entre deux pas de temps différents : {(step[src] != step[dst]).sum()} sur {len(src)}")
print(f"nœuds étiquetés dans les pas de test (35-49) : {(lab & (step >= 35)).sum()}, "
      f"dont utilisables au moment de prédire (protocole temporel) : 0")'''),
('md', r'''### Vérification : notre `propagate` donne le même résultat que NetworkX
Sur un pas de test, on révèle 50 % des labels et on compare avec `nx.harmonic_function` (utilisée au notebook 02).'''),
('code', r'''import networkx as nx
from networkx.algorithms.node_classification import harmonic_function
t = 40; rng = np.random.default_rng(SEED)
ids_t = np.where(step == t)[0]; lab_t = ids_t[lab[ids_t]]
rev = rng.choice(lab_t, len(lab_t) // 2, replace=False); hid = np.setdiff1d(lab_t, rev)
ours = propagate(np.zeros(N), rev, alpha=1)[hid] > 0.5
G = nx.Graph(); G.add_nodes_from(ids_t)
sub = (step[src] == t); G.add_edges_from(zip(src[sub], dst[sub]))
for n in rev: G.nodes[n]['label'] = int(y[n])
nxp = dict(zip(G.nodes(), harmonic_function(G)))
theirs = np.array([nxp[n] == 1 for n in hid])
print(f"pas {t} : accord avec NetworkX sur {len(hid)} nœuds cachés = {100 * (ours == theirs).mean():.1f} %")'''),
('md', r'''### Pourquoi la propagation seule ne peut pas prédire le futur
Dans le protocole temporel, on connaît les labels des pas 1 à 34 et on prédit les pas 35 à 49. Or **aucune arête ne relie deux pas de temps** (cellule ci-dessus : 0 arête).
Les labels du passé ne peuvent donc **jamais atteindre** une transaction future : tous les scores restent à 0 et tout est classé licite.'''),
('code', r'''rev_train = np.where(train_mask.values)[0]                 # on révèle TOUS les labels du passé
f = propagate(np.zeros(N), rev_train, alpha=1)
te = test_mask.values
print(f"score maximal reçu par un nœud de test : {f[te].max():.3f}")
p, r, f1, _ = precision_recall_fscore_support(y[te], (f[te] > 0.5).astype(int), average='binary', zero_division=0)
print(f"Propagation pure, protocole temporel : précision {p:.3f} | rappel {r:.3f} | F1 illicite {f1:.3f}")
print("=> Pour utiliser la propagation, il faut soit des scores de départ dans le futur (Partie A), soit quelques labels du présent (Partie B).")'''),

('md', r'''# Partie A : Propagation sans label de test (protocole temporel strict)
**Idée :** les nœuds de test n'ont pas de label, mais le Random Forest leur donne une **probabilité** d'être illicite. On propage ces probabilités sur le graphe : un nœud entouré de nœuds suspects devient plus suspect (*Smooth* de Correct & Smooth).

**Choix de $\alpha$ honnête :** RF entraîné sur les pas 1 à 29, $\alpha$ choisi sur la validation (pas 30 à 34), puis RF réentraîné sur 1 à 34 et test **une seule fois** sur 35 à 49. $\alpha = 0$ redonne le RF seul.'''),
('code', r'''X_AF = df[AF].values.astype(np.float32)

def rf_proba(m_train, n_trees=500):
    sc = StandardScaler().fit(X_AF[m_train])
    rf = RandomForestClassifier(n_estimators=n_trees, n_jobs=-1, random_state=SEED).fit(sc.transform(X_AF[m_train]), y[m_train])
    return rf.predict_proba(sc.transform(X_AF))[:, 1]

t0 = time.time()
p_val = rf_proba(lab & (step <= 29))                       # pour choisir alpha
p_test = rf_proba(train_mask.values)                       # modèle final (le même que "RF AF")
print(f"RF entraînés en {time.time() - t0:.0f}s")

ALPHAS = [0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
mv = lab & (step >= 30) & (step <= 34)
val_f1 = {a: precision_recall_fscore_support(y[mv], (propagate(p_val, [], a)[mv] > 0.5).astype(int),
                                             average='binary', zero_division=0)[2] for a in ALPHAS}
print("F1 validation (pas 30-34) selon alpha :", {a: round(v, 3) for a, v in val_f1.items()})
ALPHA_A = max(val_f1, key=val_f1.get)
print("alpha choisi sur la validation :", ALPHA_A)'''),
('code', r'''st = step[te]
res_A = []
res_A.append(evaluate('RF AF (reference)', y[te], (p_test[te] > 0.5).astype(int), st, show=False))
f_smooth = propagate(p_test, [], ALPHA_A)
res_A.append(evaluate('RF AF + LP lissage', y[te], (f_smooth[te] > 0.5).astype(int), st, show=True))

def periods(pred):
    out = {}
    for name, m in [('35-42', te & (step < 43)), ('43-49', te & (step >= 43))]:
        out[f'F1 {name}'] = round(precision_recall_fscore_support(y[m], pred[m], average='binary', zero_division=0)[2], 3)
    return out
tabA = pd.DataFrame([{**{k: r[k] for k in ['modele', 'precision', 'rappel', 'f1_illicite']}, **periods(pr)}
                     for r, pr in zip(res_A, [(p_test > 0.5).astype(int), (f_smooth > 0.5).astype(int)])])
display(tabA.set_index('modele'))
os.remove(f'{RESULTS}/res_rf_af_reference.csv')            # doublon de "RF AF" (notebook 02) : hors du tableau final'''),

('md', r'''# Partie B : Propagation avec quelques labels récents (budget d'étiquetage)
**Scénario réaliste :** chaque période, des analystes vérifient une petite partie des nouvelles transactions. On **révèle k %** des labels de chaque pas de test (k = 10 %, 30 %, 50 %) et on prédit les **(100 − k) % restants**, jamais vus par aucun modèle.

| Modèle | Labels du passé (1-34) | Labels révélés du pas courant | Graphe |
|---|---|---|---|
| B1. LP seule (harmonique) | non | oui (propagés) | oui |
| B2. RF AF | oui | non | non |
| B3. RF AF + LP | oui | oui (propagés) | oui |
| B4. RF AF réentraîné | oui (+ pas de test précédents) | oui (ajoutés à l'entraînement) | non |
| B5. RF AF réentraîné + LP | oui (+ pas de test précédents) | oui (entraînement **et** propagation) | oui |

- B4/B5 : avant chaque pas de test t, le RF est réentraîné sur tous les pas < t (on suppose que leurs labels sont connus après coup, comme le test « RF retrained every step » d'Adam) **plus** les labels révélés du pas t. 200 arbres pour limiter le temps de calcul.
- $\alpha$ de B3/B5 choisi sur la validation (pas 30 à 34) avec le même budget.
- Moyenne sur **3 tirages** des labels révélés. **Ces scores ne sont pas comparables à la Partie A** : le modèle voit une partie des labels du présent, et on évalue seulement les nœuds cachés.'''),
('code', r'''BUDGETS, SEEDS_B = [0.1, 0.3, 0.5], [0, 1, 2]

def reveal(steps, k, rng):
    out = []
    for t in steps:
        ids = np.where(lab & (step == t))[0]
        out.append(rng.choice(ids, int(round(k * len(ids))), replace=False))
    return np.concatenate(out)

def scores(pred, hidden):
    out = {}
    for name, m in [('F1 tout', np.ones(N, bool)), ('F1 35-42', step < 43), ('F1 43-49', step >= 43)]:
        h = hidden & m
        out[name] = precision_recall_fscore_support(y[h], pred[h], average='binary', zero_division=0)[2]
    return out

# alpha par budget, choisi sur la validation (RF 1-29, pas 30-34)
ALPHA_B = {}
for k in BUDGETS:
    rv = reveal(range(30, 35), k, np.random.default_rng(99)); hv = mv.copy(); hv[rv] = False
    f1s = {a: precision_recall_fscore_support(y[hv], (propagate(p_val, rv, a)[hv] > 0.5).astype(int), average='binary', zero_division=0)[2]
           for a in ALPHAS[1:]}
    ALPHA_B[k] = max(f1s, key=f1s.get)
print("alpha choisi par budget :", ALPHA_B)

rows, t0 = [], time.time()
for k in BUDGETS:
    for s in SEEDS_B:
        rv = reveal(TEST_STEPS, k, np.random.default_rng(s))
        hidden = te.copy(); hidden[rv] = False
        # B4 : RF réentraîné avant chaque pas de test, avec les labels révélés du pas
        p_re = np.zeros(N)
        for t in TEST_STEPS:
            m = lab & (step < t); m[rv[step[rv] == t]] = True
            sc = StandardScaler().fit(X_AF[m])
            rf = RandomForestClassifier(200, n_jobs=-1, random_state=SEED).fit(sc.transform(X_AF[m]), y[m])
            ids = step == t
            p_re[ids] = rf.predict_proba(sc.transform(X_AF[ids]))[:, 1]
        preds = {
            'B1. LP seule': propagate(np.zeros(N), rv, 1),
            'B2. RF AF': p_test,
            'B3. RF AF + LP': propagate(p_test, rv, ALPHA_B[k]),
            'B4. RF AF reentraine': p_re,
            'B5. RF AF reentraine + LP': propagate(p_re, rv, ALPHA_B[k]),
        }
        for name, f in preds.items():
            rows.append({'budget': f'{int(k * 100)} %', 'graine': s, 'modele': name, **scores((f > 0.5).astype(int), hidden)})
    print(f"budget {int(k * 100)} % terminé, {time.time() - t0:.0f}s")

B = pd.DataFrame(rows)
tabB = B.groupby(['budget', 'modele'])[['F1 tout', 'F1 35-42', 'F1 43-49']].agg(['mean', 'std']).round(3)
tabB.to_csv(f'{RESULTS}/propagation_budget.csv')          # pas de préfixe res_ : protocole différent, hors tableau final
display(tabB)'''),
('code', r'''fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
mean = B.groupby(['budget', 'modele'])[['F1 35-42', 'F1 43-49']].mean().reset_index()
for ax, col in zip(axes, ['F1 35-42', 'F1 43-49']):
    for name, g in mean.groupby('modele'):
        ax.plot(g.budget, g[col], marker='o', label=name)
    ax.set_title(f'{col.replace("F1 ", "Pas ")}' + (' (après la fermeture du marché noir)' if '43' in col else ''))
    ax.set_xlabel('labels révélés par pas de test'); ax.grid(alpha=.3)
axes[0].set_ylabel('F1 illicite (nœuds cachés)'); axes[1].legend(fontsize=8)
plt.suptitle('Budget d\'étiquetage : qui profite des labels récents ?'); plt.tight_layout(); plt.show()'''),

('md', r'''# Partie C : Benchmark final
### Tableau 1 : protocole temporel strict (aucun label de test), toutes les méthodes du projet
Même découpage et même métrique que les notebooks 02 à 05 ; la propagation y entre sous forme de **lissage** (Partie A).'''),
('code', r'''res = pd.concat([pd.read_csv(f) for f in glob.glob(f'{RESULTS}/res_*.csv')], ignore_index=True).drop_duplicates('modele')
def family(m):
    if 'LP' in m: return '5. Propagation de labels'
    if 'emb gnn' in m.lower() or ('emb ' in m and 'RF' in m): return '4. Hybride'
    if m.startswith(('GCN', 'GraphSAGE', 'GAT')): return '3. GNN'
    if 'DeepWalk' in m or 'node2vec' in m: return '2. Embeddings'
    return '1. Classique'
res['famille'] = res.modele.map(family)
cols_pre, cols_post = [f'f1_t{t}' for t in range(35, 43)], [f'f1_t{t}' for t in range(43, 50)]
res['F1 moyen par pas 35-42'] = res[cols_pre].mean(1).round(3)
res['F1 moyen par pas 43-49'] = res[cols_post].mean(1).round(3)
final = res[['famille', 'modele', 'precision', 'rappel', 'f1_illicite', 'F1 moyen par pas 35-42', 'F1 moyen par pas 43-49']] \
    .sort_values(['famille', 'f1_illicite'], ascending=[True, False])
display(final.set_index(['famille', 'modele']))
final.to_csv(f'{RESULTS}/tableau_final_06.csv', index=False)'''),
('md', r'''### Tableau 2 : avec un budget d'étiquetage (protocole B)
F1 illicite moyen sur les nœuds cachés (3 tirages). Ligne de référence : sans aucun label récent, le RF AF fait 0,915 sur 35-42 et **0,033** sur 43-49 ; le RF réentraîné à chaque pas fait 0,099 sur 43-49 (tests de dérive d'Adam).'''),
('code', r'''piv = B.groupby(['modele', 'budget'])[['F1 tout', 'F1 43-49']].mean().round(3).unstack('budget')
display(piv)'''),
('md', CONCLUSION),
]

nb = nbf.v4.new_notebook()
nb.metadata = nb05.metadata
nb.cells = [nbf.v4.new_markdown_cell(s) if k == 'md' else nbf.v4.new_code_cell(s) for k, s in cells]
nbf.write(nb, os.path.join(OUT, '06_propagation_labels.ipynb'))
print('written', os.path.join(OUT, '06_propagation_labels.ipynb'), len(nb.cells), 'cells')
