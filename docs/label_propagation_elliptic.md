# Label propagation on the Elliptic Bitcoin graph

**Project:** Graph Machine Learning, illicit Bitcoin transaction detection (Elliptic dataset)
**Notebook:** `notebooks/06_propagation_labels.ipynb`

## 1. What we implemented

Label propagation (the harmonic function): every unlabelled node takes the **average label of its neighbours**, and labelled nodes keep their true label. We repeat until the values stop changing. A score above 0.5 means illicit.

- Our implementation matches NetworkX `harmonic_function` on **99.7%** of nodes.
- It uses **only the graph**, no transaction features. It relies on **homophily** (linked nodes look alike).
- On a 4-node chain `I – A – B – L` (I illicit, L licit), it gives A = 0.67 (illicit) and B = 0.33 (licit).

## 2. Why label propagation alone cannot predict the future

Our protocol learns on time steps 1–34 and predicts steps 35–49.

- **0 edges out of 234,355** connect two different time steps. Each step is a separate graph.
- Past labels can therefore never reach a future transaction. Propagating all the training labels gives a maximum score of **0.000** on the test steps, so **F1 = 0**.

This comes from how the graph is built, not from a tuning problem. To use label propagation, we need either scores to propagate in the future steps (A), or a few labels from the current step (B).

## 3. Results

### A. No test labels (same protocol as all other models)
The Random Forest probabilities are spread over the graph (the "Smooth" step of Correct & Smooth). The smoothing strength was chosen on validation steps 30–34.

| Model | Precision | Recall | F1 illicit | F1 steps 43–49 |
|---|---|---|---|---|
| RF on AF features | 0.971 | 0.724 | 0.830 | 0.033 |
| RF on AF + label propagation smoothing | 0.981 | 0.722 | **0.832** | 0.033 |

The gain is minimal: the AF features already contain the average of the 1-hop neighbours, and homophily is weak (only 12% of an illicit node's neighbours are illicit).

### B. With a labelling budget (k% of each test step revealed)
F1 on steps 43–49 (after the dark market shutdown), on the hidden nodes only, mean of 3 random draws. Not comparable to table A, because the models see part of the current labels.

| Model | 10% | 30% | 50% |
|---|---|---|---|
| Label propagation alone | 0.025 | 0.477 | 0.492 |
| RF on AF (past labels only) | 0.028 | 0.021 | 0.040 |
| RF on AF + label propagation | 0.029 | 0.021 | 0.040 |
| **RF on AF retrained (past + revealed labels)** | **0.417** | **0.533** | **0.553** |
| RF on AF retrained + label propagation | 0.373 | 0.514 | 0.530 |

- With enough fresh labels (30% or more), label propagation alone recovers about 0.5 F1 after step 43, where every other model collapses.
- A Random Forest retrained on the same fresh labels does better. With only 10% of the labels, it goes from 0.03 to 0.42.
- Adding label propagation on top of the retrained RF lowers the score slightly.

## 4. Can label propagation label the unknown transactions (77% of nodes)?

**Partly: it can score them, but those scores cannot be used as true labels.**

- **They cannot be checked.** On labelled nodes, label propagation reaches F1 of about 0.57–0.71 when half the labels are revealed, so it misses about 1 illicit in 3 or 4 even in good conditions.
- **Unknown transactions are not a random sample.** They are the ones Elliptic could not identify, so accuracy measured on labelled nodes may not carry over to them.
- **Pseudo-labelling them was already tested without gain.** Self-training on the unknown transactions of the training period added 17k to 92k pseudo-labels, mostly licit. Result: F1 0.831 vs 0.830 (confirmation bias). It also does not help after step 43, because pseudo-labels repeat old fraud patterns.

**The realistic use is to rank unknown transactions for analysts (active learning):**
1. Score the unknown transactions with label propagation, or RF + label propagation.
2. Send the most suspicious ones to analysts for a real label.
3. Retrain the model with these real labels. This is what recovers performance after step 43 in table B.

## 5. Conclusion

- Label propagation is implemented and checked. It confirms there is signal in the graph, but on Elliptic it does not beat a Random Forest on neighbour features, and it cannot work without labels in the same time step.
- Against the drift after step 43, the solution is **fresh labels** (labelling budget, active learning). Label propagation is most useful to **choose which transactions to label**, not to replace the labelling.
