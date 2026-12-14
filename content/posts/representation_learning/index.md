---
title: "A Sequence Is a Graph in Disguise"
date: 2026-12-13
math: true
categories: ["recommender systems", "representation learning"]
toc: true
---

I keep a graph to track my posts and find that it all comes back to representation learning. The theme is quite fitting, for now I am a representation learning engineer at Meta Ranking AI.

{{< figure src="https://www.dropbox.com/scl/fi/mdnfg1bly5qb4bjq5d2lv/Screenshot-2026-12-13-at-10.45.19-AM.png?rlkey=r6dfzkmmgc570ddiq2vnke7rc&st=ba7qaxex&raw=1" width="1800" >}}

In life, you get to know someone by looking at the people around them (a social graph) or the things they've done over time (an action sequence). At most companies, graph learning, sequence learning, and other kinds of representation learning each have their own turf and often contend with each other --- just as in a classic ML textbook like [Murphy (2022)](https://probml.github.io/pml-book/book1.html), where each gets its own chapter, hundreds of pages apart. But deep down, **all representation models are connected**.

<!--more-->

Having worked on both graph and sequence models, it only hit me recently that a sequence is just a graph in disguise: nodes are items and user states $(u, t)$ over time; edges connect past states to future ones and each state to the items engaged at that moment.

If rival paradigms are just different readings of the same log optimizing the same underlying math, then **they must overlap in predictable ways --- and diverge in equally predictable ways.** I've been trying to be "productive" for so long --- this post is my theoretical indulgence. Maybe it also pays rent by showing where models are redundant, what each uniquely contributes, and how one can borrow from another.

# One Log, Three Readings

One tiny log is enough to see the whole story. User $u$ leaves four events over four days; a second user, $v$, views $i_2$ and later buys $i_3$.

| Day | User $u$'s event | Item (brand) | State after event | Next target to predict |
|---|---|---|---|---|
| 1 | view | $i_1$ ($A$) | $s_1 = f(i_1)$ | $i_2$: same brand $A$ (familiar) |
| 2 | view | $i_2$ ($A$) | $s_2 = f(i_1, i_2)$ | $i_3$: new brand $B$ (novel) |
| 3 | buy | $i_3$ ($B$) | $s_3 = f(i_1, i_2, i_3)$ | $i_1$: seen before (repeat) |
| 4 | view | $i_1$ ($A$) | $s_4 = f(i_1, i_2, i_3, i_1)$ | whatever comes next |

Watch how this single log admits three readings:

{{< figure src="one_log_three_readings.jpg" caption="One log, three readings. Rewriting a sequence as a temporal graph is lossless. Collapsing time produces a static graph --- and you can only unroll it back if timestamps survived." width="1800" >}}

1. **Sequence.** Keep $u$'s events in chronological order: $[i_1, i_2, i_3, i_1]$. Each prefix produces a state $s_t$ trained to predict what comes next.
2. **Temporal graph (the lossless rewrite).** Split node $u$ into one state node per timestamp: $(u, t_1) \to (u, t_2) \to (u, t_3) \to (u, t_4)$, each linked to the item engaged at time $t$. Past edges are inputs; future edges are targets. Nothing is lost --- a sequence *is* this directed temporal graph.
3. **Static graph (collapse time).** Merge $u$'s state nodes back into one node $u$, drop timestamps, and fold the day-1 and day-4 views of $i_1$ into a single edge. Put $v$ in the same graph and add side edges a timeline never carried: $i_1 \to A$, $i_2 \to A$, $i_3 \to B$.

The round trip is asymmetric. Going **sequence $\to$ static graph** is always possible, and lossy: you trade away order, recency, and repeats for a global view across users and side entities. Going **static graph $\to$ sequence** works *only* if timestamps survived on the edges so you can sort $u$'s edges and unroll $u$ back into $(u, t)$ states.

Between the two sits the temporal graph network ([TGAT](https://arxiv.org/abs/2002.07962)), making a user sequence model just a 1-hop temporal graph around one user. Practitioners walk this bridge constantly: [DeepWalk](https://arxiv.org/abs/1403.6652) turned graphs into sequences via random walks to borrow word2vec; [SR-GNN](https://arxiv.org/abs/1811.00855) turned sessions into directed graphs to run a GNN; Alibaba's [EGES](https://arxiv.org/abs/1803.02349) went full circle, building an item graph from behavior sequences and walking it back into sequences.

# Same Edges, Same Loss --- Until You Change the Negatives

Lay the main representation families side by side on our 6-event log, and their positive pairs line up almost one for one:

| Family | Positive pair from the toy log | What "similar" means |
|---|---|---|
| Matrix factorization | A user and an engaged item: $(u, i_1), (v, i_3)$ | Engaged by the same users |
| [Item2Vec](https://arxiv.org/abs/1603.04259) | Two items close in a timeline: $(i_1, i_2), (i_2, i_3)$ | Co-occur in sessions |
| [DeepWalk](https://arxiv.org/abs/1403.6652) | Two nodes close on a random walk: all of the above, plus $(u, v)$ | Reachable by short paths |
| Knowledge graph ([TransE](https://proceedings.neurips.cc/paper/2013/file/1cecc7a77928ca8133fa24680a88d2f9-Paper.pdf), [TwHIN](https://arxiv.org/abs/2202.05387)) | Two ends of a typed edge: $u \xrightarrow{\text{buy}} i_3$, $i_1 \to A$ | Linked by the same relations |
| Contrastive sequence ([PinnerFormer](https://arxiv.org/abs/2205.04507)) | A history so far and a future item: $[i_1, i_2] \to i_3$ | Lead to the same futures |

A knowledge graph's engagement edges and a sequence model's future targets are literally the same user--item pairs, seen without and with time.

Even more striking, **their losses optimize for the exact same quantity.** As Lilian Weng surveys in her posts on [self-supervised](https://lilianweng.github.io/posts/2019-11-10-self-supervised/) and [contrastive learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/), contrastive objectives balance pulling positive pairs together (*alignment*) and pushing unrelated pairs apart (*uniformity*, [Wang & Isola, 2020](https://arxiv.org/abs/2005.10242)). Train a dot-product score $s(x, y)$ with negative sampling or InfoNCE against negatives drawn from $q(y)$, and the optimal score converges to a log density ratio:

$$s^*(x, y) = \log \frac{p(y \mid x)}{q(y)} + \text{const}.$$

When negatives match item frequency ($q(y) = p(y)$), that ratio is the **pointwise mutual information (PMI)**:

$$\text{PMI}(x, y) = \log \frac{p(x, y)}{p(x)p(y)}.$$

This one optimum quietly unifies half of representation learning:

- Word2vec with negative sampling factorizes a shifted PMI matrix ([Levy & Goldberg, 2014](https://proceedings.neurips.cc/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html)).
- DeepWalk, LINE, and node2vec factorize closed-form PMI-like graph matrices ([Qiu et al., 2018](https://arxiv.org/abs/1710.02971)).
- InfoNCE recovers the exact same density ratio ([van den Oord et al., 2018](https://arxiv.org/abs/1807.03748)), and a spectral contrastive loss over augmented image pairs recovers the top eigenvectors of an implicit similarity graph ([HaoChen et al., 2021](https://arxiv.org/abs/2106.04156)).

What *splits* two models with identical positives is the denominator $q(y)$ --- **what counts as "chance"**:

- **In-batch (popularity) negatives** set $q(y) \propto p(y)$, dividing popularity out to recover pure PMI: what is *distinctive* about this user.
- **Uniform corpus negatives** (or in-batch negatives with a $-\log q(y)$ **logQ correction**, [Yi et al., 2019](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/)) flatten $q(y)$, estimating $\log p(y \mid x)$ with popularity kept in (see my {{< backlink "negative_sampling" "post" >}} on negative sampling).
- **Shown-but-skipped impressions** change the question altogether: "chance" becomes "items the system already thought were plausible." That trains a sharp *ranker*, not a *retriever* --- at Facebook Search, training retrieval on non-click impressions instead of random negatives lost 55% recall in absolute terms ([Huang et al., 2020](https://arxiv.org/abs/2006.11632)).

# What's Left Is Three Dials

Once positives and negatives are fixed, only three choices separate a static graph model from a sequence model:

1. **Order.** Collapse timestamps into one node per user, or unroll them into states $(u, t)$.
2. **Store vs. compute.** *Store* a learned row per ID in a table (matrix factorization, DeepWalk, TwHIN) or *compute* a vector on the fly from neighbors and features ([GraphSAGE](https://arxiv.org/abs/1706.02216), [PinSage](https://arxiv.org/abs/1806.01973), sequence models) --- {{< sidenote "transductive vs. inductive" >}}Transductive models only hold vectors for IDs seen during training. Inductive models compute vectors for brand-new nodes from their features or neighbors.{{< /sidenote >}}.
3. **Average.** How neighbors' vectors get combined --- uniform mean, fixed graph weights, or learned attention.

Even **store vs. compute** is closer than it looks. Take one gradient step on user $u$'s stored row under a logistic loss pulling $u$ toward engaged items $a$ and away from negatives $n$:

$$u \leftarrow u + \eta \Big( \sum_a w_a a - \sum_n w_n n \Big), \qquad w_a = 1 - \sigma(u \cdot a),\; w_n = \sigma(u \cdot n).$$

**Training a lookup table is neighbor averaging in slow motion**: each step passes signal one hop, and over many steps $u$ and $v$ both drift toward $i_2$ and $i_3$, pulling $v$ near $i_1$ without explicitly walking any path. A computed model does the exact same averaging in **one forward pass**.

Flip one dial at a time, and one end of the RecSys zoo walks straight into the other: start with **Matrix Factorization** (stored rows, no order) $\to$ turn on explicit neighbor *averaging* to get **[LightGCN](https://arxiv.org/abs/2002.02126)** $\to$ flip *store* to *compute* to get **GraphSAGE** $\to$ turn *order* on and let attention pick the weights to get **PinnerFormer**. (Or change MF's positives from user--item pairs to session pairs for **Item2Vec**, then swap sessions for random walks to get **DeepWalk**.)

# The Same Dials Elsewhere

I used to think this was just a quirky bridge between graphs and sequences. Then I flipped through [Murphy (2022)](https://probml.github.io/pml-book/book1.html) and saw the same dials turning one textbook chapter into another.

My favorite example is how **attention (Ch. 15), kNN (Ch. 16), and k-means (Ch. 21)** are all one weighted average, $\text{out}(q) = \sum_i w_i v_i$, with different weights.

Plug in three numbers. Suppose a query $q$ has similarities $s = [1.0,\; 0.8,\; 0.0]$ to three keys with values $[10,\; 20,\; 30]$. Turn the softmax temperature $\tau$ down:

- **$\tau = 1.0$ (soft attention):** weights $[0.46,\; 0.37,\; 0.17] \;\to\; \text{output} = 17.1$.
- **$\tau = 0.1$ (sharper attention):** weights $[0.88,\; 0.12,\; 0.00] \;\to\; \text{output} = 11.2$.
- **$\tau = 0.01$ (1-NN):** weights $[1.00,\; 0.00,\; 0.00] \;\to\; \text{output} = 10.0$.

Attention is a Nadaraya--Watson kernel smoother ([Tsai et al., 2019](https://arxiv.org/abs/1908.11775)), or a soft dictionary lookup (see my {{< backlink "attention_as_dict" "post" >}}); kNN is the same dictionary with a hard cutoff (for equal-length keys, maximizing $q \cdot k$ is identical to minimizing $\lVert q - k \rVert^2$). Run soft attention in *both* directions --- points attending over centroids, centroids averaging their points --- and you get **soft k-means** (and with learned projections, [Slot Attention](https://arxiv.org/abs/2006.15055) or [Set Transformer](https://arxiv.org/abs/1810.00825)).

```python
import torch

def attention(q, K, V, tau):
    # soft: every key gets weight; tau -> 0 recovers 1-NN
    w = torch.softmax(K @ q / tau, dim=0)
    return w @ V

def knn(q, K, V, k):
    # hard: top-k keys split the weight equally
    idx = torch.topk(K @ q, k).indices
    return V[idx].mean(dim=0)

def soft_kmeans_step(X, C, beta):
    # points attend to centroids, then centroids average their points
    R = torch.softmax(-beta * torch.cdist(X, C) ** 2, dim=1)
    return (R.T @ X) / R.sum(dim=0)[:, None]
```

Cognitive science met this exact continuum decades earlier: **exemplar models** attend over every stored memory, **prototype models** compress each category to a k-means centroid, and [Griffiths et al. (2007)](https://escholarship.org/uc/item/5p6505mf) showed they are two endpoints of one family --- a debate ML replayed as [Matching Networks](https://arxiv.org/abs/1606.04080) vs. [Prototypical Networks](https://arxiv.org/abs/1703.05175).

Once you look for them, the same kind of translation connects chapters across all of representation learning:

| Models | Why they are the same math | The dial that changes |
|---|---|---|
| **CNN** (Ch. 14) $\leftrightarrow$ **Transformer** (Ch. 15) $\leftrightarrow$ **GNN** (Ch. 23) | Same message passing over a 2D pixel grid, a complete token graph, or an arbitrary network ([Joshi, 2025](https://arxiv.org/abs/2506.22084)) | **Topology:** which nodes count as neighbors |
| **PCA / MF** (Ch. 20, 22) $\leftrightarrow$ **Sparse Coding** $\leftrightarrow$ **GMM & K-Means** (Ch. 21) | All minimize $\lVert X - ZW \rVert_F^2$: unconstrained $Z$ gives PCA/MF; sparse $Z$ gives dictionary learning; soft probabilities give GMMs; one-hot $Z$ gives **k-means** | **Code constraint:** continuous vs. sparse vs. discrete clusters |
| **Next-Token Softmax** ([SASRec](https://arxiv.org/abs/1808.09781), LLMs) $\leftrightarrow$ **InfoNCE** | Full-vocabulary softmax $\frac{\exp(s \cdot e_{y^+})}{\sum_v \exp(s \cdot e_v)}$ *is* InfoNCE with the entire catalog as negatives; sample the denominator and you're back at contrastive learning | **Negative set:** full catalog vs. sampled negatives |
| **Contrastive SSL** ([SimCLR](https://arxiv.org/abs/2002.05709)) $\leftrightarrow$ **Covariance SSL** ([Barlow Twins](https://arxiv.org/abs/2103.03230), [VICReg](https://arxiv.org/abs/2105.04906)) | Contrastive pushes *examples* apart via $ZZ^\top$; non-contrastive decorrelates *dimensions* via $Z^\top Z$ --- and both matrices share the exact same nonzero eigenvalues ([Garrido et al., 2023](https://arxiv.org/abs/2206.02574)) | **Regularizer axis:** contrast rows ($ZZ^\top$) vs. columns ($Z^\top Z$) |

Clustering is discrete matrix factorization. Next-token prediction is full-catalog contrastive learning. Even non-contrastive vision SSL is the transpose of contrastive SSL.

# So What? Overlap, Unique Signal, and Blending

This is where the theory earns its keep. If two representation models sit on the same raw log and train against corpus-wide negatives, **they have to overlap** --- especially on warm items, active users, and recent histories. Shipping a graph model alongside a contrastive sequence model and expecting orthogonal gains on warm traffic is fighting the PMI math.

The real question is **what is genuinely unique to each paradigm, and what only *seems* unique.** Go back to our toy log: user $u$'s three future targets are three distinct paths in the graph.

| Interest | Path from user to target | In the toy log | What it takes |
|---|---|---|---|
| **Repeat** | 1 hop (already a neighbor) | Day 4: $u - i_1$ | Memory of recent items. Static graphs merge repeats away. |
| **Familiar brand** | 3 hops via an entity: user -- item -- brand -- item | Day 2: $u - i_1 - A - i_2$ | Seeing the brand edge --- **genuinely graph-unique** unless brand is a sequence feature. |
| **Novel discovery** | 3 hops via a peer: user -- shared item -- peer -- item | Day 3: $u - i_2 - v - i_3$ | Cross-user collaborative signal. |

Notice the trap in row three:

- **What only *seems* unique to graphs:** cross-user collaborative filtering. Walking $u - i_2 - v - i_3$ looks graph-exclusive, yet a sequence model absorbs much of that same signal indirectly through item embeddings and Transformer weights trained across everyone.
- **What is *genuinely* unique to graphs:** multi-hop paths through entities a user timeline never logs (brands, sellers, creators, products); long-horizon memory beyond any sequence window; and **multi-relational separation**. In our toy log, $u$ *viewed* $i_1$ and never *bought* it --- a positive for viewing, a potential negative for buying. Knowledge graphs let each relation apply its own transform (translation in TransE, rotation in [RotatE](https://arxiv.org/abs/1902.10197)) so two relations can disagree without pulling one user vector in opposite directions.
- **What is *genuinely* unique to sequences:** order, recency, repeat cadence, and **inductive freshness** --- a new user with three clicks or a fresh item with content features gets a vector immediately, without waiting for a batch table retrain.

## Borrowing Across Dials

Because these models are one construction with different settings, you don't have to pick a camp. You can import whichever dial your model is missing.

**Getting graph-unique signal into a sequence model (cheapest first):**

1. **Graph vectors as item features.** Join pre-trained graph embeddings for items and brands onto each event token in the sequence so every token brings its multi-hop neighborhood into the Transformer. *(Always use a graph snapshot built strictly before the sequence window so future edges don't leak in.)*
2. **Graph-retrieved neighbor tokens.** For a user's recent events, append top co-engaged items from an item-to-item graph as extra context tokens, giving attention explicit 2-hop context at inference time.
3. **Graph-mined hard negatives.** Sample hard negatives two hops away in the graph --- items tied to the user's brands or peers that the user skipped (the personalized PageRank trick from [PinSage](https://arxiv.org/abs/1806.01973)).
4. **Relation-specific heads (or joint objectives).** Borrow TransE's trick to stop multi-task tug-of-war: keep one shared sequence backbone with a separate projection head per action type (view vs. buy; see my {{< backlink "mtml" "post" >}} on MMoE) --- or train graph, sequence, and content objectives inside one encoder ([OmniSage](https://arxiv.org/abs/2504.17811)).

You can borrow from the other rows of our table, too: use hard kNN search over lifelong histories before soft attention ([SIM](https://arxiv.org/abs/2006.05639)), or cluster a user's history into discrete multi-interest prototypes ([PinnerSage](https://arxiv.org/abs/2007.03634)) so one vector doesn't average unrelated tastes into mush.

**And going the other way --- giving a graph what sequences have:**

1. **Time on edges.** Decay edge weights by recency, or split each user into a short-term and long-term node so the table stops averaging last hour with last quarter.
2. **Directed "next" edges.** Add item $\to$ next-item transition edges from timelines (SR-GNN, EGES) so the graph sees order without a sequence encoder.
3. **An inductive fallback.** For cold nodes missing from the table, aggregate their initial neighbors' rows GraphSAGE-style between retrains.

---

None of this makes the engineering any easier. A dial is easy to name and hard to turn: "flip *store* to *compute*" hides a real-time serving stack, and "change your negatives" hides months of sampling experiments.

But I like knowing the zoo is small. A new paper stops being a new species and becomes a new setting of dials I already recognize. When two models overlap, I know why; when they disagree, there are only a few places to look. And every so often, two things I learned years apart from different books turn out to be one thing wearing two outfits --- kNN and attention, PCA and k-means, exemplars and prototypes, a graph and a sequence. That never gets old.

# References

1. The textbook where these models live chapters apart 👉 [*Probabilistic Machine Learning: An Introduction*](https://probml.github.io/pml-book/book1.html) (2022) by Kevin P. Murphy, *MIT Press*.
2. Lilian Weng's two surveys on pretext tasks and contrastive objectives 👉 [*Self-Supervised Representation Learning*](https://lilianweng.github.io/posts/2019-11-10-self-supervised/) (2019) and [*Contrastive Representation Learning*](https://lilianweng.github.io/posts/2021-05-31-contrastive/) (2021).
3. Word2vec negative sampling factorizes shifted PMI 👉 [*Neural Word Embedding as Implicit Matrix Factorization*](https://proceedings.neurips.cc/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html) (2014) by Levy & Goldberg, *NeurIPS*.
4. DeepWalk, LINE, PTE, and node2vec as matrix factorization 👉 [*Network Embedding as Matrix Factorization*](https://arxiv.org/abs/1710.02971) (2018) by Qiu et al., *WSDM*.
5. InfoNCE and its density-ratio optimum 👉 [*Representation Learning with Contrastive Predictive Coding*](https://arxiv.org/abs/1807.03748) (2018) by van den Oord et al., *arXiv*.
6. Contrastive learning as alignment and uniformity 👉 [*Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere*](https://arxiv.org/abs/2005.10242) (2020) by Wang & Isola, *ICML*.
7. Contrastive SSL as spectral graph factorization 👉 [*Provable Guarantees for Self-Supervised Deep Learning with Spectral Contrastive Loss*](https://arxiv.org/abs/2106.04156) (2021) by HaoChen et al., *NeurIPS*.
8. Duality between sample-contrastive and covariance SSL 👉 [*On the Duality Between Contrastive and Non-Contrastive Self-Supervised Learning*](https://arxiv.org/abs/2206.02574) (2023) by Garrido et al., *ICLR*.
9. Attention as a Nadaraya--Watson kernel smoother 👉 [*Transformer Dissection: A Unified Understanding of Transformer's Attention via the Lens of Kernel*](https://arxiv.org/abs/1908.11775) (2019) by Tsai et al., *EMNLP*.
10. Transformers as GNNs on complete token graphs 👉 [*Transformers are Graph Neural Networks*](https://arxiv.org/abs/2506.22084) (2025) by Joshi, *arXiv*.
11. Exemplars and prototypes unified 👉 [*Unifying Rational Models of Categorization via the Hierarchical Dirichlet Process*](https://escholarship.org/uc/item/5p6505mf) (2007) by Griffiths et al., *CogSci*.