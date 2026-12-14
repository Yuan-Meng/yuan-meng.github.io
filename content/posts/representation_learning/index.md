---
title: "Primitives of Representation: A Sequence is a Graph In Disguise"
date: 2026-12-13
math: true
categories: ["recommender systems", "representation learning"]
toc: true
---

I keep a graph to track my posts and find that it all comes back to representation learning. The theme is quite fitting, for now I am a representation learning engineer at Meta Ranking AI.


{{< figure src="https://www.dropbox.com/scl/fi/mdnfg1bly5qb4bjq5d2lv/Screenshot-2026-12-13-at-10.45.19-AM.png?rlkey=r6dfzkmmgc570ddiq2vnke7rc&st=ba7qaxex&raw=1" width="1800">}}

In life, you get to know someone by looking at the people around them (a social graph) or the things they've done over time (an action sequence). At most companies, graph learning, sequence learning, and other kinds of representation learning each have their own turf and often contend with each other --- just as in a classic ML textbook like [Murphy (2022)](https://probml.github.io/pml-book/book1.html), where each gets its own chapter, hundreds of pages apart. But deep down, **all representation models are connected**.

<!--more-->

Having worked on both graph and sequence models, it occurred to me how a sequence is a graph in disguise: nodes are items and user states $(u, t)$ over time; edges connect past and future states and each state to items engaged at that moment. Oh but not just these two --- all representation learning models can be described with a few primitives.

Every embedding model does two things. It picks pairs that should be close and pulls them together, and it picks things that should be far and pushes them apart. Models differ in which pairs they pick.


{{< figure src="five_primitives.png" caption="Five choices. Every model in this post is one setting of each." width="1800">}}

1. **Pull**: Which pair of entities belong together
2. **Push**: What pushes them away and what counts as "chance"
3. **Store**: Where the vector that represents something lives --- as a stored row in a table, or a function that computes it from a state
4. **Average**: How to reduce multiple vectors to a representation
5. **Order**: Whether the time dimension is kept or collapsed

One model morphs into another by changing one primitive at a time. I've been trying to be "productive" for so long --- this post is my theoretical indulgence. Perhaps the theory also sheds light on where models must overlap and where they can't.

# Five Primitives of Representation Learning

I'll use one toy log throughout. User $u$ views item $i_1$ from brand $A$ on day 1, views $i_2$ (also from $A$) on day 2, buys $i_3$ from brand $B$ on day 3, and views $i_1$ again on day 4. A second user, $v$, views $i_2$ and then buys $i_3$.

## Pull: Which Pairs Belong Together

Every embedding model does two things. It picks pairs that should be close and pulls them together, and it picks things that should be far and pushes them apart. Let's start with the pulling. Models differ in which pairs they pick:

| Method | A positive pair is... | So "similar" means... |
|---|---|---|
| Matrix factorization | A user and an item they engaged with, like $(u, i_1)$ or $(v, i_3)$ | Engaged by the same users |
| [Item2Vec](https://arxiv.org/abs/1603.04259) | Two items close together in one user's timeline, like $(i_1, i_2)$ or $(i_2, i_3)$ | Occur in the same sessions |
| [DeepWalk](https://arxiv.org/abs/1403.6652) | Two nodes a few steps apart on a random walk over the graph: all of the above, plus pairs several hops apart, like $(u, v)$ | Reachable by short paths |
| Knowledge graph embedding ([TransE](https://proceedings.neurips.cc/paper/2013/file/1cecc7a77928ca8133fa24680a88d2f9-Paper.pdf), [TwHIN](https://arxiv.org/abs/2202.05387)) | The two ends of a typed edge, like $u \xrightarrow{\text{buy}} i_3$ or $i_1 \xrightarrow{\text{belongs to}} A$ | Linked by the same relations |
| Contrastive sequence model ([PinnerFormer](https://arxiv.org/abs/2205.04507)) | A user's history so far and an item they engage with later, like $[i_1, i_2] \to i_3$ | Lead to the same futures |
| Ranking-supervised user model ([SUM](https://arxiv.org/abs/2311.09544), [LLaTTE](https://arxiv.org/abs/2601.20083)) | A user's history and an item they were shown and engaged with, like $[i_1, i_2]$ with $i_3$ shown and bought | Have the same outcomes when shown |

Look at the examples: every row is cut from the same log. A knowledge graph's engagement edges and a sequence model's targets are the same user–item pairs, seen without and with their timestamps. That's why these models overlap so much, and the differences between rows are exactly where they can't.

What does all this pulling converge to? Something simple. For models trained against sampled negatives or a softmax, the dot product of two vectors ends up estimating how much more often the pair occurs than chance would predict. That quantity has a name, the **pointwise mutual information**:

$$\text{PMI}(x, y) = \log \frac{p(x, y)}{p(x) p(y)}.$$

[Levy and Goldberg (2014)](https://proceedings.neurips.cc/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html) proved it for word2vec's negative sampling, up to a shift of $\log k$ for $k$ negatives per positive. DeepWalk, LINE, and node2vec turned out to factorize matrices of the same kind ([Qiu et al., 2018](https://arxiv.org/abs/1710.02971)). The InfoNCE loss behind most contrastive models has the same optimum: the score that minimizes it is, up to a constant, $\log \frac{p(y \mid x)}{p(y)}$, which is the PMI again ([van den Oord et al., 2018](https://arxiv.org/abs/1807.03748)). Matrix factorization, graph embedding, and contrastive sequence learning sit in different chapters, yet trained this way, they estimate the same quantity.

The last row of the table is the exception. A ranker trained only on shown items estimates the probability of engagement given that the item was shown. There's no "chance" term in it at all, which brings us to the second primitive. 

## Push: What Counts as Chance

"Chance" in the PMI isn't a law of nature. It's whatever your negatives are drawn from. If negatives come from some distribution $q(y)$, the best score a model can learn is

$$s(x, y) = \log \frac{p(y \mid x)}{q(y)} + \text{const},$$

that is, how likely the pair is, relative to how likely the sampler was to offer it. (The constant is the same for every $y$, so it never changes a ranking.) Three cases are worth remembering:

- **Negatives in proportion to popularity.** That's what in-batch negatives give you, since popular items show up in more batches. Now $q(y)$ is popularity, so popularity is divided out of the score and you're back at the PMI. The model learns what's special about this user, and a blockbuster gets no credit for being a blockbuster.
- **Negatives from the whole catalog, uniformly.** Now $q(y)$ is flat and the score estimates $\log p(y \mid x)$, popularity included. You can get the same effect while keeping in-batch negatives: subtract $\log q(y)$ from the logit during training, which is the logQ correction ([Yi et al., 2019](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/)). Same positives, same negatives, different meaning (see my {{< backlink "negative_sampling" "post" >}} on negative sampling for details).
- **Negatives from what was shown and skipped.** Now "chance" means "things the system already thought were plausible". The model learns to split hairs among plausible items, but never learns to tell a plausible item from the rest of the corpus. At Facebook Search, a retrieval model trained on non-click impressions instead of random negatives lost 55% recall in absolute terms ([Huang et al., 2020](https://arxiv.org/abs/2006.11632)).

So two models with identical positives can disagree purely because of what they push away. It's also why a retrieval model and a ranking model aren't worse versions of each other. One answers "out of everything, what belongs with this user?" and the other "among the things I'd show, which one wins?" Each is right about its own question.

## Store: Where a Vector Lives

A vector has to come from somewhere, and there are only two places.

- **Stored.** One row per ID in a table, learned directly. Matrix factorization, DeepWalk, and knowledge graph embeddings work this way.
- **Computed.** A function of the entity's features or neighbors, run when needed. A sequence model computes a user's vector from the items in their history. A graph neural network computes a node's vector from its neighbors ([GraphSAGE](https://arxiv.org/abs/1706.02216), [PinSage](https://arxiv.org/abs/1806.01973)). An item tower computes an item's vector from its features.

Graph people call the first kind {{< sidenote "transductive" >}}A transductive model only has vectors for the nodes it was trained on. An inductive model can produce a vector for a node it has never seen, which was the whole point of GraphSAGE.{{< /sidenote >}} and the second inductive. The surprise is how close the two are. Take one gradient step on user $u$'s stored row, for a loss that pulls $u$ toward the items they engaged with and away from sampled negatives:

$$u \leftarrow u + \eta \Big( \sum_a w_a a - \sum_n w_n n \Big)$$

Here $a$ runs over the engaged items and $n$ over the negatives. The weights are $w_a = 1 - \sigma(u \cdot a)$ and $w_n = \sigma(u \cdot n)$, so a pair pulls or pushes harder the more the model is still getting it wrong.

The first sum is a weighted sum of $u$'s neighbors in the graph. **Training a table is neighbor averaging in slow motion**: each step passes information one hop, and over many steps it travels further. That's how a table learns that $v$ might like $i_1$, an item $v$ never touched, without following any path explicitly. Both users are pulled toward $i_2$ and $i_3$, so they end up close to each other, and $i_1$ sits next to $u$.

A computed model does the same averaging inside one forward pass. Mean-pool a user's history and you have, up to normalization, one layer of [LightGCN](https://arxiv.org/abs/2002.02126) on the user node. Let attention choose the weights and time choose the order, and you have a sequence model. Other users still reach it, through the item vectors it reads and the weights it shares, both of which were trained on everyone. It's the same collaborative signal a table holds, kept in a different place.

So the two kinds of model do the same thing at different moments, and the timing is what you feel in practice:

| | Stored | Computed |
|---|---|---|
| A new user or item | Has no row until the next training | Gets a vector as soon as it has history or features |
| Freshness | Changes only when the table is retrained | Can change the moment a new event arrives, if you compute it online |
| What it can hold | Anything that co-occurs often enough, however long ago, for any kind of entity | Only what its inputs contain: the events inside its window |
| Cost | One row per entity; serving is a lookup | A model call per update |

## Average: Whose Vectors, How Much Each

Both ways of getting a vector end in the same operation: take a query, find its neighbors, average them.

$$\text{out}(q) = \sum_i w_i v_i$$

Each neighbor $i$ has a key $k_i$ and a value $v_i$, and its weight $w_i$ grows with the similarity between the query $q$ and $k_i$. My favorite example of methods in disguise is that kNN, attention, and k-means are this one operation with different settings:

| | How similarity becomes weight | Who gets weight |
|---|---|---|
| kNN | $1/k$ for the $k$ most similar keys, 0 for the rest | A few neighbors, equally |
| Attention | $w_i \propto \exp(q \cdot k_i / \tau)$, with $\tau = \sqrt{d}$ | Every key, closer ones more |
| Soft k-means, assignment step | $r_{ij} \propto \exp(-\beta \lVert x_i - c_j \rVert^2)$ | Every centroid, closer ones more |

- **Attention is a soft kNN.** In statistics, this weighted average is called a kernel smoother (Nadaraya and Watson wrote it down in 1964), and attention is one ([Tsai et al., 2019](https://arxiv.org/abs/1908.11775)). Lower the temperature $\tau$ and the weight piles onto the closest key; in the limit, attention returns the single nearest neighbor. kNN ranks by distance and attention by dot product, which give the same order when keys have equal length, since $\lVert q - k \rVert^2 = \lVert q \rVert^2 + \lVert k \rVert^2 - 2 q \cdot k$. I once wrote about attention as a soft dictionary lookup (see my {{< backlink "attention_as_dict" "post" >}}); kNN is the same dictionary with a hard cutoff.
- **k-means is attention run in both directions.** In the assignment step, each point attends over the centroids. In the update step, each centroid becomes the average of the points, weighted by how much each point assigned to it. [Slot Attention](https://arxiv.org/abs/2006.15055) runs this loop with learned projections, and [Set Transformer](https://arxiv.org/abs/1810.00825) pools a set by letting learned seed vectors attend over it. [PinnerSage](https://arxiv.org/abs/2007.03634) clusters a user's history into a few interests in the same spirit, keeping one representative item per cluster instead of an average.
- **What changes is where the neighbors come from.** A graph model averages over the edges it was given. A sequence model averages over the user's own past events, with attention deciding which ones matter. Retrieval averages over whatever a similarity search returns: [SIM](https://arxiv.org/abs/2006.05639) searches a user's lifelong history for the behaviors relevant to a candidate, then attends over the few it finds --- hard attention first, soft attention second (see my {{< backlink "seq_user_modeling" "post" >}} on sequential user modeling).

The same three in a few lines of PyTorch:

```python
import torch

def attention(q, K, V, tau):
    # soft: every key gets some weight
    w = torch.softmax(K @ q / tau, dim=0)
    return w @ V

def knn(q, K, V, k):
    # hard: the k most similar keys share the weight equally
    idx = torch.topk(K @ q, k).indices
    return V[idx].mean(dim=0)

def soft_kmeans_step(X, C, beta):
    # points attend over centroids, then centroids average their points
    R = torch.softmax(-beta * torch.cdist(X, C) ** 2, dim=1)
    return (R.T @ X) / R.sum(dim=0)[:, None]
```

Turn `tau` down and `attention` becomes `knn` with $k = 1$. Turn `beta` up and `soft_kmeans_step` becomes the k-means you learned in school.

# An Old Debate in Disguise

If you've sat through a lecture on categorization, you've met this operation before. **Exemplar models**, such as Nosofsky's Generalized Context Model, keep every example in memory and classify a new item by its summed similarity to each of them, with similarity falling off as distance grows (Shepard's law of generalization). That's attention over a memory of examples, where the values are labels. **Prototype models** keep one average per category, which is the k-means end of the table. Psychologists spent decades asking which one people use, until [Griffiths et al. (2007)](https://escholarship.org/uc/item/5p6505mf) showed the two are endpoints of one family: what varies is how many clusters a category is allowed to have.

Machine learning replayed the debate a decade later. [Matching Networks](https://arxiv.org/abs/1606.04080) classify a new example by attending over a handful of labeled ones --- an exemplar model. [Prototypical Networks](https://arxiv.org/abs/1703.05175) average each class into a prototype and take a softmax over distances --- a prototype model. It's the same choice either way: average over everything you've seen, or over a summary of it.

# Order: Keep Time or Collapse It

The last primitive is the one textbooks hide best, because it decides which chapter a model lands in. A sequence is a graph unrolled in time, and a graph is a sequence with time collapsed. With the other four primitives in hand, converting between a knowledge graph embedding and a contrastive sequence model is mechanical. Start from $u$'s timeline:

| Day | Event | Item (brand) | User state after the event | Next engagement the state should predict |
|---|---|---|---|---|
| 1 | view | $i_1$ ($A$) | $s_1 = f(i_1)$ | $i_2$: same brand $A$ (familiar) |
| 2 | view | $i_2$ ($A$) | $s_2 = f(i_1, i_2)$ | $i_3$: new brand $B$ (novel) |
| 3 | buy | $i_3$ ($B$) | $s_3 = f(i_1, i_2, i_3)$ | $i_1$: seen before (repeat) |
| 4 | view | $i_1$ ($A$) | $s_4 = f(i_1, i_2, i_3, i_1)$ | whatever comes next |

**Sequence → graph: collapse time.**

1. Turn each event into an edge between the user and the item, labeled with its action: $u \xrightarrow{\text{view}} i_1$, $u \xrightarrow{\text{view}} i_2$, $u \xrightarrow{\text{buy}} i_3$.
2. Drop the timestamps and merge repeats. The day-1 and day-4 views of $i_1$ become one edge.
3. Put every user in the same graph. User $v$ also links to $i_2$ and $i_3$.
4. Add edges a timeline never had: $i_1 \to A$, $i_2 \to A$, $i_3 \to B$.
5. Store one vector per node and train them so that real edges score above corrupted ones. You now have a knowledge graph embedding.

**Graph → sequence: unroll time.**

1. Keep the timestamps on $u$'s edges and sort them. A graph that already threw its timestamps away can't be unrolled.
2. Split the node $u$ into one node per moment, ($u$, day 1) through ($u$, day 4). Each is linked to the items engaged before it, which are its inputs, and to the items engaged after it, which are its targets.
3. Stop storing a vector for $u$. Compute each ($u$, day $t$) vector from its inputs with attention.
4. Train so that each state scores its future items above other items. You now have a contrastive sequence model.

{{< figure src="one_log_two_views.png" caption="One log, two views. Collapsing time puts every user's events in one graph and adds edges a timeline never had. Unrolling time gives each user a row of states, each scored against the item that comes next." width="1800">}}

Between the two sits the temporal graph, where edges keep their timestamps and node vectors are computed from past edges ([TGAT](https://arxiv.org/abs/2002.07962)). A sequence model is a temporal graph model that looks one hop around the user. And the round trip isn't a thought experiment. DeepWalk turned graphs into sequences by walking them and reusing word2vec. [SR-GNN](https://arxiv.org/abs/1811.00855) turned sessions into graphs and ran a graph network on them. Alibaba's [EGES](https://arxiv.org/abs/1803.02349) goes all the way around: it builds an item graph from behavior sequences, then learns embeddings from walks on that graph. Pinterest's [OmniSage](https://arxiv.org/abs/2504.17811) trains graph, sequence, and content objectives in one model. And a Transformer itself is a graph network on a fully connected graph of its tokens ([Joshi, 2025](https://arxiv.org/abs/2506.22084)).

Each direction keeps some things and gives up others:

| | Collapsing time (toward a graph) | Unrolling time (toward a sequence) |
|---|---|---|
| Keeps | Every user's edges in one place. Paths through brands, sellers, or any other entity you add. A vector for every entity, not only users. As much memory as the table has been trained on. | Order and recency. A state that updates with each event. Vectors for a user with a few events and for a new item with features. A target that is literally "what comes next". |
| Gives up | Order, recency, and repeat visits. Anything about a node created since the last training. | Other users' recent behavior at inference time. Entities and event types that aren't in the sequence. Everything before the window. |

# Turning One Model into Another

Here's the whole zoo as five settings each. Two of the five set the objective, that is, what a model learns from:

| Model | Pull | Push |
|---|---|---|
| Matrix factorization | A user and an engaged item | Unseen items, sampled or all at low weight |
| Item2Vec | Two items in one session | Random items, by popularity |
| DeepWalk | Two nodes on one random walk | All other nodes, through a softmax |
| TransE, TwHIN | The two ends of a typed edge | The same edge with one end swapped |
| LightGCN | A user and an engaged item | Random unseen items |
| GraphSAGE, PinSage | Nodes that co-occur | Random negatives (PinSage adds hard ones) |
| Two-tower retrieval | A user and an engaged item | The rest of the batch |
| PinnerFormer | A history and what follows it | The batch plus random items |
| Ranking-supervised user model | A shown item that was engaged | Shown items that weren't |

The other three set the encoder, that is, how a vector gets made:

| Model | Store | Average | Order |
|---|---|---|---|
| Matrix factorization | A row per user and item | Nothing explicit; training does it slowly | Dropped |
| Item2Vec | A row per item | Nothing explicit | A window at most |
| DeepWalk | A row per node | Walks stand in for hops | Dropped |
| TransE, TwHIN | A row per node, a transform per relation | Nothing explicit | Dropped |
| LightGCN | Rows, then mixed | Neighbors' rows, fixed weights | Dropped |
| GraphSAGE, PinSage | Computed from features | Sampled neighbors, learned aggregator | Dropped |
| Two-tower retrieval | Computed from features | Whatever the towers pool | Mostly dropped |
| PinnerFormer | Computed from history | Attention over past events | Kept |
| Ranking-supervised user model | Computed from history | Pooling or attention, inside a ranker | Kept |

Now walk the tables a flip or two at a time:

- **Matrix factorization → Item2Vec.** Change *pull* from user–item pairs to item–item pairs inside a session. Users leave the table; they're implied by which items sit together.
- **Item2Vec → DeepWalk.** The "session" becomes a random walk on a graph, so pairs can be several hops apart.
- **DeepWalk → TransE.** Give edges types, and let each relation transform the vectors before they're compared.
- **Matrix factorization → LightGCN.** Turn on *average*. A row is no longer used as is; it's mixed with its neighbors' rows first.
- **LightGCN → GraphSAGE.** Flip *store* to computed. Vectors come from features and sampled neighbors, so a node the model has never seen still gets one.
- **Matrix factorization → two-tower retrieval.** Flip *store* on both sides, and let the rest of the batch do the *pushing* (see my {{< backlink "ebr" "post" >}} on embedding-based retrieval).
- **Two-tower → PinnerFormer.** Flip *order*. The user tower reads a time-ordered history, and the pair becomes "history so far → what follows".
- **PinnerFormer → ranking-supervised user model.** Change *push* from the corpus to shown-but-skipped items, and the question changes from "what belongs with this user?" to "which shown item wins?"

Nine models, each a flip or two from its neighbor. That's what I mean by same atoms, different bonds.

# Three Interests, Three Paths

The graph view also explains something a timeline hides. When we call a recommendation a repeat, a familiar brand, or a discovery, we're describing three kinds of path from the user to the item:

| Interest | Path from user to target | In the toy log | What it takes |
|---|---|---|---|
| Repeat | 1 hop: the item is already a neighbor | Day 4: $u$ – $i_1$ | Memory. A list of the user's recent items already has it. |
| Familiar brand | 3 hops through a brand: user – engaged item – brand – new item | Day 2: $u$ – $i_1$ – $A$ – $i_2$ | Seeing the brand. A graph has the edge. A sequence model sees it only if brand is a feature on its events. |
| Novel | 3 hops through another user: user – shared item – other user – new item | Day 3: $u$ – $i_2$ – $v$ – $i_3$ | Collaborative signal. A table gets it by training over shared rows; a sequence model gets it from item vectors and weights trained on everyone. |

It explains a tug of war, too. Say you train one sequence model with two kinds of positives, views and purchases. User $u$ viewed $i_1$ and never bought it, so $(u, i_1)$ is a positive for the first objective and fair game as a negative for the second: one loss pulls the pair together while the other pushes the very same pair apart. In graph terms, those are two **relation types**, and the same pair is an edge under *view* and a non-edge under *buy*. A knowledge graph handles this routinely: each entity keeps one shared vector, and each relation gets its own transform of it --- a translation in TransE, a rotation in [RotatE](https://arxiv.org/abs/1902.10197) --- so the two relations can disagree about a pair and both be satisfied. A sequence model can borrow the recipe: one shared history, a separate head per relation, much like the task towers in a multi-task ranker (see my {{< backlink "mtml" "post" >}} on MMoE).

# A Vector Can't Be Richer Than Its Partners

Here's a law that falls out of the primitives for free. An embedding can be 256 wide and still live in a few dozen directions. [Guo et al. (2024)](https://arxiv.org/abs/2310.04400) call this **embedding collapse** and measure it with *information abundance*: the sum of the singular values of the embedding matrix divided by the largest one. It equals 1 when every vector points the same way, and the full width when every direction is used equally.

Why would training waste width? Go back to the gradient step in the "store" section. Every step adds to $u$ a multiple of some item vector, because the gradient of $u \cdot a$ with respect to $u$ is $a$. Apart from its random start, a row is therefore always a weighted sum of the vectors it was multiplied with, and training can't move it outside the space they span. It's neighbor averaging seen from its other side: **a vector can't be richer than its partners**.

In a ranker, each feature's embedding is multiplied with many other features' embeddings, and some of those partners are poor: a field with three values has three vectors at most. Guo et al. show that such fields drag down the fields they interact with, and that this is one reason larger models stop getting better. Graph networks know a version of the same thing as over-smoothing: average over neighbors too many times and nodes become indistinguishable ([Li et al., 2018](https://arxiv.org/abs/1801.07606)).

So two things decide how exposed a model is: what its vectors are multiplied with during training (*pull* and *average*), and whether the loss spreads unrelated things apart (*push*).

| | Multiplied with | Spread apart by | Where it can go wrong |
|---|---|---|---|
| A user vector trained inside a ranker | The ranker's interaction layers: candidate features and other fields, rich and poor | Nothing directly. A few binary labels only need the directions that move the logit. | This is the setting Guo et al. studied: past some width, a wider vector stops helping. |
| A two-tower contrastive model | One kind of partner: the item tower's vectors, as targets and as negatives | In-batch and hard negatives, which spread vectors over the sphere ([Wang and Isola, 2020](https://arxiv.org/abs/2005.10242)) | Negatives don't rule collapse out ([Jing et al., 2022](https://arxiv.org/abs/2110.09348)). If the item tower collapses, user vectors follow, since they're built against it. |
| A table of graph embeddings | Rows of several entity types under several relations; some types have few nodes | Corrupted edges | Popular nodes pulling every row toward one direction. Rarely trained rows stay near their random start, which looks abundant and is noise. |

Three things keep this honest:

- **More abundance isn't better by itself.** Random vectors score about as high as it gets. In Guo et al.'s experiments, the network with no explicit interaction was the less collapsed one, and it still got worse as it grew, because interaction is also what keeps a model from fitting noise.
- **It can be tied to quality.** For self-supervised encoders, effective rank alone, with no labels, tracked downstream performance well enough to pick hyperparameters ([Garrido et al., 2023](https://arxiv.org/abs/2210.02885)).
- **The fix is familiar.** Instead of one wider embedding, Guo et al. train several embedding sets, each with its own interaction module, which keeps the sets diverse. It rhymes with the separate-heads recipe from the last section: several vectors, each with its own job, instead of one vector asked to do everything.

# Trading Primitives

Since these models are one construction with different choices, each can take a choice from the other. A sequence model can borrow from a graph, cheapest first:

- **Graph vectors as item features.** Feed a graph's item and brand vectors into the sequence model's item tower and event tokens. Each item then carries its graph neighborhood into the sequence for the cost of a join. (Use a snapshot from before the training window, so no future edges leak in.)
- **Neighbor tokens.** For the user's last few events, append the top co-engaged items from a precomputed item-to-item graph as extra context.
- **Graph-informed negatives.** Pick hard negatives from the graph, such as popular items two hops away that the user didn't engage with. PinSage trains this way, with hard negatives chosen by personalized PageRank.
- **Distillation.** Add an auxiliary loss that pulls the sequence model's user state toward the graph's user vector, or has it predict the user's graph neighbors.

And a graph can borrow from a sequence:

- **Time on edges.** Weight edges by recency, or give a user a recent node and a long-term node, so the table stops averaging last week with last quarter.
- **"Next" edges.** Add item → item transition edges from timelines, as SR-GNN and EGES do. The graph gets a sense of order with no sequence model.
- **A computed fallback.** For a node with no row yet, compute a vector from its neighbors' rows, GraphSAGE-style, so new items and new users are covered between trainings.

# Why I Keep Coming Back to This

None of this makes the engineering any easier. A primitive is easy to name and hard to change: "flip *store* to computed" hides a serving system, and "change what you *push*" hides months of sampling experiments.

But I like knowing the zoo is small. A new paper stops being a new species and becomes a new setting of something I already know. When two models disagree, there are only five places to look. And every so often, two things I learned years apart, from different books, turn out to be one thing wearing two outfits --- kNN and attention, exemplars and prototypes, a graph and a sequence. That never gets old.

# References

## Books & Old Debates
1. The textbook where these ideas live chapters apart 👉 [*Probabilistic Machine Learning: An Introduction*](https://probml.github.io/pml-book/book1.html) (2022) by Kevin P. Murphy, *MIT Press*.
2. Prototypes and exemplars as two ends of one family 👉 [*Unifying Rational Models of Categorization via the Hierarchical Dirichlet Process*](https://escholarship.org/uc/item/5p6505mf) (2007) by Griffiths et al., *CogSci*.
3. The exemplar model, reinvented for few-shot learning 👉 [*Matching Networks for One Shot Learning*](https://arxiv.org/abs/1606.04080) (2016) by Vinyals et al., *NeurIPS*.
4. The prototype model, reinvented for few-shot learning 👉 [*Prototypical Networks for Few-shot Learning*](https://arxiv.org/abs/1703.05175) (2017) by Snell et al., *NeurIPS*.

## Pull & Push
5. Word2vec's negative sampling factorizes a shifted PMI matrix 👉 [*Neural Word Embedding as Implicit Matrix Factorization*](https://proceedings.neurips.cc/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html) (2014) by Levy and Goldberg, *NeurIPS*.
6. So do DeepWalk, LINE, PTE, and node2vec 👉 [*Network Embedding as Matrix Factorization: Unifying DeepWalk, LINE, PTE, and node2vec*](https://arxiv.org/abs/1710.02971) (2018) by Qiu et al., *WSDM*.
7. InfoNCE and the density ratio it estimates 👉 [*Representation Learning with Contrastive Predictive Coding*](https://arxiv.org/abs/1807.03748) (2018) by van den Oord et al., *arXiv*.
8. The logQ correction for in-batch negatives 👉 [*Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/) (2019) by Yi et al., *RecSys*.
9. Shown-but-skipped items make poor retrieval negatives 👉 [*Embedding-based Retrieval in Facebook Search*](https://arxiv.org/abs/2006.11632) (2020) by Huang et al., *KDD*.

## The Model Zoo
10. Word2vec for items in a session 👉 [*Item2Vec: Neural Item Embedding for Collaborative Filtering*](https://arxiv.org/abs/1603.04259) (2016) by Barkan and Koenigstein, *MLSP*.
11. Random walks turn a graph into "sentences" 👉 [*DeepWalk: Online Learning of Social Representations*](https://arxiv.org/abs/1403.6652) (2014) by Perozzi et al., *KDD*.
12. A relation as a translation 👉 [*Translating Embeddings for Modeling Multi-relational Data*](https://proceedings.neurips.cc/paper/2013/file/1cecc7a77928ca8133fa24680a88d2f9-Paper.pdf) (2013) by Bordes et al., *NeurIPS*.
13. A relation as a rotation 👉 [*RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space*](https://arxiv.org/abs/1902.10197) (2019) by Sun et al., *ICLR*.
14. Twitter's knowledge graph embeddings of users, content, and advertisers 👉 [*TwHIN: Embedding the Twitter Heterogeneous Information Network for Personalized Recommendation*](https://arxiv.org/abs/2202.05387) (2022) by El-Kishky et al., *KDD*.
15. A node's vector computed from sampled neighbors 👉 [*Inductive Representation Learning on Large Graphs*](https://arxiv.org/abs/1706.02216) (2017) by Hamilton et al., *NeurIPS*.
16. Pinterest's web-scale version, with hard negatives from personalized PageRank 👉 [*Graph Convolutional Neural Networks for Web-Scale Recommender Systems*](https://arxiv.org/abs/1806.01973) (2018) by Ying et al., *KDD*.
17. Graph convolution with everything but neighbor averaging stripped away 👉 [*LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation*](https://arxiv.org/abs/2002.02126) (2020) by He et al., *SIGIR*.
18. Pinterest's contrastive user sequence model 👉 [*PinnerFormer: Sequence Modeling for User Representation at Pinterest*](https://arxiv.org/abs/2205.04507) (2022) by Pancha et al., *KDD*.
19. Pinterest's multi-interest user embeddings via clustering 👉 [*PinnerSage: Multi-Modal User Embedding Framework for Recommendations at Pinterest*](https://arxiv.org/abs/2007.03634) (2020) by Pal et al., *KDD*.
20. Alibaba's search-then-attend model for lifelong histories 👉 [*Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction*](https://arxiv.org/abs/2006.05639) (2020) by Pi et al., *CIKM*.
21. Meta's upstream user models, whose embeddings feed downstream ads rankers 👉 [*Scaling User Modeling: Large-scale Online User Representations for Ads Personalization in Meta*](https://arxiv.org/abs/2311.09544) (2024) by Zhang et al., *WWW Companion*.
22. Meta's multi-stage sequence model with a large upstream user encoder 👉 [*LLaTTE: Scaling Laws for Multi-Stage Sequence Modeling in Large-Scale Ads Recommendation*](https://arxiv.org/abs/2601.20083) (2026) by Xiong et al., *arXiv*.

## Attention, kNN & k-means
23. Attention as a kernel smoother 👉 [*Transformer Dissection: A Unified Understanding of Transformer's Attention via the Lens of Kernel*](https://arxiv.org/abs/1908.11775) (2019) by Tsai et al., *EMNLP*.
24. Soft k-means with learned projections 👉 [*Object-Centric Learning with Slot Attention*](https://arxiv.org/abs/2006.15055) (2020) by Locatello et al., *NeurIPS*.
25. Pooling a set by attention from learned seeds 👉 [*Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks*](https://arxiv.org/abs/1810.00825) (2019) by Lee et al., *ICML*.

## Graphs & Sequences
26. Attention over a node's time-stamped neighbors 👉 [*Inductive Representation Learning on Temporal Graphs*](https://arxiv.org/abs/2002.07962) (2020) by Xu et al., *ICLR*.
27. Sessions turned into graphs 👉 [*Session-based Recommendation with Graph Neural Networks*](https://arxiv.org/abs/1811.00855) (2019) by Wu et al., *AAAI*.
28. Alibaba's round trip from sequences to an item graph and back to walks 👉 [*Billion-scale Commodity Embedding for E-commerce Recommendation in Alibaba*](https://arxiv.org/abs/1803.02349) (2018) by Wang et al., *KDD*.
29. Pinterest's graph, sequence, and content objectives in one model 👉 [*OmniSage: Large Scale, Multi-Entity Heterogeneous Graph Representation Learning*](https://arxiv.org/abs/2504.17811) (2025) by Badrinath et al., *KDD*.
30. The title says it all 👉 [*Transformers are Graph Neural Networks*](https://arxiv.org/abs/2506.22084) (2025) by Joshi, *arXiv*.

## Embedding Collapse
31. Information abundance, interaction collapse, and the multi-embedding fix 👉 [*On the Embedding Collapse when Scaling up Recommendation Models*](https://arxiv.org/abs/2310.04400) (2024) by Guo et al., *ICML*.
32. Over-smoothing in graph convolution 👉 [*Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning*](https://arxiv.org/abs/1801.07606) (2018) by Li et al., *AAAI*.
33. Contrastive learning as alignment plus uniformity 👉 [*Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere*](https://arxiv.org/abs/2005.10242) (2020) by Wang and Isola, *ICML*.
34. Dimensional collapse happens even with negatives 👉 [*Understanding Dimensional Collapse in Contrastive Self-supervised Learning*](https://arxiv.org/abs/2110.09348) (2022) by Jing et al., *ICLR*.
35. Effective rank as a label-free quality signal 👉 [*RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank*](https://arxiv.org/abs/2210.02885) (2023) by Garrido et al., *ICML*.
