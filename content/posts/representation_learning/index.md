---
title: "Primitives of Representation: A Sequence is a Graph In Disguise"
date: 2026-12-15
math: true
categories: ["recommender systems", "representation learning"]
toc: true
---

I use a graph to track my blogposts and find that it all comes back to representation learning. The theme is quite fitting, for now I am an ML engineer in a representation learning org at Meta Ranking AI.

{{< figure src="https://www.dropbox.com/scl/fi/mdnfg1bly5qb4bjq5d2lv/Screenshot-2026-12-13-at-10.45.19-AM.png?rlkey=r6dfzkmmgc570ddiq2vnke7rc&st=ba7qaxex&raw=1" width="1800">}}

I recently enjoyed reading my colleague's [blog](https://renee-jia.github.io/research-blog/), in which she said all sequence models aim to "know someone a bit better." Well, doesn't every representation model, including the human mind? In life, you get to know someone by looking at the people around them (a social graph) and the things they've done over time (an action sequence). 

At most companies, each representation learning method has its own turf (a team or an org with a dedicated scope) --- like in classic ML textbooks such as Murphy ([2022](https://probml.github.io/pml-book/book1.html), [2023](https://probml.github.io/pml-book/book2.html)), each one gets its own chapter, hundreds of pages apart. But it hit me now, having worked on graph and sequence models back and forth, that *a sequence is a graph in disguise*. Nodes are user states over time and engaged items; edges connect one's past and future and from a state to items engaged in it.


{{< figure src="https://www.dropbox.com/scl/fi/blxu5510is8j6b9xhuci9/Screenshot-2026-12-15-at-6.32.40-PM.png?rlkey=g0pnq733fpqyzz0mjlcu2ktec&st=n4usu8u7&raw=1" width="1800">}}


<!--more-->

Perhaps representation learning models can all be described with a few primitives and one model can morph into another by changing one primitive at a time.  I've been trying to be "productive" for so long --- this post is my theoretical indulgence. The theory also sheds light on where representation models must overlap and where they can't. 

{{< admonition >}} I don't write about Meta internal models, unless they have become public knowledge. Opinions are my own and don't reflect that of Meta. {{< /admonition >}}

# A Sequence is a Graph In Disguise

## Sequence $\leftrightarrow$ Dynamic Graph $\rightarrow$ Static Graph

Below is a toy engagement log showing users $u$ and $v$'s activities on 3 items from 2 brands over 4 days. Each row is an engagement:

| Day | User | Item | Brand |
|---|---|---|---|
| 1 | $u$ | $i_1$ | $A$ |
| 2 | $u$ | $i_2$ | $A$ |
| 2 | $v$ | $i_2$ | $A$ |
| 3 | $u$ | $i_3$ | $B$ |
| 3 | $v$ | $i_3$ | $B$ |
| 4 | $u$ | $i_1$ | $A$ |

There are 3 ways to organize and read these engagements:
1. **A sequence per user.** Each user's engagement log is organized into its own timeline: $u$ engaged with $i_1 \to i_2 \to i_3 \to i_1$, and $v$ with $i_2 \to i_3$. One user has no visibility into what others do.
2. **A graph that keeps time.** We organize the engagement log into a dynamic graph and let the nodes be engaged items and each user in a given state, $(u, t_i)$ and $(v, t_j)$. Edges connect each user's past to future, and from each state to items engaged in that moment. If we follow a user's edges, we reconstruct the sequence. Users are connected via shared items or paths.
3. **A graph that drops time.** If we don't care about time, we can let the nodes be users and engaged items, and see engagements from the same user to the same item over time as the same edge. Edge weights denote engagement counts. We can add metadata to enrich the static graph, such as from an item to its brand.

{{< figure src="sequence_is_a_graph.png" caption="One engagement log, three readings. A history runs along one user's chain of states; shared items bridge the chains." width="1800">}}

This is not a new idea. In fact, many classic papers view graphs and sequences through the lens of one another. The earliest of them, [DeepWalk](https://arxiv.org/abs/1403.6652) (2014), says so in its conclusion: <span style="background-color: #FFC31B">"In our view, language modeling is actually sampling from an unobservable language graph."</span> 

DeepWalk itself goes in the other direction. It has a graph and no timestamps, so it makes sequences up: from every node, it starts random walks, each step moving to a neighbor picked uniformly at random, and feeds the walks to word2vec as sentences. Nodes that keep landing in the same window end up with similar vectors.

{{< figure src="deepwalk_toy.png" caption="DeepWalk on the toy log: one random walk, read as a sentence." width="1800">}}

Alibaba's [EGES](https://arxiv.org/abs/1803.02349) (2018) goes all the way around, starting from real sequences. It cuts each user's clicks into one-hour sessions, draws a directed edge between two items clicked back to back, and weighs the edge by how often that happens across all users. Walks on this item graph, which follow heavier edges more often, then become new sequences for word2vec. Time is used once, to draw the edges, and then let go. Why the detour? Because a graph can see all users' sessions, so a walk can chain moves that no single user ever made.

{{< figure src="eges_toy.png" caption="EGES on the toy log, with each user's whole history drawn as one session." width="1800">}}

But a walk is not a history. A walk like $i_3 \to v \to i_2 \to u \to i_1$ hops *across* users through shared items, in an order nobody lived through. A history runs *along* one user's chain, in the order it happened.

To keep the event order, the temporal graph attention network (TGAT; [Xu et al., 2020](https://arxiv.org/abs/2002.07962)) leaves time information on the edges. It computes the embedding of a node at a given time, $(u, t)$, by attending only to the neighbors $u$ interacted with before $t$. An edge that occurred at time $t_i$ carries a learned encoding $\Phi(t - t_i)$ representing how long ago it happened, helping the trained model to weigh recent edges more.

{{< figure src="tgat_toy.png" caption="TGAT on the toy log: embedding a user on day 4 from its past edges." width="1800">}}

[TGN](https://arxiv.org/abs/2006.10637) (2020) gives each node a *memory*, a vector that summarizes all events so far, like an RNN's hidden state summarizing the words it has read. Each event updates the memory of the nodes involved. When $u$ engages with $i_2$, a GRU updates $u$'s memory with $i_2$'s memory, the time since $u$'s previous event, and the event features. $i_2$'s memory is updated the same way, w.r.t. $u$'s. To embed $(u, t)$, TGN starts from $u$'s memory and blends in the memories of nodes recently engaged by $u$, using TGAT's attention to keep the embedding fresh even when $u$ itself has been quiet. Each node's memory runs *along* its own events --- a "sequence model" per node --- and attention reaches *across* to its neighbors. Taking either away regresses the model performance.

{{< figure src="tgn_toy.png" caption="TGN on the toy log: memory along, attention across." width="1800">}}

*Along and across* --- at the end of the day, this is what still separates a graph model from a sequence model after superficial commonalities are stripped, and tells us what each can borrow from the other.

## Shared Positive Pairs and Losses

A graph model and a sequence model share the same positive pairs and the same loss. In fact, *both are trained to fit the same number*. That number, for a user and an item, is the log of how much more often than chance the user engages with the item. For $u$ and $i_1$ in our toy log, it is $\log \frac{2/4}{2/6} = \log 1.5$ --- $u$ spends 2 of their 4 engagements on $i_1$, an item that only takes up 2 of all 6 engagements. The graph model fits this ratio directly. The sequence model fits it moment by moment, and its ratios average to the same 1.5. Proof in 4 steps.

**Step 1: Shared positives.** Every row of the log is a positive pair for each model. Both put the engaged item on one side. On the other, the graph model puts the user, and the sequence model puts the user's state before the engagement (everything that user has done so far).

| Day | Engagement | Graph pair | Sequence pair |
|---|---|---|---|
| 1 | $u$ engages $i_1$ | $(u, i_1)$ | $((u, 0), i_1)$ |
| 2 | $u$ engages $i_2$ | $(u, i_2)$ | $((u, 1), i_2)$ |
| 2 | $v$ engages $i_2$ | $(v, i_2)$ | $((v, 1), i_2)$ |
| 3 | $u$ engages $i_3$ | $(u, i_3)$ | $((u, 2), i_3)$ |
| 3 | $v$ engages $i_3$ | $(v, i_3)$ | $((v, 2), i_3)$ |
| 4 | $u$ engages $i_1$ | $(u, i_1)$ again | $((u, 3), i_1)$ |

A state is written as a pair: who and when. $(u, 2)$ is user $u$ as of day 2, and it stands for everything $u$ has done by then: $i_1 \rightarrow i_2$. On day $t$, the sequence pair uses the state from the day before, $(u, t - 1)$. $(u, 0)$ and $(v, 1)$ are empty states: the user hasn't done anything yet. With no history, a sequence model can only predict a first engagement from whatever else it knows about the user, and many models skip it. Without the day, and the graph and sequence columns are the same.

Both models play the game from Lilian Weng's [post](https://lilianweng.github.io/posts/2019-11-10-self-supervised/): we hide a subset of information and predict it using the rest --- in other words, we let the data supervise itself. Here, we hide which item was engaged and ask the model to pick it out of a list of candidates. The hidden item is the *positive*. The models only differ in what "the rest" is: the graph model may look at every other engagement in the log, earlier or later; the sequence model, only at what the same user did before.

**Step 2: Shared loss.** To play the guessing game, we hide the positive item $i$ amongst $K$ *negatives*, items drawn at random from some distribution $q$. We also give the model a clue, the *context* $c$: the user $u$ for the graph model, the state $(u, t)$ for the sequence model. The model gives each candidate $j$ a score $s(c, j)$, usually a dot product of two embeddings, and is rewarded for scoring the positive highest:

$$\mathcal{L} = -\log \frac{\exp s(c, i)}{\sum_{j \in \mathcal{C}} \exp s(c, j)}$$

Here $\mathcal{C}$ is the list of candidates: the positive plus the $K$ negatives. The model is graded on a multiple-choice question with $K + 1$ options and one right answer. The grade is the InfoNCE loss ([van den Oord et al., 2018](https://arxiv.org/abs/1807.03748)) from contrastive learning, also known as the sampled softmax. And $q$ is where the wrong options come from: uniform if we draw them from the catalog at random, popularity if we reuse the other positives in the batch (see my {{< backlink "negative_sampling" "post" >}} on negative sampling).

**Step 3: What the loss wants.** Which scores make this loss as small as it can get? Suppose we knew two things about the data:

- $p(j \mid c)$: given context $c$, how likely candidate $j$ is to be engaged. The context can be a user or a user state, and we keep it general.
- $q(j)$: how likely $j$ is to be drawn as a negative. With in-batch negatives, that is $j$'s share of all engagements, which happens to be $2/6$ for each of the 3 items in our toy log.

If $j$ is the real item, it shows up with probability $p(j \mid c)$; if it's a decoy, with probability $q(j)$. The more the first outweighs the second, the safer the bet that $j$ is real. The best possible guess that $j$ is real is the ratio of the two, divided by the sum of all the candidates' ratios:

$$\frac{p(j \mid c) / q(j)}{\sum_{k \in \mathcal{C}} p(k \mid c) / q(k)}$$

To put numbers on it, pick one context, say the user $u$, and show $i_1$, $i_2$, and $i_3$ to the model. $p(j \mid u)$ is $2/4$ for $i_1$ and $1/4$ each for $i_2$ and $i_3$, so the ratios are $\frac{2/4}{2/6} = 1.5$, $\frac{1/4}{2/6} = 0.75$, and $\frac{1/4}{2/6} = 0.75$, which add up to 3. So the best guesses of each item being real are 50%, 25%, and 25%. Any other context, like a user state, works the same way.

Now revisit the contrastive loss we laid out in Step 2 ---

$$\mathcal{L} = -\log \frac{\exp s(c, i)}{\sum_{j \in \mathcal{C}} \exp s(c, j)}$$

It's $-\log$ of the chance the model gives to the correct answer. A cross-entropy loss like this is minimized when the chances the model gives are the true ones (best guesses). So for every candidate $j$:

$$\begin{aligned} \frac{\exp s(c, j)}{\sum_{k \in \mathcal{C}} \exp s(c, k)} &= \frac{p(j \mid c) / q(j)}{\sum_{k \in \mathcal{C}} p(k \mid c) / q(k)} \cr \exp s(c, j) &= A \cdot \frac{p(j \mid c)}{q(j)} \cr s^\star(c, j) &= \log \frac{p(j \mid c)}{q(j)} + \log A \end{aligned}$$

Line 1 sets the model's chance equal to the best guess. Line 2 moves both bottoms to the right --- each sums over the whole list and is the same for every candidate, so the left bottom divided by the right bottom is a constant $A$. Line 3 takes the log on both sides.

Earlier we derived the best empirical guess given the data. Now we derive the best model score given the loss. The best score is the log of how many times more often $j$ goes with $c$ than chance, where "chance" is how often $j$ turns up as a negative. We can take $A = 1$ so that the constant is zero. The best scores are then $\log 1.5 \approx 0.41$ for $i_1$, and $\log 0.75 \approx -0.29$ for $i_2$ and $i_3$. A score above zero means "more often than chance", and below zero, "less often". Feed the 3 scores back to the softmax in the loss, and $i_1$ gets $\frac{1.5}{1.5 + 0.75 + 0.75} = 0.5$. We are back at the 50%, 25%, and 25% of the best guesses.

With $q$ as popularity, this ratio is the pointwise mutual information that [Levy and Goldberg (2014)](https://proceedings.neurips.cc/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html) found inside word2vec, and Weng's [tour](https://lilianweng.github.io/posts/2021-05-31-contrastive/) of contrastive learning covers the rest of the family.

**Step 4: The two targets, side by side.** Step 3 never asked what the context was, so its result holds for both graph and sequence models. The two models' best scores differ only in the context $c$:

| | Context $c$ | Best score, up to a constant |
|---|---|---|
| Graph model | $u$ | $\log \frac{p(i \mid u)}{q(i)}$ |
| Sequence model | $(u, t)$ | $\log \frac{p(i \mid u, t)}{q(i)}$ |

The bottom is the same "chance" and only the top differs. The graph model asks how often $u$ engages with $i$ overall. The sequence model asks how likely $u$ is to engage with $i$ next, given its state $(u, t)$.

Let's work it out for $u$ and $i_1$. The graph model's ratio is 1.5, where we plugged in $u$ as $c$. The sequence model has one ratio per state:

| State | What $u$ does next | $p(i_1 \mid u, t)$ | Ratio |
|---|---|---|---|
| $(u, 0)$ | $i_1$ | 1 | $\frac{1}{2/6} = 3$ |
| $(u, 1)$ | $i_2$ | 0 | 0 |
| $(u, 2)$ | $i_3$ | 0 | 0 |
| $(u, 3)$ | $i_1$ | 1 | $\frac{1}{2/6} = 3$ |

In a log this small, each state is followed by exactly one item, so every probability is 0 or 1. (A real model sees many similar states with different next items, so its probabilities fall in between.) When $i_1$ comes next, it is a sure thing against a chance of $2/6$, so the ratio is 3 times chance. When it doesn't, the ratio is 0. Averaging the four ratios, $(3 + 0 + 0 + 3) / 4 = 1.5$, we get the graph model's ratio.

This is no accident, but the law of total probability --- the share of $u$'s engagements that go to $i$ is the average over that in each of $u$'s states, weighted by how likely each state occurs in $u$'s timeline.

$$p(i \mid u) = \sum_t p(t \mid u) \cdot p(i \mid u, t)$$

Here, $p(t \mid u)$ is the weight of state $(u, t)$. In our toy example, it's $1/4$ for each of $u$'s 4 states. Divide both sides by $q(i)$:

$$\frac{p(i \mid u)}{q(i)} = \sum_t p(t \mid u) \cdot \frac{p(i \mid u, t)}{q(i)}$$

The left side is the graph model's ratio. Each fraction on the right is the sequence model's ratio in one state. So the graph model's target is the sequence model's target, averaged over time. (The average is over ratios. Each model's score is then the log of its own ratio.)

So the overlap is forced by the math. If what a user does next doesn't depend on when we ask, the two models are fitting the same numbers. <span style="background-color: #FFC31B">Whatever is stable about a user's taste, both are trained to learn.</span> They can only differ on what moves from moment to moment, which the sequence model keeps and the graph model averages away.

## The "Graph" Behind Contrastive Learning

While writing this post, I stumbled upon a paper ([HaoChen et al., 2021](https://arxiv.org/abs/2106.04156)) on contrastive learning for images, asking a deep question:

> Why should representations learned via contrastive learning --- which only pulls together two views of the same image and pushes apart random pairs --- be useful in downstream tasks?

And it arrives at a much deeper answer:

> Positive pairs draw a graph. Classes are its clusters. Contrastive learning finds them. A downstream task only has to use the discovered clusters.

{{< figure src="haochen_figure_1.png" caption="Figure 1 of HaoChen et al. (2021). Left: views are nodes, and classes are clusters. Right: the learned features are built from the graph's top eigenvectors." width="1800">}}

**What is the graph?** Every possible "view" (a crop here, a color shift there) of every image is a node. Two views are connected if they can come from the same image, and the weight of the edge is how often the two are drawn as a positive pair. The authors call it the *population augmentation graph*: "population" because it covers every image there could be, not just a training set. No one builds or stores it --- after all, no one can instantiate a node per view of every photo in the universe. It is simply the recipe for positive pairs, read as a graph.

**Why do classes form clusters?** While two very different French bulldogs usually share no view, they can still be connected "by a sequence of French bulldogs": each photo is close enough to the next one to produce look-alike views. By contrast, a bulldog and a cat almost never produce the same view. So each breed forms a tightly knit cluster of the graph, and very few edges cross from dogs to cats.

**Where does the contrastive loss come from?** The classic way to find clusters in a graph is spectral clustering, and its first step is to give every node a vector, such that the dot product of two vectors matches the weight of the edge between them. Nodes in the same cluster end up with similar vectors. The authors write this objective out for their graph, and it turns out to be a contrastive loss in a generic form:

$$\begin{aligned} \mathcal{L} &= -2 \cdot \mathbb{E} \big[ f(x)^\top f(x^+) \big] \cr &\quad {} + \mathbb{E} \big[ \big( f(x)^\top f(x^-) \big)^2 \big] \end{aligned}$$

Here $f$ is a network that computes a view's vector, $(x, x^+)$ is a positive pair, and $(x, x^-)$ is a negative pair, two views drawn independently. The first line raises the dot product of positive pairs, and the second shrinks it toward zero for negative pairs. It is a close relative of the loss in our Step 2, and it trains on mini-batches, because drawing a positive pair *is* sampling an edge of the graph.

**When does it help downstream?** The authors prove that a linear classifier on these node embeddings recovers the classes with a small error, under two conditions: (1) few edges cross between classes and (2) the embedding has more dimensions than the graph has clusters (twice as many, to be exact), as each cluster needs its own direction.

**What does it say about our engagement log?** Give each user and each item a vector, read the 6 rows as edges, and we can minimize the spectral contrastive loss by hand. For a pair that takes up a share $p$ of the rows, where chance alone would give $c$, a dot product of $s$ costs $-2ps + cs^2$, which is lowest at $s = p / c$. For $u$ and $i_1$, $p = 2/6$, and $c = \frac{4}{6} \cdot \frac{2}{6}$ is $u$'s share of the rows times $i_1$'s, so $s = 1.5$. That is the ratio from Step 3, without its log. Step 3 started from pairs and never needed a graph. This paper starts from a graph and arrives at pairs.

The downstream guarantee interests me as much as the graph $\leftrightarrow$ contrastive learning equivalence. We train user representations on engagement pairs and hope they help downstream retrieval or ranking models. This paper tells us it works best when the things a downstream task wants to tell apart sit in different clusters of learned representations. It also hints at how large the vectors need to be, i.e., on the order of the number of clusters worth telling apart.

# Five Primitives of Representation

## How Can One Learn What the Others Can't?

If models are so similar, how can one learn what the others can't? By turning a knob: which pairs to *pull* together, what to *push* them away from, whether to keep *order*, where to *store* a vector, and whose vectors to *average*. These are "primitives of representation learning."

{{< figure src="primitive_flips_five.png" caption="Five primitives. Read across a row: one setting changes, and so does the chapter." width="1800">}}

We have already seen the first two when discussing shared positives and losses of graph and sequence models. 

- **Pull**: *Which pairs belong together.* Pair up words that share a document, you'd get latent semantic indexing. Pair up words that share a "session window," you'd get word2vec. Pair up nodes that share a random walk, you'd get DeepWalk. (add a sentence for graph and sequence)
- **Push**: *What pushes them apart, and so what counts as "chance".* Something has to keep all vectors from collapsing onto one point: a constraint in Laplacian eigenmaps, a few sampled negatives in word2vec, every other class in a softmax. And two models with the same positives can disagree purely because of what they push away. For instance, a ranker is a retriever with different negatives: pushed only against items that were shown, it learns to split hairs among loosely relevant items, not to find them in the whole corpus. At Facebook Search, swapping random negatives for shown-but-skipped ones cost 55% recall in absolute terms ([Huang et al., 2020](https://arxiv.org/abs/2006.11632)).

If a graph model and a sequence model set both the same way, they will be trained to fit the same number. What's left to differ between them is how the context $c$ gets its vector. Below are the choices to make:

- **Order.** If we keep the time dimension, then the context is a user state $(u, t)$. If we collapse it, the context is a user $u$. Architectures differ on the same choice: an RNN's neighbors sit on a line, a CNN's on a grid, a GNN's wherever the edges say (§15.5, §23.4).
- **Store.** We can store each representation as a row in an embedding table and learn it directly. Or, we can compute a representation on the fly, based on neighbors or states. A state shows up once and never again, so it has to be *computed* from things that do come back: the items. The textbook makes the same move twice: matrix factorization keeps a row per user; an autoencoder computes that row from the user's ratings, which is to say from their neighbors. word2vec keeps a row per word; BERT computes one per word in context.
- **Average.** If we were to compute a representation on the fly, how do we do it? By blending neighbors. An RNN builds each state from its two incoming edges, the previous state and the current item. A Transformer adds shortcut edges from every earlier state and lets attention weigh them; no wonder [Joshi (2025)](https://arxiv.org/abs/2506.22084) could title a paper "Transformers are Graph Neural Networks". Either way, **a sequence model is a graph neural network that never leaves one user's chain**.

The stored row is an average too. Take one gradient step on $u$'s row, for a loss that pulls $u$ toward its items $a$ and away from negatives $n$:

$$u \leftarrow u + \eta \Big( \sum_a w_a a - \sum_n w_n n \Big)$$

The weights, $w_a = 1 - \sigma(u \cdot a)$ and $w_n = \sigma(u \cdot n)$, only say how wrong the model still is. Training a table is neighbor averaging in slow motion. Each step moves information one hop, and the hops add up: $i_2$ and $i_3$ are both pulled toward $u$ and $v$, so they end up side by side, though no edge joins two items. At scale, that is how a table can score a user against an item they never touched, with no path ever followed. It also means a row can't be richer than its partners: apart from its random start, it never leaves the space their vectors span. [LightGCN](https://arxiv.org/abs/2002.02126) does the averaging in the forward pass instead, and [UltraGCN](https://arxiv.org/abs/2110.15114) moves it back into the loss.

## See Where Models Must Overlap

Wherever they share *pull* and *push*. As we've seen over and again: Two models that pull the same pairs against the same notion of chance are after the same scores, whatever their encoders look like. The textbook has clean cases: a linear autoencoder ends up at the same subspace as PCA; word2vec and GloVe give similar results, and both come out of factorizing PMI counts.

For graphs and sequences, the most overlap would fall on on popular items and active users, where both models have seen plenty of the same pairs, and the sequence model has an advantage on what happens next, where order and recency matter. It's also why the encoder often matters less than its chapter suggests: [SimpleX](https://arxiv.org/abs/2109.12613) found that the loss and the number of negatives matter as much as the encoder, and a plain model with both set right beat most of 29 baselines.

The gain can only come from what one sees and the other can't.

## Know What Only One Model Can See

**The sequence sees along each user's timeline.** The *then* edges from past to future states carry order, recency, return visits, and a state that moves with every event.

**The graph sees across users.** Facts that were never events, like the edge from item $i_1$ to brand $A$. Edges older than any window: a graph squeezes years into counts, while a sequence keeps order and has to cut off somewhere. A vector for every kind of node, brands included. And, if its vectors are computed from live neighbors, what other users did since the last training, which a sequence model reads only through item vectors frozen at that point.

**Some of that only seems unique.** Take the path $u$–$i_2$–$v$–$i_3$, the collaborative signal that looks like a graph's signature. A sequence model has it too. Its item vectors and weights were trained on everyone's chains, so it already knows that $i_3$ tends to follow $i_2$: the same signal, baked in ahead of time. The brand path $u$–$i_1$–$A$–$i_2$ is one feature away, since a feature shared by two tokens is an edge to a common node. And the day-4 return to $i_1$ needs neither model: $i_1$ is already $u$'s neighbor, and a plain list of recent items has it. What a sequence truly lacks is narrower: *fresh* edges across users, facts nobody turned into a feature, and whatever fell out of the window.

**And some of it is *store*, not graph or sequence.** A stored row is a cheap lookup, but a new user or item has none until the next training. A computed state costs a model call, but it exists after a user's first few events. A graph model can be either: TwHIN stores, GraphSAGE computes.

## Walk From One Model to Another

The two families differ in *whose* vectors get blended into a user (everything they ever touched, or their past in order) and *when* (during training, or at request time). You can walk from one to the other one flip at a time, and every stop is a published model:

| Model | Store | Average | Order |
|---|---|---|---|
| [TwHIN](https://arxiv.org/abs/2202.05387) | A row per node | In training only | Collapsed |
| [LightGCN](https://arxiv.org/abs/2002.02126) | A row per node | **Graph neighbors** | Collapsed |
| [GraphSAGE](https://arxiv.org/abs/1706.02216) | **Computed** | Graph neighbors | Collapsed |
| [TGAT](https://arxiv.org/abs/2002.07962) | Computed | Graph neighbors | **Kept** |
| [SASRec](https://arxiv.org/abs/1808.09781) | Computed | **Own past only** | Kept |

There is no row where the graph model ends and the sequence model begins.

The same walk works inside a single primitive. My favorite example of methods in disguise sits on *average*: softmax attention, kNN, and k-means are one dial. Take the three items as a memory: $i_1 = (1, 0)$, $i_2 = (0.8, 0.6)$, $i_3 = (0, 1)$. The two brand-$A$ items point in similar directions; the brand-$B$ item is off on its own. A new brand-$A$ item arrives as a query, $q = (0.96, 0.28)$, with dot products 0.96, 0.94, and 0.28 against the memory. What should the memory answer?

- **Softmax attention** answers with a weighted average of the memory, with weights $w_j \propto \exp(q \cdot i_j / \tau)$ (see my {{< backlink "attention_as_dict" "post" >}} on attention as a soft dictionary lookup).
- **kNN** answers with the plain average of the top $k$: the same weights, rounded to $1/k$ or $0$.
- **k-means** takes its averages before any query shows up. It splits the memory into $K$ clusters, keeps the centroids, and answers with the nearest one. Building the clusters is attention run both ways: points attend over the centroids to pick one, then each centroid averages the points that picked it.

{{< figure src="one_dial.png" caption="Three stops on one path. kNN and k-means land on them exactly; attention slides through them as its temperature drops. Every answer is an average of the memory, so none leaves the triangle." width="1800">}}

| | The mean of everything | The brand-$A$ centroid | The nearest item |
|---|---|---|---|
| The exact point | $(0.60, 0.53)$ | $(0.90, 0.30)$ | $(1, 0)$ |
| Attention | $\tau = 10$: $(0.61, 0.52)$ | $\tau = 0.2$: $(0.89, 0.29)$ | $\tau = 0.01$: $(0.98, 0.05)$ |
| kNN | $k = 3$ | $k = 2$ | $k = 1$ |
| k-means | $K = 1$ | $K = 2$ | $K = 3$ |

At $\tau = 0.2$, attention puts weights of 0.52, 0.46, and 0.02 on the three items; kNN with $k = 2$ rounds them to 0.5, 0.5, and 0. One dial, how many neighbors blend into the answer, under three names. The only other difference is *store* again: attention and kNN average when the query arrives, while k-means averaged ahead of time and kept the result. [Ramsauer et al. (2021)](https://arxiv.org/abs/2008.02217) proved the general version: attention is the update rule of a modern Hopfield network, and what it settles on comes in exactly these three kinds --- an average of everything, an average of a subset, or one stored pattern. Recommenders have walked the dial too: YouTube mean-pooled the watch history ([Covington et al., 2016](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/)), [DIN](https://arxiv.org/abs/1706.06978) let the candidate set the weights, [SIM](https://arxiv.org/abs/2006.05639) took the top $k$ first, and [PinnerSage](https://arxiv.org/abs/2007.03634) kept a few clusters per user (see my {{< backlink "seq_user_modeling" "post" >}} on sequential user modeling).

For readers who want the theorem instead of the toy: [I-Con](https://arxiv.org/abs/2504.16929) shows that over 23 objectives --- k-means, t-SNE, contrastive learning, and cross-entropy classification among them --- minimize a single KL divergence between two distributions over each point's neighbors, one from the data and one from the model.

## Borrow Across Methods

Flip one primitive toward the other model and leave the rest alone.

**What a sequence model can take from a graph**, cheapest first:

- **Store.** Make each token a graph vector. In [PinnerFormer](https://arxiv.org/abs/2205.04507), every Pin in the sequence enters as its [PinSage](https://arxiv.org/abs/1806.01973) embedding, so each token already carries its neighborhood. (Use a graph snapshot from before the training window, so no future edges leak in.)
- **Average.** Give attention more to look at. Append each recent item's top graph neighbors as extra tokens. Search a lifelong history for behaviors in the candidate's category, as SIM does --- a walk on the graph, from the candidate to its category to the user's past items. Or attend over friends' recent sessions ([DGRec](https://arxiv.org/abs/1902.09362)), the one fix on this list for *fresh* edges across users.
- **Push.** Let the graph pick the hard negatives. PinSage ranks candidates by personalized PageRank and takes the near misses: close in the graph, but not the positive.
- **Pull.** Add the graph's pairs as extra objectives, as [OmniSage](https://arxiv.org/abs/2504.17811) does with graph, sequence, and content losses in one model, or pull the user state toward the graph's user vector. PinnerFormer widens its own pairs instead: it is trained on a user's actions over a long future window, not just the next one, which moves its target toward the graph's time-averaged one.

**What a graph can take from a sequence:**

- **Order.** Put time back on the edges: timestamps for attention to read (TGAT), or, with no change to the model, recency weights, or a recent node next to a long-term node for each user, so the table stops averaging last week with last quarter.
- **Pull.** Ask the sequence's question. Add *next* edges between consecutive items ([SR-GNN](https://arxiv.org/abs/1811.00855), EGES), and the graph gets a sense of order with no sequence encoder. Or train on the future: build the graph from edges before a cutoff and take the positives from after it, as TGN does, so the model predicts what comes next instead of filling in what's missing.
- **Store.** Stop waiting for the next training. Keep a memory on each node, updated at every event (TGN). Or, for a node with no row yet, compute one from its neighbors' rows, GraphSAGE-style.

Which flip is worth making depends on where each model falls short. If the graph wins on items a user reaches only through a shared brand, graph vectors as tokens are the cheap fix. If the sequence wins on tomorrow but not on next week, recency is what the graph is missing. And where neither beats a plain list of the user's recent items, neither needs the other.

# You Know a Vector by the Company It Keeps

Linguists say that you know a word by the company it keeps. It holds for every vector in this post. A vector is an average of the company it was trained to keep; "graph" or "sequence" only settles who counts as company, and whether we remember the order they came in. What the vector is good for downstream is settled there too, by which things its pairs wire together. When two models disagree, there are only five places to look. 

# References

## On Sequences and Graphs
1. Random walks turn a graph into "sentences" 👉 [*DeepWalk: Online Learning of Social Representations*](https://arxiv.org/abs/1403.6652) (2014) by Perozzi et al., *KDD*.
2. Alibaba's round trip from sessions to an item graph and back to walks 👉 [*Billion-scale Commodity Embedding for E-commerce Recommendation in Alibaba*](https://arxiv.org/abs/1803.02349) (2018) by Wang et al., *KDD*.
3. Attention over a node's time-stamped neighbors 👉 [*Inductive Representation Learning on Temporal Graphs*](https://arxiv.org/abs/2002.07962) (2020) by Xu et al., *ICLR*.
4. A memory on every node, updated at each event 👉 [*Temporal Graph Networks for Deep Learning on Dynamic Graphs*](https://arxiv.org/abs/2006.10637) (2020) by Rossi et al., *arXiv*.
5. InfoNCE and the density ratio it estimates 👉 [*Representation Learning with Contrastive Predictive Coding*](https://arxiv.org/abs/1807.03748) (2018) by van den Oord et al., *arXiv*.
6. Word2vec's negative sampling factorizes a shifted PMI matrix 👉 [*Neural Word Embedding as Implicit Matrix Factorization*](https://proceedings.neurips.cc/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html) (2014) by Levy and Goldberg, *NeurIPS*.
7. Positive pairs as edges, a contrastive loss as spectral decomposition 👉 [*Provable Guarantees for Self-Supervised Deep Learning with Spectral Contrastive Loss*](https://arxiv.org/abs/2106.04156) (2021) by HaoChen et al., *NeurIPS*.

## On Primitives
8. The textbooks where these ideas live chapters apart 👉 [*Probabilistic Machine Learning: An Introduction*](https://probml.github.io/pml-book/book1.html) (2022) and [*Advanced Topics*](https://probml.github.io/pml-book/book2.html) (2023) by Kevin P. Murphy, *MIT Press*.
9. A tour of contrastive losses 👉 [*Contrastive Representation Learning*](https://lilianweng.github.io/posts/2021-05-31-contrastive/) (2021) by Lilian Weng, *Lil'Log*.
10. The title says it all 👉 [*Transformers are Graph Neural Networks*](https://arxiv.org/abs/2506.22084) (2025) by Joshi, *arXiv*.
11. Graph convolution with everything but neighbor averaging stripped away 👉 [*LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation*](https://arxiv.org/abs/2002.02126) (2020) by He et al., *SIGIR*.
12. Attention's three kinds of fixed points 👉 [*Hopfield Networks is All You Need*](https://arxiv.org/abs/2008.02217) (2021) by Ramsauer et al., *ICLR*.
13. Over 23 losses as one KL divergence 👉 [*I-Con: A Unifying Framework for Representation Learning*](https://arxiv.org/abs/2504.16929) (2025) by Alshammari et al., *ICLR*.