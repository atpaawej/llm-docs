---
title: Information Theory & Language
description: Entropy, cross-entropy, KL divergence, and why language is compressible.
---

# Information Theory & Language

Welcome to the very beginning. Before we build neural networks, transformers, or
any of the machinery that powers modern LLMs, we need to understand something
more fundamental: **what is information?**

This might sound like a philosophical question. But in 1948, Claude Shannon —
a 32‑year‑old mathematician at Bell Labs — gave it a precise, mathematical
answer. And that answer, information theory, turns out to be the hidden
foundation beneath every large language model in existence today.

By the end of this chapter, you won't just know definitions. You'll feel in your
bones why LLMs work at all, why language is compressible, and what "training a
model" actually *means* in terms of information.

---

## What Is Information?

Let's start with a thought experiment.

Suppose I'm about to send you a message. Before the message arrives, you have
some uncertainty about what it will say. After you read it, that uncertainty is
resolved.

**Information is the reduction of uncertainty.**

Here's the key intuition: the more surprised you are by a message, the more
information it carries. If I tell you "the sun rose this morning," you learn
nothing — you already knew that with near‑certainty. That message carries
almost zero information. But if I tell you "a meteor struck downtown," your
uncertainty drops dramatically. That message carries a lot of information.

> A message's information content is proportional to how *surprising* it is.

Shannon formalized this. He said: if an event has probability $P(x)$, then
the amount of information gained by learning that event happened is

$$I(x) = -\log_2 P(x)$$

This is called **self‑information** (or sometimes "surprisal"). Let's
understand why the formula looks like this.

### Why the Logarithm?

Three properties we want:

1. **Additivity for independent events.** If I flip two coins, the information
   from both flips should be the sum of the information from each flip.
   Probabilities multiply ($P(A \cap B) = P(A) \cdot P(B)$ for independent
   events), so taking $\log$ turns multiplication into addition.

2. **Monotonicity.** Less probable events should carry more information. The
   negative sign ensures this — as $P(x)$ gets smaller, $-\log P(x)$ gets
   larger.

3. **Non‑negativity.** Information can't be negative (learning something can't
   reduce what you know). Since $0 \le P(x) \le 1$, the negative log is always
   $\ge 0$.

The base 2 gives us **bits**. A fair coin flip ($P = 0.5$) carries
$-\log_2(0.5) = 1$ bit of information — one yes/no question resolves it.

If we use the natural logarithm, the unit is **nats** (natural units). In deep
learning, you'll mostly see nats because $\ln$ appears naturally in gradient
calculations. For intuition, bits are clearer. We'll use both throughout this
chapter, but we'll flag the difference when it matters.

### Examples

- **Fair coin:** $P(\text{heads}) = 0.5$.
  $I(\text{heads}) = -\log_2(0.5) = 1$ bit. One coin flip = one bit.
- **Loaded coin (90% heads):** $P(\text{heads}) = 0.9$.
  $I(\text{heads}) = -\log_2(0.9) \approx 0.15$ bits. When heads comes up,
  you're barely surprised — it was almost certain.
  $I(\text{tails}) = -\log_2(0.1) \approx 3.32$ bits. Tails is shocking.
- **Rolling a 7 on two dice:** $P = 6/36 = 1/6$.
  $I = -\log_2(1/6) \approx 2.58$ bits.
- **Winning the lottery:** $P \approx 1/300{,}000{,}000$.
  $I \approx 28.2$ bits. That's a lot of information — but it's also why a
  single lottery win tells you almost nothing about how the lottery system
  works. Rare events are informative *about themselves* but not necessarily
  representative.

This last point matters deeply for LLMs. A model that only sees common,
unsurprising tokens learns very little. The rare, surprising tokens — the
"lottery wins" of language — carry the most signal. But there's a tension:
extremely rare events are also noisy. This is the bias‑variance tradeoff in
embryonic form.

---

## Entropy: The Average Surprise

Self‑information tells us how surprising a *single* event is. But what if we
want to know how surprising a *whole random process* is, on average?

That's **entropy**:

$$H(X) = -\sum_{x \in \mathcal{X}} P(x) \log_2 P(x)$$

Or equivalently:

$$H(X) = \mathbb{E}_{x \sim P}[\, -\log_2 P(x) \,]$$

Entropy is the expected (average) self‑information. It answers: *"On average,
how many bits do I need to communicate a message drawn from this
distribution?"*

### Interpreting Entropy

- **High entropy** = high uncertainty = many bits needed. A uniformly random
  process has maximum entropy.
- **Low entropy** = low uncertainty = few bits needed. A predictable process
  has low entropy.
- **Zero entropy** = deterministic. Only one possible outcome. You need zero
  bits to communicate it — the receiver already knows what's coming.

### Example 1: Fair Coin

$$H = -\big[0.5 \log_2(0.5) + 0.5 \log_2(0.5)\big] = -\big[0.5 \cdot (-1) + 0.5 \cdot (-1)\big] = 1 \text{ bit}$$

One bit per flip. That makes sense — every flip is a pure toss‑up.

### Example 2: Biased Coin (90% Heads)

$$H = -\big[0.9 \log_2(0.9) + 0.1 \log_2(0.1)\big] \approx -\big[0.9 \cdot (-0.152) + 0.1 \cdot (-3.322)\big] \approx 0.469 \text{ bits}$$

Less than one bit. Why? Because you can *predict* most outcomes. A smart
encoding — use a short code for "heads" and a longer one for "tails" — would
require fewer bits on average than naive 1‑bit‑per‑flip encoding.

This is the fundamental connection between entropy and compression: **entropy
is the theoretical minimum average message length needed to transmit data from
a given distribution losslessly.** Shannon's source coding theorem states:

> The expected length of the shortest possible code for a random variable $X$
> is at least $H(X)$ bits, and can be made arbitrarily close to $H(X)$.

In other words, you cannot compress a stream below its entropy without losing
information. You *can* reach exactly the entropy limit with a perfect code
(e.g., Huffman coding, arithmetic coding).

### Example 3: A Four‑Sided Die

| Outcome | Probability |
|---------|-------------|
| 1       | 1/2         |
| 2       | 1/4         |
| 3       | 1/8         |
| 4       | 1/8         |

$$H = -\frac{1}{2}\log_2\frac{1}{2} -\frac{1}{4}\log_2\frac{1}{4} -\frac{1}{8}\log_2\frac{1}{8} -\frac{1}{8}\log_2\frac{1}{8}$$

$$H = 0.5 + 0.5 + 0.375 + 0.375 = 1.75 \text{ bits}$$

Notice: we can encode this in fewer than $\log_2(4) = 2$ bits because the
distribution is uneven. An optimal code might be: `1 → 0`, `2 → 10`,
`3 → 110`, `4 → 111`. Average length: $0.5 \cdot 1 + 0.25 \cdot 2 + 0.125 \cdot 3 + 0.125 \cdot 3 = 1.75$ bits — exactly the entropy. Perfect.

### Entropy Across Scales

A single character of English text has entropy around **4–5 bits**, far less
than $\log_2(26) \approx 4.7$ would suggest if all letters were equally likely.
Why? Because English has structure. $e$ is much more common than $z$;
$q$ is almost always followed by $u$; the letter $t$ is likely in "the";
and so on. The structure reduces uncertainty.

The **per‑character entropy of English** has been estimated at roughly
**1.3–1.5 bits** for extended text when contextual prediction is taken into
account. That means the 26‑letter alphabet (plus spaces and punctuation) could
theoretically be compressed to about 1.5 bits per character on average.

This is a striking number. It tells us that written English is about **70%
redundant**. You can remove the majority of characters and still reconstruct the
meaning. (Think about how you can read "Th* q**ck br*wn f*x j*mps *v*r th*
l*zy d*g." — your brain fills in the gaps using context.)

This redundancy is why LLMs can work at all. If language were incompressible
white noise, no model could predict the next token. The fact that language has
structure — patterns, dependencies, regularities — is what makes learning
possible.

---

## Cross‑Entropy: The Foundation of LLM Training

Now we arrive at the single most important quantity in modern deep learning.

If entropy measures "how surprised we should be" by a distribution $P$, then
**cross‑entropy** measures "how surprised we are" when we *think* the
distribution is $Q$, but the true distribution is $P$.

$$H(P, Q) = -\sum_{x} P(x) \log_2 Q(x)$$

This is the average number of bits needed to encode events from $P$ using a
code optimized for $Q$.

### Cross‑Entropy in LLMs

Every single transformer language model in existence is trained to minimize
cross‑entropy. Here's how:

When an LLM processes a sentence like "The cat sat on the ____", it produces a
probability distribution over every possible next token (typically ~50K–200K
tokens in the vocabulary). The model's prediction is $Q$ — its estimated
probability for each token.

The **true distribution** $P$ comes from the training data. In the actual text,
the next word is "mat." So $P$ has probability 1 on "mat" and 0 everywhere
else. (This is called a "one‑hot" distribution.)

The model's loss for this token is:

$$\mathcal{L} = -\log_2 Q(\text{mat})$$

That's it. If the model assigns high probability to the correct token, the loss
is low. If it assigns low probability — if it's "surprised" by the correct
answer — the loss is high.

Summed over every token position in the entire training corpus, this is the
**cross‑entropy loss** (often converted to nats by using natural log).

Let's see it in action.

### A Concrete Example

Suppose we're predicting the next word after "The cat sat on the ____."

**True next word (from data):** "mat"

| Token | True $P$ | Model $Q_1$ | Model $Q_2$ |
|-------|----------|-------------|-------------|
| mat   | 1        | 0.60        | 0.05        |
| rug   | 0        | 0.20        | 0.50        |
| floor | 0        | 0.10        | 0.25        |
| sofa  | 0        | 0.05        | 0.15        |
| ...   | 0        | 0.05        | 0.05        |

**Loss for Model 1:** $-\log_2(0.60) \approx 0.74$ bits
**Loss for Model 2:** $-\log_2(0.05) \approx 4.32$ bits

Model 1 is better at this token. But crucially, cross‑entropy considers the
*entire* distribution: we want high probability on the correct token *and*
low probability on all incorrect tokens.

Averaged over millions of tokens, cross‑entropy tells us how well the model's
predictive distribution matches the true distribution of natural language.

### Cross‑Entropy vs. Entropy

Recall:

$$H(P) = -\sum_x P(x) \log P(x)$$
$$H(P, Q) = -\sum_x P(x) \log Q(x)$$

The difference is $P$ vs $Q$ inside the log. When $Q = P$, cross‑entropy equals
entropy: $H(P, P) = H(P)$. When $Q$ diverges from $P$, cross‑entropy is larger.

**The irreducible minimum loss for an LLM is the entropy of natural language
itself.** If language has an entropy of $H_\text{lang}$ bits per token, then
even a perfect model cannot achieve a cross‑entropy lower than $H_\text{lang}$.
In practice, models are far from this limit, but it gives us a theoretical
floor.

### Why Cross‑Entropy and Not Accuracy?

Why not just train the model to maximize the probability of the correct token
(which is equivalent, mathematically)? Because cross‑entropy has a direct
information‑theoretic interpretation: *how many bits of surprise does the model
have about the data?* This connects to compression, and compression connects to
understanding — more on this in the [Connection to LLMs](#connection-to-llms)
section.

---

## KL Divergence: The Price of Approximation

**KL divergence** (Kullback‑Leibler divergence) measures how much information
is lost when we use $Q$ to approximate $P$. It's defined as:

$$D_{KL}(P \parallel Q) = \sum_{x} P(x) \log \frac{P(x)}{Q(x)}$$

Which can be rewritten as:

$$D_{KL}(P \parallel Q) = H(P, Q) - H(P)$$

KL divergence is the **extra bits** you pay to encode data from $P$ using a
code optimized for $Q$, beyond the theoretically optimal $H(P)$. It's the
*penalty* for using the wrong distribution.

### Key Properties

**1. Non‑negativity: $D_{KL}(P \parallel Q) \ge 0$**

This is Gibbs' inequality. KL divergence is always non‑negative, and it equals
zero if and only if $P = Q$ everywhere.

$$D_{KL}(P \parallel Q) = 0 \iff P(x) = Q(x) \text{ for all } x$$

This is the theoretical foundation for training: minimize KL divergence (or
equivalently, cross‑entropy) until the model's distribution matches the data
distribution.

**2. Asymmetry: $D_{KL}(P \parallel Q) \neq D_{KL}(Q \parallel P)$**

KL divergence is not a metric (it's not a distance). It's a *directed* measure.
Consider:

- $D_{KL}(P \parallel Q)$ averages over $P$'s outcomes: "how surprised is $P$
  by $Q$?"
- $D_{KL}(Q \parallel P)$ averages over $Q$'s outcomes: "how surprised is $Q$
  by $P$?"

These can be very different.

**Intuitive asymmetry example:** Let $P$ be "it rains 100% of the time" and $Q$
be "it rains 50% of the time."

$$D_{KL}(P \parallel Q) = 1 \cdot \log\frac{1}{0.5} + 0 \cdot \log\frac{0}{0.5} = \log 2 = 1 \text{ bit}$$

But But $D_{KL}(Q \parallel P) = 0.5 \cdot \log\frac{0.5}{1} + 0.5 \cdot
\log\frac{0.5}{0} = \infty$ (since $\log\frac{0.5}{0}$ diverges). Because $Q\log\frac{0.5}{0} = \infty$ (since $\log\frac{0.5}{0}$ diverges). Because $Q$
expects it to sometimes not rain, but $P$ says it *never* happens — an event
$Q$ considers possible is impossible under $P$. Infinite surprise.

This asymmetry matters in LLM training: the direction we optimize (This asymmetry matters in LLM training: the direction we optimize ($D_{KL}(P
\parallel Q)$ where $P$ is the data and $Q\parallel Q)$ where $P$ is the data and $Q$ is the model) forces the model to
assign *some* probability to everything that appears in the data — it can't
afford to rule anything out.

**3. Chain rule:** KL divergence respects the structure of sequential data.

$$D_{KL}(P(x_1, ..., x_n) \parallel Q(x_1, ..., x_n)) = \sum_t \mathbb{E} [D_{KL}(P(x_t | x_{<t}) \parallel Q(x_t | x_{<t}))]$$

This is why autoregressive training — predicting the next token given previous
tokens — perfectly minimizes the KL divergence between the model's joint
distribution and the data's joint distribution.

### KL Divergence vs. Cross‑Entropy in Practice

In modern LLM training, we almost always minimize **cross‑entropy** rather than
KL divergence directly. Since:

$$H(P, Q) = H(P) + D_{KL}(P \parallel Q)$$

and $H(P)$ is a constant (the entropy of the training data), minimizing
cross‑entropy is equivalent to minimizing KL divergence. We use cross‑entropy
as the loss function because it only requires evaluating $\log Q(x)$ — we don't
need to compute $\log P(x)$, which we don't have direct access to.

---

## Why Language Has Structure

Natural language is astonishingly non‑random. If it were random — if every
character were equally likely and independent of every other — an LLM could
never learn to predict it. The entropy of such a sequence would be maximal, and
the best any model could do is guess uniformly.

But language is deeply structured, and this structure makes it predictable.

### Zipf's Law

In 1935, the linguist George Zipf noticed something peculiar about word
frequencies. If you rank words by how often they appear in a large corpus:
- Rank 1: "the" (most frequent)
- Rank 2: "of"
- Rank 3: "and"
- ...

Then the frequency of a word is roughly proportional to the inverse of its rank:

$$\text{frequency} \propto \frac{1}{\text{rank}}$$

More precisely, in English, the $k$-th most frequent word appears with
probability roughly $P(k) \propto k^{-1}$, often approximated as probability roughly $P(k) \propto k^{-1}$, often approximated as $P(k) \propto
k^{-s}$ where $s \approx 1k^{-s}$ where $s \approx 1$. This is a **power law**.

**What this means:** The top 100 words account for roughly 50% of all text
in English. These are function words — "the," "a," "of," "to," "and," "I,"
"you," "it" — that carry grammatical structure but little semantic content on
their own.

**Why this is good for LLMs:** Power‑law distributions have a relatively high
predictability mass concentrated in a few common items. A model that learns to
predict "the" in context (almost always followed by a noun) and "of" (almost
always after quantities or possession) captures a huge chunk of the probability
mass.

Zipf's law also means that vocabulary is never "complete." After 10,000 common
words, there are 100,000 less common ones, and a million rare ones. An LLM will
see many tokens only a handful of times during training. This is why
sub‑word tokenization (BPE, WordPiece, SentencePiece) is essential — it breaks
rare words into common sub‑word units, trading off vocabulary size against
sequence length.

### Dependency Structure

Language isn't a bag of independent words. Words have relationships that span
long distances:

- **Syntax:** "The **dog** that chased the **cat** that caught the **mouse**
  **ran** away." The subject "dog" and the verb "ran" are separated by 12
  words. This long‑range dependency is a structural feature that a model must
  capture.

- **Semantics:** In "She **went** to the bank to **deposit** a check," the word
  "bank" is disambiguated by "deposit" — these are semantic neighbors even
  though they're far apart in a bag‑of‑words model.

- **Pragmatics and discourse:** "It was raining. **So** she took an umbrella."
  The word "so" signals a causal relationship spanning sentences.

These dependencies create **mutual information** between tokens that are far
apart. Mutual information $I(X; Y)$ measures how much knowing $X$ tells you
about $Y$:

$$I(X; Y) = \sum_{x, y} P(x, y) \log \frac{P(x, y)}{P(x)P(y)}$$

If two tokens are independent, $I = 0$ (their joint distribution is just the
product of their marginals). If they're highly dependent, $I$ is large. The
long‑range dependencies in language mean that $I(x_t; x_{t-k})$ decays slowly
with distance $k$ — much more slowly than a Markov chain would suggest.

This is the fundamental reason transformers with attention — which can
directly connect any pair of tokens regardless of distance — outperform RNNs
and LSTMs, which struggle with long‑range dependencies due to vanishing
gradients.

### Redundancy Is the Key to Compression

We said earlier that English is about 70% redundant. This redundancy appears
at every level:

- **Character level:** "Th" is almost always followed by "e."
- **Word level:** "The" is almost always followed by a noun or adjective.
- **Phrase level:** "Once upon a time" is so predictable it's a cliché.
- **Genre level:** A research paper will contain "we propose," "experimental
  results," "in this work" with high probability.

Each level of redundancy reduces entropy. And each level is something an LLM
can learn to exploit.

A good LLM isn't memorizing text — it's learning the redundancy structure of
language at all these levels simultaneously. The lower the entropy, the better
the predictions, and the better the model appears to "understand" language.

---

## Connection to LLMs

Let's tie everything together.

### Training = Minimizing Cross‑Entropy

Every LLM is trained to minimize the cross‑entropy between:

- The **empirical distribution** of tokens in the training data (call it $P$)
- The **model's predicted distribution** (call it $Q_\theta$, where $\theta$
  are the model's parameters)

The loss for a single training example (a sequence of tokens The loss for a single training example (a sequence of tokens $x_1, x_2, ...,
x_Tx_T$) is:

$$\mathcal{L}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log Q_\theta(x_t \mid x_{<t})$$

This is **autoregressive next‑token prediction**, and it's the training
objective for GPT, Llama, Mistral, Claude, Gemini, and essentially every
modern LLM.

By minimizing this, the model is learning $Q_\theta$ such that:

$$Q_\theta(x_t \mid x_{<t}) \approx P(x_t \mid x_{<t})$$

That is, the model's conditional distributions approximate the true conditional
distributions of natural language.

### Perplexity

A derived metric is **perplexity**:

$$\text{PPL}(Q, P) = 2^{\,H(P, Q)}$$

Perplexity can be interpreted as "the model's average uncertainty per token,"
measured in number of equally‑likely alternatives. If perplexity is 10, the
model is as confused as if it had to choose uniformly among 10 tokens.

- **Perplexity of 1:** Perfect model. Zero uncertainty.
- **Perplexity of $N$:** Equivalent to uniform guessing among $N$ tokens.
- **Perplexity = vocabulary size:** Random guessing.

In practice, current frontier models achieve perplexities around **3–8** on
standard benchmarks (depending on the domain and tokenizer). This means an
LLM's effective uncertainty is equivalent to choosing between about 3–8 equally
likely next tokens — a remarkable compression of the ~50K‑token vocabulary.

### Why This Works: The Compression View

There's a deep connection between prediction and compression, formalized by the
**predictive coding** framework.

When an LLM predicts the next token, it's implicitly building a compression
scheme for the text. The model's internal representations can be seen as a
learned codebook that captures the structure of language. A model that
predicts well can also compress well, and a model that compresses well has
extracted meaningful structure from the data.

This observation has led to practical applications:

- **LLMs as compressors:** Chinchilla‑scaled models can compress English text
  to roughly 1 bit per character — approaching the theoretical entropy limit of
  natural language. This is competitive with specialized compression algorithms
  like gzip and bzip2, and in some cases exceeds them.

- **Compression as understanding:** The Hutter Prize (€500,000 for compressing
  1 GB of Wikipedia to under 114 MB) is explicitly framed around the idea that
  "compressing a file is equivalent to understanding its content." An LLM's
  ability to predict tokens — and hence compress text — is a genuine signal of
  understanding.

### The Information‑Theoretic View of Scaling

Language is compressible, but it's not *arbitrarily* compressible. The entropy
of natural language provides a hard floor on cross‑entropy loss. As models grow
larger (more parameters) and are trained on more data, their cross‑entropy
approaches this floor from above.

This is what scaling laws are measuring: **how many parameters and how much
data are needed to reach a given distance from the entropy floor.** The
celebrated Kaplan et al. (2020) and Hoffmann et al. (2022) scaling papers show
that cross‑entropy decreases as a power law with compute, parameters, and data,
until you hit diminishing returns near the entropy limit.

In other words, the fundamental reason LLMs improve with scale is that
language has a finite, non‑trivial entropy. If language had zero entropy (fully
deterministic), we wouldn't need large models. If it had maximal entropy (pure
noise), no model could learn it. We live in the Goldilocks zone where language
is structured enough to learn but rich enough that bigger models keep finding
more structure.

---

## Bringing It All Together: A Worked Example

Let's trace the complete information‑theoretic arc through a single sentence.

**Sentence:** "The quick brown fox jumps over the lazy dog."

**Step 1 — Tokenization:** The model splits this into tokens (e.g., using BPE):
`["The", " quick", " brown", " fox", " jumps", " over", " the", " lazy",
" dog", "."]`

**Step 2 — Training:** For each position $t$, the model computes
$Q_\theta(\text{token}_t \mid \text{token}_{<t})$ and the loss is
$-\log Q_\theta(\text{token}_t \mid \text{token}_{<t})$.

- Position 1 ("The"): $Q(\text{"The"} \mid \text{start})$ should be high. In
  English, many sentences start with "The."
- Position 2 ("quick"): $Q(\text{"quick"} \mid \text{"The"})$ — "quick" is
  fairly common after "The" as part of "The quick [something]." But "brown"
  would also be plausible here.
- Position 7 ("the"): - Position 7 ("the"): $Q(\text{"the"} \mid \text{"The quick brown fox jumps
  over"})  over"})$ should be very high. After "jumps over" we expect a noun phrase,
  and "the" is the most common determiner.
- Position 10 ("."): $Q(\text{"."} \mid \text{...})$ should be extremely high.
  Sentences tend to end with punctuation.

**Step 3 — The total loss** is the sum of $-\log Q$ across all 10 positions.
A well‑trained model might have an average cross‑entropy of, say, 2.5 nats per
token on this sentence (about 3.6 bits/token).

**Step 4 — Implicit compression:** If the model can predict each token with
average 3.6 bits of uncertainty, it could theoretically encode the entire
sentence in about 36 bits — far fewer than the ~300 bits (10 tokens × ~30
bits/token) of the raw UTF‑8 representation. That's the redundancy of language
in action.

**Step 5 — Generalization:** The model isn't memorizing this specific sentence.
It's learning that "The [adjective] [animal] [verb]s over the [adjective]
[animal]" is a valid English pattern, and it's assigning probability
accordingly. Cross‑entropy minimization forces the model to discover these
patterns because patterns reduce uncertainty.

---

## Summary

We've covered the essential ideas from information theory that underpin every
LLM:

| Concept | Definition | LLM Connection |
|---------|------------|----------------|
| **Self‑information** | $I(x) = -\log P(x)$ | Surprise of a single prediction |
| **Entropy** | $H(P) = -\sum P \log P$ | Lower bound on loss; irreducible uncertainty of language |
| **Cross‑entropy** | $H(P,Q) = -\sum P \log Q$ | The actual loss function every LLM minimizes |
| **KL divergence** | $D_{KL}(P \| Q) = \sum P \log (P/Q)$ | The gap between model and data; extra "cost" of approximation |
| **Perplexity** | $2^{H(P,Q)}$ | Intuitive model quality metric |
| **Zipf's law** | $f \propto 1/r$ | Why language is predictable (most probability mass on few tokens) |
| **Mutual information** | $I(X;Y) = \sum P(x,y) \log[P(x,y)/P(x)P(y)]$ | Why long-range dependencies matter |

Armed with these tools, you can think about LLMs not as mysterious black boxes
but as **engines that minimize cross‑entropy over natural language**. Every
training run is a journey toward the entropy floor. Every improvement in
perplexity represents a genuine increase in the model's ability to capture the
structure of language.

In the next chapter, we'll see how this framework translates into actual
learning — from the simple perceptron through the deep neural networks that
form the backbone of modern LLMs.

---

## Further Reading

- Shannon, C. E. (1948). *A Mathematical Theory of Communication.* — The
  original paper that started it all. Remarkably readable.
- MacKay, D. J. C. (2003). *Information Theory, Inference, and Learning
  Algorithms.* — A masterpiece that connects information theory to machine
  learning. Free online.
- Zipf, G. K. (1935). *The Psychobiology of Language.* — The original Zipf's
  law monograph.
- Kaplan, J. et al. (2020). *Scaling Laws for Neural Language Models.* — How
  cross‑entropy decreases with model size.
- Hoffmann, J. et al. (2022). *Training Compute‑Optimal Large Language Models.*
  (Chinchilla paper) — The definitive scaling law study.
- Deletang, G. et al. (2023). *Language Modeling is Compression.* — Direct
  experimental evidence connecting LLM next‑token prediction to compression.
