---
title: Scaling Laws
description: The predictable relationship between compute, data, and model size — and why bigger is better.
---

# Scaling Laws

In 2020, a paper from OpenAI changed how the entire field thought about training
neural networks. The paper, *"Scaling Laws for Neural Language Models"* by Kaplan
et al., presented a surprising finding: the performance of a language model follows
a **predictable power-law relationship** with the amount of compute, data, and
parameters used to train it.

Before this paper, the conventional wisdom was that model performance was a
noisy, unpredictable function of architecture and hyperparameters. You'd train a
model, see how it did, and tweak. There was no theory of *how big* a model
needed to be for a given level of performance.

Scaling laws changed all of that. They gave us equations. They gave us
predictions. And they gave us a clear answer to the most important question in
the field: **should we make models bigger, or train them on more data?**

The answer — and its refinement by DeepMind's Chinchilla paper in 2022 — is the
reason you've seen model sizes explode from GPT-2's 1.5 billion parameters to
estimates of 10+ trillion parameters for the largest 2025-era models. It's the
reason companies are spending billions on GPU clusters. And it's the reason the
entire field believes, with mathematical justification, that bigger is better.

Let's understand why.

---

## The Discovery

The insight behind scaling laws is surprisingly simple: **neural language models
exhibit power-law improvement** as you increase any of three resources — model
parameters, training data, or compute.

What does "power-law" mean? When performance improves as $x^{-\\alpha}$, where
$x$ is some resource and $\\alpha$is a positive constant. Doubling$x$ gives a
fixed *factor* of improvement, not a fixed *amount* of improvement. The first
doubling of parameters helps a lot; the tenth doubling helps less, but still
meaningfully.

> **What Kaplan et al. actually measured:** They trained hundreds of language
> models of varying sizes (from 10M to 10B parameters) with varying amounts of
> data, and found that cross-entropy loss $L$ followed a clean power-law decay
> with respect to parameters $N$, dataset size $D$, and compute $C$ — *regardless
> of model architecture details*.

This was radical. It meant that the specific architectural choices — which
activation function, how many layers versus how wide, exact attention
implementation — were secondary to the *scale* of the model. For a given
compute budget, almost any reasonable architecture hit the same loss. The
primary knob was size.

### Why does this happen?

The intuition is rooted in information theory. Language is a complex, high-entropy
source. To model it well, you need to capture an enormous number of patterns —
syntactic rules, semantic relationships, world knowledge, stylistic conventions,
reasoning chains. Each pattern requires some "capacity" in the model to
represent it.

If you think of the model as having $N$ parameters, each parameter can store
roughly a fixed amount of information (a few bits). The more parameters you
have, the more patterns you can memorize or approximate. But language itself
has a finite amount of structure — you eventually hit a point where adding
parameters helps less because you've already captured most of the regularities
worth capturing.

This is where the power-law comes from: the number of useful patterns in
natural language follows a Zipfian distribution. A few patterns are extremely
common and easy to learn (syntax, basic word associations). Many more are rare
and hard to learn (obscure facts, uncommon idioms, subtle reasoning patterns).
As you scale, you're progressively capturing rarer and rarer patterns, each
giving smaller marginal gains.

---

## The Three Axes

There are three knobs you can turn when training a language model. Scaling laws
describe how each one affects the final loss.

| Axis | Symbol | Typical Unit | What It Controls |
|------|--------|-------------|------------------|
| Model Size | $N$ | Parameters | Number of weights in the network |
| Dataset Size | $D$ | Tokens | Total training data seen |
| Compute | $C$ | FLOPs | Total floating-point operations |

These three are linked by a fundamental identity we'll return to later:

$$
C \\approx 6 N D
$$

For now, let's focus on how $N$ and $D$ individually affect the loss $L$.

### The joint scaling law

The canonical form, proposed by Kaplan et al. and refined
by subsequent work, models the loss as a sum of three terms:

$$
L(N, D) = \\left(\\frac{N_c}{N}\\right)^{\\alpha_N} +
          \\left(\\frac{D_c}{D}\\right)^{\\alpha_D} + L_\\infty
$$

Let's unpack this:

- **$L_\\infty$** — The *irreducible loss*. This is the entropy of natural
  language itself. Even an infinite model trained on infinite data cannot
  achieve zero loss, because language is inherently unpredictable. Given "I ate
  ___ for breakfast," there are many valid completions. This term represents the
  fundamental uncertainty in the data.

- **$(N_c / N)^{\\alpha_N}$** — The *capacity term*.$N_c$ is a constant
  (roughly $8.8 \\times 10^{13}$from empirical fits).$\\alpha_N \\approx 0.076$
  controls how quickly adding parameters reduces loss.

- **$(D_c / D)^{\\alpha_D}$** — The *data term*.$D_c$ is another constant
  (about $5.4 \\times 10^{13}$).$\\alpha_D \\approx 0.095$ controls how quickly
  adding data reduces loss.

The key observation: **both exponents are small**. Increasing $N$ by a factor
of 10 only reduces the loss by $10^{-0.076} \\approx 0.84$ — a 16% reduction in
that term. The improvements are real but diminishing.

### What the shape tells us

If you plot $L(N, D)$ as a function of $N$ for a fixed $D$, you see a
characteristic curve: rapid improvement at small $N$, then a plateau as you
approach the data-limited regime where the $(D_c/D)^{\\alpha_D}$ term dominates.
The same shape appears if you vary $D$ with $N$ fixed.

The practical implication: **you need both more parameters AND more data** to
keep improving. Scaling only one axis eventually runs into diminishing returns
dictated by the other.

---

## Kaplan Scaling Laws

Kaplan et al. established three specific scaling relationships that became the
foundation of the field.

### Loss scales as a power of model size

When dataset size is not the bottleneck (i.e., you have enough data that the
data term is small relative to the capacity term), the loss follows:

$$
L(N) \\propto N^{-0.076}
$$

This means: to cut the loss in half (reduce it by 50%), you need to increase
parameters by a factor of:

$$
\\frac{N_2}{N_1} = \\left(\\frac{L_1}{L_2}\\right)^{1/0.076} \\approx 2^{13.2} \\approx 9,400
$$

That's an enormous multiplier. But remember — we're talking about *loss*, not
*capabilities*. A 1% reduction in loss at modern levels can correspond to
dramatic improvements in reasoning, factuality, and instruction-following.

### Loss scales as a power of dataset size

Similarly, when model size is not the bottleneck:

$$
L(D) \\propto D^{-0.095}
$$

Note that $\\alpha_D > \\alpha_N$, meaning **increasing data has a steeper slope
than increasing parameters** — each doubling of data reduces loss more than
each doubling of parameters.

This was the first hint that the field was over-focusing on model size at the
expense of data. GPT-3 had 175 billion parameters but was trained on only 300
billion tokens — about 1.7 tokens per parameter. The scaling laws suggested
this was wildly suboptimal.

### The compute frontier

Since $C \\approx 6ND$, we can eliminate$N$and$D$ to express loss purely in
terms of compute:

$$
L(C) \\propto C^{-0.050}
$$

The exponent is smaller than either $\\alpha_N$or$\\alpha_D$, because compute
constrains both parameters *and* data — you can never have enough of both. But
this was the most practically important result: **if you only care about
achieving the lowest loss for a given compute budget, there's an optimal
allocation between $N$ and $D$**.

### A concrete example

Suppose you have a fixed compute budget and want to train the best possible
model. Kaplan's analysis said: allocate most of your compute to making the
model larger, and use whatever data you can fit with the remaining compute.
Specifically, they found that for every 10× increase in compute, you should
increase model size by about 8.3× and dataset size by about 1.2×.

This was the prevailing wisdom for two years. Companies built models like
GPT-3, Jurassic-1, and Megatron-Turing NLG following this recipe. Then came
Chinchilla.

---

## Chinchilla Optimality

In 2022, DeepMind published *"Training Compute-Optimal Large Language Models"*
— the "Chinchilla paper" — which argued that Kaplan's allocation was wrong.
Dramatically wrong.

Using a more careful experimental methodology (training models with varying
ratios of parameters to tokens and observing where loss was minimized for a
given compute budget), they found that **the optimal model is much smaller,
trained on much more data** than Kaplan's laws suggested.

### The methodology

Chinchilla used three complementary approaches to determine the optimal
parameter-to-token ratio:

1. **Approach 1 (Fixed compute budget):** Train models of varying sizes with
   the same FLOPs budget. Find which size gives the lowest loss.

2. **Approach 2 (Fixed model size):** Train the same model architecture with
   varying amounts of data. Fit a parametric function $L(N, D)$ and solve for
   the optimal $N$ given $C$.

3. **Approach 3 (IsoFLOP analysis):** Train many models at specific compute
   budgets (e.g., $10^{19}$, $10^{20}$, $10^{21}$ FLOPs), varying the ratio
   of $N$ to $D$. Find the minimum loss on each isoFLOP curve.

All three approaches converged on the same result.

### The optimal allocation

Chinchilla's key finding:

$$
N_{opt} = \\left(\\frac{C}{6}\\right)^{1/2}, \\quad
D_{opt} = \\left(\\frac{C}{6}\\right)^{1/2}
$$

Wait — both are the same expression? Yes. This implies that $N_{opt}$ and
$D_{opt}$ grow at the **same rate** as compute increases. Doubling compute means
increasing both parameters and tokens by $\\sqrt{2} \\approx 1.41$.

More concretely, the optimal number of **training tokens per parameter** is:

$$
\\frac{D_{opt}}{N_{opt}} \\approx 20
$$

**Twenty tokens per parameter.** Compare this to Kaplan's recommendation
(roughly 1-2 tokens per parameter), or GPT-3's actual ratio (~1.7). The
difference is an order of magnitude.

### Why Kaplan overestimated optimal model size

The discrepancy comes from methodology. Kaplan et al. trained models while
varying parameters and data simultaneously, but they didn't train to
completion — they stopped early due to compute constraints. This meant their
models were **undertrained** relative to their eventual optimal performance,
and their extrapolations assumed that the loss curves would continue to
improve with more data at the same rate. Chinchilla trained until convergence
at each configuration, which changed the fitted exponents.

> **The Chinchilla model itself:** DeepMind trained a 70 billion parameter model
> on 1.4 trillion tokens — a 20:1 token-to-parameter ratio. Despite being 4×
> smaller than GPT-3, it matched or outperformed GPT-3 across standard
> benchmarks. It was a stunning empirical validation of the theory.

### The practical meaning

For a fixed compute budget $C$, Chinchilla says: resist the temptation to make
the model huge. Make it modestly sized, and use all your remaining compute to
feed it a truly enormous amount of data.

This reversed the industry trend. After Chinchilla, every major model release
included a "tokens trained" number, and that number kept going up. LLaMA (2023)
used a 1 trillion token budget at just 7B parameters — a 140:1 ratio, far
exceeding even Chinchilla's recommendation, trading compute-optimality for
inference efficiency.

---

## Emergent Abilities

One of the most fascinating and controversial aspects of scaling laws is
**emergence**: the observation that certain capabilities appear suddenly at
specific model scales, with no smooth improvement leading up to them.

### What "emergence" looks like

If you plot model performance on a benchmark against model size, most metrics
show the smooth power-law decay we've been describing. But a few metrics —
particularly those involving multi-step reasoning, in-context learning, or
instruction following — show a different pattern: flat near zero for small
models, then a sudden jump to non-trivial performance past a threshold.

Examples include:

- **Few-shot reasoning:** Small models (under 1B parameters) perform at chance
  on tasks like arithmetic word problems or logical deduction. At some threshold
  (varying by task, often 10-100B parameters), performance suddenly rises.

- **Chain-of-thought prompting:** The ability to benefit from "let's think step
  by step" prompting emerges only in larger models.

- **Code generation:** Models below a certain size cannot produce syntactically
  valid code; above it, they can write functioning programs.

### The measurement threshold hypothesis

A serious challenge to the emergence narrative comes from Schaeffer et al.
(2023), who argued that **apparent emergence is an artifact of discrete
metrics**. The argument goes like this:

Many emergence benchmarks use **non-linear or discontinuous metrics**: multiple
choice accuracy (which jumps from 25% to 30% even if the model is smoothly
improving), exact string match, or pass/fail on specific test cases. If you
replace these with a continuous metric (like per-token log-probability on the
same tasks), the "emergent" capabilities show the same smooth power-law
improvement as everything else.

The implication: abilities don't suddenly appear. They're continuously improving
all along, but we only notice them when they cross a measurement threshold.

### Why it matters which one is true

If emergence is real (capabilities genuinely appear at scale), then scaling is
the only path to unlocking new abilities — no amount of algorithmic improvement
at small scale will reveal what's latent at large scale.

If emergence is a measurement artifact, then we might be able to unlock the
same capabilities through better prompting, better fine-tuning, or better
evaluation metrics — without a 100× increase in model size.

The evidence suggests **both mechanisms are at work**. Some tasks genuinely
require a certain representational capacity (you can't solve a 5-step reasoning
problem if your model has fewer than 5 effective "steps" of computation). Other
tasks show smooth improvement that only *looks* emergent because of how we
measure them.

---

## The Compute-Optimal Frontier

Let's step back and look at the big picture. When we plot all major language
models on a graph of loss versus total training compute, we get something
remarkable: a **clean frontier** that parallelizes the scaling law.

### The frontier curve

If you plot $L$ versus $C$ for models ranging from 2020's GPT-3 to 2024's
Llama 3, they fall on an approximately straight line in log-log space. Models
on this line are *compute-optimal* — they achieve the lowest possible loss for
their total training budget.

Models below the line (lower loss than expected) suggest super-efficient
training or architectural innovations. Models above it (higher loss than
expected) are undertrained.

### Where major models sit

| Model | Parameters | Training Tokens | Token:Param Ratio | Compute-Optimal? |
|-------|-----------|----------------|-------------------|:---:|
| GPT-3 (2020) | 175B | 300B | 1.7 | No — undertrained |
| Chinchilla (2022) | 70B | 1.4T | 20 | Yes |
| LLaMA 2 (2023) | 70B | 2T | 28 | Slightly over-trained |
| Llama 3 (2024) | 8B | 15T | 1,875 | Way over-trained |
| GPT-4 (est.) | 1.8T | 13T | ~7 | Possibly under-trained |
| Gemini 1.5 (est.) | ~1T | ~10T | ~10 | Near-optimal |

The most interesting case is **Llama 3**. Meta trained an 8 billion parameter
model on 15 trillion tokens — roughly 100× the Chinchilla-optimal data
allocation for that model size. Why would they do this?

### Training beyond compute-optimality

There are legitimate reasons to deviate from compute-optimality:

1. **Inference efficiency.** A smaller model trained on vastly more data can
   match the performance of a larger, compute-optimal model — but costs much
   less to serve. Llama 3 8B, trained on 15T tokens, reportedly matches the
   performance of models 3-5× its size.

2. **Continued improvements from data.** Even far past the compute-optimal
   point, more data continues to improve the model, albeit at a reduced
   efficiency. If you have abundant data but limited inference budget, this
   trade-off makes sense.

3. **Loss plateauing.** In the post-Chinchilla era, many models are trained
   with abundant compute but limited high-quality data. The bottleneck shifts
   from compute to data curation.

This last point brings us to the most pressing question in modern scaling.

---

## Broken Scaling

By 2025, the clean scaling laws of 2020-2022 are showing cracks. The
2024-2026 generation of models — Claude 4, GPT-5, Gemini 2.5, Kimi K3 — show
**diminishing returns** from pure scale that weren't predicted by the earlier
power-law fits.

### The data wall

The most fundamental limit: **we're running out of high-quality text data**.

Estimates put the total stock of high-quality human-written text on the
internet at roughly 15-20 trillion tokens. By 2024, the largest models were
already approaching this limit. Llama 3 8B consumed 15T tokens — nearly the
entire usable internet — in a *single model*.

What happens when you've exhausted the data? A few options:

- **Synthetic data:** Training on model-generated text. This works for some
  tasks (mathematical reasoning, code) but degrades for open-ended generation.
  The "model collapse" phenomenon shows that repeated synthetic data can cause
  irreversible loss of distributional quality.

- **Multi-modal data:** Images, audio, video offer additional tokens. Frontier
  models now incorporate vision and audio, but the marginal value of these
  modalities for language understanding is still being explored.

- **Data quality over quantity:** Every major 2024-era lab has shifted focus
  from collecting *more* data to curating *better* data — filtering,
  deduplication, curriculum ordering.

### The diminishing compute returns

Even when data is available, the marginal benefit of additional compute is
shrinking. The exponent $\\alpha_C \\approx 0.050$ in the scaling law means
that to halve the loss, you need roughly:

$$
\\frac{C_2}{C_1} = 2^{1/0.05} \\approx 2^{20} \\approx 1,000,000
$$

A million-fold increase in compute to halve the loss. We've gone from
GPT-3 ($10^{23}$ FLOPs) to estimates of GPT-5 ($10^{27}$ FLOPs) — a
10,000× increase — for an improvement in loss of roughly:

$$
\\left(\\frac{10^{27}}{10^{23}}\\right)^{-0.05} = (10^{4})^{-0.05} = 10^{-0.2} \\approx 0.63
$$

A 37% reduction in loss for a 10,000× compute increase. That's diminishing
returns on a galactic scale.

### Is architecture the new frontier?

As pure scaling has become less attractive, the field is turning back to
**architectural innovation** as the primary driver of improvement:

- **Mixture-of-Experts (MoE):** Sparse activation models (like Mixtral, GPT-4,
  Gemini) separate total parameters from per-token compute, effectively
  decoupling the two axes of the scaling law.

- **State-space models:** Architectures like Mamba challenge the dominance of
  attention, offering linear-time sequence modeling that may scale differently
  than transformers.

- **Post-training improvements:** RLHF, DPO, constitutional AI, and inference-time
  compute (chain-of-thought, Tree-of-Thoughts) all improve task performance
  without increasing pre-training scale.

The emerging consensus: **scaling still works, but it's no longer the only game
in town**. The era of "just make it bigger" from 2020-2023 is over. The next
generation of progress will come from combining scale with smarter architecture
and better data curation.

---

## Implications for Training

If you're training a language model, what does all of this mean for your
decision-making? Let's put it together into a practical framework.

### The fundamental equation

Everything rests on one equation, worth memorizing:

$$
C \\approx 6 N D
$$

Where $C$ is total training FLOPs, $N$ is the number of non-embedding
parameters, and $D$ is the number of tokens seen during training. The factor
of 6 comes from the forward pass (2 FLOPs per parameter per token) plus the
backward pass (4 FLOPs per parameter per token).

This is the **budget constraint**. Given $C$, every choice of $N$ determines
$D$, and vice versa.

### The decision framework

1. **What is your compute budget?** Determine the maximum FLOPs you can
   sustainably train with. This is your $C$.

2. **What is your inference budget?** If serving cost is critical (most user-
   facing products), you want the smallest model that achieves acceptable
   performance. Trade off training compute for inference efficiency by training
   a smaller model on more data (over-training, like Llama 3).

3. **What is your data budget?** If you have limited high-quality data (a
   common constraint for specialized domains), use a smaller model that can
   be fully trained on available data. The ratio $D/N$ should match your data
   abundance.

4. **Benchmark your scaling curve.** Train several small models that are
   compute-scaled versions of your target. Plot loss vs. compute. Extrapolate
   to predict your target's performance. If the projection looks flat, adjust
   your target.

### A worked example

Suppose you have a compute budget of $10^{23}$ FLOPs (roughly GPT-3 scale) and
your primary concern is inference cost:

1. The Chinchilla-optimal allocation gives $N_{opt} = (C/6)^{1/2} \approx
    4 \times 10^{10}$ (40B parameters) and $D_{opt} = 20 \times N \approx
   800B tokens.

2. But if you want to serve the model at scale, 40B parameters is expensive.
   Instead, you could train an 8B model on as many tokens as compute allows:
   $D = C / 6N = 10^{23} / (6 \times 8 \times 10^9) \approx 2 \times
   10^{12}$ tokens — 2 trillion tokens.

3. This model is severely over-trained by Chinchilla standards (250 tokens per
   parameter vs 20), but it may match a 40B compute-optimal model in
   performance while costing 5× less to serve.

This trade-off — trading training efficiency for inference efficiency — is
exactly what Meta did with Llama 3, and it's become the dominant strategy for
the 2024-2026 generation.

### The final takeaway

Scaling laws are not a law of nature. They're an empirical observation about
a specific technology (autoregressive transformers trained with gradient
descent) at a specific moment in history. They may break tomorrow.

But as long as they hold, they give us something invaluable: **a mathematical
foundation for decision-making**. Instead of guessing, we can compute. Instead
of hoping, we can extrapolate. Instead of betting everything on a hunch, we
can follow the equations.

And the equations say: go bigger. Keep going bigger. But be smart about how
you allocate your resources — because the data you have, the compute you can
afford, and the model you can serve are all different numbers, and the art of
training lies in balancing them.

---

## Key Takeaways

- **Scaling laws** describe power-law relationships between loss, model size,
  dataset size, and compute.

- **Kaplan et al. (2020)** established the basic framework but overestimated
  optimal model size due to undertrained models.

- **Chinchilla (2022)** corrected the allocation: 20 tokens per parameter is
  compute-optimal, giving $N_{opt} = D_{opt} = \sqrt{C/6}$.

- **Emergent abilities** may be real or a measurement artifact — likely both.

- **The compute frontier** shows most major models cluster along a predictable
  loss-vs-compute curve.

- **Scaling is slowing** due to data exhaustion and diminishing returns,
  driving renewed interest in architecture and data quality.

- **The fundamental equation** $C \\approx 6ND$ governs every training
  decision, and optimal allocation depends on your inference budget, data
  budget, and compute budget — not just what's theoretically optimal for loss.

---

*"The most reliable way to predict the future is to scale up."*
— Adapted from a paraphrase of Kaplan et al.
