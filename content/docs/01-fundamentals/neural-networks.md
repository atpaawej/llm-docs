---
title: Neural Networks
description: From the perceptron to deep learning — the foundation of all modern LLMs.
---


# Neural Networks

Every large language model you've heard of — Claude, GPT-4, Gemini, Llama — is,
at its core, a **neural network**. And every neural network is built from a single,
surprisingly simple idea: a mathematical neuron loosely inspired by the biological
ones in your brain.

In this chapter we'll start from nothing and build up the full picture: from a
single perceptron making a binary decision, all the way to the deep, multi-layer
networks that power today's frontier models. No code, no black boxes — just
> **Who this is for:** You know basic algebra and have seen a graph before. That's
> it. If you've ever wondered what "deep learning" actually *means* under the hood,
> you're in the right place.

---

## The Perceptron

Let's begin with the simplest possible question a machine could answer: **yes or
no?**

Suppose we're building a system that looks at a tiny grayscale image (say
28×28 pixels, like old handwritten digits) and decides: *does this image show a
cat?* Not a complex scene analysis — just a single yes/no answer.

How could we automate this? One approach: treat each pixel as a number (its
brightness, from 0 to 1), and use those numbers to make a decision.

### The math of a single neuron

A **perceptron** is the simplest possible neural unit. It takes several inputs,
multiplies each by a **weight**, adds them all up (plus a **bias**), and then
passes the result through an **activation function** to produce an output.

In mathematical form:

$$
y = \sigma(w \cdot x + b)
$$

Let's unpack that. If our image has $n$ pixels, then $x$ is a vector of pixel
values $[x_1, x_2, ..., x_n]$. The weight vector $w = [w_1, w_2, ..., w_n]$ says
how important each pixel is for detecting a cat. The **bias** $b$ is a single
number that shifts the decision boundary — like a threshold that says "how sure
do we need to be?"

The dot product $w \cdot x$ is just:

$$
w \cdot x = w_1 x_1 + w_2 x_2 + \cdots + w_n x_n
$$

Every pixel casts a weighted vote. If a pixel tends to be dark in cat images
(fur), its weight might be positive; if it tends to be bright (blank background),
its weight might be negative. The sum of all these weighted votes, plus the bias,
determines the output.

### A concrete example

Imagine we've simplified the problem down to just **two pixels**: pixel A (upper-left corner)
and pixel B (center). After training, the model has learned these weights and bias:

- $w_1 = 2.0$ (pixel A is important for detecting cats)
- $w_2 = -1.0$ (pixel B being bright actually *reduces* the cat score)
- $b = -0.5$

Now a new image comes in with pixel values $x = [0.8, 0.3]$. The computation:

$$
z = (2.0 \times 0.8) + (-1.0 \times 0.3) + (-0.5) = 1.6 - 0.3 - 0.5 = 0.8
$$

If we use a **step activation** (output 1 if $z > 0$, else 0), then $y = 1$ — the
model says "yes, this is a cat."

Change the input to $x = [0.1, 0.9]$ and we get $z = 0.2 - 0.9 - 0.5 = -1.2$,
so $y = 0$ — "not a cat."

That's it. A perceptron draws a **straight line** (a linear decision boundary)
through the space of possible inputs. Everything on one side is "cat," everything
on the other is "not cat."

### Why a line?

This is the crucial limitation — and the crucial insight. A single perceptron can
only separate things that are **linearly separable**. In two dimensions, that
means a straight line. In higher dimensions, it's a **hyperplane** — a flat
slice through a high-dimensional space.

If the true boundary between "cat" and "not cat" looks like a zigzag or a circle,
one perceptron can't learn it. This was proved by Minsky and Papert in 1969 and
caused the first "AI winter" — a period of reduced funding and interest in neural
networks.

The solution? Don't use one neuron. Use **many**, and stack them in layers.

---

## Activation Functions

If we only used linear operations, stacking layers would be pointless — a stack
of linear transformations is just another linear transformation. To learn complex
patterns, we need **non-linearity**.

An activation function is the "squashing" function that decides how a neuron
fires. It's what gives neural networks their power.

### Sigmoid

The sigmoid function is the classic biological-inspired activation:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

It takes any real number and squashes it into the range $(0, 1)$. Large positive
inputs approach 1; large negative inputs approach 0. The transition is smooth.

$$ \sigma(-5) \approx 0.007, \quad \sigma(0) = 0.5, \quad \sigma(5) \approx 0.993 $$

Intuitively, sigmoid models a "fuzzy" version of a neuron firing: instead of a
binary spike (0 or 1), you get a graded response. This smoothness is critical
for learning, which we'll see in the backpropagation section.

**Why it matters:** Sigmoid was the default activation for decades. It's still
used in the output layer of binary classifiers because it naturally produces a
probability-like output.

**The problem:** For very large or very small inputs, sigmoid **saturates** —
the gradient becomes nearly zero, and learning grinds to a halt (the "vanishing
gradient" problem).

### Tanh

The hyperbolic tangent is a shifted and scaled sigmoid:

$$
\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}
$$

It squashes into $(-1, 1)$ instead of $(0, 1)$. This **zero-centered** property
is often beneficial because it prevents the gradient from always pushing in the
same direction.

**Intuition:** $\tanh(0) = 0$, $\tanh(3) \approx 0.995$, $\tanh(-3) \approx -0.995$.
It's like sigmoid, but symmetric around zero.

### ReLU (Rectified Linear Unit)

ReLU is startlingly simple:

$$
\text{ReLU}(z) = \max(0, z)
$$

If $z > 0$, output $z$. If $z \leq 0$, output $0$.

That's it. No squashing, no fancy math. And yet ReLU **revolutionized deep
learning** when it was popularized around 2010. Why?

1. **No saturation for positive values** — the gradient stays at 1 for all $z > 0$,
   solving the vanishing gradient problem.
2. **Sparsity** — roughly half of a ReLU layer's outputs are exactly zero, which
   acts as a natural regularizer.
3. **Computationally trivial** — a single max operation vs. computing exponentials.

**Intuition:** A ReLU neuron is either "off" (0) or "on" (passing through its
input). It's a simple gate that either blocks or transmits information.

**The catch:** If a neuron never fires for any training example (it's always in
the $z \leq 0$ region), its gradient is always 0, and it can never learn. This
is "dead ReLU" — and it's a real problem in practice.

### GELU (Gaussian Error Linear Unit)

Modern LLMs don't use ReLU. They use **GELU**:

$$
\text{GELU}(z) = z \cdot \Phi(z)
$$

where $\Phi(z)$ is the cumulative distribution function of the standard normal
distribution.

GELU is a smooth approximation of ReLU that keeps the positive-region behavior
but also allows **small negative activations** to pass through (weighted by how
far below zero they are). This prevents the "dead neuron" problem.

$$
\text{GELU}(-1) \approx -0.16, \quad \text{GELU}(2) \approx 1.95
$$

Compare to ReLU: $\text{ReLU}(-1) = 0$, $\text{ReLU}(2) = 2$.

GELU was introduced in 2016 and is the default activation in GPT models, BERT,
and most modern transformers. The small negative information flow turns out to
help learning in very deep networks — every neuron contributes at least a tiny
signal.

### Why non-linearity matters

Without activation functions, a neural network is just matrix multiplication
after matrix multiplication — which collapses to a single linear transformation.
No matter how many layers you stack, you can't model anything more complex than
a line.

Non-linear activations are what allow neural networks to approximate **any
function** (a result known as the universal approximation theorem). Every bump,
curve, and twist in the decision boundary comes from these simple squashing or
gating functions.

---

## Multi-Layer Networks

A single neuron can only draw a straight line. But what if we combine many
neurons in layers, where the outputs of one layer become the inputs to the next?

This is the **multi-layer perceptron** (MLP), also called a **feed-forward
neural network**.

### Architecture

An MLP has three parts:

- **Input layer:** The raw data (pixel values, word embeddings, etc.).
- **Hidden layers:** One or more layers of neurons that process the data internally.
- **Output layer:** The final prediction.

Each hidden layer applies a linear transformation followed by a non-linear
activation:

$$
h_1 = \sigma(W_1 x + b_1)
$$
$$
h_2 = \sigma(W_2 h_1 + b_2)
$$
$$
y = W_3 h_2 + b_3
$$

Here $W_1$, $W_2$, $W_3$ are **weight matrices** — collections of all the
individual weights connecting every neuron in one layer to every neuron in the
next. $b_1$, $b_2$, $b_3$ are bias vectors.

### What does "depth" buy us?

Imagine you need to classify handwritten digits. The digit "8" has two loops;
the digit "3" has a distinctive curve. These are **geometric** features — loops,
edges, intersections.

A single-layer network can only learn a linear decision boundary; it can't
capture "two loops." But a two-layer network can: the first layer learns to
detect edges and curves (simple patterns), and the second layer learns to
combine those into "loops" and then into "8 vs. 3."

The **depth** of a network is the number of hidden layers. Each additional layer
allows the network to represent more **abstract** features:

- **Layer 1:** Edges, corners, simple textures
- **Layer 2:** Shapes, patterns (two parallel edges = line segment)
- **Layer 3:** Parts of objects (a loop, a straight stroke)
- **Layer 4:** Full objects (the digit 8)

This isn't just an empirical observation — it's a mathematical property. A deep
network can represent certain functions **exponentially more efficiently** than
a shallow one. Roughly: a shallow network might need a million neurons to
approximate some function, while a deep network of the same total capacity might
need only thousands.

### The Universal Approximation Theorem

There's a famous theorem that says: a neural network with **one hidden layer**
and enough neurons can approximate any continuous function to arbitrary
accuracy.

This sounds like depth is unnecessary. But there's a catch: the number of
neurons required might be **astronomically large**. The universal approximation
theorem tells us what's *possible*, not what's *practical*.

Depth lets us be practical. A deep network with many layers uses far fewer
total parameters than a shallow network with one enormous layer to achieve the
same accuracy. This is the **depth-efficiency tradeoff**, and it's why every
state-of-the-art model is deep.

### A mental picture

Think of a multi-layer network as an **assembly line**. At each station (layer),
raw materials (data) are transformed a little bit. The first station does simple
processing (extracting edges). The second station combines those into shapes.
The third combines shapes into objects. The final station reads the result and
makes a decision.

The deeper the assembly line, the more sophisticated the final product can be.

---

## Training: Backpropagation

How does a neural network learn? It starts with random weights, makes predictions,
compares them to the correct answers, and adjusts the weights to make better
predictions next time.

The magic is in the **adjustment step** — and it's just calculus.

### The learning loop

Training follows a simple cycle:

1. **Forward pass:** Feed an input through the network, compute the prediction.
2. **Compute loss:** Measure how wrong the prediction was.
3. **Backward pass:** Calculate how much each weight contributed to the error.
4. **Update weights:** Nudge each weight in the direction that reduces the error.
5. Repeat.

Steps 3 and 4 are where all the action happens.

### Gradient descent

We'll start with step 4 because it's simpler. Once we know *how wrong* a weight
made us, we want to adjust it. The rule is:

$$
w \leftarrow w - \eta \frac{\partial L}{\partial w}
$$

Here $\frac{\partial L}{\partial w}$ is the **partial derivative** of the loss
$L$ with respect to the weight $w$ — it tells us: "if we increase $w$ a tiny
bit, does the error go up or go down, and how fast?" The **learning rate**
$\eta$ controls how big a step we take.

We subtract because we want to go *downhill* on the error surface. If $\frac{\partial L}{\partial w} > 0$ (increasing $w$ increases error), we decrease $w$. Vice versa.

### The chain rule (backpropagation)

Now for step 3 — the hard part. How do we compute $\frac{\partial L}{\partial w}$
for a weight deep in the network?

Imagine a simple chain: input $x$ → multiply by weight $w$ → get $z = w \cdot x$
→ apply sigmoid → get $y = \sigma(z)$ → compute loss $L = (y - \text{target})^2$.

To find $\frac{\partial L}{\partial w}$, we apply the **chain rule**:

$$
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial y} \cdot
\frac{\partial y}{\partial z} \cdot \frac{\partial z}{\partial w}
$$

Each factor is simple:

- $\frac{\partial L}{\partial y} = 2(y - \text{target})$ — how the loss changes
  with the output
- $\frac{\partial y}{\partial z} = \sigma(z)(1 - \sigma(z))$ — how the sigmoid
  output changes with its input (this is the derivative of sigmoid)
- $\frac{\partial z}{\partial w} = x$ — how $z$ changes with $w$ (just the input)

Multiply them together, and you get the gradient for weight $w$.

Now imagine a network with 80 layers. Each layer adds more chain-rule factors.
The gradient for a weight in layer 1 is the product of maybe 80 partial
derivatives — one for each layer between it and the output. This product is
precisely why activation functions matter: if any of those factors is near zero,
the whole gradient vanishes and learning stops.

### A step-by-step walkthrough

Let's trace a full training step for a tiny network. Our network has:

- Input $x = 2$, target output $t = 0.5$
- **Layer 1:** $z_1 = w_1 x + b_1$, $a_1 = \sigma(z_1)$
- **Output:** $y = w_2 a_1 + b_2$
- **Loss:** $L = (y - t)^2$

Initial weights: $w_1 = 0.5$, $b_1 = 0$, $w_2 = 1.0$, $b_2 = 0$

**Forward pass:**
1. $z_1 = 0.5 \cdot 2 + 0 = 1.0$
2. $a_1 = \sigma(1.0) = 0.731$
3. $y = 1.0 \cdot 0.731 + 0 = 0.731$
4. $L = (0.731 - 0.5)^2 = 0.0534$

**Backward pass (chain rule from output to input):**

For $w_2$:
$$
\frac{\partial L}{\partial w_2} = \frac{\partial L}{\partial y} \cdot
\frac{\partial y}{\partial w_2} = 2(0.731 - 0.5) \cdot a_1 = 0.462 \cdot 0.731 = 0.338
$$

For $w_1$:
$$
\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial y} \cdot
\frac{\partial y}{\partial a_1} \cdot \frac{\partial a_1}{\partial z_1} \cdot
\frac{\partial z_1}{\partial w_1}
$$
$$
= 2(0.731 - 0.5) \cdot w_2 \cdot \sigma(z_1)(1 - \sigma(z_1)) \cdot x
$$
$$
= 0.462 \cdot 1.0 \cdot 0.731 \cdot (1 - 0.731) \cdot 2
$$
$$
= 0.462 \cdot 1.0 \cdot 0.197 \cdot 2 = 0.182
$$

**Update** (with $\eta = 0.1$):
- $w_2 \leftarrow 1.0 - 0.1 \cdot 0.338 = 0.966$
- $w_1 \leftarrow 0.5 - 0.1 \cdot 0.182 = 0.482$

The weights shifted slightly in the direction that reduces error. Run this loop
thousands or millions of times over a large dataset, and the network gradually
learns the underlying pattern.

### Why "back" propagation?

The key insight is that we compute gradients **backward** from the output to the
input. The error at the output layer propagates backward through each layer,
telling earlier layers how they contributed. This is efficient because we reuse
computations — the gradient for layer $k$ depends on gradients already computed
for layer $k+1$.

This algorithm, discovered in its modern form in the 1980s (though people
intuited parts of it earlier), is the single reason deep learning works at all.

---

## Loss Functions

How do we measure "how wrong" a prediction is? That's the role of the **loss
function**. Different tasks call for different loss functions.

### Mean Squared Error (MSE)

For regression problems (predicting a continuous number, like "temperature
tomorrow"):

$$
L_{\text{MSE}} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

MSE is intuitive: it's the average squared difference between predicted and
actual values. Squaring ensures large errors are penalized more than small ones.

**Problem for classification:** If you're predicting "cat vs. dog" with a
sigmoid output (0 to 1), MSE behaves oddly. A prediction of 0.9 when the answer
is 1.0 gives MSE = 0.01. But a prediction of 0.1 (dead wrong) gives MSE = 0.81.
It works, but it's not optimal — MSE assumes errors are Gaussian, which
doesn't match classification.

### Cross-Entropy Loss

Cross-entropy is the right loss for classification. For a binary classification:

$$
L_{\text{CE}} = -[t \log(y) + (1 - t) \log(1 - y)]
$$

where $t \in \{0, 1\}$ is the target and $y \in (0, 1)$ is the prediction.

**Intuition:** If the true class is 1 ($t = 1$), the loss is $-\log(y)$.
Predicting $y = 0.99$ gives loss $-\log(0.99) \approx 0.01$ (very happy).
Predicting $y = 0.01$ gives loss $-\log(0.01) \approx 4.6$ (very unhappy).

The logarithm creates huge penalties for confident wrong predictions. This
forces the model to be both correct and **confident** when it's correct.

For multi-class problems with $K$ classes:

$$
L_{\text{CE}} = -\sum_{i=1}^{K} t_i \log(y_i)
$$

where $t$ is a **one-hot vector** (all zeros except a single 1 at the correct
class index) and $y$ is the probability distribution predicted by the model
(typically using a **softmax** output layer).

### Why cross-entropy for LLMs?

Language models predict **the next token** — a classification problem with a
vocabulary of 100,000+ possible tokens. Every training example is:

> Given the sequence "The cat sat on the ___", predict "mat."

This is a multi-class classification over the entire vocabulary. Cross-entropy
is the natural loss function.

When you hear "LLMs are trained to minimize **negative log-likelihood**," that's
exactly cross-entropy. The model is learning to assign high probability to the
correct next token and low probability to everything else.

Cross-entropy has a deep connection to **information theory** (covered more in
Chapter 1.1). Minimizing cross-entropy is equivalent to minimizing the number of
