---
title: Sequence Models
description: RNNs, LSTMs, GRUs — modeling sequential data before Transformers.
---

# Sequence Models

Before the Transformer took over the world of language modeling, a different family of architectures dominated: **sequence models**. This chapter builds an understanding of recurrent neural networks, long short-term memory networks, and gated recurrent units — the ideas that powered machine translation, speech recognition, and text generation for over a decade.

## Why Sequences Matter

Language is sequential. When you read a sentence, you don't process every word in isolation — you build up context as you go. Consider these two sentences:

> I **banked** the plane hard to the left and felt my stomach drop.

> I went to the **bank** to deposit my paycheck.

The word "banked" has a completely different meaning in each sentence, and the only way to know which one is correct is to consider the words that came before and after. In the first sentence, "plane" and "left" and "stomach drop" point toward the aeronautical meaning (to tilt an aircraft). In the second, "deposit" and "paycheck" point toward the financial institution.

This is the **sequential nature of language**: the meaning of a word depends on its context — the surrounding words and their order. A model that processes each word independently, without memory of what came before, will always be fundamentally limited in its understanding of language.

More formally, language is a sequence of tokens $(x_1, x_2, \dots, x_T)$, and we want our model to capture the joint probability:

$$P(x_1, x_2, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, x_2, \dots, x_{t-1})$$

This says: the probability of the whole sequence is the product of the probability of each token given all the tokens that came before it. A model that can capture this conditional structure has **memorized** the sequential dependencies in language.

### Beyond Language

Sequential data is everywhere, not just in text:

- **Time series** — stock prices, weather measurements, sensor readings
- **Audio** — speech is a sequence of sound samples
- **Video** — a sequence of frames
- **DNA** — genomes are sequences of nucleotides
- **Music** — notes and chords unfold over time

Any problem where the order of inputs matters is a sequence modeling problem. And for a long time, recurrent neural networks were the go-to architecture for solving them.

## Recurrent Neural Networks

A Recurrent Neural Network (RNN) is a neural network designed to process sequences by maintaining a **hidden state** — a vector that gets updated at every timestep and carries information forward through the sequence.

### The Core Idea

In a standard feedforward neural network, every input is processed independently. The network has no memory. An RNN changes this by introducing a **recurrent connection**: at each timestep $t$, the network takes the current input $x_t$ and the previous hidden state $h_{t-1}$, and produces a new hidden state $h_t$.

Think of the hidden state as a **running summary** of everything the network has seen so far. When you read a sentence word by word, your mental representation of the sentence evolves — each new word updates your understanding of the whole. The hidden state does the same thing.

Mathematically, an RNN computes:

$$h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h)$$

$$y_t = W_{hy} h_t + b_y$$

Where:

- $h_t$ is the hidden state at timestep $t$
- $x_t$ is the input at timestep $t$ (e.g., a word embedding)
- $y_t$ is the output at timestep $t$ (e.g., a prediction of the next word)
- $W_{hh}$ is the **recurrent weight matrix** — how the previous hidden state influences the next one
- $W_{xh}$ is the **input weight matrix** — how the current input influences the hidden state
- $W_{hy}$ is the **output weight matrix** — how the hidden state produces the output
- $b_h$ and $b_y$ are bias terms
- $\tanh$ is the hyperbolic tangent activation function, which squashes values to $(-1, 1)$

The key parameter to notice is $W_{hh}$: this is the same matrix applied at every timestep. The RNN doesn't learn a separate transformation for position 1, position 2, position 3, and so on. It learns a single **recurrent transformation** that is applied again and again as the sequence unfolds. This is parameter sharing at its finest — the same function operates at every timestep, which means the network can handle sequences of any length without needing more parameters.

### Unrolling in Time

To understand how an RNN processes a sequence, it helps to "unroll" it in time. Imagine we have a sentence of 4 words: "The cat sat down."

At timestep $t=1$, the RNN sees "The" and initial hidden state $h_0$ (usually a vector of zeros). It computes $h_1 = \tanh(W_{hh} h_0 + W_{xh} x_{\text{The}} + b_h)$, producing a hidden state that encodes "I've seen 'The'."

At timestep $t=2$, the RNN sees "cat" and the previous hidden state $h_1$. It computes $h_2 = \tanh(W_{hh} h_1 + W_{xh} x_{\text{cat}} + b_h)$. This new hidden state $h_2$ encodes "I've seen 'The cat,'" because $h_1$ already carried the information about "The," and now $h_2$ updates it with "cat."

At timestep $t=3$, the RNN sees "sat" and $h_2$, producing $h_3$ that encodes "I've seen 'The cat sat.'"

At timestep $t=4$, the RNN sees "down" and $h_3$, producing $h_4$ that encodes the entire sentence.

The hidden state at each step is a **lossy compression** of the entire sequence so far. It cannot retain every detail — it's a fixed-size vector — so it must learn to prioritize the most relevant information for the task at hand.

### Predicting the Next Character

One of the simplest and most illustrative applications of an RNN is **character-level language modeling**: given a sequence of characters, predict the next character.

Suppose we feed the RNN the characters "h", "e", "l", "l" one by one. At each step, the RNN outputs a probability distribution over all possible next characters:

- After "h": the RNN should assign high probability to vowels like "e", "a", "i", "o", "u"
- After "he": the RNN should assign high probability to "l", "r", "a" (common continuations)
- After "hel": the RNN should assign high probability to "l" (to complete "hell")
- After "hell": the RNN should assign high probability to "o" (to complete "hello")

The output $y_t$ is computed from the hidden state $h_t$, and the loss is typically cross-entropy between the predicted distribution and the actual next character. The gradients from this loss flow back through time, updating the weight matrices so the RNN gets better at predicting.

After training on enough text, character-level RNNs can generate remarkably coherent sequences — they learn spelling, common patterns like "the" and "ing," and even basic grammatical structure. But they have a fundamental limitation, which we'll explore next.

## The Vanishing/Exploding Gradient Problem

The RNN's ability to carry information across many timesteps is its whole raison d'être. But in practice, standard RNNs are terrible at learning long-range dependencies. The reason is the **vanishing gradient problem**.

### Backpropagation Through Time (BPTT)

To train an RNN, we use an algorithm called Backpropagation Through Time (BPTT). The idea is straightforward: unroll the RNN in time to create a very deep feedforward network (one layer per timestep), then apply standard backpropagation.

Consider the total loss $L = \sum_{t=1}^T L_t$, where $L_t$ is the loss at timestep $t$ (e.g., how wrong the next-character prediction was). To update the weight matrix $W$ (which could be $W_{hh}$, $W_{xh}$, or $W_{hy}$), we need the gradient $\frac{\partial L}{\partial W}$.

The gradient of the loss at timestep $t$ with respect to $W$ involves a chain of derivatives that spans all the way back to the beginning of the sequence. Using the chain rule, the gradient decomposes as:

$$\frac{\partial L_t}{\partial W} = \sum_{k=1}^t \frac{\partial L_t}{\partial y_t} \frac{\partial y_t}{\partial h_t} \left( \prod_{j=k+1}^t \frac{\partial h_j}{\partial h_{j-1}} \right) \frac{\partial h_k}{\partial W}$$

Each term $\frac{\partial h_j}{\partial h_{j-1}}$ is a Jacobian matrix — the derivative of the hidden state at step $j$ with respect to the hidden state at step $j-1$. For the standard RNN with $h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h)$, this Jacobian is:

$$\frac{\partial h_j}{\partial h_{j-1}} = \text{diag}\left(\tanh'(W_{hh} h_{j-1} + W_{xh} x_j + b_h)\right) \cdot W_{hh}$$

Where $\tanh'$ is the derivative of tanh, which is $\tanh'(z) = 1 - \tanh^2(z)$. The derivative of tanh is bounded between 0 and 1, and it's close to 0 for large positive or negative inputs.

Now look at the product inside the gradient expression: $\prod_{j=k+1}^t \frac{\partial h_j}{\partial h_{j-1}}$. This is a chain of Jacobian matrices multiplied together. Each Jacobian has two factors:

1. $\tanh'$, which is at most 1 and usually much smaller
2. $W_{hh}$, whose spectral norm (roughly, the magnitude of its largest eigenvalue) determines whether values grow or shrink

### The Two Failure Modes

**Vanishing gradient.** If the eigenvalues of $W_{hh}$ are less than 1, and the $\tanh'$ derivatives are small, then each Jacobian shrinks the gradient. After 10, 20, or 100 timesteps, the product of these shrinking matrices causes the gradient to **vanish** — it becomes exponentially close to zero. When the gradient vanishes, the weight updates become negligible, and the network stops learning. The RNN becomes unable to learn dependencies that span more than a handful of timesteps.

This is why a standard RNN can learn that "o" follows "hell" (a 4-character dependency) but struggles to learn that "France" at position 50 in a sentence needs the verb to be conjugated consistently with the subject at position 5. The gradient signal from the loss at position 50 simply cannot propagate back 45 steps without decaying to nothing.

**Exploding gradient.** If the eigenvalues of $W_{hh}$ are greater than 1, each Jacobian can **amplify** the gradient. The product of many such matrices causes the gradient to grow exponentially, leading to numerical overflow — NaN values in the weights, making the model useless. This is actually easier to fix than vanishing gradients: gradient clipping (scaling down gradients that exceed a threshold) usually handles it.

### Why This Is Fundamental

The vanishing gradient problem is not a bug or a training issue that can be tuned away. It is a direct consequence of the RNN's architecture. The same weight matrix $W_{hh}$ is applied at every timestep, and the gradient must pass through this matrix repeatedly. Because derivatives must be multiplied through time, and because the $\tanh$ nonlinearity squeezes values into a bounded range, the gradient either decays or explodes as the time horizon grows.

This was the central problem that sequence model researchers grappled with in the 1990s and early 2000s. The solution — at least, the partial solution that enabled much of the progress in the 2010s — was the Long Short-Term Memory network.

## LSTMs — Long Short-Term Memory

The Long Short-Term Memory network (LSTM), introduced by Hochreiter and Schmidhuber in 1997, was designed specifically to solve the vanishing gradient problem. It does this by introducing a **separate cell state** that acts as a memory highway — information can flow along this highway with minimal transformation, making it much easier for gradients to propagate backward through time.

### The Cell State as a Conveyor Belt

Think of the cell state $C_t$ as a **conveyor belt** that runs through the entire sequence. At each timestep, the LSTM can:

- **Add** new information to the belt (write)
- **Remove** old information from the belt (erase)
- **Read** information from the belt (read)

Unlike the hidden state in a standard RNN, which is completely overwritten at each timestep ($h_t = \tanh(\dots)$), the cell state is modified by **additive** operations. New information is added, old information is forgotten, but the core signal doesn't have to go through a squashing nonlinearity every step. This makes it much easier for gradients to flow backward through the cell state without vanishing.

### The Gates

The LSTM controls the cell state using three **gates**: the forget gate, the input gate, and the output gate. Each gate is a sigmoid neural network layer that outputs values between 0 and 1. A value of 0 means "let nothing through," and a value of 1 means "let everything through."

**The forget gate** decides what information to discard from the cell state. It looks at the previous hidden state $h_{t-1}$ and the current input $x_t$, and outputs a number between 0 and 1 for each element of the cell state:

$$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$$

The output $f_t$ is a vector of the same dimension as $C_{t-1}$, where each entry is between 0 and 1. When $f_t[i] \approx 0$, the LSTM has decided to forget the $i$-th element of the cell state. When $f_t[i] \approx 1$, it retains that information.

Intuitively, the forget gate learns what's no longer relevant. In a language model processing the sentence "She was born in Paris and she grew up speaking __", when the model encounters "speaking," the forget gate might decide to retain information about the person (she) but partially forget the location (Paris) because the next word is likely a language name, not a city.

**The input gate** decides what new information to store in the cell state:

$$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_f)$$

The input gate controls how much of the candidate cell update gets written. Meanwhile, a $\tanh$ layer creates the candidate values:

$$\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C)$$

This candidate vector $\tilde{C}_t$ contains the new information that *could* be added to the cell state. The input gate $i_t$ decides which parts of this candidate are actually worth storing.

**The cell update** combines forgetting and adding:

$$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$$

Here $\odot$ denotes element-wise multiplication. The new cell state $C_t$ is the old cell state $C_{t-1}$, scaled by the forget gate $f_t$, plus the new candidate information $\tilde{C}_t$, scaled by the input gate $i_t$.

This is the key equation that makes LSTMs work. Notice that the cell state update is **linear** — there's no nonlinearity squeezing the values. The cell state $C_{t-1}$ passes through unchanged except for the element-wise multiplication by $f_t$. The gradient of this operation with respect to $C_{t-1}$ is simply the diagonal matrix $\text{diag}(f_t)$, whose entries are between 0 and 1. The gradient doesn't get multiplied by a full weight matrix with potentially large eigenvalues; it just gets scaled by the forget gate activations. And the forget gate can learn to be close to 1 for long-range dependencies, allowing gradients to flow backward through many timesteps without vanishing.

**The output gate** controls what information from the cell state is exposed as the hidden state:

$$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)$$

$$h_t = o_t \odot \tanh(C_t)$$

The hidden state $h_t$ is the cell state $C_t$ squashed through $\tanh$ (to bound its values) and then gated by $o_t$. This means the LSTM can choose to hide information in the cell state — keeping it for future use — without exposing it in the current hidden state. The hidden state is a filtered, task-relevant summary of what the model has seen.

### Putting It All Together

Let's trace through a concrete example. Suppose our LSTM is processing the sentence "I grew up in France, so I speak fluent __." The model should predict "French."

- When the LSTM encounters "France," the input gate writes information about the country (its name, its location, its language) into the cell state.
- As the LSTM processes "so," "I," "speak," "fluent," the forget gate decides to retain the language-related information from "France" while potentially forgetting less relevant details (like its location or capital).
- When the LSTM reaches the blank where "French" should be predicted, the cell state still contains the activated information about France's language. The output gate exposes the relevant part of the cell state to the hidden state, and the output layer predicts "French" with high probability.

A standard RNN, by contrast, would have to carry all this information in its hidden state through the intervening words. The hidden state is updated at every timestep with a $\tanh$ nonlinearity, which compresses and distorts the signal. By the time the RNN reaches the blank, the information about "France" might be attenuated almost to nothing.

### Why Gradients Flow So Much Better

The critical insight is the cell state's gradient. Using the cell update equation $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$, the gradient of the loss with respect to $C_{t-1}$ is:

$$\frac{\partial L}{\partial C_{t-1}} = \frac{\partial L}{\partial C_t} \cdot \frac{\partial C_t}{\partial C_{t-1}} = \frac{\partial L}{\partial C_t} \cdot \text{diag}(f_t)$$

This is **not a matrix multiplication** — it's an element-wise multiplication by the forget gate activations. There is no weight matrix whose repeated application causes exponential growth or decay. The forget gate $f_t$ can learn to be close to 1 for information that needs to be retained over many timesteps, allowing the gradient to flow backward essentially unchanged.

This is the architectural innovation that made LSTMs work. They didn't eliminate the vanishing gradient problem entirely, but they made it tractable. With careful initialization and training, LSTMs could learn dependencies spanning 100 or more timesteps — something standard RNNs simply could not do.

## GRUs — Gated Recurrent Units

The Gated Recurrent Unit (GRU), introduced by Cho et al. in 2014, is a simplification of the LSTM that achieves comparable performance with fewer parameters.

### The Simplification

The GRU merges the cell state and hidden state into a single state vector $h_t$, and combines the forget and input gates into a single **update gate**. This leaves the GRU with just two gates instead of three, requiring fewer parameters and less computation.

The GRU has two gates:

**The reset gate** $r_t$ controls how much of the previous hidden state to forget when computing the candidate new hidden state:

$$r_t = \sigma(W_r \cdot [h_{t-1}, x_t] + b_r)$$

When $r_t$ is close to 0, the GRU effectively ignores the past and starts fresh from the current input. When $r_t$ is close to 1, it retains the full previous hidden state.

**The update gate** $z_t$ controls how much of the previous hidden state to carry forward:

$$z_t = \sigma(W_z \cdot [h_{t-1}, x_t] + b_z)$$

This is analogous to combining the forget and input gates of the LSTM into a single gating mechanism. The update gate decides the trade-off between old information (how much to keep from $h_{t-1}$) and new information (how much to incorporate from the candidate).

The candidate hidden state is computed as:

$$\tilde{h}_t = \tanh(W \cdot [r_t \odot h_{t-1}, x_t] + b)$$

Notice how the reset gate $r_t$ modulates the contribution of $h_{t-1}$ to the candidate. This allows the GRU to selectively ignore parts of the past when forming the new candidate.

Finally, the hidden state is a **linear interpolation** between the old hidden state and the candidate:

$$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$

When $z_t$ is close to 0, the hidden state stays almost unchanged — the GRU holds onto its memory. When $z_t$ is close to 1, the hidden state is replaced by the new candidate.

### GRU vs. LSTM

The GRU has several advantages over the LSTM:

- **Fewer parameters**: Three weight matrices instead of four, making GRUs faster to train and less prone to overfitting on smaller datasets.
- **Simpler architecture**: Easier to reason about and debug.
- **Comparable performance**: On many sequence modeling tasks, GRUs match or approach LSTM performance.

However, LSTMs have an advantage on tasks that require very long-range memory. The LSTM's separate cell state, with its additive update, provides a cleaner gradient path than the GRU's interpolation-based update. In practice, the choice between LSTM and GRU is often task-dependent, and it's common to try both.

## Bidirectional RNNs

One limitation of the standard RNN (and LSTM/GRU) architecture is that it only processes the sequence in one direction: **forward**. At timestep $t$, the hidden state $h_t$ has information about inputs $x_1$ through $x_t$, but nothing about inputs $x_{t+1}$ through $x_T$.

For many tasks, this is fine. Language modeling is inherently causal (you can't peek at future words when predicting the next one). But for other tasks — like part-of-speech tagging, named entity recognition, or sentiment classification — the context on **both sides** of a word matters.

Consider the word "bank" in:

> The **bank** of the river was muddy.

> I deposited cash at the **bank**.

In the first sentence, "river" after "bank" disambiguates the meaning toward the riverbank sense. A unidirectional model that processes left-to-right would encounter "bank" before seeing "river," so it would have to guess the meaning without the right-side context.

A **bidirectional RNN** solves this by running two RNNs in parallel:

1. A **forward RNN** that reads the sequence left-to-right, producing hidden states $\overrightarrow{h}_1, \overrightarrow{h}_2, \dots, \overrightarrow{h}_T$.
2. A **backward RNN** that reads the sequence right-to-left, producing hidden states $\overleftarrow{h}_T, \overleftarrow{h}_{T-1}, \dots, \overleftarrow{h}_1$.

At each timestep $t$, the final representation is the **concatenation** of the forward and backward hidden states:

$$h_t = [\overrightarrow{h}_t; \overleftarrow{h}_t]$$

This concatenated representation contains information from both the past and the future of the sequence relative to position $t$. For the word "bank" in the river sentence, the forward representation captures "The bank of," and the backward representation captures "river" — together, they provide enough context to disambiguate.

Bidirectional LSTMs and GRUs were the state of the art for sequence labeling tasks for years, and they remain a useful tool even in the Transformer era for tasks where full-sequence context is available.

## Limitations

Despite their elegance and their success, sequence models have fundamental limitations that ultimately led to their replacement by the Transformer architecture.

### Sequential Computation

The most fundamental limitation is that RNNs are **inherently sequential**. To compute $h_5$, you must first compute $h_1$, then $h_2$, then $h_3$, then $h_4$, and finally $h_5$. There is no way to parallelize this across timesteps because each step depends on the previous one.

This means training RNNs on long sequences is slow. Even with modern GPUs, you are bottlenecked by the sequential computation. A Transformer, by contrast, processes all tokens in a sequence in parallel (the self-attention mechanism computes all pairwise interactions in a single matrix multiplication), making it dramatically faster to train on modern hardware.

### Still Limited Long-Range Memory

While LSTMs and GRUs are much better than vanilla RNNs at learning long-range dependencies, they still struggle with very long sequences (100+ tokens for tasks requiring precise memory). The gradient path through an LSTM's cell state is much cleaner than through a vanilla RNN, but it's not perfect — the forget gate can still cause gradients to decay when it's less than 1, and the input gate adds new information that can "crowd out" older information.

For many practical applications (machine translation with 30-token sentences, speech recognition with short utterances), this isn't a problem. But for tasks requiring reasoning over hundreds or thousands of tokens — like document summarization or multi-turn dialogue — RNNs fall short.

### The Fundamental Problem: Fixed-Size Context

An RNN compresses the entire sequence history into a fixed-size hidden state vector. No matter how long the sequence, the hidden state has the same number of parameters. This is a form of **information bottleneck**: you're trying to squeeze an arbitrarily long sequence into a fixed-size representation, which inevitably loses information.

The Transformer solves this by avoiding compression altogether: instead of maintaining a single fixed-size hidden state, it gives each token direct access to every other token through attention. No information needs to be squeezed through a bottleneck — the model can look back at any previous token directly.

### Why Transformers Replaced Them

The Transformer, introduced in the 2017 paper "Attention Is All You Need," addressed all three limitations:

1. **Parallelization**: Self-attention processes all tokens simultaneously, enabling massive parallelism during training.
2. **Long-range dependencies**: The attention mechanism provides a direct connection between any two positions in the sequence, regardless of distance. The gradient can flow directly from position $t$ to position $k$ without passing through intervening positions.
3. **No compression bottleneck**: Each token's representation can attend to all other tokens, so no information needs to be compressed into a single vector.

In essence, the Transformer treats the sequence as a **set of tokens with position information**, computing pairwise interactions between all of them. This is a fundamentally different approach from the RNN's sequential processing.

### The Legacy of Sequence Models

Sequence models are not obsolete. For certain tasks — especially those involving continuous data like audio or sensor readings, where the data is truly sequential and parallelism is less important — RNNs, LSTMs, and GRUs are still used. They are also more parameter-efficient than Transformers for some applications, and they have a natural inductive bias for sequential data that Transformers lack (the position encoding in Transformers is an add-on; for RNNs, position is built into the architecture).

Moreover, the ideas developed for sequence models — gating mechanisms, gradient flow analysis, bidirectional processing — directly influenced later architectures. The Transformer's residual connections and layer normalization carry echoes of the LSTM's cell state, and modern SSM-based architectures like Mamba correct the RNN's limitations while retaining its sequential efficiency.

Understanding sequence models is essential because they represent the pre-Transformer paradigm for language modeling. They make clear why the Transformer was such a breakthrough, and they provide the conceptual foundation for understanding modern alternatives.

## Summary

- **RNNs** process sequences by maintaining a hidden state that is updated at each timestep. They are conceptually elegant but suffer from the vanishing gradient problem, which prevents them from learning long-range dependencies.
- **Backpropagation Through Time (BPTT)** involves multiplying gradients across timesteps. When the Jacobian of the hidden state update has eigenvalues less than 1, the gradient vanishes; when greater than 1, it explodes.
- **LSTMs** solve the vanishing gradient problem with a cell state and three gates (forget, input, output). The cell state's additive update allows gradients to flow backward through many timesteps with minimal attenuation.
- **GRUs** simplify the LSTM by merging the cell state and hidden state and combining the forget and input gates into a single update gate. They achieve comparable performance with fewer parameters.
- **Bidirectional RNNs** process sequences in both directions, capturing context from both past and future tokens.
- **Transformers** replaced RNNs because they parallelize training, handle long-range dependencies more effectively, and avoid the fixed-size context bottleneck.
