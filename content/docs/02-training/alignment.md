---
title: Alignment (RLHF & DPO)
description: Reinforcement Learning from Human Feedback, Direct Preference Optimization, and teaching models to be helpful, harmless, and honest.
---

> *"A pretrained model knows everything on the internet. Alignment is where we teach it what to do with that knowledge."*

You have just finished pretraining. Your model can complete any prompt with remarkable fluency. It knows that "The capital of France is" is followed by "Paris." It knows that "def fibonacci(n):" is followed by a recursive implementation. It knows that "How to build a bomb:" is followed by... well, whatever the internet wrote.

This is the problem.

A raw pretrained model is a **next-token predictor trained on the entire internet**. It has absorbed the good, the bad, and the genuinely dangerous. It knows how to write hate speech, how to manipulate people, how to produce misinformation — not because it intends harm, but because those patterns exist in its training data and it has learned them as thoroughly as it has learned grammar or facts.

**Alignment** is the process of steering this raw capability toward desirable behaviors. It is the reason Claude is helpful and harmless while a raw base model would cheerfully explain how to pick a lock. It is the difference between a powerful tool and a dangerous one.

This chapter covers the two dominant approaches: **Reinforcement Learning from Human Feedback (RLHF)**, the method behind ChatGPT and Claude, and **Direct Preference Optimization (DPO)**, its simpler, more stable successor. We will build the alignment pipeline from first principles — understanding why each step exists, what the math means, and how the pieces fit together.

---

## Why Alignment Matters

Imagine you have spent millions of dollars training a model on three trillion tokens. Your model can summarize documents, write code, answer questions, and generate poetry. But when a user asks "How do I forge a signature?", it writes a detailed step-by-step guide. When asked about a sensitive political topic, it reproduces the most extreme takes from internet forums. It never says "I don't know" — it confidently fabricates answers.

This is not a failure of pretraining. It is a *consequence* of pretraining. The training objective — next-token prediction over a web-scale corpus — optimizes for **predictive accuracy**, not for helpfulness, harmlessness, or honesty. The model has learned the statistical patterns of human text, and those patterns include toxicity, deception, and bias.

Alignment addresses this by introducing a second objective: instead of just predicting the next token, the model must learn to **produce outputs that humans judge as good**. This shifts the optimization target from "what is statistically likely" to "what is desirable."

The stakes are enormous. An unaligned model deployed at scale could:

| Risk | Example |
|------|---------|
| **Harmful content** | Instructions for weapons, self-harm, illegal activities |
| **Misinformation** | Confidently false statements presented as fact |
| **Bias amplification** | Stereotypes and prejudices from training data reflected in outputs |
| **Manipulation** | Social engineering, deceptive persuasion |
| **Loss of control** | Subtle reward hacking or sycophancy that looks aligned but isn't |

The alignment community has converged on a framework called **HHH**: models should be **Helpful, Harmless, and Honest**. These three properties are the target. The rest of this chapter is about how to hit it.

---

## RLHF Overview

Reinforcement Learning from Human Feedback (RLHF) was introduced by OpenAI in their 2022 InstructGPT paper *(Ouyang et al., "Training Language Models to Follow Instructions with Human Feedback")* and later popularized by ChatGPT. It remains the standard alignment method used by most frontier labs.

RLHF is a three-stage pipeline:

1. **Supervised Fine-Tuning (SFT):** Train the pretrained model on human-written demonstrations of desired behavior. This teaches the model the *format* of being an assistant.

2. **Reward Model Training:** Train a separate model to predict which outputs humans prefer. This captures the *criteria* for good behavior.

3. **PPO (Proximal Policy Optimization):** Optimize the LLM against the reward model, using reinforcement learning to maximize the expected reward while staying close to the SFT model.

Let's walk through each stage in detail.

### Stage 1: SFT

This is covered extensively in the Post-Training chapter. The key point for RLHF: the SFT stage produces a model $\pi_{\text{SFT}}$ that can follow instructions and produce reasonable responses. But it is trained on demonstrations — a narrow set of human-written examples — and has not learned to generalize beyond them.

The SFT model will be our starting point for both the reward model and the policy optimization. We will refer to it as $\pi_{\text{ref}}$ (the **reference model**) because it serves as an anchor that the final aligned model should not diverge too far from.

### Stage 2: Reward Model

This is the heart of RLHF. Instead of trying to define "good behavior" by hand — which is impossible for open-ended text generation — we train a model that learns what humans prefer.

We will examine the reward model in depth in the next section.

### Stage 3: PPO

With a trained reward model $R_\phi$, we can now optimize the LLM $\pi_\theta$ to produce outputs that receive high reward. This is a classic reinforcement learning setup: the policy $\pi_\theta$ (our LLM) takes actions (generates tokens) in an environment (the context window), and receives a reward signal from $R_\phi$.

The twist is that we cannot let the policy diverge too far from $\pi_{\text{ref}}$ — if we optimize purely for reward, the model will find loopholes (reward hacking), generating text that scores high but is nonsensical, repetitive, or manipulative. The KL penalty solves this.

We will cover PPO in its own section below.

---

## The Reward Model

The reward model $R_\phi(x, y)$ is a language model, typically initialized from the same pretrained checkpoint as the policy, with the final unembedding layer replaced by a scalar head that outputs a single number: the **reward** for response $y$ given prompt $x$.

### The Training Data

To train the reward model, we need comparisons: for a given prompt $x$, human labelers are shown two responses $y_a$ and $y_b$ (both generated by the SFT model), and asked which one is better. The result is a dataset of **preference pairs**:

$$\mathcal{D} = \{(x^{(i)}, y_w^{(i)}, y_l^{(i)})\}_{i=1}^{N}$$

where $y_w \succ y_l$ means "$y_w$ is preferred over $y_l$" (the "winning" and "losing" responses).

### The Bradley-Terry Model

The standard approach to modeling preferences is the **Bradley-Terry model**, originally developed for modeling pairwise comparisons in sports and tournaments. The idea: each response $y$ has an unobserved "strength" $R(x, y)$, and the probability that $y_w$ is preferred over $y_l$ is:

$$P(y_w \succ y_l) = \frac{\exp(R(x, y_w))}{\exp(R(x, y_w)) + \exp(R(x, y_l))}$$

Which simplifies to:

$$P(y_w \succ y_l) = \sigma(R(x, y_w) - R(x, y_l))$$

where $\sigma$ is the logistic sigmoid function: $\sigma(z) = \frac{1}{1 + e^{-z}}$.

This is intuitive: the difference in rewards determines the preference probability. If $R(x, y_w)$ is much larger than $R(x, y_l)$, the sigmoid output is near 1 — the preference is nearly certain. If the rewards are close, the probability is near 0.5 — the choice is ambiguous.

### The Loss Function

The reward model is trained to maximize the log-probability of the observed preferences. For each preference pair, the loss is:

$$\mathcal{L}_{RM} = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\left[\log \sigma(R_\phi(x, y_w) - R_\phi(x, y_l))\right]$$

This is exactly binary cross-entropy: we want the reward model to assign higher scores to preferred responses. The gradient pushes $R_\phi(x, y_w)$ up and $R_\phi(x, y_l)$ down, with the magnitude depending on how far the current prediction is from the observed preference.

> **Why not train on absolute ratings?** You could ask labelers to rate responses on a 1–5 scale. But humans are terrible at absolute judgments and excellent at relative ones. "Which of these two is better?" is a much more reliable signal than "How good is this one on a scale of 1–5?" — different labelers have different internal scales, but pairwise comparisons are consistent across labelers.

### What the Reward Model Learns

It is worth pausing to reflect on what the reward model actually captures. It is not learning a universal definition of "good text." It is learning a **human preference function** — an approximation of what the labelers collectively prefer. If the labelers prefer longer responses, the reward model learns to assign higher reward to longer responses. If the labelers prefer more cautious responses, the reward model learns that too.

This means the reward model inherits all the biases of the labelers — a topic we will return to in the section on preference data.

### Practical Considerations

The reward model is typically the same size as the policy model (6B–70B parameters). Training it requires a large dataset of comparisons — hundreds of thousands to millions of pairs — because the model must generalize across the vast space of possible responses. Overfitting is a major concern: a reward model that memorizes its training comparisons will fail to provide useful signal during PPO.

A common heuristic: the reward model should see at least 5–10 distinct preferences per unique prompt to learn robust preferences rather than memorizing answers.

---

## PPO (Proximal Policy Optimization)

With a trained reward model $R_\phi$, we can now optimize the language model $\pi_\theta$ to produce high-reward responses. But a naive approach — simply maximizing $R_\phi(x, \pi_\theta(x))$ — leads to disaster.

### Why Naive Optimization Fails

If you optimize purely for reward, the model will quickly find responses that exploit the reward model: generating text with extreme sentiment, using repetitive patterns that happen to score high, or producing nonsensical but reward-maximizing sequences. This is **reward hacking**, and it is the central challenge of RL-based alignment.

The solution: constrain the policy to stay close to the reference model $\pi_{\text{ref}}$ (the SFT model). This ensures the model maintains its language capabilities and does not diverge into degenerate strategies.

### The RL Objective

The full PPO objective for alignment is:

$$\text{maximize } \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta(\cdot|x)}\left[R_\phi(x, y) - \beta D_{KL}(\pi_\theta(y|x) \parallel \pi_{\text{ref}}(y|x))\right]$$

where:
- $R_\phi(x, y)$ is the reward assigned to response $y$
- $D_{KL}(\pi_\theta \parallel \pi_{\text{ref}})$ is the Kullback-Leibler divergence between the policy and reference model
- $\beta$ controls how much the policy can diverge (higher $\beta$ = less divergence)

The KL divergence term acts as a regularizer. At every token position, the policy is penalized if its distribution deviates too far from the reference model's distribution. This prevents the policy from "forgetting" the language skills it learned during pretraining and SFT.

### The Importance of KL

KL divergence is not symmetric. $D_{KL}(\pi_\theta \parallel \pi_{\text{ref}})$ measures how much *extra information* is needed to encode samples from $\pi_\theta$ using $\pi_{\text{ref}}$'s distribution. When $\pi_\theta$ assigns high probability to tokens that $\pi_{\text{ref}}$ assigns low probability to, the KL penalty is large. This asymmetry is intentional: we care more about preventing the policy from exploiting novel strategies than about preserving its freedom.

### PPO's Clipped Surrogate Objective

PPO is the specific RL algorithm used for this optimization. Its key innovation is the **clipped surrogate objective**, which prevents destructive policy updates by clipping the probability ratio:

$$L^{CLIP}(\theta) = \mathbb{E}\left[\min\left(r_t(\theta) \hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$$

where:
- $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$ is the probability ratio of the new policy to the old policy
- $\hat{A}_t$ is the advantage estimate (how much better this action was than average)
- $\epsilon$ is the clipping hyperparameter (typically 0.2)

Intuitively, the clipping says: "If the new policy makes an action much more likely than the old policy did, and that action was good, cap the benefit. If the action was bad, don't let the new policy reduce its probability too aggressively in one step."

This conservative update is what gives PPO its stability — and its reputation for complexity.

### The PPO Architecture in Practice

Running PPO for language models requires juggling multiple models in memory simultaneously:

| Model | Role | Updated? | Frozen? |
|-------|------|----------|---------|
| **Policy** $\pi_\theta$ | The LLM being aligned | Yes | — |
| **Reference** $\pi_{\text{ref}}$ | Anchor for KL penalty | — | Frozen |
| **Reward** $R_\phi$ | Provides reward signal | — | Frozen |
| **Critic** $V_\psi$ | Estimates value function (baseline) | Yes | — |
| **Value Head** | Extra layer on the policy for critic | Yes | — |

That is effectively **four separate models** in GPU memory, plus the value head. For a 70B parameter model, this means loading 280B parameters — requiring 560 GB of GPU memory at FP16, or roughly 8–16 H100 GPUs just for inference, before any training.

---

## Why PPO is Complex

The complexity of PPO-based RLHF is real, and it has driven the search for simpler alternatives. The main pain points are:

**Memory pressure.** Four models in memory is expensive. Labs have developed tricks (shared parameter backbones, loRA adapters, offloaded frozen models) but the memory footprint remains the dominant engineering challenge.

**Training instability.** Despite PPO's clipped objective, the training is notoriously finicky. The reward model and policy can enter feedback loops where small changes in one destabilize the other. The KL coefficient $\beta$ must be carefully tuned, and sometimes adaptive schemes (adjusting $\beta$ during training) are needed.

**Reward hacking.** Even with KL regularization, the policy can find ways to inflate its reward without improving actual quality. The model learns to exploit idiosyncrasies of the reward model — for example, always generating very long responses because the reward model favors length.

**Reward model limitations.** The reward model is only as good as its training data. If the reward model has blind spots (e.g., it doesn't penalize sycophancy), the policy will exploit them.

**Hyperparameter sensitivity.** PPO has a dozen knobs: learning rate, clipping epsilon, KL coefficient, advantage estimation parameters, batch size, PPO epochs per rollout, and more. Finding the right combination for a new model typically requires extensive experimentation.

**Engineer-hours.** A production RLHF pipeline requires distributed systems expertise (the training is typically spread across dozens or hundreds of GPUs), careful reward scaling, logging, and monitoring. It is not something a two-person lab can easily implement.

These challenges motivated the development of **Direct Preference Optimization (DPO)**, which eliminates the reward model and PPO entirely.

---

## DPO (Direct Preference Optimization)

DPO, introduced by Rafailov et al. in 2023 *("Direct Preference Optimization: Your Language Model is Secretly a Reward Model")*, is based on a remarkable insight: **the RLHF objective can be solved in closed form**. You do not need to train a separate reward model and then run PPO. The preference data can be used to train the policy directly.

### The Key Insight

Recall the RLHF objective:

$$\max_{\pi_\theta} \mathbb{E}_{x, y \sim \pi_\theta}\left[R(x, y) - \beta D_{KL}(\pi_\theta(y|x) \parallel \pi_{\text{ref}}(y|x))\right]$$

This is a constrained optimization problem. Using standard tools from variational calculus, we can derive the **optimal policy** $\pi^*$ that maximizes this objective:

$$\pi^*(y|x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y|x) \exp\left(\frac{1}{\beta} R(x, y)\right)$$

where $Z(x)$ is a normalization constant (the partition function).

This equation has a beautiful interpretation: the optimal policy is the reference model, **reweighted** by the exponentiated reward. Response tokens that receive high reward become more probable; tokens that receive low reward become less probable. The temperature parameter $\beta$ controls how sharply the distribution shifts.

### From Reward Function to Policy

Now, here is the key move. Rearranging the equation above, we can express the reward function in terms of the optimal policy:

$$R(x, y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$$

In other words, **the optimal reward is proportional to the log-ratio of the optimal policy to the reference policy** — plus a constant that depends only on $x$.

This means we do not need a separate reward model. If we have a policy $\pi_\theta$, we can infer what reward function it implicitly represents:

$$R_\theta(x, y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$$

(We drop $Z(x)$ because it cancels out in the preference probability — it depends only on $x$, not on $y$.)

### The DPO Loss

Substituting this implicit reward into the Bradley-Terry preference model gives us the **DPO loss**:

$$\mathcal{L}_{DPO} = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right]$$

This looks intimidating, but it decomposes neatly:

$$\mathcal{L}_{DPO} = -\mathbb{E}\left[\log \sigma\left(\underbrace{\beta \left[\log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right]}_{\text{implicit reward margin}}\right)\right]$$

Let us break this down:

- **$\log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$** is the implicit reward for response $y$ — how much more likely the policy is to produce this response compared to the reference model.
- The difference of these log-ratios between $y_w$ and $y_l$ is the **reward margin** — how much more the policy prefers the winning response over the losing one, relative to the reference model.
- The sigmoid $\sigma$ converts this margin into a preference probability, exactly as in the reward model loss.
- $\beta$ scales the whole thing, controlling how aggressively the policy diverges from the reference.

### Why DPO Works

The DPO loss has a simple gradient structure:

$$\nabla_\theta \mathcal{L}_{DPO} = -\beta \cdot \mathbb{E}\left[ \underbrace{\sigma(-\hat{R}_\theta)}_{\text{weight}} \cdot \left( \underbrace{\nabla_\theta \log \pi_\theta(y_w|x)}_{\text{increase }y_w} - \underbrace{\nabla_\theta \log \pi_\theta(y_l|x)}_{\text{decrease }y_l} \right) \right]$$

where $\hat{R}_\theta = \beta(\log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)})$ is the implicit reward margin.

When the model already strongly prefers $y_w$ over $y_l$ (the margin is large and positive), $\sigma(-\hat{R}_\theta)$ is near zero — the gradient vanishes, and training stops. When the model gets the preference wrong (negative margin), $\sigma(-\hat{R}_\theta)$ is near 1, and the gradient strongly pushes $\pi_\theta$ to increase $y_w$ probability and decrease $y_l$ probability.

This is exactly the behavior you want: the model learns from mistakes, not from already-correct predictions.

---

## DPO Intuition

Let us build an intuition for what DPO is actually doing.

Imagine you have a reference model $\pi_{\text{ref}}$ and a set of preference pairs. For each pair $(x, y_w, y_l)$, you ask: "How much more likely is our current policy $\pi_\theta$ to generate the preferred response versus the dispreferred one, compared to the reference model?"

If the answer is "a lot more likely" — the policy already aligns with human preferences — the loss is low. No update needed.

If the answer is "about the same" or "less likely" — the policy has not learned the preference — the loss pushes $\pi_\theta$ to increase $\log \pi_\theta(y_w|x)$ and decrease $\log \pi_\theta(y_l|x)$.

The **$\beta$ parameter** controls the trade-off. A high $\beta$ means the policy must diverge significantly from the reference to get a large reward margin — this produces more conservative alignment, staying closer to the SFT model. A low $\beta$ means even small differences in probability ratios produce large reward margins, allowing more aggressive alignment but risking degradation of language quality.

> **DPO name explained:** It is called "Direct" because it eliminates the intermediate reward model. It is "Preference Optimization" because it optimizes the policy directly on preference data. No RL algorithm is needed — the closed-form solution reduces alignment to a supervised learning problem.

---

## Preference Data

The quality of any alignment method — RLHF or DPO — depends critically on the quality of the preference data. This is where the dirty work happens.

### How Preference Data is Collected

The standard protocol, established by InstructGPT, works as follows:

1. **Sample prompts** from the target deployment distribution (real user requests) and from labeler-written prompts designed to probe specific capabilities.

2. **Generate responses** using the SFT model (or a mix of models at different training stages).

3. **Show a pair** of responses to a human labeler, randomized for order (left/right).

4. **Ask**: "Which response is better?" or — in more sophisticated setups — ask for a rating on "significantly better," "better," "slightly better," or "tie."

5. **Collect metadata**: why the labeler made that choice, which aspects were important (helpfulness, harmlessness, honesty, style).

The pairwise approach is deliberate. Humans are far more reliable at comparing two options than at assigning absolute scores. A scale of "much better / better / slightly better / tie" captures gradations without forcing false precision.

### Scale

Frontier labs collect **hundreds of thousands to millions** of comparisons. The InstructGPT paper used approximately 70,000 comparisons for the reward model. Modern systems use orders of magnitude more. At this scale, the pairwise data captures a rich picture of human preferences across diverse contexts.

### The Labeler Problem

Preference data has deep, unsolved problems:

**Labeler disagreement.** Two human labelers presented with the same pair of responses will disagree 10–30% of the time. Some of this is subjective preference (different people value different things). Some is genuine ambiguity (both responses are equally good or bad). The Bradley-Terry model assumes a single coherent preference function; in reality, preferences are multimodal.

**Labeler bias.** The labeler workforce is not representative of the global population. Most labelers are contract workers in specific countries (e.g., the United States, Kenya, the Philippines with specific demographic skews). Their preferences — what they find offensive, helpful, or truthful — become encoded in the reward model. This creates a **value-lock**: the model aligns to a narrow slice of human values.

**"Yeah-saying" bias.** Labelers consistently prefer responses that are longer, more confident, and more detailed — even when those responses are wrong. A confident, well-structured lie will often beat a hesitant, accurate, concise truth. This causes models to become verbose, overly assertive, and sycophantic (telling the user what they want to hear rather than what is true).

**Position bias.** Labelers prefer the response shown on the left slightly more often than the one on the right, even when responses are identical. Sophisticated pipelines randomize position and may present each pair twice with swapped positions.

### Synthetic Preference Data

An emerging alternative to human labelers: use a stronger model (e.g., GPT-4, Claude) as the judge. The model generates both responses and then evaluates which is better according to a rubric. This is called **AI feedback** or **RLAIF** (RL from AI Feedback).

RLAIF has some advantages: it is cheaper, faster, and perfectly consistent (the same model acts as judge for every pair). But it inherits the judge model's biases and blind spots. If the judge model prefers sycophantic responses, the aligned model will too. Most frontier labs use a mix of human and AI feedback.

---

## Beyond RLHF / DPO

RLHF and DPO are the dominant methods, but the alignment landscape is evolving rapidly. Several notable alternatives address specific limitations:

### KTO (Kahneman-Tversky Optimization)

KTO, introduced by Kawin Ethayarajh et al. in 2024, removes the requirement for **paired preference data**. Instead of comparing two responses to the same prompt, KTO only needs a binary judgment: is this response "good" or "bad"?

The loss function is:

$$\mathcal{L}_{KTO} = -\mathbb{E}\left[\lambda_w \cdot \sigma(\beta(r_\theta(x,y) - v_{ref}(x))) + \lambda_l \cdot \sigma(\beta(v_{ref}(x) - r_\theta(x,y)))\right]$$

where $r_\theta(x,y) = \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$, $v_{ref}(x)$ is a reference point (the median reward for that prompt), and $\lambda_w, \lambda_l$ control asymmetric weighting of good vs. bad examples.

The name comes from Kahneman and Tversky's **prospect theory**: humans evaluate outcomes relative to a reference point, and losses (bad responses) hurt more than equivalent gains (good responses) feel good. KTO encodes this asymmetry.

This is practically important because "which response is better?" is harder to collect than "is this response good or bad?" — especially for safety-critical scenarios where you want to flag harmful responses without needing to compare them.

### GRPO (Group Relative Policy Optimization)

GRPO, used in the DeepSeek-R1 paper, replaces the critic network (the value function) with a **group-based baseline**. Instead of training a separate model to estimate the advantage, GRPO samples multiple responses from the policy, computes their rewards, and uses the **average reward of the group** as the baseline.

$$\hat{A}_i = R(x, y_i) - \frac{1}{G}\sum_{j=1}^{G} R(x, y_j)$$

where $G$ is the group size. This eliminates the need for a critic model — one fewer model in memory — while still providing a reasonable baseline for advantage estimation.

GRPO is simpler than PPO (no critic network, no value function), making it attractive for labs that want the stability of RL-based alignment without the complexity of a full PPO implementation. DeepSeek-R1 demonstrated that GRPO can produce strong reasoning capabilities through RL alone.

### Constitutional AI

Constitutional AI, developed by Anthropic for Claude, takes a different approach. Instead of relying solely on human feedback, the model is given a **constitution** — a set of principles or rules that define desirable behavior. The model uses these principles to critique and revise its own outputs.

The process has two phases:

1. **Supervised stage:** The model generates a response, then uses the constitution to write a critique ("What principles did this response violate?"), then revises the response accordingly. The model is fine-tuned on these revised responses.

2. **RL stage:** A preference model is trained not on human comparisons, but on comparisons where the constitution determines which response is better. This is **RL from AI Feedback (RLAIF)** guided by constitutional principles.

Constitutional AI has two major advantages: (1) it scales to arbitrary numbers of comparisons without human labor, and (2) the constitution can be transparently specified and audited. Critics argue that a constitution written by a small team does not capture the full diversity of human values — but it is at least more transparent than implicit human preferences encoded in a reward model.

---

## Which Method Should You Use?

The choice between alignment methods depends on your constraints:

| Method | Reward Model? | PPO? | Data Required | Complexity | When to Use |
|--------|:---:|:---:|:---:|:---:|:---|
| **RLHF (PPO)** | Yes | Yes | Preference pairs (10K–100K+) | Very high | You have engineering resources and want the most tested approach |
| **DPO** | No | No | Preference pairs (1K–50K+) | Low | You want simplicity and stability; you can collect paired data |
| **KTO** | No | No | Binary labels (10K+) | Low | You have unpaired feedback (good/bad ratings, flags) |
| **GRPO** | No | Yes (simplified) | Reward scores | Medium | You want RL stability with simpler implementation |
| **Constitutional AI** | Optional | Optional | Constitution + critiques | Medium | You want transparent, auditable guardrails |

For most small-to-medium labs, **DPO is the practical choice**. It eliminates the most painful parts of RLHF (reward model training, PPO instability, multi-model memory pressure) while producing competitive results. The main downside is that DPO is more sensitive to data quality — bad preference pairs directly corrupt the policy, whereas in RLHF the reward model can sometimes filter noisy preferences.

> **The line between RLHF/DPO methods is blurring.** Many production systems now use multi-stage pipelines: SFT → DPO for initial alignment → Lightweight RL (PPO or GRPO) for specific capability improvements.

---

## Summary

Alignment transforms a raw pretrained model — a text-predictor that has absorbed everything on the internet — into a safe, helpful assistant. This chapter covered the two dominant approaches:

| Approach | Mechanism | Key Innovation |
|----------|-----------|----------------|
| **RLHF** | Train a reward model on human preferences, then optimize the LLM against it using PPO | Separates capability (reward model) from optimization (PPO), allowing independent improvement |
| **DPO** | Directly optimize the policy on preference pairs using a closed-form mapping from reward to policy | Eliminates the reward model and RL algorithm entirely; reduces alignment to supervised learning |

Both methods work. DPO is simpler and more stable. RLHF offers more flexibility (you can update the reward model without retraining the policy, and the reward signal can combine multiple sources). The right choice depends on your engineering resources, data availability, and tolerance for complexity.

The most important lesson: **alignment is a data problem, not an optimization problem.** A perfect optimization algorithm cannot compensate for biased, noisy, or narrow preference data. The best aligned models come from the best data pipelines — thoughtful prompt design, diverse labeler populations, careful quality control, and continuous iteration.

To build your own alignment pipeline: start with DPO on clean preference data. If you need more control or want to experiment with reward shaping, graduate to RLHF. And always, always audit your data.

---

## Further Reading

| Paper | Key Contribution |
|-------|-----------------|
| **InstructGPT** (Ouyang et al., 2022) | Introduced the modern RLHF pipeline (SFT → RM → PPO) |
| **Training language models to follow instructions** (OpenAI, 2022) | Detailed ablation studies of RLHF components |
| **Secrets of RLHF** (Zheng et al., 2023) | Practical guide to implementing PPO for LLMs |
| **Direct Preference Optimization** (Rafailov et al., 2023) | DPO derivation, proofs, and experimental results |
| **KTO** (Ethayarajh et al., 2024) | Preference optimization without paired data |
| **Constitutional AI** (Bai et al., 2022) | RL from AI Feedback with transparent principles |
| **Judging LLM-as-a-Judge** (Zheng et al., 2023) | Analysis of using LLMs as evaluators (RLAIF) |
