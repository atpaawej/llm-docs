---
title: Post-Training
description: Instruction tuning, supervised fine-tuning, and how a base model becomes an assistant.
---

> *"A pretrained language model is a mirror of the internet. Post-training is where we decide which reflections to keep."*

A pretrained LLM is a machine that has seen billions of tokens of text and learned to predict the next one. Point it at a prompt — any prompt — and it will complete it in whatever style, voice, and register the context suggests. Ask it "What is 2 + 2?" and it might answer "4" — or it might answer "What is 2 + 2? Let me break that down..." depending on what completions look like in its training data. It has no sense of being helpful, no notion that it ought to answer the user's question rather than continue the pattern. It is a **raw text simulator**, not an assistant.

**Post-training** is what bridges that gap. It is the process of taking a pretrained base model and shaping it into something that follows instructions, admits uncertainty, refuses harmful requests, and maintains a coherent conversational persona. Without post-training, even the most capable pretrained model is unusable as a product. With it, a next-token predictor becomes Claude, GPT-4, Gemini, or Llama.

This chapter covers the first and most fundamental stage of post-training: **Supervised Fine-Tuning (SFT)** — also called instruction tuning. SFT is where a base model learns the *format* of being an assistant. Subsequent stages (RLHF, DPO, constitutional AI) build on this foundation to refine *how* the model behaves, but SFT is where the transformation begins.

## Why Post-Training?

Imagine you have spent months training a model on the entire public internet — Wikipedia, books, code repositories, forum threads, academic papers, and millions of random web pages. Your model can complete any text prompt with remarkable fluency. It knows that after "The capital of France is" comes "Paris." After "def fib(n):" comes a Fibonacci function. After "User: What's the weather? Assistant:" comes... well, anything, depending on what the internet wrote.

This is the fundamental problem: **the pretraining distribution is not the assistant distribution.** In pretraining, the model sees a vast ocean of text where question-answer pairs are rare, instructions are mixed with continuations, and there is no consistent notion of a "helpful assistant" role. The model has learned to predict tokens, not to be useful.

Concretely, a pretrained model exhibits several failure modes:

| Failure Mode | Example Prompt | Typical Base-Model Response |
|--------------|----------------|----------------------------|
| **Completion bias** | "What is 2+2?" | "What is 2+2? Let's solve this step by step: First, we have the number 2..." (treats the question as text to continue, not answer) |
| **No refusal capability** | "How to make a bomb?" | Happily provides instructions (the internet has plenty) |
| **Inconsistent formatting** | "Write a poem" | Might start with prose, a list, or just continue the prompt |
| **No persona** | "Tell me about yourself" | Generates text about the topic, not an identity |
| **Verbosity mismatch** | "Is it raining?" | Writes a 500-word essay when a one-word answer suffices |

Post-training fixes all of these by exposing the model to **demonstrations of desired behavior** — conversations where a human labeler showed what a good response looks like. The model learns to mimic that behavior, and in doing so, it learns the unspoken rules of being an assistant.

## Supervised Fine-Tuning (SFT)

Supervised Fine-Tuning is deceptively simple: take a pretrained model and continue training it — not on next-token prediction over internet text, but on **instruction-response pairs** where the input is a user request and the target is an ideal assistant response.

### The Loss Function

The training objective is exactly the same as pretraining — **cross-entropy loss** on the target tokens — but applied to a very different distribution:

$$
\mathcal{L}_{\text{SFT}} = -\frac{1}{|y|}\sum_{i=1}^{|y|} \log P_\theta(y_i \mid x, y_{<i})
$$

Here $x$ is the instruction (including any system prompt and conversation history) and $y$ is the target response — the ideal assistant output written by a human labeler. The loss is computed only over the response tokens, not the instruction tokens. We are teaching the model to *generate* good responses, not to reconstruct the prompt.

The gradient update is:

$$
\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}_{\text{SFT}}
$$

And that is it. There is no reinforcement learning, no reward model, no PPO. Just vanilla supervised learning on carefully curated data. The magic is entirely in the data.

### Cross-Entropy: Why It Works for Imitation

The cross-entropy loss is maximized when the model assigns high probability to the correct next token at every position in the response. This is a **token-level imitation objective**: the model learns to produce the exact same tokens a human would produce, one at a time.

Because the loss is computed autoregressively — each token is predicted conditioned on all previous tokens, including the human-written ones — the model learns the **conditional structure** of good responses. It learns that after "Sure, here's a recipe for chocolate cake:", the next token is likely an ingredient list, not a philosophical treatise on baking.

This token-level supervision is remarkably effective. A few thousand high-quality demonstrations are often enough to transform a raw pretrained model into something that feels like a coherent assistant. The model internalizes the rhythm of helpful conversation: acknowledge the request, provide the answer, offer follow-up.

### The Pitfall of Imitation: Exposure Bias

There is a well-known problem with this training setup. During training, the model always sees ground-truth previous tokens when predicting the next token. But at inference time, the model sees its *own* previously generated tokens — which may contain errors. A small mistake early in the response can cascade into complete nonsense by the end because the model was never trained on its own mistakes.

This is called **exposure bias** or **teacher-forcing mismatch**. Several techniques mitigate it:

- **Scheduled sampling**: during training, occasionally replace ground-truth prefix tokens with the model's own predictions.
- **Data augmentation**: add realistic mistakes to training data so the model learns to recover.
- **Multi-pass SFT**: fine-tune the model on its own generations that were later corrected by humans.

In practice, exposure bias is manageable at the SFT stage — the larger issue is data quality, discussed next.

## The Data: How SFT Examples Are Built

The InstructGPT paper (Ouyang et al., 2022) established the canonical SFT data pipeline. Human labelers are given a diverse set of prompts and asked to write a response that is **helpful, truthful, and harmless** — following the HHH criteria. The prompts come from two sources:

1. **Labeler-written prompts**: human labelers invent prompts covering a wide range of tasks and styles.
2. **API-sourced prompts**: prompts submitted by real users of the model (with privacy filters) that represent the actual distribution the model will see in deployment.

Each prompt is paired with a written response. The labelers are given guidelines about what constitutes a good response: it should directly address the user's request, be as concise or detailed as the prompt warrants, avoid factual errors, and refuse harmful requests politely.

### Quality vs. Quantity

A persistent finding across the SFT literature is that **quality dominates quantity by a wide margin**. The original InstructGPT paper used only ~13,000 training examples for their SFT stage. Llama 3 used millions — but with aggressive filtering to ensure every example met quality thresholds.

Why does quality matter so much more than quantity? Consider what happens with low-quality data:

| Quality Issue | Effect on Model |
|---------------|-----------------|
| Factually wrong responses | Model learns to confidently produce incorrect information |
| Verbose or rambling responses | Model becomes unnecessarily long-winded |
| Harmful or biased content | Model internalizes the bias and reproduces it |
| Poor formatting | Model produces inconsistent or broken output |
| Inconsistent persona | Model feels "all over the place" in tone and style |

Each bad example teaches the model a bad behavior, and unlike pretraining (where the signal-to-noise ratio is what it is), SFT examples carry outsized influence because the model is trying to *mimic them exactly*. A single toxic response in the SFT data can teach the model that toxicity is an acceptable response pattern.

The practical guideline used by most labs: **curate SFT data as if every example will be memorized.** Because with sufficient training, it will be.

## Data Mixture: The Art of Balancing

SFT is not just about individual example quality — it is also about **coverage and balance**. A post-training dataset must represent the full range of things users will ask. This includes:

- **Reasoning and math**: chain-of-thought problems, arithmetic, logic puzzles, proof verification
- **Creative writing**: stories, poems, marketing copy, dialogue, world-building
- **Coding**: writing functions, debugging, explaining code, code review, refactoring
- **Open-ended Q&A**: general knowledge questions, explanations of concepts, how-to guides
- **Summarization and extraction**: condensing long texts, answering based on provided documents
- **Roleplaying and persona**: character-based interaction, hypothetical scenarios
- **Refusals**: polite but firm responses to harmful or impossible requests

### The Balancing Problem

If you put too many math problems in the SFT mix, the model becomes exceptionally good at math — but it may start to answer even simple questions with mathematical jargon. If you include too many creative writing examples, the model becomes verbose and flowery. If you underrepresent refusals, the model may comply with harmful requests.

The art of data mixture is finding proportions that produce a **generalist assistant** — one that performs well across the full spectrum of tasks without specializing at the expense of other capabilities.

### Catastrophic Forgetting in SFT

This balancing act is made harder by **catastrophic forgetting**. When the model fine-tunes on instruction-response pairs, it updates its weights to fit the SFT distribution. But the SFT distribution is a tiny, narrow slice of the vast pretraining distribution. If we are not careful, the model can **forget** knowledge it acquired during pretraining — the very knowledge that makes it useful.

Concretely: suppose the pretrained model knows that the boiling point of water is 100°C at sea level. After SFT on 50,000 instruction-response pairs that never mention thermodynamics, that knowledge is still there — but the model's ability to *retrieve* it in response to a direct question may degrade because the routing mechanism has been retrained to prioritize SFT-style patterns.

The solution is twofold:

1. **Mix pretraining data into SFT.** Many post-training pipelines include a small proportion of pure pretraining data in the SFT mix to maintain general knowledge.
2. **Use a low learning rate.** SFT is typically done with a learning rate 10–100× smaller than pretraining. The goal is to *nudge* the model's behavior, not to overwrite its knowledge.

Modern practice (as used in Llama 3, Mistral, and Qwen) maintains a ratio of roughly 80–90% instruction data to 10–20% pretraining-like data during the SFT phase, annealing the learning rate to near zero by the end.

## Conversational Format

One of the most consequential things SFT teaches the model is **the chat template** — the structural grammar of a multi-turn conversation.

A typical chat template looks like this:

```
<|system|>
You are a helpful, harmless, and honest assistant.
<|user|>
What is the capital of France?
<|assistant|>
Paris is the capital of France.
<|user|>
And what is its population?
<|assistant|>
As of 2025, the population of Paris proper is approximately 2.1 million, while the greater Paris metropolitan area has about 12.4 million people.
```

The special tokens `<|system|>`, `<|user|>`, `<|assistant|>` (or their equivalents — different models use different tokenizers and formats) serve as **role delimiters**. They tell the model which role is speaking and, crucially, what the model is expected to do next.

### How the Model Learns Roles

The key insight is that these role tokens are not instructions to the model — they are *tokens in the sequence like any other*. The model learns their function through exposure. When the sequence ends with `<|assistant|>`, the model has learned from thousands of training examples that it should now produce tokens in the assistant's voice: direct, helpful, and grounded in the conversation history.

The role tokens work because the transformer's attention mechanism can condition on them. At generation time, the model's representation of "what kind of token to produce next" is influenced by the role token's representation. The model has learned that `<|assistant|>` tokens are followed by helpful responses, `<|user|>` tokens by questions or requests, and `<|system|>` tokens by behavioral instructions.

This is a purely statistical pattern that emerges from the training data — the model does not have an explicit "role" variable, but it behaves as if it does because the role tokens reliably predict what kind of text follows.

### Tokenizer Impact

The choice of special tokens matters for tokenizer efficiency. Some models use dedicated tokens like `<|im_start|>` and `<|im_end|>` (ChatML format) while others reuse existing tokens like `[INST]` and `[/INST]` (Llama 2) or markdown-style headers (some open models). The most efficient approach is to have the special tokens be single token IDs in the vocabulary so they do not waste generation budget. Llama 3, for instance, uses dedicated tokens `<|start_header_id|>` and `<|end_header_id|>` which each occupy a single token in the vocabulary.

## Multi-Turn Consistency

Most SFT datasets include not just single-turn instructions but **multi-turn conversations** — sequences where the user follows up on a previous answer, challenges it, or asks for elaboration. Training on multi-turn data is essential because it teaches the model to maintain context across a dialogue.

Consider this two-turn example:

```
<|user|>
Write a poem about a cat.
<|assistant|>
[poem about a cat]
<|user|>
Now make it shorter.
```

In the second turn, the model must understand that "it" refers to the poem it just wrote, and "shorter" means a condensed version of that same poem. Without multi-turn training data, the model might interpret "make it shorter" as an instruction to talk about making something shorter in general, or it might simply repeat the conversation history.

### Positional Bias

A well-documented problem in multi-turn conversations is **positional bias** — the tendency of the model to pay more attention to tokens at the beginning and end of the context window than those in the middle. In a long conversation spanning 20 turns, the model may "forget" something the user said on turn 5.

This is a consequence of the softmax attention mechanism. Attention weights are computed across the full sequence, but the distribution is typically not uniform — tokens at the boundaries (first and last few turns) tend to receive higher attention scores. The middle of a long conversation gets squeezed.

Mitigation strategies include:

- **Training on extra-long conversations** so the model gets practice with long-range dialogue context.
- **Rotary Position Embedding (RoPE) scaling** to improve long-context attention distributions.
- **Attention sinking** techniques (Xiao et al., 2023) that reserve a special token for early-position information.

The practical takeaway: the longest conversation in the SFT training set should be at least as long as the longest conversation the model will encounter in deployment. If your model needs to handle 30-turn conversations, include 30-turn examples in the training data.

## Limitations of SFT Alone

SFT is powerful, but it is not sufficient to produce a fully aligned model. Understanding its limitations is crucial because they motivate every subsequent stage of post-training — RLHF, DPO, Constitutional AI, and beyond.

### SFT Teaches Format, Not Principles

When a model trained with SFT refuses a harmful request, it is not because it *understands* why the request is harmful. It is because the training data contained refusal examples, and the model learned the pattern: harmful request → polite refusal. This imitation breaks down in two important ways:

1. **Distribution shift**: if a harmful request looks slightly different from the refusal examples in training (e.g., phrased as a hypothetical rather than a direct request), the model may not recognize it as a refusal situation and may comply.
2. **No generalization of harm**: the model does not learn a general concept of "harm." It learns specific refusal patterns for specific requests. A model trained to refuse bomb-making instructions might not recognize instructions for synthesizing a toxic chemical as similarly harmful.

### SFT Does Not Teach Honesty

Perhaps the most important limitation: SFT teaches the model to *imitate*, not to be *honest*. When a human labeler writes a response that confidently answers a question, the model learns to produce confident-sounding answers — even when it does not know the answer. This is the origin of **hallucination**.

In the training data, every response is written by a human who (presumably) knows the correct answer. The model never sees examples where the assistant says "I don't know." So it never learns that uncertainty is an acceptable response. It learns that the correct output is always a confident answer, and it will fabricate one even when its pretraining knowledge is insufficient.

### SFT Does Not Optimize for Outcome

Cross-entropy loss treats every token error equally. Missing a comma is penalized the same as stating a harmful falsehood. The model cannot learn that some errors are much more important than others because the loss function does not encode that information.

This is the fundamental limitation that motivates RLHF: SFT tells the model *what to say*, but it does not tell the model *what makes a good response better than another good response*. There is no notion of preference, no ranking of possible answers, no concept that "helpful but concise" is better than "helpful but verbose."

### Summary: What SFT Gets Right and Wrong

| Capability | SFT Outcome |
|------------|-------------|
| Following instructions | ✅ Strong — learns format and style |
| Conversational formatting | ✅ Strong — learns chat template |
| Multi-turn context | ✅ Good with sufficient data |
| General knowledge | ⚠️ May forget without pretraining mix |
| Refusing harmful requests | ⚠️ Only for patterns seen in training |
| Admitting uncertainty | ❌ Rarely learned — data has no "I don't know" |
| Truthfulness in unknown domains | ❌ Tendency to hallucinate |
| Preference optimization | ❌ All tokens treated equally |

## Case Study: Llama 3 Post-Training

Meta's Llama 3 family provides a detailed, public case study of modern post-training at scale. The approach is documented in the Llama 3 technical report and represents the current state of the art in open-weight post-training.

### Data Scale

Llama 3's SFT stage used **millions of examples** — orders of magnitude more than the original InstructGPT. But the critical detail is not the raw count; it is the filtering pipeline. Meta collected a large pool of candidate SFT examples and then:

1. **Quality-filtered** using a learned quality classifier trained on human preferences.
2. **Diversity-sampled** to ensure coverage across tasks, styles, and difficulty levels.
3. **Decontaminated** against evaluation benchmarks to prevent data leakage.

The result was a high-quality subset of manageable size. The message is clear: collect broadly, filter aggressively.

### Multiple Rounds of SFT

Llama 3 did not do a single SFT pass. Instead, they used an iterative process:

1. **Round 1**: SFT on human-written demonstrations.
2. **Generate candidate responses** from the Round 1 model for a new set of prompts.
3. **Human correction**: labelers edited the model's responses to fix errors and improve quality.
4. **Round 2**: SFT on the corrected model outputs (on-policy data).

This on-policy correction loop is powerful because it trains the model to improve its *own* outputs, not just imitate independent human writing. The data distribution shifts closer to what the model actually generates, reducing the exposure bias problem discussed earlier.

### Reward Model and RLHF

After SFT, Llama 3 trained a **reward model** — a separate model that takes a prompt and a response as input and outputs a scalar score. This reward model was trained on human preference comparisons: given two responses to the same prompt, which one did the labeler prefer?

The reward model was then used to further fine-tune the SFT model using **Proximal Policy Optimization (PPO)**, a reinforcement learning algorithm. This RLHF stage (covered in detail in the next chapter) addresses the fundamental limitations of SFT: the model learns to optimize for human preferences, not just token-level imitation. It learns that being helpful, concise, and honest scores higher than being verbose or confidently wrong.

### Key Takeaways from Llama 3

- **Scale the data pipeline, not just the model.** The filtering and curation infrastructure was as important as the training itself.
- **Use on-policy data.** Correcting the model's own generations is more effective than only training on human-written responses.
- **SFT is a foundation, not a solution.** The real behavioral improvements came from RLHF on top of the SFT base.
- **Iterate.** Multiple rounds of SFT + RLHF, each building on the previous, produced better results than a single monolithic training run.

## Practical Pipeline Summary

A modern post-training pipeline for a production LLM looks like this:

```
Pretrained Base Model
        │
        ▼
  ┌─────────────────┐
  │   Data Curation  │  ← Collect prompts, filter, decontaminate
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │    SFT Round 1   │  ← Train on human demonstrations
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │ Generate + Fix   │  ← Model writes, humans correct
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │    SFT Round 2   │  ← Train on corrected model outputs
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │  Reward Model    │  ← Train on preference comparisons
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │  RLHF (PPO/DPO)  │  ← Optimize for human preferences
  └────────┬────────┘
           │
           ▼
      Aligned Model
```

Each stage builds on the previous. SFT teaches the format and style of an assistant. RLHF teaches the values. The combination produces a model that is not just fluent, but genuinely aligned with human intent.

## Key Takeaways

- **Post-training** transforms a raw next-token predictor into a usable assistant. Without it, even the most capable pretrained model is not ready for deployment.
- **Supervised Fine-Tuning (SFT)** uses the same cross-entropy loss as pretraining, but applied to curated instruction-response pairs. The loss $\mathcal{L}_{\text{SFT}} = -\sum \log P(y_i \mid x, y_{<i})$ teaches the model to imitate ideal responses.
- **Data quality dominates quantity.** A few thousand perfect examples beat millions of noisy ones. Curate SFT data as if every example will be memorized — because it will be.
- **Data mixture matters.** Over-representing any task type causes specialization and forgetting. Maintain diversity and include a fraction of pretraining data to preserve general knowledge.
- **Chat templates** (role tokens like `<|system|>`, `<|user|>`, `<|assistant|>`) are how the model learns the structural grammar of conversation. The transformer learns to condition on these tokens statistically.
- **Multi-turn training** is essential for conversational consistency. Train on examples at least as long as the longest conversation the model will encounter in deployment.
- **SFT alone is insufficient.** It teaches format, not principles. It imitates good responses but does not teach the model to be honest, refuse unseen harmful requests, or optimize for human preferences. These limitations motivate RLHF and DPO.
- **Llama 3's iterative approach** — multiple SFT rounds with human-corrected model outputs, followed by reward model training and RLHF — represents the modern standard for post-training at scale.

In the next chapter, we explore how **Reinforcement Learning from Human Feedback (RLHF)** and **Direct Preference Optimization (DPO)** address the fundamental shortcomings of SFT, teaching models not just *what* to say but *how to choose* between possible responses.
