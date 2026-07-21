import Link from 'next/link';

export default function Home() {
  return (
    <main className="flex-1">
      {/* Hero Section */}
      <section className="bg-gradient-to-b from-blue-900/10 to-background">
        <div className="container mx-auto px-6 py-24 text-center max-w-4xl">
          <h1 className="text-5xl font-bold tracking-tight mb-6">
            LLMs from Scratch
          </h1>
          <p className="text-xl text-muted-foreground mb-8 leading-relaxed">
            A comprehensive first-principles journey from nothing to frontier models.
            Built for Aawej Pathan — with math, intuition, and zero code.
          </p>
          <div className="flex flex-wrap justify-center gap-4">
            <Link
              href="/docs"
              className="inline-flex items-center gap-2 rounded-lg bg-primary px-6 py-3 text-primary-foreground font-medium hover:bg-primary/90 transition-colors"
            >
              Start Learning →
            </Link>
            <Link
              href="/docs/01-fundamentals/information-theory"
              className="inline-flex items-center gap-2 rounded-lg border border-border px-6 py-3 font-medium hover:bg-accent transition-colors"
            >
              Jump to Chapter 1
            </Link>
          </div>
        </div>
      </section>

      {/* Features */}
      <section className="container mx-auto px-6 py-16 max-w-5xl">
        <div className="grid md:grid-cols-3 gap-8">
          <div className="rounded-xl border border-border p-6">
            <h3 className="text-lg font-semibold mb-2">🔬 First Principles</h3>
            <p className="text-muted-foreground">
              We build everything from the ground up — information theory → neural
              networks → attention → transformers → frontier LLMs.
            </p>
          </div>
          <div className="rounded-xl border border-border p-6">
            <h3 className="text-lg font-semibold mb-2">📐 Math-First</h3>
            <p className="text-muted-foreground">
              Every concept explained with clean mathematics. No code — just
              equations, intuition, and English.
            </p>
          </div>
          <div className="rounded-xl border border-border p-6">
            <h3 className="text-lg font-semibold mb-2">🏗️ Full Stack</h3>
            <p className="text-muted-foreground">
              From tokenization to mixture of experts. Covers Claude, GPT-4, Gemini,
              Kimi K3, DeepSeek, and more.
            </p>
          </div>
        </div>
      </section>

      {/* Chapter Overview */}
      <section className="bg-muted/30 py-16">
        <div className="container mx-auto px-6 max-w-4xl">
          <h2 className="text-3xl font-bold mb-10 text-center">The Journey</h2>
          <div className="space-y-6">
            {[
              { num: '01', title: 'Information Theory & Language', desc: 'Entropy, cross-entropy, KL divergence — why language is compressible.' },
              { num: '02', title: 'Neural Networks', desc: 'Perceptrons, backpropagation, embeddings, and why depth works.' },
              { num: '03', title: 'Sequence Models', desc: 'RNNs, LSTMs, GRUs, and the limits of recurrence.' },
              { num: '04', title: 'The Attention Mechanism', desc: 'Queries, Keys, Values — the revolution that changed everything.' },
              { num: '05', title: 'The Transformer Architecture', desc: 'Self-attention, multi-head, positional encodings, layer norm.' },
              { num: '06', title: 'Training Large Language Models', desc: 'Pretraining, scaling laws, data curation, distributed training.' },
              { num: '07', title: 'Post-Training', desc: 'Instruction tuning, RLHF, DPO, preference optimization.' },
              { num: '08', title: 'Advanced Architectures', desc: 'Mixture of Experts, Mamba, RWKV, and alternative designs.' },
              { num: '09', title: 'Frontier Models Deconstructed', desc: 'Claude, GPT-4, Gemini, Kimi K3, DeepSeek, Llama — anatomy and innovations.' },
              { num: '10', title: 'Inference & Deployment', desc: 'KV caching, quantization, speculative decoding, MoE routing.' },
            ].map((ch) => (
              <Link
                key={ch.num}
                href={`/docs/0${ch.num === '10' ? '' : ch.num}-${ch.title.toLowerCase().replace(/[\s&]+/g, '-').replace(/[^a-z0-9-]/g, '')}`}
                className="flex items-start gap-4 rounded-xl border border-border p-5 hover:bg-accent transition-colors group"
              >
                <span className="text-3xl font-bold text-primary/40 group-hover:text-primary transition-colors">
                  {ch.num}
                </span>
                <div>
                  <h3 className="text-lg font-semibold group-hover:text-primary transition-colors">{ch.title}</h3>
                  <p className="text-muted-foreground text-sm">{ch.desc}</p>
                </div>
              </Link>
            ))}
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="border-t border-border py-8 text-center text-sm text-muted-foreground">
        <p>Built with ❤️ for Aawej Pathan by Tim (Hermes Agent)</p>
      </footer>
    </main>
  );
}
