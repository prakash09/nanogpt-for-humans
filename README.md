This is an expert‑level guide to nanochat (https://github.com/karpathy/nanochat). It explains every component, why it exists, what breaks without it, and how the pieces fit end‑to‑end. Use it as a reading map with code pointers, pitfalls, and micro‑exercises to learn the repo faster.

This is a complete, concept‑by‑concept guide to the nanochat codebase: every moving part, why it exists, how it interacts, what breaks if you remove it, and how to reason about alternatives. You need only Python comfort and curiosity. We make no prior ML assumptions: every concept is introduced from first principles, then tied to the exact function in this repository.

Learning loop (used everywhere): Predict → Try → Observe → Explain → Vary → Pitfalls → Map to Code → Micro‑exercises.

---

## Table of Contents

1. Foundations: Numbers, Vectors, Probabilities, and Information
2. Tokenization from First Principles (and why nanochat’s split pattern is the way it is)
3. Datasets at Scale: Parquet, Streaming, and Non‑blocking GPU Feeds
4. The Transformer, Precisely: Norms, Rotary, Attention, MQA, and MLPs
5. Initialization, Stability, and “Logit Softcap”
6. Counting Compute: FLOPs, MFU, and the Chinchilla Data‑to‑Param Ratio
7. Optimizers that Fit the Model: Why Muon + AdamW (and how Dist variants work)
8. The Training Loop, End to End (DDP, BF16, schedulers, grad accumulation)
9. Measuring What Matters: Loss, Bits‑Per‑Byte, and the CORE Metric
10. Teaching Conversation: Special Tokens, Rendering, and Masking
11. Midtraining and SFT: Mixtures, Padding, and What the Loss Really Sees
12. Simple RL for Reasoning: On‑Policy Sampling, Rewards, and Pass@k
13. Fast Inference: KV Caches, MQA Replication, and UTF‑8‑Safe Streaming
14. Serving: One Process, Many GPUs, SSE, and Abuse Prevention
15. Checkpointing and Reproducibility: What We Save and Why
16. Experiments and Variations: If You Change X, Expect Y
17. Labs and Checklists (do‑it‑now exercises)
Epilogue: Reading and Modifying nanochat like a Pro

---

The pipeline is tokenizer → base pretrain → midtrain → SFT → (optional RL) → serve. Everything else exists to make these stages efficient and safe.

Explain: We will mirror this order but go deeper: each feature answers a concrete failure mode (instability, OOM, latency, or poor quality). You will repeatedly see “Why it exists” and “What breaks without it.”

Map to code: speedrun.sh (overview), README.md.

Pitfalls if skipped: Reading files in isolation (e.g., gpt.py only) hides design intent; you’ll miss why e.g. QK norm and softcap co‑exist.

---

## 1) Foundations: Numbers, Vectors, Probabilities, and Information

We will use four ideas constantly:

1) Vectors and embeddings: A token id (an integer) is mapped to a dense vector (embedding). This is a learned lookup table. Predict: If two tokens appear in similar contexts, their embeddings will drift closer.

Try:

```python
import torch
emb = torch.nn.Embedding(10, 4)   # 10 tokens, 4-dim embedding
ids = torch.tensor([2, 7, 7, 2])
vecs = emb(ids)
print(vecs.shape)  # (4, 4)
```

2) Probabilities via softmax: The model outputs a logit for every token; softmax turns these into probabilities. High logits → high probability.

3) Cross‑entropy loss: Measures how surprised the model is by the true next token. Lower is better. We sometime convert from nats (natural log base) to bits by dividing by ln(2).

4) Information and compression: If your tokenizer compresses text well (fewer tokens per byte), the same model capacity can “cover more text.” That is why we measure bits‑per‑byte (bpb) later.

---

## 2) Tokenization from First Principles

Goal: Turn raw text into tokens that are efficient for the model to learn on, and render conversations for chat.

File tour: nanochat/tokenizer.py, scripts/tok_train.py, scripts/tok_eval.py, rustbpe/.

Concepts:
- Special tokens define structure: BOS (document delimiter), role markers (<|user_start|>, <|assistant_start|>, …), and tool markers (<|python_start|>, <|output_start|>).
- Split pattern (SPLIT_PATTERN) governs how text is pre‑chunked before BPE learns merges. Numbers are limited to length 1–2 here (not 1–3 as in GPT‑4) to avoid over‑allocating vocabulary to long numbers in small models.
- Two implementations: HuggingFace Tokenizers (general, slower) and RustBPE+tiktoken (fast training via Rust, fast inference via tiktoken).

Predict: If the pre‑split treats 4‑digit numbers as a single pre‑token (\p{N}{1,4}), small vocabularies may waste slots and under‑represent common substrings—hurting compression on prose. Hence 1–2 here.

Try:

```python
import regex as re
pat = re.compile(r"\p{N}{1,2}")
print(pat.findall("1999 is not 20"))  # ['19', '99', '20']
```

Observe: Numbers are split into 2‑digit pieces—better reuse for a small vocab.

Why these choices:
- SPECIAL_TOKENS allow the training loop to mask exactly what should be supervised (assistant text) and ignore what should not (user text, tool outputs). Without them, you can’t express roles or tool calls cleanly.
- ByteLevel pre‑tokenizer + decoder ensure reversible byte handling; no accidental Unicode corruption.

What breaks if removed/changed:
- Remove BOS: documents can run together; model confuses boundaries; perplexity increases.
- Treat tool outputs as supervised targets: the model learns to regurgitate calculator outputs rather than learn to decide when to call tools.
- Use 1–3 digits pre‑split with tiny vocab: numeric heavy datasets dominate merges; worse compression for prose; bpb up.

Map to code:
- SPECIAL_TOKENS at top of nanochat/tokenizer.py.
- SPLIT_PATTERN comment explains the 1–2 digits choice.
- HuggingFaceTokenizer.train_from_iterator uses ByteLevel and Regex split.
- RustBPETokenizer.train_from_iterator: trains via rustbpe, builds tiktoken Encoding; encodes via encode_ordinary(_batch) for speed.
- render_conversation: outputs ids and mask (1 for assistant tokens to train on; 0 for everything else).
- render_for_completion: trims last assistant message and appends <|assistant_start|> to prime generation.
- scripts/tok_train.py: writes token_bytes.pt for bpb accounting (special tokens count as 0 bytes by design).
- scripts/tok_eval.py: compares compression against GPT‑2 and GPT‑4 tokenizers.

Micro‑exercises:
1) In render_conversation, find the assert that user and assistant strictly alternate. Why protect this? (Prevents accidental train‑on‑user.)
2) Change SPLIT_PATTERN to use \p{N}{1,3}. Re‑train tokenizer on a small slice and compare ratios in scripts/tok_eval.py.

---

## 3) Datasets at Scale: Parquet, Streaming, and Non‑blocking GPU Feeds

Goal: Stream billions of characters without ever holding them all in memory; always keep the GPU fed without stalls.

Files: nanochat/dataset.py, nanochat/dataloader.py.

Key ideas:
- Parquet row_groups: read in chunks (good locality), not entire files.
- On‑demand HTTP download with retries and temp files; safe rename to final path only on success.
- Tokenizing loader uses a deque scratch buffer on CPU and pinned memory to stage to GPU with non_blocking=True.

Predict: If you push B*T+1 tokens into a scratch tensor, inputs are scratch[:-1], targets are scratch[1:]. This creates next‑token supervision for all positions and avoids off‑by‑one bugs.

Try (minimal):

```python
from collections import deque
import torch
B,T = 2, 4
needed = B*T + 1
buf = deque([i for i in range(needed)])
scratch = torch.tensor([buf.popleft() for _ in range(needed)])
inputs = scratch[:-1].view(B,T)
targets = scratch[1:].view(B,T)
print(inputs) ; print(targets)
```

Observe: Every input position has a target (the next token). No padding, no masking required during base pretraining.

Why these choices:
- BOS on every document; concatenating documents in the stream is fine because BOS is a normal token the model can learn around.
- inputs as int32 (sufficient for vocab ids ≤ 2^31) while targets as int64 (PyTorch’s cross_entropy expects int64 targets). This prevents silent dtype errors.
- Pinned memory and non_blocking=True allow CPU→GPU transfers to overlap with compute.

What breaks if removed/changed:
- Skip pinned memory: transfers become synchronous; you underutilize GPUs.
- Forget +1 tokens: the last column has no target; shapes misalign; loss crashes.
- Forget BOS: model can’t easily learn “start of document” context; perplexity regresses.

Map to code:
- dataset.py: download_single_file with exponential backoff; parquets_iter_batched yields row_groups.
- dataloader.py: tokenizing_distributed_data_loader builds deque token_buffer, scratch pinned tensor, and yields CUDA tensors with non_blocking=True.

Micro‑exercises:
1) In dataloader, change tokenizer_threads and tokenizer_batch_size; watch CPU utilization and throughput.
2) Change device dtype for inputs to int64; it will work but waste memory. Measure the difference.

---

## 4) The Transformer, Precisely: Norms, Rotary, Attention, MQA, and MLPs

Files: nanochat/gpt.py

We’ll read this module top to bottom, concept by concept.

4.1) RMSNorm without parameters
- Function norm(x) calls F.rms_norm(x, (last_dim,))—no gamma/beta. Predict: If you drop learnable scale, you save parameters and still stabilize activations.
- Why it exists: RMSNorm tends to stabilize attention logits; per‑token scale makes gradients well‑behaved.
- If removed: Training becomes more sensitive to LR and depth; may overflow with BF16.

4.2) Rotary embeddings (RoPE)
- apply_rotary_emb splits channel dim into halves (x1, x2), rotates by cos/sin per time step, then concatenates back.
- Precompute cos/sin up to rotary_seq_len (10× sequence_len) in BF16 to save memory.
- Why: Relative position encoding without huge learned tables; generalizes better to slightly longer contexts.
- If you set base too low: nearby positions look too similar; long‑range attention degrades. Too high: over‑rotate; local info under‑emphasized.

4.3) Multi‑Query Attention (MQA)
- n_kv_head ≤ n_head; we project fewer key/value heads and replicate them across query heads. repeat_kv does expand.
- Why: During inference, KV cache scale is O(L×H_kv×T×D); smaller H_kv cuts memory and bandwidth. Quality impact is minimal for many tasks.
- If n_head % n_kv_head ≠ 0: code asserts; replication would be fractional otherwise.

4.4) Attention forward paths
- Training or equal lengths (Tq==Tk): use is_causal=True soft mask; fastest path.
- Single token inference (Tq==1): attend to full cache with is_causal=False; much faster than building a full mask.
- Chunked inference (Tq>1, Tk> Tq): build a block mask: all prefix tokens allowed, plus tril within the chunk. Why: streaming chunks while preserving autoregression.
- If you always use is_causal=True at inference: correctness ok but slower; you mask many zeros repeatedly.

4.5) MLP with ReLU²
- c_fc expands to 4×d; apply ReLU then square (sharpens activations); c_proj brings it back.
- Why: ReLU² has simple kernels and works surprisingly well; avoids GELU’s cost.
- If you switch to GELU/SwiGLU: quality can improve slightly but kernels are heavier; measure MFU.

4.6) Residual pattern and final norm
- x = x + attn(norm(x)); then x = x + mlp(norm(x)); final norm before lm_head.
- Why: Pre‑norm transformers train better at depth.
- If you remove final norm: logits variance grows with depth; softcap later mitigates but not fully.

Map to code:
- GPTConfig for sizes; GPT.__init__ builds ModuleDict transformer with wte and h blocks; lm_head untied.
- _precompute_rotary_embeddings uses outer products; caches bfloat16 cos/sin as buffers (persistent=False so checkpoints smaller).

Micro‑exercises:
1) In CausalSelfAttention.forward, follow tensors shapes through transposes until y is projected back.
2) Change head_dim so n_embd % n_head ≠ 0; confirm the assertion fires early (good footgun prevention).

---

## 5) Initialization, Stability, and “Logit Softcap”

Files: nanochat/gpt.py (init_weights and forward)

5.1) Weight init
- Linear layers: normal(0, std) where std depends on fan_in and fan_out; see reference in code.
- Embeddings: normal(0, 1).
- Zero the lm_head and c_proj weights initially.

Why zero out lm_head and projections?
- Early in training, huge random projections can explode logits; zero init ensures the network behaves like a shallow residual around zero—stable starts.
- With Muon + AdamW split, the early learning focuses on embeddings/unembedding while deep matrices ramp up.

If you skip zeroing c_proj: the residual stream accumulates larger values; with BF16 and high LR you can get NaNs in the first few hundred steps.

5.2) Logit softcap
- After lm_head, apply: logits = softcap * tanh(logits / softcap).
- Why: Clamps extreme logits smoothly; stabilizes cross‑entropy gradients and sampling; avoids saturating softmax where tiny numerical errors dominate.
- If removed: Training can still work, but with higher variance in loss and occasional destabilization (especially for small models or aggressive LRs).

Micro‑exercises:
- Compare training curves with softcap=15 vs disabled on a small run; watch variance.

---

## 6) Counting Compute: FLOPs, MFU, and Chinchilla

Files: nanochat/gpt.py: estimate_flops; scripts/base_train.py.

Concepts:
- FLOPs/token ~ 6×non‑embedding params + 12×layers×heads×head_dim×seq_len (per cited paper). Embedding params are not used per token.
- Chinchilla rule of thumb: optimal tokens ≈ 20× parameters. Used to compute num_iterations from target ratio in base_train.
- MFU (model FLOPs utilization): observed FLOPs/s divided by H100 theoretical TFLOPs in BF16.

Predict: If you double sequence length, FLOPs/token increases via the attention term; throughput falls unless you reduce batch size.

If you ignore Chinchilla and under‑train tokens: model underfits capacity; waste parameters. Over‑train many epochs: overfit and waste compute.

---

## 7) Optimizers that Fit the Model: Muon + AdamW (and Dist variants)

Files: nanochat/muon.py, nanochat/adamw.py, GPT.setup_optimizers.

Split rationale:
- Embedding + lm_head behave like lookup tables and 1D parameters: AdamW with weight decay works well.
- Deep 2D matrices (Linear layers) benefit from Muon: SGD‑momentum + Newton–Schulz orthogonalization of the update to maintain well‑conditioned steps.

Muon details:
- Groups parameters by identical shapes; orthogonalizes the update per 2D matrix with zeropower_via_newtonschulz5 in BF16.
- Aspect‑ratio scaled step: multiply step by sqrt(max(1, m/n)).
- If you apply Muon to embeddings: you violate assumptions (2D matrices); code asserts elsewhere but conceptually wrong.

DistMuon:
- Reduce‑scatter to average grads shard‑wise; owner rank updates; all‑gather to replicate; amortizes communication.

DistAdamW:
- Shards updates row‑wise across ranks; reduce_scatter_tensor to get local slice gradient; update local slice; all_gather_into_tensor to sync weights.

LR scaling ∝ 1/√d_model for AdamW groups:
- Reason: same step magnitude across model scales (empirical). If omitted, larger models overstep and diverge at the same base LR.

Micro‑exercises:
- Read DistMuon: identify where momentum buffers live and why only owners keep them.
- In setup_optimizers, track how initial_lr is saved for schedulers.

---

## 8) The Training Loop, End to End

Files: scripts/base_train.py, nanochat/common.py, nanochat/dataloader.py

8.1) compute_init (nanochat/common.py)
- Seeds RNG; enables TF32 matmul (float32 matmuls use tensor cores on H100); sets BF16 autocast later.
- DDP detection via environment variables (RANK, LOCAL_RANK, WORLD_SIZE); sets device; initializes NCCL.
- If you forget dist.barrier(): ranks can race; inconsistent startup and hangs.

8.2) Batching logic
- tokens_per_fwdbwd = device_batch_size × max_seq_len; world_tokens_per_fwdbwd multiplies by ddp_world_size.
- grad_accum_steps ensures total_batch_size matches desired global tokens per optimization step.
- If total_batch_size % world_tokens != 0: code asserts (prevents silent accumulation drift).

8.3) Precision and compilation
- autocast BF16 wraps forward passes; torch.compile(model, dynamic=False) speeds stable shapes.
- If you set dynamic=True with variable lengths (SFT), compilation thrashes; that’s why SFT uses the uncompiled model.

8.4) Scheduling
- get_lr_multiplier: optional warmup, linear warmdown; Muon momentum ramps from 0.85 to 0.95 over first ~300 steps.
- If you omit warmdown: you can end with too‑high LR; validation loss rebounds.

8.5) Evaluation inside training
- Periodic val bpb (all ranks) and CORE metric (master prints); periodic samples via Engine.
- If you evaluate only on rank 0 but forget all_reduce for losses: metrics will be biased by partial data.

8.6) Logging and report
- The run logs MFU, tok/sec, times; at the end saves a checkpoint with meta including model_config and user_config.

---

## 9) Measuring What Matters: Loss, Bits‑Per‑Byte, and CORE

Files: nanochat/loss_eval.py, scripts/base_loss.py, scripts/base_eval.py

Bits‑per‑byte (bpb):
- Cross‑entropy (nats) per token divided by average bytes per token for the same stream (excluding specials) → nats per byte. Convert to bits by log2.
- token_bytes.pt maps token id → byte count (0 for specials). Summing on the validation stream yields fair loss independent of tokenizer size.
- If you don’t exclude specials, bpb is biased down (specials carry no bytes but can be easy to predict).

CORE metric:
- Multiple ICL tasks; accuracy centered against random baseline so 0 = random, 1 = perfect.
- If a task is highly imbalanced, centering prevents inflated scores by trivial strategies.

---

## 10) Teaching Conversation: Special Tokens, Rendering, and Masking

Files: nanochat/tokenizer.py (render_conversation)

Why rendering matters: The model only learns to predict targets with mask=1. We want it to produce assistant messages, not copy the user or tool outputs.

Structure:
- Start with BOS.
- For each message: user → wrap in <|user_start|> … <|user_end|> with mask 0. assistant → <|assistant_start|> … <|assistant_end|> with mask 1 for content.
- Tool parts inside assistant content: <|python_start|> … <|python_end|> are mask 1 (the call text), but tool outputs are wrapped in <|output_start|> … <|output_end|> with mask 0 (don’t train on outputs).

If you mask tool outputs as 1: the model memorizes calculator answers and stops relying on the tool engine.

System messages: If present at first position, merged into the first user message. Why: keep strict alternation and avoid teaching a third role.

---

## 11) Midtraining and SFT: Mixtures, Padding, and the Real Loss

Files: scripts/mid_train.py, scripts/chat_sft.py, tasks/*

Midtraining:
- Mixture of SmolTalk (general chat), MMLU (multiple choice), GSM8K (math + tool use). Teaches special tokens and answer formats.
- Data loader produces a continuous token stream from rendered conversations (no per‑row padding), like base pretraining but on chat‑style data.
- approx_progress and last_step: allows one‑pass epoch termination in distributed setting; synchronized to prevent hangs.

SFT:
- Batches of variable length rendered conversations; collate into a padded tensor with pad token = <|assistant_end|>. Targets where mask=0 are set to −1 (ignore_index) so loss excludes them.
- examples_per_step = device_batch_size × world_size, target_examples_per_step ensures stable gradient noise via grad accumulation.
- If you pad with 0 (BOS) and forget to mask: you train the model to emit BOS tokens mid‑message; quality degrades.

Evaluation in SFT:
- chat_eval distinguishes generative and categorical; categorical narrows logits to available choices to reduce noise.

---

## 12) Simple RL for Reasoning: On‑Policy Sampling, Rewards, and Pass@k

Files: scripts/chat_rl.py, tasks/gsm8k.py

Sampling:
- For each example, sample num_samples completions with temperature>0; decode; reward each sample (exact answer match, often).
- Build inputs/targets from sampled tokens only (not prompt), with targets masked at tool outputs and prompt (engine returns masks already aligned).

Policy gradient objective:
- logp = −loss(model(inputs, targets, reduction='none')) reshaped to (B,T). Advantage per sequence is (reward − mean_reward). Objective is (logp * advantage).sum() normalized by valid tokens.
- If you forget normalization by valid tokens: longer samples dominate gradient; bias learning.

Evaluation:
- pass@k from multiple samples; distributed aggregation across ranks.

Why on‑policy (no reference, no PPO ratio): simpler, faster for small‑scale RL; suffices to bump math.

---

## 13) Fast Inference: KV Caches, MQA Replication, and UTF‑8‑Safe Streaming

Files: nanochat/engine.py

Design:
- Prefill: run the whole prompt once to fill KV cache (batch=1). Then replicate KV for num_samples so multiple generations share the prefix.
- RowState per sample: tracks current tokens, forced tokens (for tool outputs), whether inside python block, and completion status.
- sample_next_token: temperature 0 = argmax; with top‑k, restrict candidates, improve diversity/speed.

Calculator tool:
- use_calculator(expr) allows digits, +-*/(). Disallows power and letters; timeouts; returns None on unsafe.
- When <|python_end|> is seen, decode python expression tokens, evaluate safely, inject <|output_start|> result <|output_end|> as forced tokens with mask=0.

Stopping:
- Stop on <|assistant_end|> or BOS (if sampled mid‑stream due to error). If you don’t stop on BOS, a stray BOS can produce nested sequences.

Micro‑exercises:
- Read KVCache.prefill to see shape checks; explain why sequence_len can expand (resize_ with 1024 buffer).

---

## 14) Serving: One Process, Many GPUs, SSE, and Abuse Prevention

Files: scripts/chat_web.py, nanochat/ui.html

WorkerPool:
- On startup, load model/tokenizer per GPU; keep workers in an asyncio.Queue; each request acquires/releases a worker.

Endpoints:
- GET / serves UI; POST /chat/completions streams SSE (text/event‑stream) with JSON lines: {"token": "…"} and a final {"done": true}.

Validation:
- Clamp temperature/top‑k/max_tokens; limit messages/lengths; validate roles. Prevents trivial abuse and pathological latencies.

UTF‑8 correctness:
- Accumulate tokens until decoding does not end with replacement character (�). Otherwise a partial multi‑byte char would flicker.

If you skip validation: a single huge message or max_tokens=1e9 will degrade service for everyone.

---

## 15) Checkpointing and Reproducibility

Files: nanochat/checkpoint_manager.py, nanochat/common.py

Saving:
- model_<step>.pt (state_dict), optim_<step>.pt (when applicable), meta_<step>.json (model_config, user_config, step, losses/metrics).
- Assign=True load_state_dict and lstrip("_orig_mod.") fix torch.compile key prefixes.
- Tokenizer is saved separately under base_dir/tokenizer/ (pickle for tiktoken encoding, plus token_bytes.pt).

Repro tips:
- Set seeds (CPU and CUDA) in compute_init; expect some nondeterminism removed but full determinism may reduce throughput.

---

## 16) Experiments and Variations: If You Change X, Expect Y

- Increase n_kv_head replication (i.e., reduce kv heads): faster inference; small degradation on tasks requiring fine‑grained attention.
- Replace ReLU² with SwiGLU: likely small quality gain; measure MFU hit.
- Remove softcap: watch for spiky losses and outlier logits; sampling gets brittle.
- Use longer rotary base: better long‑range generalization; may hurt short‑range if too large; re‑tune LR.
- Pad SFT with BOS instead of assistant_end: model learns to output BOS; replies look broken.
- Train without masking tool outputs: model memorizes calculator results and stops “calling” tool; generalization collapses.

---

## 17) Labs and Checklists

Lab 1: Tokenizer Effects
- Change SPLIT_PATTERN for numbers; retrain tokenizer on 100MB; compare bpb on code vs prose.

Lab 2: Stability Without Softcap
- Train a tiny model without logit softcap; record NaN incidence and variance of loss; re‑enable and compare.

Lab 3: KV Cache Throughput
- Measure decode tokens/s for n_kv_head = n_head vs n_head/2; plot speed vs accuracy on a small eval slice.

Checklist before long runs
- [ ] Tokenizer exists and token_bytes.pt present
- [ ] total_batch_size divisible by world_tokens
- [ ] BF16 autocast enabled; TF32 matmul set
- [ ] grad_accum_steps computed and logged
- [ ] eval_bundle present for CORE
- [ ] disk space sufficient for shards and checkpoints

---

## Epilogue: Reading and Modifying nanochat like a Pro

You now know not just what each function does, but why it exists and what breaks without it. Start by changing one design choice (e.g., GELU vs ReLU², or dynamic RoPE) and push it end‑to‑end: tokenizer → training → eval → inference → serving. Keep the Predict → Try → Observe → Explain → Vary loop tight and always tie changes back to bpb/CORE/throughput.

Happy building.

