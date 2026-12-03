---
title: "Doubling decode speed of a 27B LLM on one H200: MTP speculative decoding + FP8"
date: 2026-12-03
description: "One vLLM flag gave 1.8x faster decoding without changing the output distribution. FP8 added another 10%. Here are the numbers, the bandwidth math behind them, and why the two speed-ups don't multiply."
tags: ["llm-inference", "vllm", "speculative-decoding", "fp8", "gpu", "h200"]
draft: false
---

We run an internal AI assistant on a self-hosted **Qwen3.8-27B** served by vLLM on one NVIDIA H200. It has a chat agent and a "lab" agent that writes and runs Python in a sandbox. The model reasons a lot, so a single agent task can generate tens of thousands of tokens.

At **~65 tokens/s** per request, that adds up. One failed task spent **33 minutes** generating ~123k tokens and only 7 minutes running code, out of a 40-minute budget.

So I spent a day trying to make decoding faster without buying hardware. The short version:

| Setup | Decode tok/s (1 request) | vs production |
|---|---|---|
| bf16 (production) | 65 | 1.00× |
| FP8 | 88.5 | 1.36× |
| bf16 + MTP | 115 | 1.77× |
| **FP8 + MTP** | **127** | **1.96×** |

**MTP speculative decoding gives most of the gain from a single flag, and the output distribution doesn't change.** FP8 adds ~10% on top, and in my evaluation it caused no measurable quality loss.

Below is why it works, why the speed-ups don't simply multiply, and what broke along the way.

## Why decoding is slow: it's the memory, not the math

At batch size 1, generating a token means reading **every weight of the model from HBM once**. The arithmetic is tiny compared to the data movement.

- 27B parameters × 2 bytes (bf16) ≈ **54 GB per token**
- H200 HBM bandwidth ≈ **4.8 TB/s**
- Theoretical ceiling: 4.8 / 0.054 ≈ **~90 tok/s**

We measured 64–65 tok/s, about **72% of peak bandwidth**, which is normal efficiency. You can't tune your way much past that ceiling. There are only two real levers:

1. **Fewer bytes per token.** Quantize the weights. FP8 halves them, and Hopper runs FP8 matmuls natively.
2. **More tokens per weight read.** Use speculative decoding. A cheap draft proposes *k* tokens, and the big model checks all of them in **one** forward pass. Because the step is memory-bound, checking 4 positions costs about as much as generating 1. Every accepted draft token is close to free. With rejection sampling, the output distribution is *exactly* the model's own, so it's lossless by construction.

## The model already ships its own draft

Qwen3.8-27B is a hybrid. Of its 64 layers, 48 use linear attention (gated DeltaNet, which keeps a recurrent state instead of a KV cache) and 16 use full attention. It also comes with:

- **One multi-token-prediction (MTP) layer** (`"mtp_num_hidden_layers": 1` in `config.json`), trained to predict tokens further ahead. vLLM can use it as the speculative draft, so you don't need a separate draft model.
- **An official FP8 checkpoint** (`Qwen/Qwen3.8-27B-FP8`, fine-grained FP8 with 128×128 block scales). Its model card says quality is "nearly identical" but gives no numbers, so I had to measure it myself.

The KV cache is already small because of the linear-attention layers, so I didn't expect an FP8 KV cache to help. I only tested weight quantization.

## Setup

- 1× H200 141 GB (a full-GPU MIG instance), vLLM 0.29.0, the same serve flags as production
- 6 requests built from the **real production system prompts** (3 chat, 3 code-writing). The questions were synthetic, thinking was on, and sampling used the model's defaults (T=1.0, top_p 0.95, top_k 20)
- Two concurrency levels: **1 request at a time** (the latency a user sees) and **10 at once** (similar to our production mix)
- Decode tok/s is measured from streamed deltas. MTP acceptance comes from vLLM's Prometheus counters

Enabling MTP is one extra argument:

```bash
vllm serve Qwen/Qwen3.8-27B-FP8 --max-model-len 131072 \
  --gpu-memory-utilization 0.88 --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

## Results

| Setup | 1 request, tok/s | 10 at once, tok/s per request | 10 at once, total tok/s | MTP acceptance |
|---|---|---|---|---|
| bf16 | 63.7 | 56.5 | 390 | – |
| FP8 | 88.5 | 60.6 | 448 | – |
| bf16 + MTP (k=3) | 115.3 | 89.5 | 556 | 0.43 |
| FP8 + MTP (k=3) | 127.1 | 94.8 | 656 | 0.45 |

![Qwen3.8-27B throughput with 10 concurrent requests on one H200: bf16, FP8, bf16 + MTP, FP8 + MTP](/images/decode_speed.svg)

bf16 on the test machine (63.7) matched production (65.0) within 2%, so the gains come from the configuration, not the hardware.

Some things I noticed:

- **Without MTP, speed is flat:** ±0.5% across requests. **With MTP, it depends on the content:** 106–141 tok/s, because acceptance depends on how predictable the text is. Code-writing requests ran faster than analytics questions.
- **MTP still helps under load.** Speculative decoding usually loses value as batching pushes the GPU toward compute-bound. At 10 concurrent requests, MTP still gave ×1.4–1.6. FP8 + MTP delivered **1.68× the total throughput** of plain bf16.

## Why 1.39 × 1.81 ≠ 2.5

FP8 alone gives ×1.39 and MTP alone gives ×1.81, so you might expect ×2.5 together. We got ×2.0. Here's why.

**FP8 doesn't halve the step time.** bf16 runs at 63.7 tok/s × 54 GB ≈ 3.4 TB/s (72% of peak). FP8 runs at 88.5 tok/s × 29 GB (the FP8 checkpoint size) ≈ 2.6 TB/s (53%). The checkpoint isn't all FP8: the embeddings, LM head, vision encoder and MTP head stay in bf16. Of those, only the LM head is read on every plain decode step (embeddings are a single-row lookup, and the vision encoder only runs on images). The bigger factor is per-token costs that don't depend on weight precision: linear-attention state updates, attention, kernel launches and sampling. They stay the same and become a bigger share of a shorter step.

**MTP's step barely shrinks with FP8.** With *k* = 3 and acceptance *a*, one verification step yields 1 + k·a tokens on average:

- bf16: 1 + 3 × 0.427 = 2.28 tokens/step at a measured ×1.81 speed-up, so one MTP step costs **~1.26×** a plain step
- FP8: 1 + 3 × 0.450 = 2.35 tokens/step at only ×1.44 over plain FP8, so one MTP step costs **~1.64×** a plain FP8 step

In absolute terms, a plain step went from 15.7 ms (bf16) to 11.3 ms (FP8), 28% shorter. An MTP step went from 19.8 ms to 18.5 ms, only 7% shorter. The bf16 draft head and the precision-independent costs above make up much more of an MTP step, so FP8 has less to cut there. **Optimizations that shrink the same bottleneck compete with each other.** It's an obvious point in hindsight, and it's easy to forget when you're stacking tricks.

## Does FP8 hurt quality?

MTP is lossless by construction, but FP8 changes the numerics. I ran both FP8 + MTP and bf16 + MTP on two internal evaluation sets:

- **An agentic review task:** 192 real cases, each handled in a separate multi-turn agent episode with tools, and scored against labels from a human expert
- **A chat test set:** 200 pass/fail questions covering tool routing, counts and follow-ups

| Setup | Review: correct of 192 | Chat: passed of 200 | Review batch wall time |
|---|---|---|---|
| FP8 + MTP | **136** | 152 | **167 min** |
| bf16 + MTP | 132 | 156 | 177 min |

At first glance it looks like "FP8 wins review, bf16 wins chat." But look at the noise:

- FP8 and bf16 disagreed on 37 of 192 cases. Only FP8 was right on 12, only bf16 on 8 (sign test p ≈ 0.5).
- **Two bf16 runs with the same weights disagreed on 54 cases.** At temperature 1.0 over multi-turn agent episodes, a single run is noisy at about ±2–3%.

So the honest conclusion is **no measurable loss, at a resolution of a few percent.** To detect smaller differences I'd need about 3 repeats per setup. When you compare model variants on agentic evals, always measure the run-to-run variance of the *same* setup first. Without that number, you can't tell whether a 4-point gap means anything.

Also note the wall-time column. Total throughput went up 18% in the synthetic benchmark, but the agentic batch only got 6% faster. Agent episodes alternate model replies with tool calls and script execution, and those don't speed up. **Amdahl's law applies to agents too.**

## Running vLLM without Docker on an older driver

About half the day went into infrastructure. The host was an LXC container with no Docker and a CUDA 12.8 driver (570). Three problems came up, in this order:

1. **CUDA mismatch.** vLLM 0.29.0's default PyPI wheel targets CUDA 13.0, which a 570 driver can't run. The release also publishes a `+cu129` wheel, and CUDA 12.9 user space runs on a 12.8 driver thanks to minor-version compatibility.
2. **`Failed to find C compiler`.** Triton compiles a small C helper at startup. Fix: `apt-get install gcc`.
3. **`Could not find nvcc`.** FlashInfer was trying to JIT-compile its top-k/top-p sampling kernel, because the model's default sampling uses `top_k=20`. Fix: `VLLM_USE_FLASHINFER_SAMPLER=0` to fall back to vLLM's own sampler. Sampling is a negligible share of a decode step, and bf16 speed matched production.

DeepGEMM also complained about the missing CUDA toolkit, but vLLM quietly fell back to a Cutlass block-scaled FP8 kernel with no failure.

The full recipe:

```bash
uv venv --python 3.12 .venv && . .venv/bin/activate
uv pip install "https://github.com/vllm-project/vllm/releases/download/v0.29.0/vllm-0.29.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl" \
  --torch-backend=cu129
sudo apt-get install -y gcc
export VLLM_USE_FLASHINFER_SAMPLER=0

vllm serve Qwen/Qwen3.8-27B-FP8 --max-model-len 131072 \
  --gpu-memory-utilization 0.88 --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'

# check MTP acceptance
curl -s localhost:8000/metrics | grep -E 'spec_decode_num_(accepted|draft)_tokens_total'
```

## Limitations

- Small sample: 6 requests sequentially and one batch of 10 per setup. Non-MTP numbers vary by <1%, but MTP acceptance depends on the content, so real traffic may differ.
- `max_tokens` was 3000, while production replies run to 5–16k tokens. I didn't measure behavior at long context.
- `num_speculative_tokens` wasn't tuned. With ~0.43 acceptance, k=2 might give a similar speed-up with less wasted verification under load.
- FP8 quality was checked with one run per setup, which can only rule out a large loss.

## Takeaways

1. **If your model ships an MTP head, turn it on.** One flag gave ×1.8 single-request speed with the same output distribution. It's the cheapest large win available.
2. **FP8 is a good second step, not a multiplier.** +10% on top of MTP, +18% throughput under load, and ~23 GB less HBM for weights (the checkpoints are 52 and 29 GB on disk). No quality loss was measurable at our resolution.
3. **Do the bandwidth math first.** Bytes per token ÷ HBM bandwidth tells you the ceiling and which levers are worth pulling.
4. **The cheapest token is the one you don't generate.** Reasoning dominates our agent replies, and every token removed benefits from every speed-up above. Trimming unnecessary reasoning is my next experiment.

For our worst case, the 33 minutes of model time in that failed agent task now becomes **~17 minutes**, comfortably inside the 40-minute budget.

*Questions or a different result on your setup? Reach out on [LinkedIn](https://www.linkedin.com/in/kamil-gabdulkhakov-764b64432) or [X](https://x.com/realgkamil). I'm especially curious how MTP acceptance looks on other workloads.*
