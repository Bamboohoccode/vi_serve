---

  # How Big Should Your Batch Be? A Roofline Look at LLM Decoding

  Hi! Today we're going to figure out how to choose a batch size for LLM inference — and why,
  during decoding, your GPU spends most of its time *waiting* instead of *computing*.

  We'll do the math on **Qwen3-0.6B** running on an **NVIDIA T4**. A little arithmetic, I promise :>

  ---

  ## 1. Setup

  Notation:
  - **B** — batch size (number of sequences decoded together)
  - **L** — KV cache length (tokens already in the cache: prompt + tokens generated so far)

  Qwen3-0.6B config:

  | Parameter | Value |
  |---|---|
  | Hidden size | 1024 |
  | Layers | 28 |
  | Query heads | 16 |
  | KV heads (GQA) | 8 |
  | Head dim | 128 |
  | MLP intermediate size | 3072 |
  | Vocab size | 151,936 |

  T4 numbers (I measured them myself, spec values in parentheses):

  | | Measured | Spec |
  |---|---|---|
  | Memory bandwidth | 241 GB/s | 320 GB/s |
  | FP16 matmul throughput | 25 TFLOPS | 65 TFLOPS |
  | **Ridge point** | **~104 FLOPs/byte** | ~203 FLOPs/byte |

  > Always measure your own ceilings. The T4 is a 70 W card and throttles under load,
  > so the real ridge point is about half of the spec-sheet value.

  ---

  ## 2. Bytes moved per decode step

  Every decode step must stream **all the weights** from GPU memory to the compute units
  (they don't fit on-chip), plus **each sequence's KV cache**:

      Bytes = Weight_bytes + B × L × KV_tok + B × KV_tok
              (read once,    (read the cache)  (write the new token's K and V)
               shared by
               the whole batch)

  Where:

      Weight_bytes = 595,984,384 params × 2 bytes (FP16) ≈ 1.19 GB
      KV_tok       = 2 (K and V) × 28 layers × 8 KV heads × 128 head_dim × 2 bytes
                   = 114,688 bytes ≈ 112 KB per token

  Key point: **weights are read once per step no matter how big B is**, but the KV cache
  grows with both B and L.

  ---

  ## 3. FLOPs per decode step

  This depends on the architecture, so it's worth understanding layer by layer.

  ### Linear layers (they have weights)

  A matmul `[1, in] × [in, out]` costs `2 × in × out` FLOPs (one multiply + one add per weight).
  So for one token: **FLOPs = 2 × number of weight parameters**.

  Parameters per decoder layer:

      q_proj + k_proj + v_proj : 1024 × (2048 + 1024 + 1024) = 4,194,304
      o_proj                   : 2048 × 1024                 = 2,097,152
      gate_proj + up_proj      : 2 × 1024 × 3072             = 6,291,456
      down_proj                : 3072 × 1024                 = 3,145,728
                                                      total  = 15,728,640

  All layers plus the LM head:

      28 × 15,728,640 + 1024 × 151,936 = 595,984,384 params
      Linear FLOPs = 2 × 595,984,384 ≈ 1.19 GFLOPs per token

  ### Attention with the KV cache (no weights)

  `Q·Kᵀ` is `[1, 128] × [128, L]` and `softmax·V` is `[1, L] × [L, 128]`, each 2 × 128 × L FLOPs
  per head. With q = 16 heads × 128 = 2048:

      Attention FLOPs = 28 layers × 4 × q × L = 229,376 × L

  > GQA shares K/V between query heads, so it saves **bytes** — but every query head still does
  > its own dot products, so it doesn't save **FLOPs**.

  (Element-wise ops like SiLU, RMSNorm and RoPE add only ~0.1% of the FLOPs, so we ignore them.)

  ### Total

      FLOPs = B × (1.19e9 + 229,376 × L)

  ---

  ## 4. Arithmetic intensity: will we ever become compute-bound?

  The GPU is compute-bound only when

      AI = FLOPs / Bytes  >  ridge point (~104 on T4)

  Take L = 128:

      AI(B) = B × 1.221e9 / (1.19e9 + B × 1.48e7)

  | B | AI (FLOPs/byte) | Bound by |
  |---|---|---|
  | 1 | 1.0 | Memory (weights) |
  | 16 | 13.7 | Memory |
  | 64 | 36.5 | Memory (KV cache now > weights) |
  | 128 | 50.7 | Memory (KV cache) |
  | 512 | 71.3 | Memory (KV cache) |
  | ∞ | **82.6** | Memory — never reaches 104 |

  As B → ∞ the weights become irrelevant and AI approaches FLOPs-per-sequence / KV-bytes-per-sequence:

      lim AI = 1.221e9 / (114,688 × 129) ≈ 82.6  <  104

  **At L = 128, no batch size makes decoding compute-bound.**
  Each extra sequence brings 112 KB × L of KV cache to read, and that grows faster than
  the compute it adds.

  Doing the same for other context lengths:
  | L | Limit of AI | Compute-bound possible? |
  |---|---|---|
  | 0 | ~10,000 | Yes, from B ≈ 105 |
  | 50 | ~205 | Yes, but needs B ≈ 210 |
  | ~101 | ≈ 104 | The boundary |
  | 128 | 82.6 | No |
  | ~101 | ≈ 104 | The boundary |
  | 128 | 82.6 | No |
  | 1000 | ~12 | No |
  | → ∞ | 2 | No |

  ---

  ## 5. Takeaways

  1. **Decoding is memory-bound.** At B = 1 the GPU uses ~1% of its compute.
  2. **Batching is nearly free at first.** The weights are read once and shared, so throughput
     grows almost linearly with B while each step stays about the same length.
  3. **Past a certain point, the KV cache is the real bottleneck.** At realistic context lengths
     AI levels off below the ridge point. More batching still raises throughput, but every step
     gets slower (worse latency).
  4. **To go faster, move fewer bytes.** For example, an FP8 KV cache halves KV_tok and lifts the
     L = 128 limit to ~165, which is above the ridge point. That's why KV-cache quantization, GQA
     and MLA matter so much.

  So "how big should my batch be?" comes down to: **raise B until per-step latency hits your SLA**.
  You'll be memory-bound anyway, so the goal is to share each byte you read across as many
  sequences as your latency budget allows.

  *Next post: measuring how far real code is from this roofline (spoiler: very far, thanks to overhead).*

  ---
