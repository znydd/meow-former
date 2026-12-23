# meow-former — Research & Engineering Plan

## 1. Research Goal

Run a scientifically controlled, parameter-matched pretraining comparison between **GPT-2 (2019)** and **modern 2025–2026 architectures**—specifically **Qwen 3** (modern pure Transformer control) and **Liquid AI's Mini-LFM3** (tri-hybrid gated convolution + sliding-window + global attention), followed by **Sparse MoE**—trained from scratch on a single **RTX 3060 (12 GB)** using **FineWeb-Edu**.

### Verified Hardware & Baseline Performance
- **GPU:** NVIDIA GeForce RTX 3060 (12 GB VRAM, Ampere `sm_86`, native `bf16` & TF32)
- **Stack:** PyTorch `2.11.0+cu128`, `uv`, Python `3.12.3`
- **Measured `64M` GPT-2 speed (`batch_size=8, ctx=1024, bf16, SDPA`):**
  - **Params:** `64,085,504` total (`37.8M` non-embedding)
  - **Peak VRAM:** `6.88 GB / 12 GB`
  - **Throughput:** `30,894 tok/s` eager (~`38–42K tok/s` with `torch.compile: true`)
  - **200M-token fast-track runtime:** `~1.4 hrs/model` (`compile: true`) | **500M-token full run:** `~3.5 hrs/model`

---

## 2. Locked 64M Parameter-Matched Architecture Ladder

All 3 primary models share the **exact same dataset (`FineWeb-Edu`), tokenizer (`gpt2` BPE, `50,257`), `n_layers=12`, `emb_dim=512`, `context_length=1024`, tied embeddings, `drop_rate=0.0`, and training hyperparameters**—matching both total and non-embedding parameter counts within **`< 0.4%`**:

| # | Model | Role in Experiment | Total Params | Non-Emb Params | Key Architectural Differences |
| :- | :--- | :--- | :--- | :--- | :--- |
| **1** | **GPT-2** *(2019)* | Classic Transformer baseline | **`64.1M`** | `37.8M` | Pre-LayerNorm, Learned Pos Emb, MHA (`8H, d_k=64`), GELU (`d_ff=2048`), `qkv_bias=True` |
| **2** | **Qwen 3** *(Modern Dense)* | Pure-Attention modern control | **`64.3M`** | `38.5M` | Pre-RMSNorm, RoPE, GQA (`8Q / 2KV`), **QK-RMSNorm**, SwiGLU (`d_ff=1664`) |
| **3** | **Mini-LFM3** *(2026 Tri-Hybrid)* | Post-Transformer hybrid challenger | **`64.3M`** | `38.6M` | **6 Gated Short-Conv (`k=7`) + 3 Sliding-Window GQA (`w=256`) + 3 Global GQA**, QK-RMSNorm, per-head gating, partial RoPE, sandwich RMSNorm, SwiGLU (`d_ff=1536`) |
| **4** | **Sparse MoE** *(Phase 5)* | Dense vs. Sparse scaling study | Matched active or total | — | Fine-grained Top-K SwiGLU experts + shared expert, aux-loss or aux-loss-free balancing via `BaseLM.post_step_update()` |

### Why This 3-Model Ladder Is Scientifically Defensible
- Comparing **GPT-2 → Qwen 3 → Mini-LFM3** isolates *two* separate effects:
  1. **GPT-2 → Qwen 3:** How much comes from modern pure-Transformer upgrades (`RMSNorm + RoPE + GQA + QK-Norm + SwiGLU`).
  2. **Qwen 3 → Mini-LFM3:** How much comes from replacing 50% of attention layers with **Gated Short Convolutions** and 25% with **Sliding-Window Attention** (in both validation loss AND tokens/sec / long-context VRAM).
- **12 layers** cleanly mirrors LFM3-1.7B's 24-layer ratio (`13 Conv : 5 SWA : 6 Global` → `6 Conv : 3 SWA : 3 Global`), and **`context_length=1024`** gives `window_size=256` real local-vs-global separation.

---

## 3. Project Folder Structure

```text
meow-former/
├── pyproject.toml                    # uv project + explicit PyTorch cu128 index
├── .gitignore                        # ignores runs/, data/processed/, draft/
├── docs/
│   ├── plan.md                       # this research & engineering plan
│   ├── gpt2_architecture.html        # interactive original GPT-2 architecture blueprint
│   └── codebase_explorer.html        # interactive call-tree & I/O contract explorer
├── configs/
│   └── gpt2_64m.yaml                 # locked 64M baseline config (200M fast-track)
├── data/
│   ├── raw/                          # local sanity text (the-verdict.txt)
│   ├── processed/                    # gitignored <dataset>__<tokenizer>/{train.bin, val.bin, meta.json}
│   ├── tokenizers/                   # tiktoken wrapper + build_tokenizer() registry
│   ├── prepare.py                    # streaming HF or local offline tokenization
│   └── dataset.py                    # vectorized np.memmap loader + deterministic val iterator
├── models/
│   ├── __init__.py                   # MODEL_REGISTRY + build_model(cfg)
│   ├── base.py                       # BaseLM (ce_loss vs aux_loss, active_parameters, post_step_update)
│   ├── components/                   # reusable atomic primitives (norm, attention, ffn; later pos_emb, conv, moe)
│   └── gpt2.py                       # authentic GPT-2 (+ future qwen3.py, lfm3.py, moe.py)
├── engine/
│   ├── trainer.py                    # TF32, bf16 AMP, torch.compile, grad accum, fused AdamW, atomic ckpts
│   ├── evaluator.py                  # deterministic val_ce_loss, val_ppl, val_bpb
│   └── generate.py                   # inference_mode greedy / temperature / top-k / top-p sampling
├── scripts/
│   ├── train.py                      # uv run python -m scripts.train --config ... [--resume ...]
│   ├── eval.py                       # uv run python -m scripts.eval --ckpt ... [--data-dir ...]
│   └── sample.py                     # uv run python -m scripts.sample --ckpt ... --prompt "..."
├── runs/                             # gitignored outputs: best.pt, last.pt, metrics.jsonl, config.yaml
└── draft/                            # gitignored scratch diagrams & codebase explorer
```

---

## 4. Training & Base-Model Evaluation Protocol

### Shared Training Budget (`configs/gpt2_64m.yaml`)
- **Primary Corpus:** `HuggingFaceFW/fineweb-edu` (`sample-10BT`), pre-tokenized once into `data/processed/fineweb_edu__gpt2/`.
- **Fast Hypothesis Track:** `200M` unique tokens (`batch_size=8`, `grad_accum_steps=4` → `32,768 tok/step`, `max_steps=6104`, `warmup_steps=300`, `max_lr=6e-4`, `min_lr=6e-5`, `weight_decay=0.1` on 2D+ only, `betas=[0.9, 0.95]`, `grad_clip=1.0`, `drop_rate=0.0`, `seed=42`).
- **Power-Cut Safety:** `eval_every: 250` (~every 3.5 min) writes `last.pt` atomically (`tmp` + `os.replace`) so interrupted runs resume seamlessly via `--resume`.
- **Scale-Up Track (after hypothesis validation):** Extend to `500M–1.0B` tokens if the 200M findings merit a full paper-grade run.

### Base-Model Evaluation Suite *(Zero-Shot Log-Likelihood — No SFT / Chat)*
1. **In-Domain Validation:** Held-out `FineWeb-Edu` `val_ce_loss` & `val_bpb` plotted against **both Tokens Seen** (sample efficiency) and **Wall-Clock Time** (compute efficiency).
2. **Out-of-Distribution (OOD) Perplexity:** Zero-shot evaluation via `scripts/eval.py --data-dir ...` on **`WikiText-103`** (encyclopedic) and **`LAMBADA`** (long-range paragraph comprehension).
3. **Zero-Shot Log-Likelihood Benchmarks:** **`BLiMP`** (67 linguistic minimal pairs — clean signal at 64M) + **`PIQA`**, **`SciQ`**, **`ARC-Easy`**, **`HellaSwag`**.
4. **Architecture Stress Tests:** Context-length extrapolation (`512`, `1024`, `2048`) + throughput (`tok/s`) and peak VRAM profiling.

---

## 5. Execution Roadmap & Status

### Phase 0 — Environment & Project Structure *(Done)*
- [x] Create modular folder structure (`configs/`, `data/`, `models/components/`, `engine/`, `scripts/`, `runs/`, `docs/`).
- [x] Configure `.gitignore` (`runs/`, `data/processed/`, `draft/`).
- [x] Configure `uv` with explicit PyTorch `cu128` index (`PyTorch 2.11.0+cu128`, verified RTX 3060 `bf16: True`).

### Phase 1 — Generalized GPT-2 Baseline & Full Pipeline *(Done)*
- [x] Implement fused `LayerNorm`, fixed `GELU`/`FeedForward`, and fused-QKV FlashAttention SDPA `MultiHeadAttention`.
- [x] Implement `BaseLM`, authentic `GPT2Model` (Pre-LN, `qkv_bias=True`, weight tying, `0.02/√(2N)` residual init), and `MODEL_REGISTRY`.
- [x] Implement `TiktokenTokenizer`, streaming `data/prepare.py`, and vectorized `MemmapDataLoader`.
- [x] Implement `Trainer` (TF32, `bf16`, `torch.compile`, grad accum, fused AdamW, atomic checkpoints, `--resume`), `evaluate` (CE/PPL/BPB), `generate`, and CLI scripts.
- [x] Lock `configs/gpt2_64m.yaml` and benchmark live RTX 3060 speed (`30.9K tok/s` eager, `6.88 GB` VRAM).

### Phase 2 — Run GPT-2 64M Baseline *(Next)*
- [ ] Prepare `FineWeb-Edu` shard (`data/processed/fineweb_edu__gpt2/`).
- [ ] Train `gpt2_64m_fineweb_edu_200m` (~1.4 hrs) and verify loss curve + text sampling.

### Phase 3 — Qwen 3 (64.3M Pure-Transformer Control)
- [ ] Add `RMSNorm` (`norm.py`), `RoPE` (`pos_emb.py`), `SwiGLU` (`ffn.py`), and `GroupedQueryAttention` with `QK-RMSNorm` (`attention.py`).
- [ ] Implement `models/qwen3.py`, register `"qwen3"`, add `configs/qwen3_64m.yaml`, and train on identical 200M tokens.

### Phase 4 — Mini-LFM3 (64.3M Tri-Hybrid Challenger)
- [ ] Add causal **Gated Short Convolution (`k=7`)**, **Sliding-Window GQA (`w=256`)**, per-head attention gating, partial RoPE, and sandwich RMSNorm in `models/components/`.
- [ ] Implement `models/lfm3.py` (`6 Conv + 3 SWA + 3 Global`), register `"lfm3"`, add `configs/lfm3_64m.yaml`, and train on identical 200M tokens.

### Phase 5 — Evaluation, Analysis & Optional MoE / 500M–1B Scale-Up
- [ ] Run OOD (`WikiText-103`, `LAMBADA`), `BLiMP` / `PIQA` / `SciQ`, context extrapolation, and speed/VRAM comparisons.
- [ ] Plot `val_ce_loss` & `val_bpb` vs. Tokens and vs. Wall-Clock Time; decide whether to scale up to 500M–1B tokens and add Sparse MoE (`models/components/moe.py`).
