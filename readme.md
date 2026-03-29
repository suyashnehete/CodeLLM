# CodeLLM

> A GPT-style transformer language model specialised for source code — train your own Copilot-style model from scratch.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Project Structure](#2-project-structure)
3. [Architecture](#3-architecture)
4. [Why Code Is Different from General Text](#4-why-code-is-different-from-general-text)
5. [System Requirements](#5-system-requirements)
6. [Installation](#6-installation)
7. [Training Data](#7-training-data)
8. [Data Preparation](#8-data-preparation)
9. [Training](#9-training)
10. [Resuming Training](#10-resuming-training)
11. [Generating Code](#11-generating-code)
12. [Model Presets](#12-model-presets)
13. [All Training Flags](#13-all-training-flags)
14. [Apple M1 Pro Guide](#14-apple-m1-pro-guide)
15. [Hardware Recommendations](#15-hardware-recommendations)
16. [Realistic Expectations](#16-realistic-expectations)
17. [Tips for Better Code Quality](#17-tips-for-better-code-quality)

---

## 1. Project Overview

CodeLLM is a decoder-only transformer trained exclusively on source code. It learns the patterns, idioms, and structure of programming languages and can complete function bodies, generate boilerplate, suggest variable names, and continue code given a partial file as context.

It is inspired by OpenAI Codex, DeepMind AlphaCode, and BigCode StarCoder — all of which use the same GPT-style decoder architecture trained on code-only datasets.

**What it can do after training:**

- Complete a function body given its signature and docstring
- Continue code from any partial file
- Generate repetitive boilerplate (CRUD operations, test cases, config files)
- Suggest variable names and common patterns within its training languages

**What it cannot do** (without much more compute):

- Understand natural language instructions (needs instruction tuning)
- Debug arbitrary code (needs reinforcement learning from execution feedback)
- Match GitHub Copilot quality (Copilot uses a much larger model trained on all of GitHub)

---

## 2. Project Structure

```
codellm/
├── model.py           # Transformer architecture — CodeLLM class, presets
├── train.py           # Training loop — mixed precision, checkpointing, DDP
├── prepare_data.py    # Tokenise code files / repos / HuggingFace datasets
├── generate.py        # Code completion — single prompt, file context, REPL
└── README.md          # This file
```

### What each file does

**`model.py`**
Defines `ModelConfig`, `CausalSelfAttention`, `FeedForward`, `TransformerBlock`, and `CodeLLM`. The model uses `cl100k_base` vocabulary (100,277 tokens) — the same tokenizer as GPT-4 and Codex — and longer context windows (2048–4096 tokens) suited to full function and class scope.

**`train.py`**
The training loop. Handles MPS / CUDA / CPU device setup, memory-mapped dataset loading, gradient accumulation, cosine LR schedule with warmup, mixed precision, and checkpoint saving. Multi-GPU via `torchrun`.

**`prepare_data.py`**
Three modes: scan a directory of source files recursively, tokenise a single merged text file, or download from a HuggingFace code dataset (StarCoder, CodeSearchNet). Uses `cl100k_base` tokenizer and inserts file separator tokens between documents.

**`generate.py`**
Code completion with three modes: single prompt, file context (reads the last N lines of a file as context), and an interactive REPL for iterative code generation.

---

## 3. Architecture

CodeLLM is a standard GPT-style decoder-only transformer with modifications tuned for code:

```
Code tokens (cl100k_base)
         │
         ▼
Token Embedding (vocab=100,277)
  +  Positional Embedding (context=2048)
         │
         ▼
┌──────────────────────────────┐
│    Transformer Block × N     │
│  ┌────────────────────────┐  │
│  │  Pre-LayerNorm         │  │
│  │  Causal Self-Attention │  │  ← sees only past tokens (autoregressive)
│  │  + Residual connection │  │
│  ├────────────────────────┤  │
│  │  Pre-LayerNorm         │  │
│  │  FeedForward (GELU)    │  │
│  │  + Residual connection │  │
│  └────────────────────────┘  │
└──────────────────────────────┘
         │
         ▼
Final LayerNorm
         │
         ▼
LM Head → logits over 100,277 vocab tokens
         │
         ▼
Next token (next character / identifier / keyword / operator)
```

### Key design decisions for code

| Component           | Choice                       | Why it matters for code                                 |
| ------------------- | ---------------------------- | ------------------------------------------------------- |
| Tokenizer           | `cl100k_base` (100K vocab)   | Handles identifiers, operators, indentation efficiently |
| Context length      | 2048–4096 tokens             | Fits full function bodies and class definitions         |
| Temperature default | 0.4 (lower than general LLM) | Code must be syntactically valid — less randomness      |
| Top-k default       | 40 (tighter)                 | Fewer valid next tokens in code than natural language   |
| Pre-LayerNorm       | Yes                          | More stable training, standard in modern code models    |
| Weight tying        | Yes                          | Embedding and LM head share weights — saves ~30% params |

---

## 4. Why Code Is Different from General Text

Understanding these differences explains every design choice in this project.

**Tokenizer matters more.** Code identifiers like `get_user_by_id` tokenise very differently in `gpt2` vs `cl100k_base`. The GPT-4 tokenizer was trained on code-heavy data and handles camelCase, snake_case, operators, and indentation far more efficiently — meaning more actual code fits in the same context window.

**Context must be longer.** A natural language sentence is 15–25 tokens. A python3 function with docstring and body is 150–500 tokens. A full class is 500–2000 tokens. Using a 256-token context (general LLM default) would mean the model never sees a complete function during training. This model uses 2048 tokens minimum.

**Lower temperature for generation.** In natural language, many continuations are valid — "The cat sat on the..." could end with mat, chair, floor, etc. In code, given `if x > 0:`, the next line must be indented and syntactically valid. Lower temperature (0.2–0.6) keeps the model in the high-probability region of valid syntax.

**File boundaries matter.** Code files have structure: imports at the top, class definitions, helper functions at the bottom. The model needs to see these boundaries to learn that `import` statements come before function definitions. The `# ===== NEW FILE =====` separator token teaches this structure.

**Indentation is semantic.** In python3 especially, indentation is not cosmetic — it defines scope. The tokenizer and model must preserve it exactly. `cl100k_base` handles python3 indentation tokens better than `gpt2`.

---

## 5. System Requirements

### Minimum

- python3 3.10+
- 8 GB RAM
- Any modern CPU (slow but functional for `tiny` preset)

### Recommended (Apple M1 Pro)

- python3 3.10 or 3.11
- macOS 13 (Ventura) or later
- Apple M1 Pro / M2 / M3 with 16–32 GB unified memory
- PyTorch 2.0+

### For faster training (CUDA)

- NVIDIA GPU with 8 GB+ VRAM
- CUDA 11.8 or 12.1
- Linux recommended for multi-GPU

---

## 6. Installation

### Step 1 — Clone or download the project

```bash
git clone https://github.com/suyashnehete/codellm.git
cd codellm
```

### Step 2 — Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

### Step 3 — Install PyTorch

**Apple Silicon (M1/M2/M3):**

```bash
pip3 install torch torchvision torchaudio
```

MPS support is built in since PyTorch 1.12. No extra steps needed.

**NVIDIA GPU — CUDA 12.1:**

```bash
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**NVIDIA GPU — CUDA 11.8:**

```bash
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**CPU only:**

```bash
pip3 install torch torchvision torchaudio
```

### Step 4 — Install remaining dependencies

```bash
pip3 install tiktoken numpy datasets
```

### Step 5 — Verify the installation

```bash
python3 - <<'EOF'
import torch
import tiktoken

print("PyTorch:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())
print("CUDA available:", torch.cuda.is_available())

enc = tiktoken.get_encoding("cl100k_base")
tokens = enc.encode("def hello_world():\n    print('Hello, World!')")
print(f"Tokenizer OK — 'def hello_world()...' = {len(tokens)} tokens")
EOF
```

Expected output on M1:

```
PyTorch: 2.x.x
MPS available: True
CUDA available: False
Tokenizer OK — 'def hello_world()...' = 14 tokens
```

### Step 6 — Smoke test (no data needed)

```bash
python3 train.py --preset tiny --max_iters 100
```

Expected output:

```
CodeLLM | 7,048,192 parameters | context=512 | vocab=100277
No --data_path provided. Using DummyDataset (random tokens).
iter      0 | loss 11.5163 | lr 0.00e+00 | 3,921 tok/s
iter     10 | loss 11.4891 | lr 4.00e-06 | 4,102 tok/s
...
Training complete.
```

> Note: Initial loss is ~11.5 because ln(100277) ≈ 11.5. This is normal — the model starts with a uniform distribution over the larger vocabulary.

---

## 7. Training Data

The training data is the most important decision you will make. Everything else is architecture and hyperparameters.

### Best option: StarCoder data (python3)

`bigcode/starcoderdata` is the dataset used to train StarCoder — one of the best open-source code models. It contains 80+ programming languages scraped from GitHub with permissive licenses.

For an Mac, download python3 only (the richest and most consistent language):

```bash
python3 prepare_data.py \
  --mode hf \
  --hf_dataset bigcode/starcoderdata \
  --hf_lang python3 \
  --hf_limit 200000 \
  --output tokens.bin
```

200,000 python3 files gives you ~300–500M tokens — a solid amount for the `small` preset on M1.

### Other strong datasets

| Dataset              | Language               | Tokens (200k files) | HuggingFace ID           |
| -------------------- | ---------------------- | ------------------- | ------------------------ |
| StarCoder python3    | python3                | ~400M               | `bigcode/starcoderdata`  |
| StarCoder JavaScript | JavaScript             | ~350M               | `bigcode/starcoderdata`  |
| StarCoder TypeScript | TypeScript             | ~300M               | `bigcode/starcoderdata`  |
| StarCoder Go         | Go                     | ~250M               | `bigcode/starcoderdata`  |
| StarCoder Rust       | Rust                   | ~200M               | `bigcode/starcoderdata`  |
| CodeSearchNet        | Py/Java/JS/PHP/Go/Ruby | ~150M               | `code_search_net`        |
| GitHub Code          | Multi                  | ~500M+              | `codeparrot/github-code` |

### Multi-language training

To train a model that handles multiple languages, download each separately and merge the token files:

```bash
# Download python3
python3 prepare_data.py --mode hf --hf_lang python3 --hf_limit 150000 --output python3.bin

# Download JavaScript
python3 prepare_data.py --mode hf --hf_lang javascript --hf_limit 100000 --output javascript.bin

# Download TypeScript
python3 prepare_data.py --mode hf --hf_lang typescript --hf_limit 100000 --output typescript.bin

# Merge all into one training file
python3 - <<'EOF'
import numpy as np

files = ["python3.bin", "javascript.bin", "typescript.bin"]
arrays = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
merged = np.concatenate(arrays)
merged.tofile("tokens.bin")

for f, a in zip(files, arrays):
    print(f"{f}: {len(a):,} tokens")
print(f"Merged: {len(merged):,} tokens")
EOF
```

### Train on your own codebase

If you want a model specialised on your own company's code style, libraries, or domain:

```bash
# Scan a directory of source files recursively
python3 prepare_data.py \
  --mode dir \
  --input /path/to/your/repos \
  --output tokens.bin \
  --max_file_kb 300

# Check how many tokens you collected
python3 -c "
import numpy as np
d = np.memmap('tokens.bin', dtype=np.uint16, mode='r')
print(f'{len(d):,} tokens  ({len(d)/1e6:.1f}M)')
"
```

Supported file extensions when scanning directories:

```
python3:      .py
JavaScript:  .js .jsx
TypeScript:  .ts .tsx
Go:          .go
Rust:        .rs
C/C++:       .c .cpp .h
Java:        .java
Kotlin:      .kt
Swift:       .swift
Ruby:        .rb
PHP:         .php
Shell:       .sh .bash
SQL:         .sql
Web:         .html .css
Config:      .yaml .yml .toml .json
Docs:        .md
```

### How much data do you need?

| Goal                        | Tokens | Files (python3 avg) |
| --------------------------- | ------ | ------------------- |
| Smoke test                  | Any    | Even 100 files      |
| Learn python3 syntax        | ~50M   | ~30,000 files       |
| Learn idioms and patterns   | ~200M  | ~120,000 files      |
| Solid single-language model | ~500M  | ~300,000 files      |
| Strong multi-language model | ~2B+   | 1M+ files           |

---

## 8. Data Preparation

### Option A — HuggingFace dataset (recommended for beginners)

```bash
# python3 only — best starting point
python3 prepare_data.py \
  --mode hf \
  --hf_dataset bigcode/starcoderdata \
  --hf_lang python3 \
  --hf_limit 200000 \
  --output tokens.bin
```

```bash
# JavaScript
python3 prepare_data.py \
  --mode hf \
  --hf_lang javascript \
  --hf_limit 150000 \
  --output js_tokens.bin
```

```bash
# CodeSearchNet (python3 + docstrings — great for learning function-level code)
python3 prepare_data.py \
  --mode hf \
  --hf_dataset code_search_net \
  --hf_lang python3 \
  --hf_limit 500000 \
  --output tokens.bin
```

### Option B — Your own repository or directory

```bash
# Scan a local repo
python3 prepare_data.py \
  --mode dir \
  --input ./my-project \
  --output tokens.bin

# Scan multiple repos
python3 prepare_data.py \
  --mode dir \
  --input /path/to/all/repos \
  --output tokens.bin \
  --max_file_kb 200   # skip files >200KB (likely generated/minified)
```

### Option C — From a merged text file

If you have already merged your code into a single file:

```bash
# Find and merge all python3 files
find /path/to/repos -name "*.py" | xargs cat > all_python3.txt

# Tokenise it
python3 prepare_data.py \
  --mode file \
  --input all_python3.txt \
  --output tokens.bin
```

### Verify your token file

```bash
python3 - <<'EOF'
import numpy as np

d = np.memmap("tokens.bin", dtype=np.uint16, mode="r")
print(f"Total tokens : {len(d):,}  ({len(d)/1e6:.1f}M)")
print(f"Min token id : {d.min()}")
print(f"Max token id : {d.max()}")
print(f"Invalid tokens (>100276) : {(d > 100276).sum()}")
EOF
```

---

## 9. Training

### Basic training command

```bash
python3 train.py --preset small --data_path tokens.bin
```

### Recommended command for Apple

```bash
python3 train.py \
  --preset small \
  --data_path tokens.bin \
  --dtype float32 \
  --batch_size 4 \
  --grad_accum 8 \
  --max_iters 100000 \
  --warmup_iters 500 \
  --eval_interval 1000 \
  --ckpt_interval 5000 \
  --out_dir runs/codellm_m1
```

### Recommended command for NVIDIA GPU (single)

```bash
python3 train.py \
  --preset small \
  --data_path tokens.bin \
  --dtype bfloat16 \
  --batch_size 12 \
  --grad_accum 4 \
  --max_iters 100000 \
  --compile \
  --out_dir runs/codellm_gpu
```

### Multi-GPU training (NVIDIA, 4 GPUs)

```bash
torchrun --nproc_per_node=4 train.py \
  --preset medium \
  --data_path tokens.bin \
  --dtype bfloat16 \
  --batch_size 8 \
  --grad_accum 2 \
  --max_iters 100000 \
  --compile \
  --out_dir runs/codellm_multigpu
```

### What training output looks like

```
CodeLLM | 89,714,688 parameters | context=2048 | vocab=100277
iter      0 | loss 11.5163 | lr 0.00e+00 | 892 tok/s
iter     10 | loss 11.2841 | lr 4.00e-06 | 934 tok/s
iter    500 | loss 6.4312  | lr 1.00e-04 | 941 tok/s
iter   1000 | loss 4.8821  | lr 2.00e-04 | 938 tok/s
  >> val loss: 4.7234
iter   5000 | loss 3.2419  | lr 2.00e-04 | 940 tok/s
  >> val loss: 3.1882
  >> saved checkpoint: runs/codellm_m1/ckpt_0005000.pt
```

Loss starts at ~11.5 (random over 100k vocab). Below 3.0 the model starts generating syntactically plausible code. Below 2.5 it produces recognisable python3/JS patterns.

---

## 10. Resuming Training

```bash
# Find your latest checkpoint
ls -lt runs/codellm_m1/*.pt | head -3

# Resume training
python3 train.py \
  --resume runs/codellm_m1/ckpt_0050000.pt \
  --preset small \
  --data_path tokens.bin \
  --dtype float32 \
  --batch_size 4 \
  --grad_accum 8 \
  --max_iters 100000 \
  --out_dir runs/codellm_m1
```

The optimizer state is fully saved in the checkpoint — training continues exactly where it left off, including the learning rate schedule position.

---

## 11. Generating Code

### Complete a function signature

```bash
python3 generate.py \
  --ckpt runs/codellm_m1/ckpt_0100000.pt \
  --prompt "def binary_search(arr: list, target: int) -> int:" \
  --max_new_tokens 200 \
  --temperature 0.4
```

### Complete from a docstring

```bash
python3 generate.py \
  --ckpt runs/codellm_m1/ckpt_0100000.pt \
  --prompt "def merge_sort(arr):
    \"\"\"
    Sort a list using the merge sort algorithm.
    Returns a new sorted list without modifying the original.
    \"\"\"" \
  --temperature 0.3 \
  --max_new_tokens 300
```

### Continue from a file (uses last 30 lines as context)

```bash
python3 generate.py \
  --ckpt runs/codellm_m1/ckpt_0100000.pt \
  --prompt_file mycode.py \
  --context_lines 30 \
  --max_new_tokens 150
```

### Interactive REPL mode

```bash
python3 generate.py \
  --ckpt runs/codellm_m1/ckpt_0100000.pt \
  --interactive
```

In interactive mode, type your prompt and press Enter twice to generate. Type `quit` to exit.

```
>>> def quicksort(arr):
...     # Sort in-place using quicksort algorithm
...
[model generates the function body]
```

### Show the prompt alongside the completion

```bash
python3 generate.py \
  --ckpt runs/codellm_m1/ckpt_0100000.pt \
  --prompt "class Stack:" \
  --show_prompt \
  --temperature 0.4 \
  --max_new_tokens 300
```

### Temperature guide for code

| Temperature | Use case                                                         |
| ----------- | ---------------------------------------------------------------- |
| 0.1–0.3     | Near-deterministic. Best for completing obvious patterns.        |
| 0.4–0.6     | Balanced. Good general-purpose code completion.                  |
| 0.7–0.9     | More creative. Useful for exploring alternative implementations. |
| 1.0+        | Very random. Often produces invalid syntax.                      |

---

## 12. Model Presets

Code presets use longer context windows than general LLM presets to handle full function and class scope.

| Preset   | Parameters | d_model | Layers | Heads | Context | Min RAM |
| -------- | ---------- | ------- | ------ | ----- | ------- | ------- |
| `tiny`   | ~8M        | 128     | 4      | 4     | 512     | 2 GB    |
| `small`  | ~100M      | 512     | 8      | 8     | 2048    | 8 GB    |
| `medium` | ~130M      | 768     | 12     | 12    | 2048    | 16 GB   |
| `large`  | ~400M      | 1024    | 24     | 16    | 4096    | 40 GB   |

> Parameters are slightly higher than the general LLM presets because `cl100k_base` has a larger vocabulary (100,277 vs 50,257), which increases the embedding and LM head sizes.

### Custom config

Edit `ModelConfig` in `model.py`:

```python3
cfg = ModelConfig(
    vocab_size=100277,       # always 100277 for cl100k_base
    context_length=2048,     # longer = sees more code, needs more RAM
    d_model=256,
    n_heads=8,
    n_layers=6,
    d_ff=1024,
    dropout=0.1,
    learning_rate=2e-4,      # slightly lower than general LLM
)
```

---

## 13. All Training Flags

| Flag               | Default     | Description                                                               |
| ------------------ | ----------- | ------------------------------------------------------------------------- |
| `--preset`         | `tiny`      | Model size: `tiny` / `small` / `medium` / `large`                         |
| `--data_path`      | None        | Path to tokenised `.bin` file. Omit for smoke test.                       |
| `--out_dir`        | `runs/`     | Directory to save checkpoints                                             |
| `--max_iters`      | `10000`     | Total training iterations                                                 |
| `--batch_size`     | `8`         | Micro-batch size per GPU. Use `4` on M1.                                  |
| `--grad_accum`     | `4`         | Gradient accumulation steps. Effective batch = `batch_size × grad_accum`. |
| `--warmup_iters`   | `200`       | Steps for linear LR warmup                                                |
| `--lr_decay_iters` | `max_iters` | Step at which LR reaches minimum                                          |
| `--min_lr`         | `1e-5`      | Minimum LR after cosine decay                                             |
| `--log_interval`   | `10`        | Print training loss every N steps                                         |
| `--eval_interval`  | `500`       | Compute validation loss every N steps                                     |
| `--eval_iters`     | `100`       | Batches to average for validation loss                                    |
| `--ckpt_interval`  | `1000`      | Save checkpoint every N steps                                             |
| `--resume`         | None        | Path to `.pt` checkpoint to resume from                                   |
| `--dtype`          | `bfloat16`  | Precision: `float32` (M1) / `float16` / `bfloat16` (NVIDIA)               |
| `--compile`        | off         | `torch.compile()` for ~2× speedup. Do NOT use on M1.                      |

---

## 14. Apple Guide

### Enable MPS (auto-detected, no setup needed)

Verify MPS is working:

```bash
python3 - <<'EOF'
import torch
print("MPS available:", torch.backends.mps.is_available())
t = torch.randn(3, 3).to("mps")
print("Tensor device:", t.device)
EOF
```

### Performance by preset (code models are slower than general LLMs)

Code models are slower per step than general LLMs because the larger vocabulary (100k vs 50k) makes the embedding and LM head operations twice as expensive.

| Preset | RAM used | Speed        | 100k iters  | Tokens seen |
| ------ | -------- | ------------ | ----------- | ----------- |
| tiny   | ~3 GB    | ~3,000 tok/s | ~2.5 hours  | ~80M        |
| small  | ~9 GB    | ~900 tok/s   | ~60 hours   | ~500M       |
| medium | ~18 GB   | ~300 tok/s   | ~180+ hours | ~500M       |
| large  | OOM      | —            | —           | —           |

### Recommended M1 training command

```bash
python3 train.py \
  --preset small \
  --data_path tokens.bin \
  --dtype float32 \
  --batch_size 4 \
  --grad_accum 8 \
  --max_iters 100000 \
  --warmup_iters 500 \
  --ckpt_interval 5000 \
  --out_dir runs/codellm_m1
```

### M1 rules

```
✅  --dtype float32    Always. bfloat16 is not supported on MPS.
✅  --batch_size 4     Small micro-batch. Compensate with --grad_accum 8.
✅  caffeinate         Prevent sleep during long training runs.
❌  --compile          Not supported on MPS.
❌  torchrun           M1 is single-GPU only.
❌  --dtype bfloat16   Will error or produce NaN on MPS.
```

### Training across multiple nights

```bash
# Prevent sleep (40 hours)
caffeinate -t 144000 &

# Start training
python3 train.py \
  --preset small \
  --data_path tokens.bin \
  --dtype float32 \
  --batch_size 4 \
  --grad_accum 8 \
  --max_iters 100000 \
  --ckpt_interval 5000 \
  --out_dir runs/codellm_m1

# Next night — resume
python3 train.py \
  --resume runs/codellm_m1/ckpt_0050000.pt \
  --preset small \
  --data_path tokens.bin \
  --dtype float32 \
  --batch_size 4 \
  --grad_accum 8 \
  --max_iters 100000 \
  --out_dir runs/codellm_m1
```

---

## 15. Hardware Recommendations

| Hardware          | Best preset | dtype    | compile | Speed estimate |
| ----------------- | ----------- | -------- | ------- | -------------- |
| Apple M1 Pro 32GB | small       | float32  | No      | ~900 tok/s     |
| Apple M2 Max 96GB | medium      | float32  | No      | ~2,000 tok/s   |
| RTX 3080 (10GB)   | small       | bfloat16 | Yes     | ~8,000 tok/s   |
| RTX 3090 (24GB)   | medium      | bfloat16 | Yes     | ~15,000 tok/s  |
| RTX 4090 (24GB)   | medium      | bfloat16 | Yes     | ~22,000 tok/s  |
| A100 (40GB)       | large       | bfloat16 | Yes     | ~50,000 tok/s  |
| 4× RTX 3090       | large       | bfloat16 | Yes     | ~55,000 tok/s  |

---

## 16. Realistic Expectations

### What a small model trained on M1 can do

| Task                                      | small preset, 100k iters       |
| ----------------------------------------- | ------------------------------ |
| Correct python3 indentation               | Yes                            |
| Valid function structure                  | Yes                            |
| Common idioms (list comprehensions, etc.) | Yes — if in training data      |
| Completing boilerplate (getters, CRUD)    | Yes                            |
| Generating import statements              | Yes                            |
| Writing correct logic                     | Sometimes                      |
| Complex algorithms                        | Rarely                         |
| Natural language instruction following    | No — needs fine-tuning         |
| Debugging                                 | No                             |
| Matching GitHub Copilot quality           | No — Copilot uses a 12B+ model |

### Interpreting validation loss for code

| Val Loss | What it means                               |
| -------- | ------------------------------------------- |
| 11.5     | Untrained — random over 100k vocab          |
| 7–9      | Learning token co-occurrence in code        |
| 5–6      | Learning keyword and identifier patterns    |
| 3–4      | Generating syntactically plausible code     |
| 2.5–3    | Recognisable python3/JS patterns and idioms |
| < 2.5    | Strong single-language model                |

### Tokens per step vs quality

Code models need to see more tokens per update step than general LLMs because code is denser and more structured. Effective batch size of 32–64 sequences × 2048 tokens = 65k–130k tokens per step is a good target.

---

## 17. Tips for Better Code Quality

**Train on one language first.** A model trained on 500M python3 tokens will write better python3 than one trained on 100M tokens each of 5 languages. Specialise first, then add languages.

**Filter out generated and minified files.** Use `--max_file_kb 200` in directory mode. Files larger than 200KB are almost always generated (protobuf, minified JS, vendored dependencies) and hurt training.

**Include test files.** Test files (pytest, jest, etc.) teach the model the relationship between function signatures and their expected behaviour — a surprisingly useful signal.

**Include docstrings.** If your training data has docstrings paired with function bodies, the model learns the structure of well-documented code. CodeSearchNet is excellent for this.

**Longer context is better for code.** If you have the RAM, use the `medium` preset's 2048-token context over `small`'s. Code patterns like function-calling convention require seeing the function definition and its callers in the same window.

**Low temperature for evaluation.** Always evaluate your model at `--temperature 0.2` first. If the code is already broken at low temperature, higher temperature won't fix it — you need more training.

**Watch for memorisation.** If val loss is much higher than train loss, the model is memorising training files rather than generalising. Add more diverse data or increase dropout slightly.

---

## Acknowledgements

Architecture based on:

- [nanoGPT](https://github.com/karpathy/nanoGPT) by Andrej Karpathy
- [StarCoder](https://arxiv.org/abs/2305.06161) — Li et al., 2023
- [Codex](https://arxiv.org/abs/2107.03374) — Chen et al., 2021
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al., 2017

Training data from [BigCode StarCoder](https://huggingface.co/datasets/bigcode/starcoderdata) and [CodeSearchNet](https://huggingface.co/datasets/code_search_net).

---

_CodeLLM — Your own Copilot, trained from scratch._
