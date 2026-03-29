"""
CodeLLM: A GPT-style Code Language Model
-----------------------------------------
Architecture inspired by GPT-2 / Codex / StarCoder.
Specialised for source code generation and completion
across Python, JavaScript, TypeScript, Go, Rust, and more.

Key differences from a general LLM:
  - Longer context window (2048–4096 tokens) for full function/class scope
  - Code-aware tokenizer (tiktoken cl100k_base used by GPT-4 / Codex)
  - Presets tuned for code density and indentation patterns
  - Lower temperature defaults for deterministic, syntactically correct output
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class ModelConfig:
    # Vocabulary — cl100k_base (GPT-4 / Codex tokenizer) handles code better than gpt2
    # It tokenizes identifiers, operators, and indentation more efficiently
    vocab_size: int = 100277       # cl100k_base vocab size (tiktoken)
    context_length: int = 2048     # Longer context for full functions/classes
    d_model: int = 768             # Embedding dimension
    n_heads: int = 12              # Number of attention heads
    n_layers: int = 12             # Number of transformer blocks
    d_ff: int = 3072               # Feed-forward hidden size (4 * d_model)
    dropout: float = 0.1

    # Training — slightly lower LR for code (more structured patterns)
    learning_rate: float = 2e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"


# Code-optimised presets — longer context than general LLM presets
# because source files and functions are much longer than natural language sentences
PRESETS = {
    # Good for quick experiments and verifying the pipeline
    "tiny":   dict(d_model=128,  n_heads=4,  n_layers=4,  d_ff=512,  context_length=512,  vocab_size=100277),
    # Good for single-language specialisation (e.g. Python only) on M1 Pro
    "small":  dict(d_model=512,  n_heads=8,  n_layers=8,  d_ff=2048, context_length=2048, vocab_size=100277),
    # Good for multi-language code; ~Codex-level context handling
    "medium": dict(d_model=768,  n_heads=12, n_layers=12, d_ff=3072, context_length=2048, vocab_size=100277),
    # Strong code model; needs 24 GB+ VRAM
    "large":  dict(d_model=1024, n_heads=16, n_layers=24, d_ff=4096, context_length=4096, vocab_size=100277),
}


# ---------------------------------------------------------------------------
# Building Blocks
# ---------------------------------------------------------------------------

class LayerNorm(nn.Module):
    """Layer normalisation with optional bias."""

    def __init__(self, d_model: int, bias: bool = True, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias   = nn.Parameter(torch.zeros(d_model)) if bias else None
        self.eps    = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal (masked) self-attention.
    Uses PyTorch's scaled_dot_product_attention when available (Flash Attention).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads  = cfg.n_heads
        self.d_head   = cfg.d_model // cfg.n_heads
        self.dropout  = cfg.dropout

        # Combined QKV projection (3× for efficiency)
        self.qkv_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj  = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        # Causal mask (lower-triangular)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(cfg.context_length, cfg.context_length))
               .view(1, 1, cfg.context_length, cfg.context_length)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # Compute Q, K, V
        qkv = self.qkv_proj(x)                          # (B, T, 3*C)
        q, k, v = qkv.split(C, dim=-1)                 # each (B, T, C)

        # Reshape to (B, n_heads, T, d_head)
        def split_heads(t):
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        # Scaled dot-product attention with causal mask
        scale = math.sqrt(self.d_head)
        attn  = (q @ k.transpose(-2, -1)) / scale       # (B, H, T, T)
        attn  = attn.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        attn  = F.softmax(attn, dim=-1)
        attn  = self.attn_drop(attn)

        out = attn @ v                                   # (B, H, T, d_head)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.out_proj(out))


class FeedForward(nn.Module):
    """Position-wise feed-forward network (with GELU activation)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Linear(cfg.d_ff, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """One transformer decoder block: Pre-LN attention + feed-forward."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1  = LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2  = LayerNorm(cfg.d_model)
        self.ff   = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))   # residual + attention
        x = x + self.ff(self.ln2(x))     # residual + feed-forward
        return x


# ---------------------------------------------------------------------------
# Full Language Model
# ---------------------------------------------------------------------------

class CodeLLM(nn.Module):
    """
    GPT-style autoregressive code language model.

    Trained on source code, it learns to complete functions, generate
    boilerplate, suggest variable names, and continue code in context.

    Usage
    -----
    cfg   = ModelConfig(**PRESETS["small"])
    model = CodeLLM(cfg)

    # Forward pass (returns logits + optional loss)
    logits, loss = model(input_ids, targets)

    # Code completion
    output = model.generate(prompt_ids, max_new_tokens=256, temperature=0.4)
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.transformer = nn.ModuleDict({
            "token_emb": nn.Embedding(cfg.vocab_size, cfg.d_model),
            "pos_emb":   nn.Embedding(cfg.context_length, cfg.d_model),
            "drop":      nn.Dropout(cfg.dropout),
            "blocks":    nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)]),
            "ln_f":      LayerNorm(cfg.d_model),
        })

        # Language-model head (weight-tied to token embeddings)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.transformer["token_emb"].weight  # weight tying

        # Initialize weights
        self.apply(self._init_weights)

        print(f"CodeLLM | {self.num_parameters():,} parameters | context={cfg.context_length} | vocab={cfg.vocab_size}")

    # ------------------------------------------------------------------
    # Weight initialisation (GPT-2 style)
    # ------------------------------------------------------------------

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def num_parameters(self, only_trainable: bool = True) -> int:
        params = filter(lambda p: p.requires_grad, self.parameters()) if only_trainable else self.parameters()
        return sum(p.numel() for p in params)

    def configure_optimizer(self) -> torch.optim.AdamW:
        """AdamW with weight decay applied only to 2-D parameters."""
        decay, no_decay = set(), set()
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.dim() >= 2:
                decay.add(name)
            else:
                no_decay.add(name)

        param_groups = [
            {"params": [p for n, p in self.named_parameters() if n in decay],    "weight_decay": self.cfg.weight_decay},
            {"params": [p for n, p in self.named_parameters() if n in no_decay], "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(param_groups, lr=self.cfg.learning_rate, betas=(0.9, 0.95))

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,            # (B, T)
        targets:   torch.Tensor | None = None,  # (B, T) — shifted input_ids
    ) -> tuple[torch.Tensor, torch.Tensor | None]:

        B, T = input_ids.shape
        assert T <= self.cfg.context_length, f"Sequence length {T} > context length {self.cfg.context_length}"

        device   = input_ids.device
        pos_ids  = torch.arange(T, device=device)                       # (T,)

        tok_emb  = self.transformer["token_emb"](input_ids)             # (B, T, d_model)
        pos_emb  = self.transformer["pos_emb"](pos_ids)                 # (T,  d_model)
        x        = self.transformer["drop"](tok_emb + pos_emb)

        for block in self.transformer["blocks"]:
            x = block(x)

        x      = self.transformer["ln_f"](x)
        logits = self.lm_head(x)                                        # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.cfg.vocab_size),
                targets.view(-1),
                ignore_index=-1,
            )

        return logits, loss

    # ------------------------------------------------------------------
    # Text generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        input_ids:      torch.Tensor,   # (1, T) — prompt token ids (e.g. a function signature)
        max_new_tokens: int   = 256,
        temperature:    float = 0.4,    # Lower default than general LLM — code needs to be syntactically valid
        top_k:          int   = 40,     # Tighter top-k for code (fewer valid next tokens)
        top_p:          float = 0.92,   # Nucleus sampling
        stop_tokens:    list  = None,   # Optional list of token ids that stop generation (e.g. EOF marker)
    ) -> torch.Tensor:
        """
        Autoregressively generate code tokens.

        Lower temperature (0.2–0.6) produces more deterministic, syntactically
        correct code. Higher temperature (0.8–1.0) produces more creative but
        potentially invalid code — useful for exploring alternatives.
        """

        self.eval()
        for _ in range(max_new_tokens):
            # Crop context to max length
            ctx = input_ids[:, -self.cfg.context_length:]

            logits, _ = self(ctx)
            logits     = logits[:, -1, :] / max(temperature, 1e-8)   # (1, vocab_size)

            # Top-k filtering
            if top_k > 0:
                topk_vals = torch.topk(logits, min(top_k, logits.size(-1))).values
                logits[logits < topk_vals[:, [-1]]] = float("-inf")

            # Top-p (nucleus) filtering
            if 0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove    = cum_probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[remove] = float("-inf")
                logits = torch.zeros_like(logits).scatter_(1, sorted_idx, sorted_logits)

            probs     = F.softmax(logits, dim=-1)
            next_tok  = torch.multinomial(probs, num_samples=1)       # (1, 1)
            input_ids = torch.cat([input_ids, next_tok], dim=1)

            # Stop generation if a stop token is produced (e.g. end-of-file)
            if stop_tokens and next_tok.item() in stop_tokens:
                break

        return input_ids