import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Causal Multi-Head Self-Attention with fused QKV projection.

    Uses PyTorch's FlashAttention / Memory-Efficient `scaled_dot_product_attention`
    when `use_sdpa=True`, with an exact manual fallback (`use_sdpa=False`) for
    inspection and verification.
    """

    def __init__(
        self,
        emb_dim: int,
        num_heads: int,
        context_length: int,
        dropout: float = 0.1,
        qkv_bias: bool = True,
        out_bias: bool = True,
        use_sdpa: bool = True,
    ):
        super().__init__()
        if emb_dim % num_heads != 0:
            raise ValueError(f"emb_dim ({emb_dim}) must be divisible by num_heads ({num_heads})")

        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads
        self.dropout_p = dropout
        self.use_sdpa = use_sdpa

        # Single fused GEMM for Q, K, V (authentic to GPT-2's c_attn and faster on GPU)
        self.qkv_proj = nn.Linear(emb_dim, 3 * emb_dim, bias=qkv_bias)
        self.out_proj = nn.Linear(emb_dim, emb_dim, bias=out_bias)
        self.attn_dropout = nn.Dropout(dropout)

        if not use_sdpa:
            mask = torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1)
            self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, emb_dim = x.shape

        # (B, T, d) -> (B, T, 3*d) -> 3 x (B, T, d)
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)

        # Split into heads: (B, T, d) -> (B, H, T, head_dim)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_sdpa:
            ctx = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=True,
            )
        else:
            scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
            scores = scores.masked_fill(self.causal_mask[:seq_len, :seq_len], float("-inf"))
            weights = self.attn_dropout(torch.softmax(scores, dim=-1))
            ctx = weights @ v

        # Merge heads: (B, H, T, head_dim) -> (B, T, d)
        ctx = ctx.transpose(1, 2).contiguous().view(batch_size, seq_len, emb_dim)
        return self.out_proj(ctx)
