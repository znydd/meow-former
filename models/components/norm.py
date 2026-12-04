import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    """Per-token Layer Normalization with learnable scale (gamma) and shift (beta).

    Mathematically:
        mean = x.mean(dim=-1, keepdim=True)
        var  = x.var(dim=-1, unbiased=False, keepdim=True)
        y    = scale * (x - mean) / sqrt(var + eps) + shift

    Uses PyTorch's fused `F.layer_norm` kernel for speed and numerical stability.
    """

    def __init__(self, emb_dim: int, eps: float = 1e-5):
        super().__init__()
        self.emb_dim = emb_dim
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self.emb_dim,), self.scale, self.shift, self.eps)
