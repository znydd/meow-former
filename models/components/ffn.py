import torch
import torch.nn as nn
import torch.nn.functional as F


class GELU(nn.Module):
    """OpenAI GPT-2 tanh-approximated Gaussian Error Linear Unit (fused kernel).

    Formula:
        0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x, approximate="tanh")


class FeedForward(nn.Module):
    """Position-wise Feed-Forward Network (expand -> GELU -> project)."""

    def __init__(self, emb_dim: int, hidden_dim: int | None = None, bias: bool = True):
        super().__init__()
        hidden_dim = hidden_dim or 4 * emb_dim
        self.fc = nn.Linear(emb_dim, hidden_dim, bias=bias)
        self.act = GELU()
        self.proj = nn.Linear(hidden_dim, emb_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.act(self.fc(x)))
