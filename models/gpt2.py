import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from models.base import BaseLM
from models.components.attention import MultiHeadAttention
from models.components.ffn import FeedForward
from models.components.norm import LayerNorm


class GPT2Block(nn.Module):
    """Pre-LayerNorm GPT-2 Transformer block."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.att = MultiHeadAttention(
            emb_dim=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            context_length=cfg["context_length"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg.get("qkv_bias", True),
            out_bias=True,
            use_sdpa=cfg.get("use_sdpa", True),
        )
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.ff = FeedForward(cfg["emb_dim"], bias=True)
        self.drop_resid = nn.Dropout(cfg["drop_rate"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_resid(self.att(self.norm1(x)))
        x = x + self.drop_resid(self.ff(self.norm2(x)))
        return x


class GPT2Model(BaseLM):
    """Original OpenAI GPT-2 (Radford et al., 2019) decoder-only Transformer."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.context_length = cfg["context_length"]
        self.use_grad_checkpoint = cfg.get("grad_checkpoint", False)

        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(self.context_length, cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.blocks = nn.ModuleList([GPT2Block(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

        # Authentic GPT-2 weight initialization + residual projection scaling
        self.apply(self._init_weights)
        resid_std = 0.02 / math.sqrt(2 * cfg["n_layers"])
        for block in self.blocks:
            nn.init.normal_(block.att.out_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ff.proj.weight, mean=0.0, std=resid_std)

        # Weight tying: Language Modeling Head shares Token Embedding matrix
        if cfg.get("tie_weights", True):
            self.out_head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
        _, seq_len = idx.shape
        if seq_len > self.context_length:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds context_length ({self.context_length})"
            )

        pos = torch.arange(seq_len, device=idx.device)
        x = self.drop_emb(self.tok_emb(idx) + self.pos_emb(pos))

        for block in self.blocks:
            if self.use_grad_checkpoint and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        x = self.final_norm(x)
        logits = self.out_head(x)

        loss = None
        metrics: dict[str, torch.Tensor] = {}
        if targets is not None:
            ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            loss = ce_loss
            metrics["ce_loss"] = ce_loss.detach()

        return logits, loss, metrics
