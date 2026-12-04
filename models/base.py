import torch
import torch.nn as nn


class BaseLM(nn.Module):
    """Shared interface for all decoder architectures (dense, hybrid, and MoE)."""

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
        """Run a forward pass.

        Args:
            idx: Token IDs of shape (batch, seq_len).
            targets: Optional shifted target token IDs of shape (batch, seq_len).

        Returns:
            logits: Next-token scores of shape (batch, seq_len, vocab_size).
            loss: Total scalar training loss (ce_loss + any MoE aux_loss), or None.
            metrics: Detached scalar diagnostics (always includes `ce_loss` when targets given).
        """
        raise NotImplementedError

    def num_parameters(self, non_embedding: bool = False) -> int:
        """Count unique parameters (PyTorch deduplicates tied weights automatically)."""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            if hasattr(self, "tok_emb"):
                n_params -= self.tok_emb.weight.numel()
            if hasattr(self, "pos_emb"):
                n_params -= self.pos_emb.weight.numel()
        return n_params

    def active_parameters(self, non_embedding: bool = False) -> int:
        """Active parameters per token. Equals total for dense models; override in MoE."""
        return self.num_parameters(non_embedding=non_embedding)

    def post_step_update(self) -> None:
        """Optional hook called after optimizer.step() (e.g. aux-loss-free MoE router bias updates)."""
        pass
