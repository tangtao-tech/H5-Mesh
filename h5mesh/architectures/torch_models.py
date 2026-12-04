"""Optional PyTorch models. Only the call schedule differs in loop arms."""
from torch import nn
import torch
from h5mesh.compiler import compile_calls


class SequenceModel(nn.Module):
    def __init__(self, model: str, repeats: int, vocab: int, classes: int,
                 width: int = 32, heads: int = 4, context: int = 64):
        super().__init__()
        self.calls = compile_calls(model, repeats)
        self.token = nn.Embedding(vocab, width)
        self.positions = nn.Embedding(context, width)
        keys = tuple(dict.fromkeys(self.calls))
        self.blocks = nn.ModuleDict({
            k: nn.TransformerEncoderLayer(width, heads, 4 * width,
                dropout=0, batch_first=True, norm_first=True) for k in keys
        })
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, classes)

    def forward(self, tokens):
        # V0 inputs are dense, unpadded; the last token is the query.
        if tokens.ndim != 2 or not 1 <= tokens.size(1) <= self.positions.num_embeddings:
            raise ValueError("expected [batch, time] within the configured context")
        pos = torch.arange(tokens.size(1), device=tokens.device)
        x = self.token(tokens) + self.positions(pos)
        mask = torch.ones((pos.numel(), pos.numel()), device=tokens.device,
                          dtype=torch.bool).triu(1)
        for key in self.calls:
            x = self.blocks[key](x, src_mask=mask)
        return self.head(self.norm(x[:, -1]))
