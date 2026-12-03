import torch
import torch.nn as nn
from .blocks import TemporalMambaBlock

class TemporalMambaBackbone(nn.Module):
    def __init__(self, n_layers, model_dim, ddf,
                 max_seq_len, n_patch, drop_rate):
        super().__init__()
        self.n_layers = n_layers
        self.model_dim = model_dim
        self.register_buffer('pos_embedding',
                             self._get_positional_encoding(max_seq_len, model_dim))
        self.encode_layers = nn.ModuleList([TemporalMambaBlock(model_dim, ddf, drop_rate)
                                             for _ in range(n_layers)])
        self.dropout = nn.Dropout(drop_rate)

    def _get_positional_encoding(self, max_len, model_dim):
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, model_dim, 2) *
                             -(torch.log(torch.tensor(10000.0)) / model_dim))
        pe = torch.zeros(1, max_len, model_dim)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, inputs, mask=None):
        seq_len = inputs.size(1)
        word_emb = inputs
        pos_emb = self.pos_embedding[:, :seq_len, :].to(inputs.device)
        emb = word_emb + pos_emb
        x = self.dropout(emb)
        for layer in self.encode_layers:
            x = layer(x, mask)
        return x
