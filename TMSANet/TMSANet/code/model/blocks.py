import torch
import torch.nn as nn
from mamba_ssm import Mamba


def FNN(model_dim, dff):
    return nn.Sequential(
        nn.Linear(model_dim, dff),
        nn.ReLU(),
        nn.Linear(dff, model_dim)
    )


class MambaBlock(nn.Module):
    def __init__(self, model_dim):
        super().__init__()
        self.mamba = Mamba(
            model_dim,
            d_state=8,
            expand=2,
        )
    def forward(self, x):
        return self.mamba(x)


class TemporalMambaBlock(nn.Module):
    def __init__(self, model_dim, ddf, dropout_rate):
        super().__init__()
        self.gn_in = nn.GroupNorm(num_groups=8, num_channels=model_dim, eps=1e-6)
        self.mamba = MambaBlock(model_dim)
        self.ffn = FNN(model_dim, ddf)
        self.layernorm1 = nn.LayerNorm(model_dim, eps=1e-6)
        self.layernorm2 = nn.LayerNorm(model_dim, eps=1e-6)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.dropout2 = nn.Dropout(dropout_rate)

    def forward(self, x, mask=None):
        x_norm = self.gn_in(x.transpose(1,2)).transpose(1,2)
        mamba_out = self.dropout1(self.mamba(x_norm))
        out1 = self.layernorm1(x_norm + mamba_out)
        ffn_output = self.dropout2(self.ffn(out1))
        out2 = self.layernorm2(out1 + ffn_output)
        return out2

class OverlappingPatchSplitter(nn.Module):
    def __init__(self, max_seq_len, p_size, overlap):
        super(OverlappingPatchSplitter, self).__init__()
        self.p_size = p_size
        self.overlap = overlap
        self.stride = p_size - overlap
        self.max_seq_len = max_seq_len
    def forward(self, inputs):
        inputs = inputs.unsqueeze(3)
        inputs = inputs.permute(0, 2, 1, 3)
        inputs_in_patch = inputs.unfold(2, self.p_size, self.stride)
        inputs_in_patch = inputs_in_patch.squeeze(3)
        inputs_in_patch = inputs_in_patch.permute(0, 2, 3, 1)
        batch_size, n_patch, p_size, d = inputs_in_patch.shape
        inputs_patch = inputs_in_patch.reshape(batch_size * n_patch, p_size, d)
        return inputs_patch

class Patchprocess(nn.Module):
    def __init__(self, batch_size, n_layers, model_dim, ddf,
                  p_size, n_patch, drop_rate):
        super(Patchprocess, self).__init__()
        self.batch_size = batch_size
        self.model_dim = model_dim
        self.n_patch = n_patch
        self.p_size = p_size
        self.proj_up = nn.Linear(64, 512)
        self.proj = nn.Linear(256, model_dim)
        self.dropout = nn.Dropout(drop_rate)

    def forward(self, inputs, training=True, mark=None):
        batch_size = inputs.size(0)
        x = inputs.view(batch_size, -1)
        x = self.proj_up(x)
        x = x.view(batch_size, 2, 256)
        B = x.shape[0] // self.n_patch
        patch_len = x.shape[1]
        x = x.view(B, self.n_patch, patch_len, -1)
        x_patches = x[:, :, -1, :]
        x_out = self.dropout(self.proj(x_patches))
        return x_out

class TaskInteraction(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.cls2box = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim))
        self.box2cls = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim))
        self.norm_cls = nn.LayerNorm(dim)
        self.norm_box = nn.LayerNorm(dim)

    def forward(self, cls_feat, box_feat):
        cls_res = self.box2cls(box_feat)
        box_res = self.cls2box(cls_feat)
        cls_feat = self.norm_cls(cls_feat + cls_res)
        box_feat = self.norm_box(box_feat + box_res)
        return cls_feat, box_feat