import torch
import torch.nn as nn
import torch.nn.functional as F
from .blocks import OverlappingPatchSplitter,Patchprocess,TaskInteraction,TemporalMambaBlock
from .backbone import TemporalMambaBackbone
from utils import pad_mask

class TMSANet(nn.Module):
    def __init__(self, n_layers, model_dim, dff,
                  num_class,
                 max_len_en, max_len,
                 p_size, overlap, n_patch,
                 batch_size, drop_rate):
        super(TMSANet, self).__init__()
        self.num_class = num_class
        self.max_len = max_len
        self.model_dim = model_dim
        self.pix_emb = OverlappingPatchSplitter(max_len_en, p_size, overlap)
        self.encoder_patch = Patchprocess(batch_size, n_layers, model_dim, dff,
                                                   p_size, n_patch, drop_rate)
        
        self.mamba_encoder = TemporalMambaBackbone(n_layers, model_dim, dff,
                                max_len_en, n_patch, drop_rate)
        
        self.freq_pix_emb = OverlappingPatchSplitter(max_len_en, p_size, overlap)
        self.freq_proj = nn.Linear(4, model_dim)
        self.gate_fusion = nn.Sequential(
            nn.Linear(model_dim * 2, model_dim),
            nn.Dropout(drop_rate),
            nn.Sigmoid()
        )

            
        self.pooling = nn.AdaptiveAvgPool1d(1)
        self.fusion = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Dropout(drop_rate)
        )
        self.freq_drop = nn.Dropout(drop_rate)

        self.cls_proj = nn.Sequential(
        nn.Linear(model_dim, model_dim),
        nn.GELU(),
        )

        self.box_proj = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
        )

        self.task_interaction = TaskInteraction(model_dim)
        self.fnn_cls = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(model_dim, num_class * max_len)
        )
        self.fnn_box = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(model_dim, max_len * 2)
        )
        self.out1 = nn.Linear(num_class, num_class)
        self.out2 = nn.Linear(2, 2)
        self.sigmoid = nn.Sigmoid()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    def forward(self, inputs, targets, training):
        pix_out = self.pix_emb(inputs)
        patch_tokens = self.encoder_patch(inputs=pix_out, training=training)
        
        patch_mask = patch_tokens[:, :, 0] + 1
        enc_mask = pad_mask(patch_mask)

        feat_mamba = self.mamba_encoder(patch_tokens, enc_mask)

        x_t = inputs.permute(0, 2, 1)
        fft = torch.fft.fft(x_t, dim=-1, norm="ortho")
        amp = torch.abs(fft)
        phase = torch.angle(fft)
        freq_feat = torch.cat([amp, phase], dim=1)
        freq_feat = freq_feat.permute(0, 2, 1)

        L = feat_mamba.size(1)
        freq_feat = F.adaptive_avg_pool1d(freq_feat.permute(0,2,1), L).permute(0,2,1)
        freq_token = self.freq_drop(self.freq_proj(freq_feat))

        concat_feat = torch.cat([feat_mamba, freq_token], dim=-1)
        gate = self.gate_fusion(concat_feat)
        fused_feat = gate * feat_mamba + (1 - gate) * freq_token

        cls_pool_feat = fused_feat.permute(0, 2, 1)
        cls_pool_feat = F.adaptive_max_pool1d(cls_pool_feat, 1).squeeze(-1)

        box_pool_feat = fused_feat.permute(0, 2, 1)
        box_pool_feat = F.adaptive_avg_pool1d(box_pool_feat, 1).squeeze(-1)

        cls_embed = self.cls_proj(cls_pool_feat)
        box_embed = self.box_proj(box_pool_feat)

        cls_embed, box_embed = self.task_interaction(
            cls_embed,
            box_embed
        )

        logits = self.fnn_cls(cls_embed)

        reg = self.fnn_box(box_embed)
        logits = logits.view(-1, self.max_len, self.num_class)
        out1 = self.out1(logits)
        reg = reg.view(-1, self.max_len, 2)
        out2 = self.sigmoid(self.out2(reg))

        return out1, out2, logits