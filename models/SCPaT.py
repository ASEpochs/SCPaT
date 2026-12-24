import torch
from torch import nn
from torch.nn import functional as F
from layers.SCPaT_layers import SemanticVectorEncoder, SCPaTEncoder, InstanceNormalizer, GlobalPredictionHead


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len, self.pred_len = int(configs.seq_len), int(configs.pred_len)
        self.n_vars, self.dim = int(configs.enc_in), int(configs.d_model)
        self.alpha, self.top_p = float(configs.alpha), float(configs.top_p)
        if configs.c_out != self.n_vars:
            raise ValueError('enc_in must equal c_out')
        if not 0 < self.alpha <= 1 or not 0 < self.top_p <= 1:
            raise ValueError('alpha and top_p must lie in (0, 1]')
        if self.dim % configs.n_heads or configs.e_layers < 1:
            raise ValueError('n_heads must divide d_model and e_layers must be positive')
        max_length = int(getattr(configs, 'max_unit_length', None) or configs.patch_len)
        if not 1 <= max_length <= self.seq_len:
            raise ValueError('max_unit_length must lie in [1, seq_len]')
        self.normalizer = InstanceNormalizer(self.n_vars, affine=True, subtract_last=False)
        self.semantic_vector_encoder = SemanticVectorEncoder(self.dim, self.n_vars, max_length,
            float(getattr(configs, 'boundary_threshold', .01)), configs.dropout)
        self.scpat_encoder = SCPaTEncoder(self.dim, configs.d_ff, configs.n_heads, configs.e_layers,
            self.top_p, configs.dropout, float(getattr(configs, 'stability_penalty', .1)),
            int(getattr(configs, 'num_experts', 4)))


        self.prediction_head = GlobalPredictionHead(self.seq_len * self.dim, self.pred_len)

    def forward(self, z_in, masks=None, is_training=None, target=None):
        if z_in.shape[1:] != (self.seq_len, self.n_vars):
            raise ValueError('input dimensions disagree with seq_len and enc_in')
        normalized = self.normalizer(z_in, 'norm')
        samples = self.semantic_vector_encoder(normalized)
        samples, router_loss = self.scpat_encoder(samples, self.alpha,
            self.training if is_training is None else is_training)
        encoded_samples = []
        for sample in samples:
            variables = []
            for c in range(self.n_vars):
                units = sample['units'][sample['variables'] == c]
                variables.append(F.pad(units, (0, 0, 0, self.seq_len - units.shape[0])))
            encoded_samples.append(torch.stack(variables).flatten(start_dim=1))
        forecast = self.prediction_head(torch.stack(encoded_samples)).transpose(1, 2)
        return self.normalizer(forecast, 'denorm'), router_loss
