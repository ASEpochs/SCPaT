import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SemanticVectorEncoder(nn.Module):
    def __init__(self, dim, n_vars, max_length, threshold=.01, dropout=0.):
        super().__init__()
        self.max_length, self.threshold = max_length, threshold
        self.configurations = ((3, 1), (5, 2), (7, 3))
        self.projection = nn.Linear(1, dim)
        self.branches = nn.ModuleList([nn.Conv1d(dim, dim, k, dilation=d, groups=dim)
                                       for k, d in self.configurations])

        self.branch_scores = nn.Parameter(torch.zeros(n_vars, len(self.configurations)))
        self.unit_projection = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim), nn.GELU())
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, length, channels = x.shape
        base = self.projection(x.transpose(1, 2).unsqueeze(-1)).reshape(batch * channels, length, -1)
        branches = [branch(F.pad(base.transpose(1, 2), ((k - 1) * d, 0))).transpose(1, 2)
                    for branch, (k, d) in zip(self.branches, self.configurations)]
        multiscale = torch.stack(branches, dim=1).reshape(batch, channels, len(branches), length, -1)
        fused = (multiscale * self.branch_scores.softmax(-1)[None, :, :, None, None]).sum(2)
        samples = []
        for b in range(batch):
            units, variables, starts, ends = [], [], [], []
            for c in range(channels):
                sequence = fused[b, c]
                activation = sequence.mean(-1).detach()
                start = 0
                while start < length:
                    maximum = min(self.max_length, length - start)
                    segment = activation[start:start + maximum]
                    counts = torch.arange(1, maximum + 1, device=x.device, dtype=x.dtype)
                    means = segment.cumsum(0) / counts
                    variances = (segment.square().cumsum(0) / counts - means.square()).clamp_min(0)
                    admissible = (variances > self.threshold).nonzero(as_tuple=True)[0]
                    size = int(admissible[0].item()) + 1 if admissible.numel() else maximum
                    units.append(self.unit_projection(sequence[start:start + size].mean(0)))
                    variables.append(c)
                    starts.append(start)
                    ends.append(start + size - 1)
                    start += size
            samples.append({'units': self.dropout(torch.stack(units)),
                            'variables': torch.tensor(variables, device=x.device),
                            'starts': torch.tensor(starts, device=x.device),
                            'ends': torch.tensor(ends, device=x.device),
                            'n_vars': channels, 'length': length})
        return samples


class TransferEntropyGraphConstructor(nn.Module):
    def __init__(self, dim, stability_penalty=.1, chunk_size=8192):
        super().__init__()
        self.stability_penalty, self.chunk_size = stability_penalty, chunk_size
        self.scorer = nn.Sequential(nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, 1))

        nn.init.constant_(self.scorer[-1].bias, .1)

    def forward(self, samples, alpha):
        channels = samples[0]['n_vars']
        sums = torch.zeros(channels * channels, device=samples[0]['units'].device, dtype=torch.float32)
        squares, counts = torch.zeros_like(sums), torch.zeros_like(sums)
        alignments = []
        for sample in samples:
            units, variables = sample['units'], sample['variables']
            starts, ends = sample['starts'], sample['ends']
            n = units.shape[0]
            following = torch.arange(n, device=units.device) + 1
            has_next = following < n
            has_next = has_next & (variables[following.clamp_max(n - 1)] == variables)
            overlap = (starts[:, None] <= ends[None, :]) & (ends[:, None] >= starts[None, :])
            source, target = (overlap & has_next[None, :]).nonzero(as_tuple=True)
            pair_ids = variables[source] * channels + variables[target]
            transition_scores = []
            for start in range(0, source.numel(), self.chunk_size):
                i, j = source[start:start + self.chunk_size], target[start:start + self.chunk_size]
                inputs = torch.cat([units[following[j]], units[i], units[j]], dim=-1)
                transition_scores.append(self.scorer(inputs).squeeze(-1))
            if transition_scores:
                scores = torch.cat(transition_scores).float()
                sums = sums.index_add(0, pair_ids, scores)
                squares = squares.index_add(0, pair_ids, scores.square())
                counts = counts.index_add(0, pair_ids, torch.ones_like(scores))
            alignments.append((source, target, pair_ids))

        means = sums / counts.clamp_min(1)
        variance = (squares - counts * means.square()).clamp_min(0) / (counts - 1).clamp_min(1)
        dispersion = torch.where(counts > 1, (variance + 1e-12).sqrt(), torch.zeros_like(variance))
        weights = F.relu(means - self.stability_penalty * dispersion) * (counts > 0)
        graphs = []
        for sample, (source, target, pair_ids) in zip(samples, alignments):
            n = sample['units'].shape[0]
            graph = weights.new_zeros(n, n).index_put((source, target), weights[pair_ids])
            keep = min(n, max(1, math.ceil(alpha * n)))
            selected = graph.topk(keep, dim=-1).indices
            sparse = torch.zeros_like(graph).scatter(-1, selected, graph.gather(-1, selected))
            normalized = sparse / (sparse.sum(-1, keepdim=True) + 1e-8)
            graphs.append((sparse, normalized))
        return graphs


def directed_modularity_partition(weights):


    w = weights.detach().double().cpu().numpy()
    n, total = w.shape[0], float(w.sum())
    labels = np.arange(n)
    if total <= 0:
        return torch.arange(n, device=weights.device)
    outgoing, incoming = w.sum(1), w.sum(0)
    group_out, group_in = outgoing.copy(), incoming.copy()
    for _ in range(max(1, n)):
        moved = False
        for i in range(n):
            old = labels[i]
            links = w[i] + w[:, i]
            candidates = np.unique(np.append(labels[links > 0], old))
            group_out[old] -= outgoing[i]
            group_in[old] -= incoming[i]
            links_by_group = np.bincount(labels, weights=links, minlength=n)
            links_by_group[old] -= 2 * w[i, i]
            scores = links_by_group[candidates] / total - (
                outgoing[i] * group_in[candidates] + incoming[i] * group_out[candidates]) / total ** 2
            old_score = scores[np.flatnonzero(candidates == old)[0]]
            best_position = int(np.argmax(scores))
            new = int(candidates[best_position]) if scores[best_position] > old_score + 1e-12 else old
            labels[i] = new
            group_out[new] += outgoing[i]
            group_in[new] += incoming[i]
            moved = moved or new != old
        if not moved:
            break
    _, compact = np.unique(labels, return_inverse=True)
    return torch.as_tensor(compact, device=weights.device)


class TransformerExpert(nn.Module):
    def __init__(self, dim, hidden, heads, dropout):
        super().__init__()
        self.encoder = nn.TransformerEncoderLayer(dim, heads, hidden, dropout,
                                                   activation='gelu', batch_first=True)
        self.bias_projection = nn.Linear(dim, dim, bias=False)

    def forward(self, sequence, semantic_bias):
        return self.encoder(sequence.unsqueeze(0)).mean(1).squeeze(0) + self.bias_projection(semantic_bias)


class ImportanceAwareRouter(nn.Module):
    def __init__(self, dim, hidden, heads, top_p=.5, dropout=0., num_experts=4, bias_scale=1.):
        super().__init__()
        self.top_p, self.bias_scale = top_p, bias_scale
        self.block_score = nn.Linear(dim, 1)
        self.content_projection = nn.Linear(dim, dim)
        self.statistic_projection = nn.Linear(4, dim, bias=False)
        self.neighbor_projection = nn.Linear(dim, dim, bias=False)
        self.logits = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, num_experts))
        self.noise = nn.Linear(dim, num_experts, bias=False)
        self.bias_projection = nn.Linear(dim, dim)
        self.base_bias = nn.Parameter(torch.zeros(dim))
        self.experts = nn.ModuleList([TransformerExpert(dim, hidden, heads, dropout) for _ in range(num_experts)])

    def forward(self, sample, sparse, labels, is_training):
        units = sample['units']
        groups = [(labels == i).nonzero(as_tuple=True)[0] for i in range(int(labels.max()) + 1)]
        embeddings, statistics = [], []
        for indices in groups:
            sequence = units[indices]
            embeddings.append((self.block_score(sequence).softmax(0) * sequence).sum(0))
            statistics.append(torch.stack([units.new_tensor(indices.numel() / units.shape[0]),
                sparse[:, indices].sum(0).mean(), sparse[indices].sum(1).mean(),
                (sample['ends'][indices] - sample['starts'][indices] + 1).to(units.dtype).mean() / sample['length']]))
        embeddings, statistics = torch.stack(embeddings), torch.stack(statistics)
        block_adjacency = sparse.new_zeros(len(groups), len(groups))
        src, tgt = (sparse.detach() > 0).nonzero(as_tuple=True)
        if src.numel():
            block_adjacency.index_put_((labels[src], labels[tgt]), torch.ones_like(src, dtype=block_adjacency.dtype), accumulate=True)
        neighborhood = (block_adjacency + block_adjacency.T) > 0
        neighborhood.fill_diagonal_(False)
        neighbors = neighborhood.to(units.dtype) @ embeddings / neighborhood.sum(-1, keepdim=True).clamp_min(1)
        routing = self.content_projection(embeddings) + self.statistic_projection(statistics) + self.neighbor_projection(neighbors)
        logits = self.logits(routing)
        if is_training:
            logits = logits + torch.randn_like(logits) * (F.softplus(self.noise(routing)) + .01)
        probabilities = logits.float().softmax(-1)
        ordered, indices = probabilities.sort(-1, descending=True)
        keep = ordered.cumsum(-1) - ordered < self.top_p
        sparse_weights = torch.zeros_like(probabilities).scatter(-1, indices, ordered * keep)
        sparse_weights = sparse_weights / sparse_weights.sum(-1, keepdim=True).clamp_min(1e-8)
        bias = self.base_bias + self.bias_scale * self.bias_projection(routing).tanh()
        outputs = torch.zeros_like(units)
        for block, member_indices in enumerate(groups):
            order = sample['starts'][member_indices].argsort(stable=True)
            sequence = units[member_indices[order]]
            selected = (sparse_weights[block] > 0).nonzero(as_tuple=True)[0]
            result = sum(sparse_weights[block, k] * self.experts[int(k)](sequence, bias[block]) for k in selected)


            outputs = outputs.index_copy(0, member_indices, result.to(outputs.dtype).expand(member_indices.numel(), -1))
        importance = probabilities.mean(0)
        load = (sparse_weights > 0).to(units.dtype).mean(0)
        loss = importance.var(unbiased=False) / (importance.mean().square() + 1e-8)
        loss = loss + load.var(unbiased=False) / (load.mean().square() + 1e-8)
        entropy = -(probabilities * probabilities.clamp_min(1e-8).log()).sum(-1).mean()
        return outputs, loss + .01 * entropy


class SCPaTEncoder(nn.Module):
    def __init__(self, dim, hidden, heads, n_layers, top_p, dropout, stability_penalty=.1, num_experts=4):
        super().__init__()
        self.graphs = nn.ModuleList([TransferEntropyGraphConstructor(dim, stability_penalty) for _ in range(n_layers)])
        self.routers = nn.ModuleList([ImportanceAwareRouter(dim, hidden, heads, top_p, dropout, num_experts) for _ in range(n_layers)])

    def forward(self, samples, alpha, is_training=False):
        losses = []
        for graph_builder, router in zip(self.graphs, self.routers):
            graphs = graph_builder(samples, alpha)
            next_samples = []
            for sample, (sparse, normalized) in zip(samples, graphs):
                labels = directed_modularity_partition(sparse)
                output, loss = router(sample, sparse, labels, is_training)
                next_samples.append(dict(sample, units=output))
                losses.append(loss)
            samples = next_samples
        return samples, torch.stack(losses).mean()


class InstanceNormalizer(nn.Module):
    def __init__(
        self,
        num_features,
        eps=1e-5,
        affine=False,
        subtract_last=False,
        non_norm=False,
    ):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        self.non_norm = non_norm
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, mode):
        if mode == "norm":
            self._get_statistics(x)
            return self._normalize(x)
        if mode == "denorm":
            return self._denormalize(x)
        raise ValueError(f"Unsupported normalization mode: {mode}")

    def _get_statistics(self, x):
        reduction_dims = tuple(range(1, x.ndim - 1))
        if self.subtract_last:
            self.last = x[:, -1, :].unsqueeze(1)
        else:
            self.mean = x.mean(dim=reduction_dims, keepdim=True).detach()
        variance = x.var(dim=reduction_dims, keepdim=True, unbiased=False)
        self.stdev = torch.sqrt(variance + self.eps).detach()

    def _normalize(self, x):
        if self.non_norm:
            return x
        x = x - (self.last if self.subtract_last else self.mean)
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.non_norm:
            return x
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps**2)
        x = x * self.stdev
        return x + (self.last if self.subtract_last else self.mean)


class GlobalPredictionHead(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.projection = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.projection(x)
