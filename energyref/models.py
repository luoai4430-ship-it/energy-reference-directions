"""CrystalEnergy and periodic adaptations of CGCNN and SchNet, on a shared edge list."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 64
MAX_NEIGHBORS = 14
BATCH = 196


class GraphLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.send = nn.Linear(WIDTH, WIDTH, bias=False)
        self.receive = nn.Linear(WIDTH, WIDTH, bias=False)
        self.edge_filter = nn.Linear(16, WIDTH)
        self.update = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, h, source, center, edge, normalizer):
        incoming = (self.send(h)[source] + self.receive(h)[center]) * self.edge_filter(
            edge
        ).sigmoid()
        aggregate = torch.zeros_like(h).index_add_(0, center, incoming) * normalizer
        return self.norm(h + self.update(aggregate))


class CrystalEnergy(nn.Module):
    def __init__(self, placement="pre", affine=False):
        self.placement = placement
        self.affine = affine
        super().__init__()
        self.embed = nn.Embedding(119, WIDTH)
        self.steps = nn.ModuleList(GraphLayer() for _ in range(3))
        self.atom_projection = nn.Linear(WIDTH, WIDTH)
        self.output = nn.Sequential(nn.Linear(WIDTH + 1, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 1))

    def forward(self, batch):
        _, z, source, center, radial, normalizer, graph, counts, volume = batch
        rep = self.embed(z)
        for block in self.steps:
            rep = block(rep, source, center, radial, normalizer)

        def project(a):
            value = self.atom_projection(a)
            return value if self.affine else F.silu(value)

        if self.placement == "pre":
            rep = project(rep)
        accum = rep.new_zeros((len(counts), WIDTH)).index_add_(0, graph, rep) / counts[:, None]
        if self.placement == "post":
            accum = project(accum)
        return self.output(torch.cat((accum, volume[:, None]), dim=1))[:, 0]


def pack(graphs, indices, device):
    picked = [graphs[i] for i in indices]
    counts = np.array([len(p[0]) for p in picked])
    ptr = np.cumsum(counts) - counts
    z = np.concatenate([p[0] for p in picked])
    center = np.concatenate([p[1] + off for p, off in zip(picked, ptr)])
    source = np.concatenate([p[2] + off for p, off in zip(picked, ptr)])
    dist = np.concatenate([p[3] for p in picked])
    graph = np.repeat(np.arange(len(counts)), counts)
    norm = 1.0 / np.sqrt(np.maximum(1, np.bincount(center, minlength=len(z))))
    vols = np.array([p[4] for p in picked])
    longs = [
        torch.as_tensor(x, dtype=torch.long, device=device) for x in (z, source, center, graph)
    ]
    values = [
        torch.as_tensor(x, dtype=torch.float32, device=device) for x in (dist, norm, counts, vols)
    ]
    d, normalization, counts_tensor, vol = values
    radial = torch.exp(
        -(((d[:, None] - torch.linspace(0.0, 5.0, 16, device=device)[None, :]) / 0.35) ** 2)
    )
    index = torch.as_tensor(indices, dtype=torch.long, device=device)
    return (
        index,
        longs[0],
        longs[1],
        longs[2],
        radial,
        normalization[:, None],
        longs[3],
        counts_tensor,
        vol,
    )


class CGBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(144, 128), nn.BatchNorm1d(128))
        self.norm = nn.BatchNorm1d(64)

    def forward(self, h, source, center, edge, cut):
        g, u = self.message(torch.cat([h[center], h[source], edge], dim=1)).chunk(2, dim=1)
        summed = torch.zeros_like(h).index_add_(0, center, g.sigmoid() * F.softplus(u))
        return F.softplus(h + self.norm(summed))


class Shift(nn.Module):
    def forward(self, h):
        return F.softplus(h) - 0.6931471805599453


class CFBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.filter = nn.Sequential(nn.Linear(16, 64), Shift(), nn.Linear(64, 64))
        self.pre = nn.Linear(64, 64, bias=False)
        self.post = nn.Sequential(nn.Linear(64, 64), Shift(), nn.Linear(64, 64))

    def forward(self, h, source, center, edge, cut):
        msg = self.pre(h)[source] * (self.filter(edge) * cut)
        return h + self.post(torch.zeros_like(h).index_add_(0, center, msg))


class Crystal(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.cg = kind == "cgcnn"
        self.embed = nn.Embedding(119, 64)
        block = CGBlock if self.cg else CFBlock
        self.blocks = nn.ModuleList([block() for _ in range(3)])
        if self.cg:
            self.head = nn.Sequential(
                nn.Softplus(), nn.Linear(64, 128), nn.Softplus(), nn.Linear(128, 1)
            )
        else:
            self.head = nn.Sequential(nn.Linear(64, 32), Shift(), nn.Linear(32, 1))

    def forward(self, batch):
        _, z, source, center, edge, _, graph, counts, _, cut = batch
        h = self.embed(z)
        for block in self.blocks:
            h = block(h, source, center, edge, cut)
        if not self.cg:
            h = self.head(h)
        mean = h.new_zeros((len(counts), h.shape[1])).index_add_(0, graph, h) / counts[:, None]
        return (self.head(mean) if self.cg else mean)[:, 0]
