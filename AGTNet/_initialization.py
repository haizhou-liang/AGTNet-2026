"""Historical initialization order, solely for reproducible AGTNet weights.
Temporary modules have no prediction methods and are discarded by AGTNet.
This preserves the frozen experiment RNG stream without a baseline model.
"""

import math

import torch

from torch import nn

from .kernels import TTKMN

class _PositionInit(nn.Module):

    def __init__(self, d, max_len=512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe = torch.zeros(max_len, d)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

class _AttentionInit(nn.Module):

    def __init__(self, dim, heads=8, r=64):
        super().__init__()
        assert dim % heads == 0
        self.h, self.d, self.r = (heads, dim // heads, r)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        scale = 1.0 / math.sqrt(self.d)
        self.W = nn.Parameter(torch.randn(self.h, self.d, r // 2) * scale)
        self.b = nn.Parameter(2 * math.pi * torch.rand(self.h, r // 2))

class _BlockInit(nn.Module):

    def __init__(self, dim, heads=8, mlp_ratio=4.0, r=64):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _AttentionInit(dim, heads, r)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(True), nn.Linear(hidden, dim))

class HistoricalInitialization(nn.Module):

    def __init__(self, args):
        super().__init__()
        self.N = args.ndim
        self.K = args.K
        self.hid = args.hid_dim
        self.te = args.te_dim
        self.preconvdim = args.preconvdim
        self.temporal_aggregation = TTKMN(self.K)
        self.te_proj1d = nn.Linear(self.te, 1)
        self.pos = _PositionInit(self.hid, max_len=self.N)
        self.blocks = nn.ModuleList([_BlockInit(self.hid, heads=args.nhead, mlp_ratio=4.0, r=64) for _ in range(args.nlayer)])
        self.feat_proj = nn.Linear(self.K + 1, self.hid)
        self.var_agg = nn.Linear(self.hid, self.hid)
        self.te_per_sin = nn.Linear(1, (self.te - 1) // 2)
        self.te_per_cos = nn.Linear(1, self.te - 1 - (self.te - 1) // 2)
        self.pre_conv = nn.Sequential(nn.Conv1d(1, self.preconvdim, kernel_size=3, padding=1), nn.ReLU(True), nn.Conv1d(self.preconvdim, 1, kernel_size=1))
        self.decoder = nn.Sequential(nn.Linear(self.hid + self.te, self.hid), nn.ReLU(True), nn.Linear(self.hid, self.hid), nn.ReLU(True), nn.Linear(self.hid, 1))
        self.te_scale = nn.Linear(1, 1)
        self.te_per = nn.Linear(1, self.te - 1)
