"""Gaussian temporal aggregation inherited from KAFNet."""
import torch
from torch import nn

class TTKMN(nn.Module):
    """Original KAFNet Gaussian pooling"""

    def __init__(self, K: int=4):
        super().__init__()
        self.K = K
        self.c = nn.Parameter(torch.linspace(0, 1, K))
        self.log_alpha = nn.Parameter(torch.zeros(K))
        self.gate = nn.Parameter(torch.zeros(K))

    def forward(self, t, x, m):
        alpha = self.log_alpha.exp() + 1e-06
        td = t - self.c.view(1, 1, self.K)
        w = torch.exp(-0.5 * td ** 2 / alpha.view(1, 1, self.K) ** 2) * m
        a = w / (w.sum(1, keepdim=True) + 1e-08)
        h = torch.einsum('blk,bld->bk', a, x)
        h = h * torch.sigmoid(self.gate)
        flag = (m.sum(1) > 0).float()
        return torch.cat([h, flag], -1)
