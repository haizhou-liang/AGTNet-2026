"""Configurable reference grid, one learned scale per point, kernel-token decoder."""
import math
import torch
from torch import nn
from ._initialization import HistoricalInitialization

class AGTNet(nn.Module):
    def __init__(self, args, tau=64/4000):
        super().__init__()
        grid_size = getattr(args, 'grid_size', 48)
        radius_multiplier = float(getattr(args, 'radius_multiplier', 2.0))
        if not isinstance(grid_size, int) or grid_size < 2:
            raise ValueError('grid_size must be an integer >=2')
        if not math.isfinite(radius_multiplier) or radius_multiplier <= 0:
            raise ValueError('radius_multiplier must be finite and positive')
        if args.ndim < 1 or args.K < 1 or args.hid_dim < 2 or args.hid_dim % 2 or args.te_dim < 3:
            raise ValueError('Invalid dimensions (hidden dimension must be positive and even)')
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError('tau must be finite and positive, in input timestamp units')
        # Preserve initialization order and checkpoint names of the frozen full model.
        frontend = HistoricalInitialization(args)
        del frontend.pre_conv
        frontend.local_net = nn.Sequential(nn.Linear(2,32),nn.ReLU(),nn.Linear(32,1))
        base = HistoricalInitialization(args)
        self.N, self.K, self.hid = args.ndim, args.K, args.hid_dim
        for name in ('pre_conv','te_scale','te_per_sin','te_per_cos','te_proj1d','temporal_aggregation'):
            setattr(self,name,getattr(base,name))
        d = self.hid
        self.token_proj = nn.Linear(3,d)
        self.variable_embedding = nn.Embedding(self.N,d)
        self.temporal_attn = nn.MultiheadAttention(d,1,batch_first=True,dropout=0.)
        self.variable_attn = nn.MultiheadAttention(d,1,batch_first=True,dropout=0.)
        self.query_attn = nn.MultiheadAttention(d,1,batch_first=True,dropout=0.)
        self.temporal_norm = nn.LayerNorm(d)
        self.variable_norm = nn.LayerNorm(d)
        self.query_proj = nn.Linear(args.te_dim,d)
        self.decoder = nn.Sequential(nn.Linear(d+args.te_dim,d),nn.ReLU(),nn.Linear(d,1))
        del self.pre_conv
        for name in ('local_net','te_scale','te_per_sin','te_per_cos','te_proj1d','temporal_aggregation'):
            setattr(self,name,getattr(frontend,name))
        self.register_buffer('tau_initial',torch.tensor(float(tau)))
        self.register_buffer('grid',torch.linspace(0,1,grid_size))
        self.log_tau_ratio = nn.Parameter(torch.zeros(grid_size))
        self.grid_size = grid_size
        self.radius_multiplier = radius_multiplier

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Accept historical checkpoints without registering the module twice.
        old_prefix = prefix + 'intra.'
        new_prefix = prefix + 'temporal_aggregation.'
        for key in list(state_dict):
            if key.startswith(old_prefix):
                new_key = new_prefix + key[len(old_prefix):]
                if new_key in state_dict:
                    error_msgs.append(f'Ambiguous checkpoint keys: {key} and {new_key}')
                else:
                    state_dict[new_key] = state_dict[key]
                del state_dict[key]
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    @property
    def tau(self):
        return self.tau_initial * self.log_tau_ratio.exp()

    def grid_features(self, X, T, M):
        B, L, N = X.shape
        if T.ndim == 2:
            T = T[..., None].expand_as(X)
        tau = self.tau.reshape(1, 1, -1, 1)
        radius = self.radius_multiplier * tau
        valid = M > 0
        lo = T.masked_fill(~valid, float('inf')).amin((1, 2))
        hi = T.masked_fill(~valid, -float('inf')).amax((1, 2))
        available = valid.any((1, 2))
        lo = torch.where(available, lo, 0.0)
        hi = torch.where(available, hi, lo)
        span = hi - lo
        coords = self.grid[None, :].expand(B, -1)
        coords = torch.where((span > 0)[:, None], coords, torch.zeros_like(coords))
        Q = lo[:, None] + span[:, None] * coords
        delta = T.permute(0, 2, 1)[:, :, None, :] - Q[:, None, :, None]
        support = valid.permute(0, 2, 1)[:, :, None, :] & (delta.abs() <= radius)
        anchor_ok = (span > 0)[:, None] | (torch.arange(self.grid_size, device=X.device)[None, :] == 0)
        support = support & anchor_ok[:, None, :, None]
        bi, ni, qi, li = support.nonzero(as_tuple=True)
        selected_tau = self.tau.reshape(-1)
        selected_tau = selected_tau[qi] if selected_tau.numel() > 1 else selected_tau[0]
        selected_delta = delta[bi, ni, qi, li] / selected_tau
        features = self.local_net(torch.stack((X[bi, li, ni], selected_delta), -1)).squeeze(-1)
        weights = torch.exp(-0.5 * selected_delta.square())
        index = (bi * N + ni) * self.grid.numel() + qi
        size = B * N * self.grid.numel()
        numerator = X.new_zeros(size).index_add(0, index, features * weights)
        mass = X.new_zeros(size).index_add(0, index, weights)
        mask = mass > 0
        U = (numerator / torch.where(mask, mass, torch.ones_like(mass))).reshape(B, N, -1)
        mask = mask.reshape(B, N, -1)
        return (U, mask, Q, coords)

    def _TE(self, t):
        return torch.cat((self.te_scale(t), torch.sin(self.te_per_sin(t)), torch.cos(self.te_per_cos(t))), -1)

    def encode(self, X, times, mask):
        B, _, N = X.shape
        U, supported, q, coords = self.grid_features(X, times, mask)
        A = self.grid.numel()
        raw = q[:, None, :].expand(B, N, A).reshape(B * N, A, 1)
        kernel_t = coords[:, None, :].expand(B, N, A).reshape(B * N, A, 1)
        enhanced = U.reshape(B * N, A, 1) + self.te_proj1d(self._TE(raw))
        pooled = self.temporal_aggregation(kernel_t, enhanced, supported.reshape(B * N, A, 1).to(X.dtype)).reshape(B, N, self.K + 1)
        available = pooled[..., -1] > 0
        centre = self.temporal_aggregation.c.view(1, 1, self.K).expand(B, N, -1)
        token = self.token_proj(torch.stack((pooled[..., :self.K], centre, available[:, :, None].expand(-1, -1, self.K).to(X.dtype)), -1))
        token = token + self.variable_embedding.weight[None, :, None, :]
        u = token.reshape(B * N, self.K, self.hid)
        v = self.temporal_norm(u)
        u = u + self.temporal_attn(v, v, v, need_weights=False)[0]
        u = u.reshape(B, N, self.K, self.hid).permute(0, 2, 1, 3).reshape(B * self.K, N, self.hid)
        v = self.variable_norm(u)
        invalid = (~available)[:, None, :].expand(-1, self.K, -1).reshape(B * self.K, N)
        all_empty = invalid.all(-1)
        safe = invalid.clone()
        safe[all_empty, 0] = False
        update = self.variable_attn(v, v, v, key_padding_mask=safe, need_weights=False)[0]
        update = update.masked_fill(all_empty[:, None, None], 0.0)
        return (u + update).reshape(B, self.K, N, self.hid).permute(0, 2, 1, 3)

    def forecasting(self, query_times, X, history_times, mask=None):
        mask = torch.ones_like(X) if mask is None else mask
        B, L, N = X.shape
        memory = self.encode(X, history_times, mask).reshape(B * N, self.K, self.hid)
        if query_times.ndim == 2:
            query_times = query_times[..., None]
        te = self._TE(query_times)
        Q = te.shape[1]
        query = self.query_proj(te)[:, None, :, :] + self.variable_embedding.weight[None, :, None, :]
        query = query.reshape(B * N, Q, self.hid)
        read = self.query_attn(query, memory, memory, need_weights=False)[0] + query
        te = te[:, None, :, :].expand(-1, N, -1, -1).reshape(B * N, Q, -1)
        y = self.decoder(torch.cat((read, te), -1)).reshape(B, N, Q)
        return y.permute(0, 2, 1).unsqueeze(0)

    def forward(self, *args, **kwargs):
        return self.forecasting(*args, **kwargs)
