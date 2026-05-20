import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ---------------------------------------------------------------------------
# PACR: Phase-Aligned Cycle-Residual forecasting
#
# Architecture:
#   Input (B, L, C) with L=96
#     -> RevIN normalization
#     -> PhaseAdaptiveCycle subtracts a shifted learned recurrent pattern
#     -> Channel-independent reshape (B*C, L)
#     -> TemporalMLP backbone with time-step mixing
#     -> AdaptiveSpectralFilter for residual frequency correction
#     -> SparsePeriodRouterHead for residual-scale selection
#     -> PhaseAdaptiveCycle restores the future recurrent pattern
#     -> RevIN denormalization
#
# Key design choices:
#   1. PhaseAdaptiveCycle models recurring structure with a bounded
#      sample-level fractional phase shift.
#   2. AdaptiveSpectralFilter adds a zero-initialized complex residual
#      correction with low-rank input-conditioned gains.
#   3. SparsePeriodRouterHead selects among residual period heads with
#      sparsemax/top-k routing.
# ---------------------------------------------------------------------------


class RecurrentCycle(nn.Module):
    """Learnable periodic pattern indexed by time position modulo cycle."""
    def __init__(self, cycle_len, enc_in):
        super().__init__()
        self.cycle_len = cycle_len
        self.w = nn.Parameter(torch.zeros(cycle_len, enc_in))

    def forward(self, index, length):
        offsets = torch.arange(length, device=index.device)
        idx = (index.long().unsqueeze(1) + offsets.unsqueeze(0)) % self.cycle_len
        return self.w[idx]


class PhaseAdaptiveCycle(nn.Module):
    """Learnable cycle memory with an input-conditioned fractional phase shift.

    The original recurrent cycle assumes that every sample is aligned to the
    same phase.  Real traffic/weather/electricity data often drift by a few
    time steps, so this module predicts a small continuous shift and samples the
    cycle memory with circular linear interpolation.  It is zero-initialized and
    therefore starts exactly as the vanilla RecurrentCycle.
    """
    def __init__(self, cycle_len, enc_in, seq_len, hidden=32, max_shift=2.0, dropout=0.0):
        super().__init__()
        self.cycle_len = cycle_len
        if max_shift is None or float(max_shift) <= 0:
            # Auto range: large enough to cover realistic local drift but still
            # bounded to a fraction of the observed window.
            max_shift = max(2.0, min(0.15 * cycle_len, 0.25 * seq_len))
        self.max_shift = float(max_shift)
        self.w = nn.Parameter(torch.zeros(cycle_len, enc_in))
        hidden = max(1, int(hidden))
        self.shift_net = nn.Sequential(
            nn.LayerNorm(seq_len * 3),
            nn.Linear(seq_len * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.shift_net[-1].weight)
        nn.init.zeros_(self.shift_net[-1].bias)

    def estimate_shift(self, x):
        # x: (B, L, C).  Mean alone can wash out high-dimensional datasets, so
        # use level, cross-channel dispersion, and temporal-change energy.
        level = x.mean(dim=-1)
        spread = x.std(dim=-1, unbiased=False)
        diff = F.pad(x[:, 1:, :] - x[:, :-1, :], (0, 0, 1, 0))
        change = diff.abs().mean(dim=-1)
        summary = torch.cat([level, spread, change], dim=-1)
        shift = torch.tanh(self.shift_net(summary)).squeeze(-1)
        return shift * self.max_shift

    def forward(self, index, length, shift=None):
        offsets = torch.arange(length, device=index.device, dtype=torch.float32)
        pos = index.float().unsqueeze(1) + offsets.unsqueeze(0)
        if shift is not None and self.max_shift > 0:
            pos = pos + shift.float().unsqueeze(1)

        left_float = torch.floor(pos)
        left = left_float.long() % self.cycle_len
        right = (left + 1) % self.cycle_len
        frac = (pos - left_float).unsqueeze(-1).to(self.w.dtype)

        left_val = self.w[left]
        right_val = self.w[right]
        return left_val * (1.0 - frac) + right_val * frac


class TemporalMLP(nn.Module):
    """Pre-norm MLP block that mixes across time steps (residual)."""
    def __init__(self, seq_len, d_ff, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(seq_len)
        self.net = nn.Sequential(
            nn.Linear(seq_len, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, seq_len), nn.Dropout(dropout))

    def forward(self, x):
        return x + self.net(self.norm(x))


class SpectralFilter(nn.Module):
    """Learnable frequency-domain residual filter.

    Applies real FFT, modulates each frequency bin with a learnable
    scalar weight, then transforms back.  Weights initialised to zero
    so the module outputs zeros at the start of training (identity when
    used as a residual addition).

    Enhanced mode (n_spectral_layers >= 2): stacks multiple spectral
    transforms with GELU non-linearity between them, allowing the model
    to learn non-linear frequency interactions (e.g. harmonics).
    """
    def __init__(self, seq_len, n_layers=1):
        super().__init__()
        self.n_freq = seq_len // 2 + 1
        self.n_layers = n_layers
        self.weights = nn.ParameterList([
            nn.Parameter(torch.zeros(self.n_freq)) for _ in range(n_layers)])
        if n_layers >= 2:
            self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # x: (B*C, L)
        if self.n_layers == 1:
            X = torch.fft.rfft(x, dim=-1)
            X = X * self.weights[0].unsqueeze(0)
            return torch.fft.irfft(X, n=x.shape[-1], dim=-1)
        # Multi-layer spectral filtering with GELU between frequency blocks.
        h = x
        for i, w in enumerate(self.weights):
            H = torch.fft.rfft(h, dim=-1)
            H = H * w.unsqueeze(0)
            h = torch.fft.irfft(H, n=x.shape[-1], dim=-1)
            if i < self.n_layers - 1:
                h = F.gelu(h)
        return self.gate * h


class AdaptiveSpectralFilter(nn.Module):
    """Input-adaptive complex spectral residual filter.

    Compared with the original real-valued per-frequency gain, this filter can
    learn phase-aware corrections through complex weights and can adapt its
    frequency response to each sample through a small low-rank gate.
    """
    def __init__(self, seq_len, rank=8, dropout=0.0):
        super().__init__()
        self.n_freq = seq_len // 2 + 1
        rank = max(1, min(int(rank), self.n_freq))
        self.real = nn.Parameter(torch.zeros(self.n_freq))
        self.imag = nn.Parameter(torch.zeros(self.n_freq))
        self.norm = nn.LayerNorm(self.n_freq * 3)
        self.gate = nn.Sequential(
            nn.Linear(self.n_freq * 3, rank),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(rank, self.n_freq * 2),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        orig_dtype = x.dtype
        h = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        X = torch.fft.rfft(h, dim=-1)
        features = torch.cat([X.real, X.imag, torch.log1p(X.abs())], dim=-1)
        adaptive = torch.tanh(self.gate(self.norm(features)))
        adaptive_real, adaptive_imag = adaptive.chunk(2, dim=-1)
        adaptive_gain = torch.complex(adaptive_real, adaptive_imag)
        base_gain = torch.complex(self.real, self.imag).unsqueeze(0)
        Y = X * (base_gain + adaptive_gain)
        y = torch.fft.irfft(Y, n=x.shape[-1], dim=-1)
        return self.dropout(y).to(orig_dtype)


class ChannelMixer(nn.Module):
    """Low-rank residual mixer across variables.

    This gives PACR a lightweight path for cross-channel interaction
    on multivariate datasets without introducing a full CxC projection.
    The last layer is zero-initialized so the mixer starts as identity.
    """
    def __init__(self, enc_in, rank, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(enc_in)
        self.net = nn.Sequential(
            nn.Linear(enc_in, rank),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(rank, enc_in),
            nn.Dropout(dropout),
        )
        nn.init.zeros_(self.net[-2].weight)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self, x):
        # x: (B, L, C)
        return x + self.net(self.norm(x))


class ChannelPrototypeMixer(nn.Module):
    """Sample-adaptive prototype mixer across channels.

    High-dimensional datasets such as Traffic contain groups of variables that
    rise and fall together.  This module forms a small set of latent channel
    prototypes from each sample, then lets every channel read a context vector
    from those prototypes.  It is a native low-rank alternative to dense
    C-by-C attention and keeps the temporal dimension explicit.
    """
    def __init__(self, seq_len, num_prototypes=32, hidden=128, dropout=0.0, gate_init=0.1):
        super().__init__()
        self.seq_len = int(seq_len)
        self.num_prototypes = max(1, int(num_prototypes))
        hidden = max(1, int(hidden))

        self.assign_norm = nn.LayerNorm(self.seq_len)
        self.assign = nn.Linear(self.seq_len, self.num_prototypes)
        self.context_norm = nn.LayerNorm(self.seq_len)
        self.refine = nn.Sequential(
            nn.Linear(self.seq_len, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.seq_len),
            nn.Dropout(dropout),
        )
        nn.init.zeros_(self.refine[-2].weight)
        nn.init.zeros_(self.refine[-2].bias)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, x):
        # x: (B, L, C)
        tokens = x.permute(0, 2, 1)  # (B, C, L)
        logits = self.assign(self.assign_norm(tokens))
        write = torch.softmax(logits, dim=1)
        proto = torch.einsum('bck,bcl->bkl', write, tokens)
        read = torch.softmax(logits, dim=-1)
        context = torch.einsum('bck,bkl->bcl', read, proto)
        delta = self.refine(self.context_norm(context - tokens))
        mixed = tokens + torch.tanh(self.gate).to(tokens.dtype) * delta
        return mixed.permute(0, 2, 1)


class OutputChannelMixer(nn.Module):
    """Low-rank cross-channel residual mixer on forecast outputs."""
    def __init__(self, enc_in, rank, dropout, gate_init=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(enc_in)
        self.net = nn.Sequential(
            nn.Linear(enc_in, rank),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(rank, enc_in),
            nn.Dropout(dropout),
        )
        nn.init.zeros_(self.net[-2].weight)
        nn.init.zeros_(self.net[-2].bias)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, x):
        # x: (B, P, C)
        return x + torch.tanh(self.gate).to(x.dtype) * self.net(self.norm(x))


class CycleContextSketch(nn.Module):
    """Compress a long lookback into a shorter cycle-aligned context.

    This is intentionally simple and native to PACR: the long sequence is
    split into equal-length context blocks, then the model learns how much to
    trust the recent block, the recency-weighted block mean, and the block-to-
    block drift.  The downstream PACR core can stay compact while still
    receiving information from the full lookback window.
    """
    def __init__(self, input_len, context_len, dropout=0.0):
        super().__init__()
        self.input_len = int(input_len)
        self.context_len = int(context_len)
        self.decay_logit = nn.Parameter(torch.tensor(1.0))
        self.mean_gate = nn.Parameter(torch.tensor(0.0))
        self.drift_gate = nn.Parameter(torch.tensor(0.0))
        self.norm = nn.LayerNorm(context_len)
        self.refine = nn.Sequential(
            nn.Linear(context_len, context_len),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(context_len, context_len),
            nn.Dropout(dropout),
        )
        nn.init.zeros_(self.refine[-2].weight)
        nn.init.zeros_(self.refine[-2].bias)

    def forward(self, x):
        # x: (B, L, C)
        B, L, C = x.shape
        K = self.context_len
        if L <= K:
            if L < K:
                pad = x[:, :1, :].expand(-1, K - L, -1)
                x = torch.cat([pad, x], dim=1)
            return x[:, -K:, :]

        pad_len = (math.ceil(L / K) * K) - L
        if pad_len > 0:
            pad = x[:, :1, :].expand(-1, pad_len, -1)
            x = torch.cat([pad, x], dim=1)

        n_blocks = x.shape[1] // K
        blocks = x.permute(0, 2, 1).reshape(B, C, n_blocks, K)
        recent = blocks[:, :, -1, :]

        age = torch.arange(n_blocks, device=x.device, dtype=x.dtype)
        age = age - age[-1]
        decay = F.softplus(self.decay_logit).to(x.dtype)
        weights = torch.softmax(decay * age, dim=0).view(1, 1, n_blocks, 1)
        context_mean = (blocks * weights).sum(dim=2)

        if n_blocks > 1:
            drift = recent - blocks[:, :, -2, :]
        else:
            drift = torch.zeros_like(recent)

        sketch = recent
        sketch = sketch + torch.tanh(self.mean_gate).to(x.dtype) * (context_mean - recent)
        sketch = sketch + torch.tanh(self.drift_gate).to(x.dtype) * drift
        sketch = sketch + self.refine(self.norm(sketch))
        return sketch.reshape(B, C, K).permute(0, 2, 1)


class CycleChannelAttn(nn.Module):
    """Cycle-aware cross-channel attention (inspired by TQNet ATQ).

    Maintains a separate learnable temporal query (cycle_len, enc_in)
    indexed by cycle position.  The query guides MultiheadAttention
    across channels: each channel is a token with seq_len features.
    """
    def __init__(self, seq_len, cycle_len, enc_in, num_heads=4, dropout=0.0, attn_dropout=0.5):
        super().__init__()
        self.cycle_len = cycle_len
        self.temporal_query = nn.Parameter(torch.zeros(cycle_len, enc_in))
        self.attn = nn.MultiheadAttention(
            embed_dim=seq_len, num_heads=num_heads,
            batch_first=True, dropout=attn_dropout)

    def forward(self, x, cycle_index, length):
        # x: (B, L, C)
        # Build query from learnable temporal_query indexed by cycle position
        offsets = torch.arange(length, device=cycle_index.device)
        idx = (cycle_index.long().unsqueeze(1) + offsets.unsqueeze(0)) % self.cycle_len
        query = self.temporal_query[idx]       # (B, L, C)

        x_t = x.permute(0, 2, 1)              # (B, C, L)
        q = query.permute(0, 2, 1)            # (B, C, L)
        out, _ = self.attn(query=q, key=x_t, value=x_t)
        return out.permute(0, 2, 1)           # (B, L, C)


class DynamicCycleBasis(nn.Module):
    """Input-conditioned future cycle residual for 96-step lookback runs.

    The fixed cycle memory stores a global periodic template.  This module adds
    a small sample/channel-specific correction: recent level, slope, volatility,
    and local drift choose a low-rank combination of learnable future phase
    bases.  It is zero-started through the coefficient path, so enabling it does
    not disturb the existing PACR solution at initialization.
    """
    def __init__(self, cycle_len, pred_len, enc_in, rank=8, hidden=16, gate_init=0.1, dropout=0.0):
        super().__init__()
        self.cycle_len = int(cycle_len)
        self.pred_len = int(pred_len)
        self.enc_in = int(enc_in)
        rank = max(1, int(rank))
        hidden = max(1, int(hidden))

        self.phase_basis = nn.Parameter(torch.empty(self.cycle_len, rank))
        self.horizon_basis = nn.Parameter(torch.empty(self.pred_len, rank))
        nn.init.normal_(self.phase_basis, mean=0.0, std=0.02)
        nn.init.normal_(self.horizon_basis, mean=0.0, std=0.01)

        self.channel_coeff = nn.Parameter(torch.zeros(self.enc_in, rank))
        self.feature_norm = nn.LayerNorm(6)
        self.coeff = nn.Sequential(
            nn.Linear(6, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, rank),
        )
        nn.init.zeros_(self.coeff[-1].weight)
        nn.init.zeros_(self.coeff[-1].bias)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, x, cycle_index):
        # x: (B, L, C), already in the model's normalized space.
        B, L, C = x.shape
        xt = x.permute(0, 2, 1)
        first = xt[:, :, 0]
        last = xt[:, :, -1]
        mean = xt.mean(dim=-1)
        std = xt.std(dim=-1, unbiased=False)
        slope = (last - first) / float(max(L - 1, 1))
        span = max(1, L // 4)
        local_drift = xt[:, :, -span:].mean(dim=-1) - xt[:, :, :span].mean(dim=-1)
        if L > 1:
            volatility = (xt[:, :, 1:] - xt[:, :, :-1]).abs().mean(dim=-1)
        else:
            volatility = torch.zeros_like(last)

        features = torch.stack([mean, std, last, slope, local_drift, volatility], dim=-1)
        coeff = torch.tanh(self.coeff(self.feature_norm(features)))
        coeff = coeff + self.channel_coeff[:C].unsqueeze(0).to(coeff.dtype)

        offsets = torch.arange(self.pred_len, device=x.device)
        idx = (cycle_index.long().unsqueeze(1) + offsets.unsqueeze(0)) % self.cycle_len
        basis = self.phase_basis[idx].to(x.dtype)
        basis = basis + self.horizon_basis[:self.pred_len].unsqueeze(0).to(x.dtype)
        out = torch.einsum('bpr,bcr->bpc', basis, coeff.to(x.dtype))
        return torch.tanh(self.gate).to(x.dtype) * out


class CyclePhaseReplay(nn.Module):
    """Replay observed residuals that share the same cycle phase as the future.

    With seq_len fixed at 96, Traffic/Solar cannot use a longer raw lookback.
    This module builds a compact per-sample phase memory from the available
    96-step residual.  Future steps read the most recent averaged residual at
    the same modulo-cycle phase, while missing phases contribute zero.  Learned
    phase, horizon, and channel reliabilities keep the replay path lightweight
    and data-adaptive.
    """
    def __init__(self, cycle_len, pred_len, enc_in, gate_init=0.1):
        super().__init__()
        self.cycle_len = int(cycle_len)
        self.pred_len = int(pred_len)
        self.enc_in = int(enc_in)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.phase_gain = nn.Parameter(torch.zeros(self.cycle_len))
        self.horizon_gain = nn.Parameter(torch.zeros(self.pred_len))
        self.channel_gain = nn.Parameter(torch.zeros(self.enc_in))

    def forward(self, residual, cycle_index):
        # residual: (B, L, C), in normalized residual space.
        B, L, C = residual.shape
        offsets = torch.arange(L, device=residual.device)
        obs_phase = (cycle_index.long().unsqueeze(1) - L + offsets.unsqueeze(0)) % self.cycle_len

        memory = residual.new_zeros(B, self.cycle_len, C)
        counts = residual.new_zeros(B, self.cycle_len, 1)
        memory.scatter_add_(1, obs_phase.unsqueeze(-1).expand(-1, -1, C), residual)
        counts.scatter_add_(1, obs_phase.unsqueeze(-1), torch.ones(B, L, 1, device=residual.device, dtype=residual.dtype))
        memory = memory / counts.clamp_min(1.0)
        mask = (counts > 0).to(residual.dtype)

        future_offsets = torch.arange(self.pred_len, device=residual.device)
        future_phase = (cycle_index.long().unsqueeze(1) + future_offsets.unsqueeze(0)) % self.cycle_len
        replay = memory.gather(1, future_phase.unsqueeze(-1).expand(-1, -1, C))
        replay = replay * mask.gather(1, future_phase.unsqueeze(-1))

        phase_gain = self.phase_gain[future_phase].unsqueeze(-1).to(residual.dtype)
        horizon_gain = self.horizon_gain[:self.pred_len].view(1, self.pred_len, 1).to(residual.dtype)
        channel_gain = self.channel_gain[:C].view(1, 1, C).to(residual.dtype)
        reliability = 1.0 + 0.25 * torch.tanh(phase_gain + horizon_gain + channel_gain)
        return torch.tanh(self.gate).to(residual.dtype) * reliability * replay


class CycleTemplateModulator(nn.Module):
    """Sample-level amplitude/bias correction for the learned cycle template."""
    def __init__(self, enc_in, hidden=16, scale_gate_init=0.1, bias_gate_init=0.05, dropout=0.0):
        super().__init__()
        hidden = max(1, int(hidden))
        self.enc_in = int(enc_in)
        self.feature_norm = nn.LayerNorm(8)
        self.net = nn.Sequential(
            nn.Linear(8, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.channel_scale = nn.Parameter(torch.zeros(self.enc_in))
        self.channel_bias = nn.Parameter(torch.zeros(self.enc_in))
        self.scale_gate = nn.Parameter(torch.tensor(float(scale_gate_init)))
        self.bias_gate = nn.Parameter(torch.tensor(float(bias_gate_init)))

    def forward(self, x, cycle_template):
        # x: (B, L, C), cycle_template: (B, P, C)
        B, L, C = x.shape
        xt = x.permute(0, 2, 1)
        first = xt[:, :, 0]
        last = xt[:, :, -1]
        mean = xt.mean(dim=-1)
        std = xt.std(dim=-1, unbiased=False)
        low = xt.amin(dim=-1)
        high = xt.amax(dim=-1)
        slope = (last - first) / float(max(L - 1, 1))
        span = max(1, L // 4)
        recent = xt[:, :, -span:].mean(dim=-1)
        early = xt[:, :, :span].mean(dim=-1)
        if L > 1:
            volatility = (xt[:, :, 1:] - xt[:, :, :-1]).abs().mean(dim=-1)
        else:
            volatility = torch.zeros_like(last)

        features = torch.stack([mean, std, low, high, last, slope, recent - early, volatility], dim=-1)
        state = self.net(self.feature_norm(features))
        scale_state = torch.tanh(state[..., 0] + self.channel_scale[:C].unsqueeze(0).to(state.dtype))
        bias_state = state[..., 1] + self.channel_bias[:C].unsqueeze(0).to(state.dtype)
        scale = torch.tanh(self.scale_gate).to(x.dtype) * scale_state.to(x.dtype).unsqueeze(1)
        bias = torch.tanh(self.bias_gate).to(x.dtype) * bias_state.to(x.dtype).unsqueeze(1)
        return scale * cycle_template + bias


class TemporalPhaseAdapter(nn.Module):
    """Low-rank horizon residual conditioned on the 96-step residual trace.

    Traffic-style long horizons need more than a static cycle memory: the last
    few days often tell us whether the next weekly template should be lifted,
    damped, or locally tilted.  This adapter keeps that correction native to
    PACR.  Each channel's 96-step residual trace produces a small set of
    coefficients; future horizon and cycle phase provide learnable bases that
    turn those coefficients into a 720-step residual.
    """
    def __init__(
        self,
        seq_len,
        pred_len,
        cycle_len,
        enc_in,
        rank=16,
        hidden=128,
        dropout=0.0,
        gate_init=0.1,
        use_direct=True,
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.cycle_len = int(cycle_len)
        self.enc_in = int(enc_in)
        rank = max(1, int(rank))
        hidden = max(rank, int(hidden))

        self.norm = nn.LayerNorm(self.seq_len)
        self.encoder = nn.Sequential(
            nn.Linear(self.seq_len, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, rank),
        )
        self.horizon_basis = nn.Parameter(torch.empty(self.pred_len, rank))
        self.phase_basis = nn.Parameter(torch.empty(self.cycle_len, rank))
        self.channel_bias = nn.Parameter(torch.zeros(self.enc_in, rank))
        nn.init.normal_(self.horizon_basis, mean=0.0, std=0.02)
        nn.init.normal_(self.phase_basis, mean=0.0, std=0.02)

        self.use_direct = bool(use_direct)
        if self.use_direct:
            self.direct = nn.Linear(self.seq_len, self.pred_len)
            nn.init.normal_(self.direct.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.direct.bias)
        else:
            self.direct = None

        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, x, cycle_index):
        # x: (B, L, C), in normalized residual space after the PACR
        # input cycle has been removed.
        B, L, C = x.shape
        xt = x.permute(0, 2, 1).reshape(B * C, L)
        zn = self.norm(xt)
        coeff = torch.tanh(self.encoder(zn)).reshape(B, C, -1)
        coeff = coeff + self.channel_bias[:C].unsqueeze(0).to(coeff.dtype)

        offsets = torch.arange(self.pred_len, device=x.device)
        phase = (cycle_index.long().unsqueeze(1) + offsets.unsqueeze(0)) % self.cycle_len
        basis = self.horizon_basis[:self.pred_len].unsqueeze(0).to(x.dtype)
        basis = basis + self.phase_basis[phase].to(x.dtype)

        out = torch.einsum('bpr,bcr->bpc', basis, coeff.to(x.dtype))
        if self.direct is not None:
            direct = self.direct(zn).reshape(B, C, self.pred_len).permute(0, 2, 1)
            out = out + direct.to(out.dtype)
        return torch.tanh(self.gate).to(out.dtype) * out


class ResidualProjectorBlock(nn.Module):
    """Gated residual MLP block used by TemporalResidualProjector."""
    def __init__(self, hidden, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden * 2)
        self.fc2 = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h, gate = self.fc1(self.norm(x)).chunk(2, dim=-1)
        h = F.gelu(h) * torch.sigmoid(gate)
        return x + self.dropout(self.fc2(self.dropout(h)))


class TemporalResidualProjector(nn.Module):
    """Nonlinear residual seq-to-horizon projector native to PACR.

    The sparse period head is deliberately compact.  For very long horizons on
    dense datasets, a channel-independent residual projector gives the model a
    higher-capacity correction path while still operating only on PACR's
    own residual representation.
    """
    def __init__(self, seq_len, pred_len, hidden=512, depth=2, dropout=0.0, gate_init=0.1):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        hidden = max(1, int(hidden))
        depth = max(1, int(depth))

        self.input_norm = nn.LayerNorm(self.seq_len)
        self.input_proj = nn.Linear(self.seq_len, hidden)
        self.blocks = nn.ModuleList([
            ResidualProjectorBlock(hidden, dropout) for _ in range(depth)
        ])
        self.output_norm = nn.LayerNorm(hidden)
        self.output_drop = nn.Dropout(dropout)
        self.output_proj = nn.Linear(hidden, self.pred_len)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, x):
        # x: (B, L, C), normalized residual space.
        B, L, C = x.shape
        h = x.permute(0, 2, 1).reshape(B * C, L)
        h = self.input_proj(self.input_norm(h))
        for block in self.blocks:
            h = block(h)
        out = self.output_proj(self.output_drop(self.output_norm(h)))
        out = out.reshape(B, C, self.pred_len).permute(0, 2, 1)
        return torch.tanh(self.gate).to(out.dtype) * out


class CycleResidualReliabilityGate(nn.Module):
    """Sample-level reliability gate for native residual candidates.

    The gate is intentionally small: it reads summary statistics from the
    96-step context and predicts softmax weights over a fixed set of residual
    forecast candidates.  It is trained end-to-end with the forecaster and is
    not a validation-time calibration layer.
    """
    def __init__(self, num_candidates=4, hidden=32, buckets=1, core_bias=2.0, blend_init=0.1, dropout=0.0):
        super().__init__()
        self.num_candidates = int(num_candidates)
        self.buckets = max(1, int(buckets))
        hidden = max(1, int(hidden))
        self.norm = nn.LayerNorm(6)
        self.net = nn.Sequential(
            nn.Linear(6, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.buckets * self.num_candidates),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            bias = self.net[-1].bias.view(self.buckets, self.num_candidates)
            bias[:, 0].fill_(float(core_bias))
        self.blend_gate = nn.Parameter(torch.tensor(float(blend_init)))
        self.last_weights = None

    def forward(self, features, candidates):
        # candidates: list of (B, P, C) tensors in the same normalized residual
        # space.  The first candidate is the PACR core path.
        if len(candidates) != self.num_candidates:
            raise ValueError(f'expected {self.num_candidates} reliability candidates, got {len(candidates)}')
        stacked = torch.stack(candidates, dim=-1)
        B, P, _, K = stacked.shape
        logits = self.net(self.norm(features.float())).view(B, self.buckets, K)
        weights = torch.softmax(logits, dim=-1).to(stacked.dtype)
        self.last_weights = weights.detach()
        if self.buckets == 1:
            weights = weights[:, :1, :].expand(-1, P, -1)
        else:
            bucket_idx = torch.arange(P, device=stacked.device) * self.buckets // P
            weights = weights[:, bucket_idx, :]
        fused = (stacked * weights.unsqueeze(2)).sum(dim=-1)
        blend = torch.tanh(self.blend_gate).to(stacked.dtype)
        return candidates[0] + blend * (fused - candidates[0])


def sparsemax(logits, dim=-1):
    """Sparsemax projection onto the probability simplex."""
    logits = logits - logits.mean(dim=dim, keepdim=True)
    zs = torch.sort(logits, descending=True, dim=dim).values
    range_shape = [1] * logits.dim()
    range_shape[dim] = logits.shape[dim]
    bound = torch.arange(
        1,
        logits.shape[dim] + 1,
        device=logits.device,
        dtype=logits.dtype,
    ).view(range_shape)
    cumulative = zs.cumsum(dim)
    support = bound * zs > (cumulative - 1)
    k = support.sum(dim=dim, keepdim=True).clamp(min=1)
    tau = (cumulative.gather(dim, k - 1) - 1) / k.to(logits.dtype)
    return torch.clamp(logits - tau, min=0)


class SparsePeriodRouterHead(nn.Module):
    """Period-sparse heads with sparsemax/top-k input-conditioned routing."""
    def __init__(
        self,
        seq_len,
        pred_len,
        periods,
        d_head,
        dropout,
        use_shortcut=False,
        router='sparsemax',
        router_temp=2.0,
        router_top_k=0,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.periods = list(periods)
        self.use_shortcut = bool(use_shortcut)
        self.router = str(router or 'sparsemax').lower()
        self.router_temp = float(router_temp)
        self.router_top_k = max(0, int(router_top_k))
        self.heads = nn.ModuleList()
        self.shortcuts = nn.ModuleList()
        self.meta = []

        for period in self.periods:
            seg_x = seq_len // period
            padded_p = math.ceil(pred_len / period) * period
            seg_y = padded_p // period
            self.meta.append((period, seg_x, padded_p, seg_y))
            self.heads.append(nn.Sequential(
                nn.Linear(seg_x, d_head),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_head, d_head),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_head, seg_y),
            ))
            if self.use_shortcut:
                self.shortcuts.append(nn.Linear(seg_x, seg_y))

        if len(self.periods) > 1:
            self.gate_norm = nn.LayerNorm(seq_len)
            self.gate_proj = nn.Linear(seq_len, len(self.periods))
            nn.init.normal_(self.gate_proj.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.gate_proj.bias)
        else:
            self.gate_norm = None
            self.gate_proj = None
        self.last_route_weights = None

    def _route(self, time_repr):
        logits = self.gate_proj(self.gate_norm(time_repr)) * self.router_temp
        if self.router == 'softmax':
            weights = torch.softmax(logits, dim=-1)
        else:
            weights = sparsemax(logits, dim=-1)

        if self.router_top_k > 0 and self.router_top_k < len(self.periods):
            _, idx = torch.topk(weights, self.router_top_k, dim=-1)
            mask = torch.zeros_like(weights).scatter_(-1, idx, 1.0)
            weights = weights * mask
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        self.last_route_weights = weights.detach()
        return weights

    def forward(self, time_repr):
        preds = []
        for i, (period, seg_x, padded_p, _) in enumerate(self.meta):
            h = time_repr.reshape(time_repr.shape[0], seg_x, period).permute(0, 2, 1)
            pred = self.heads[i](h)
            if self.use_shortcut:
                pred = pred + self.shortcuts[i](h)
            pred = pred.permute(0, 2, 1).reshape(time_repr.shape[0], padded_p)
            preds.append(pred[:, :self.pred_len])

        if len(preds) == 1:
            self.last_route_weights = None
            return preds[0]

        weights = self._route(time_repr)
        stacked = torch.stack(preds, dim=-1)
        return (stacked * weights.unsqueeze(1)).sum(dim=-1)


class LongCyclePatchBranch(nn.Module):
    """Direct long-history residual head for PACR.

    The branch looks at the full residual history before context compression and
    maps cycle-aligned history patches to future patches.  It shares the same
    sparse period routing idea as the main PACR head, but it is fed by
    raw long context so Traffic/Solar-style long-memory datasets do not have to
    rely on a 96-step extrapolation path.
    """
    def __init__(
        self,
        input_len,
        pred_len,
        periods,
        d_head,
        dropout,
        gate_init=0.1,
        router='sparsemax',
        router_temp=2.0,
        router_top_k=0,
    ):
        super().__init__()
        self.input_len = int(input_len)
        self.pred_len = int(pred_len)
        self.norm = nn.LayerNorm(input_len)
        self.head = SparsePeriodRouterHead(
            input_len,
            pred_len,
            periods,
            d_head,
            dropout,
            use_shortcut=True,
            router=router,
            router_temp=router_temp,
            router_top_k=router_top_k,
        )
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, long_repr):
        # long_repr: (B*C, input_len)
        return torch.tanh(self.gate).to(long_repr.dtype) * self.head(self.norm(long_repr))


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        input_L = configs.seq_len
        context_len = int(getattr(configs, 'context_len', 0) or 0)
        if context_len > 0 and context_len < input_L:
            L = context_len
        else:
            L = input_L
        P  = configs.pred_len
        C  = configs.enc_in
        cl = max(getattr(configs, 'cycle', 24), 1)
        d  = getattr(configs, 'd_model', 128)
        nl = getattr(configs, 'n_layers', 4)
        dp = getattr(configs, 'dropout', 0.3)
        d_head = getattr(configs, 'head_hidden', 0) or d
        d_time = getattr(configs, 'time_hidden', 0) or d
        ch_rank = max(getattr(configs, 'channel_mixer_rank', 0), 0)
        ch_layers = max(getattr(configs, 'channel_mixer_layers', 0), 0)
        out_ch_rank = max(getattr(configs, 'output_channel_mixer_rank', 0), 0)
        out_ch_layers = max(getattr(configs, 'output_channel_mixer_layers', 0), 0)
        self.use_revin = bool(getattr(configs, 'use_revin', 1))
        self.revin_affine = bool(getattr(configs, 'revin_affine', 0)) and self.use_revin
        attn_heads = max(getattr(configs, 'channel_attn_heads', 0), 0)
        self.time_mark_dim = max(getattr(configs, 'd_mark', 0), 0)
        self.use_future_time_features = bool(getattr(configs, 'use_future_time_features', 0)) and self.time_mark_dim > 0
        self.use_tq_branch = bool(getattr(configs, 'tq_branch', 0))
        self.core_only = bool(getattr(configs, 'core_only', 0))
        if self.core_only:
            self.use_tq_branch = False
        self.xpatch_branch_mode = int(getattr(configs, 'xpatch_branch', 0))
        if self.xpatch_branch_mode > 0:
            raise ValueError(
                "xpatch_branch is disabled for publishable PACR runs; "
                "use PACR-native options such as dynamic_cycle_basis instead."
            )
        self.use_xpatch_branch = False

        self.input_len = input_L
        self.core_len = L
        self.use_context_sketch = L < input_L
        self.ablation = str(getattr(configs, 'ablation', 'none') or 'none')
        self.no_cycle_memory = self.ablation == 'no_cycle'
        if self.revin_affine:
            self.revin_weight = nn.Parameter(torch.ones(1, 1, C))
            self.revin_bias = nn.Parameter(torch.zeros(1, 1, C))
        else:
            self.revin_weight = None
            self.revin_bias = None

        # Period for sparse head (must divide core length; default to 24)
        pl = getattr(configs, 'period_len', 0)
        if pl <= 0 or L % pl != 0:
            divisors = [p for p in range(min(L, 24), 0, -1) if L % p == 0]
            pl = 24 if L % 24 == 0 else divisors[0]

        alt_pl = getattr(configs, 'alt_period_len', 0)
        if alt_pl <= 0 or L % alt_pl != 0 or alt_pl == pl:
            alt_pl = 0

        raw_period_bank = str(getattr(configs, 'period_bank', '') or '').strip()
        periods = []

        def add_period(period):
            if period > 0 and L % period == 0 and period not in periods:
                periods.append(period)

        if raw_period_bank:
            for token in raw_period_bank.replace(';', ',').split(','):
                token = token.strip()
                if token:
                    try:
                        add_period(int(token))
                    except ValueError:
                        pass
        else:
            add_period(pl)
            add_period(alt_pl)
        if not periods:
            add_period(pl)

        raw_long_period_bank = str(getattr(configs, 'long_period_bank', '') or raw_period_bank or '').strip()
        long_periods = []

        def add_long_period(period):
            if period > 0 and input_L % period == 0 and period not in long_periods:
                long_periods.append(period)

        if raw_long_period_bank:
            for token in raw_long_period_bank.replace(';', ',').split(','):
                token = token.strip()
                if token:
                    try:
                        add_long_period(int(token))
                    except ValueError:
                        pass
        for period in periods:
            add_long_period(period)
        if not long_periods:
            add_long_period(pl if input_L % pl == 0 else 0)
        if not long_periods:
            divisors = [p for p in range(min(input_L, 24), 0, -1) if input_L % p == 0]
            add_long_period(24 if input_L % 24 == 0 else divisors[0])

        self.period_bank = periods
        self.long_period_bank = long_periods
        self.period_len = periods[0]
        self.alt_period_len = alt_pl if alt_pl in periods[1:] else 0

        self.seq_len  = L
        self.pred_len = P
        self.enc_in   = C
        self.cycle_len = cl
        self.last_phase_shift = None
        self.last_reliability_weights = None

        if self.use_context_sketch:
            self.context_sketch = CycleContextSketch(input_L, L, dropout=dp)
        else:
            self.context_sketch = None

        # --- Phase-adaptive recurrent cycle ---
        self.adaptive_cycle = bool(getattr(configs, 'adaptive_cycle', 1)) and not self.no_cycle_memory
        if self.no_cycle_memory:
            self.cycle = None
        elif self.adaptive_cycle:
            self.cycle = PhaseAdaptiveCycle(
                cl,
                C,
                input_L,
                hidden=getattr(configs, 'phase_shift_hidden', 32),
                max_shift=getattr(configs, 'max_phase_shift', 2.0),
                dropout=dp,
            )
        else:
            self.cycle = RecurrentCycle(cl, C)

        self.use_dynamic_cycle = bool(getattr(configs, 'dynamic_cycle_basis', 0)) and not self.no_cycle_memory
        if self.use_dynamic_cycle:
            self.dynamic_cycle = DynamicCycleBasis(
                cl,
                P,
                C,
                rank=getattr(configs, 'dynamic_cycle_rank', 8),
                hidden=getattr(configs, 'dynamic_cycle_hidden', 16),
                gate_init=getattr(configs, 'dynamic_cycle_gate', 0.1),
                dropout=dp,
            )
        else:
            self.dynamic_cycle = None

        self.use_cycle_replay = bool(getattr(configs, 'cycle_replay_branch', 0)) and not self.no_cycle_memory
        if self.use_cycle_replay:
            self.cycle_replay = CyclePhaseReplay(
                cl,
                P,
                C,
                gate_init=getattr(configs, 'cycle_replay_gate', 0.1),
            )
        else:
            self.cycle_replay = None

        self.use_cycle_template_mod = bool(getattr(configs, 'cycle_template_mod', 0)) and not self.no_cycle_memory
        if self.use_cycle_template_mod:
            self.cycle_template_mod = CycleTemplateModulator(
                C,
                hidden=getattr(configs, 'cycle_template_hidden', 16),
                scale_gate_init=getattr(configs, 'cycle_template_scale_gate', 0.1),
                bias_gate_init=getattr(configs, 'cycle_template_bias_gate', 0.05),
                dropout=dp,
            )
        else:
            self.cycle_template_mod = None

        self.use_temporal_phase_adapter = bool(getattr(configs, 'temporal_phase_adapter', 0)) and not self.no_cycle_memory
        if self.use_temporal_phase_adapter:
            self.temporal_phase_adapter = TemporalPhaseAdapter(
                L,
                P,
                cl,
                C,
                rank=getattr(configs, 'temporal_phase_rank', 16),
                hidden=getattr(configs, 'temporal_phase_hidden', 128),
                dropout=dp,
                gate_init=getattr(configs, 'temporal_phase_gate', 0.1),
                use_direct=bool(getattr(configs, 'temporal_phase_direct', 1)),
            )
        else:
            self.temporal_phase_adapter = None

        self.use_temporal_residual_projector = bool(getattr(configs, 'temporal_residual_projector', 0))
        if self.use_temporal_residual_projector:
            self.temporal_residual_projector = TemporalResidualProjector(
                L,
                P,
                hidden=getattr(configs, 'temporal_residual_hidden', d),
                depth=getattr(configs, 'temporal_residual_depth', 2),
                dropout=dp,
                gate_init=getattr(configs, 'temporal_residual_gate', 0.1),
            )
        else:
            self.temporal_residual_projector = None

        # --- Optional cross-channel mixing ---
        self.channel_mixers = nn.ModuleList(
            ChannelMixer(C, ch_rank, dp) for _ in range(ch_layers)
        ) if ch_rank > 0 and ch_layers > 0 else nn.ModuleList()

        proto_layers = max(getattr(configs, 'channel_prototype_layers', 0), 0)
        self.channel_prototype_mixers = nn.ModuleList(
            ChannelPrototypeMixer(
                L,
                num_prototypes=getattr(configs, 'channel_prototypes', 32),
                hidden=getattr(configs, 'channel_prototype_hidden', 128),
                dropout=dp,
                gate_init=getattr(configs, 'channel_prototype_gate', 0.1),
            ) for _ in range(proto_layers)
        ) if proto_layers > 0 else nn.ModuleList()

        self.output_channel_mixers = nn.ModuleList(
            OutputChannelMixer(
                C,
                out_ch_rank,
                dp,
                gate_init=getattr(configs, 'output_channel_mixer_gate', 0.1),
            ) for _ in range(out_ch_layers)
        ) if out_ch_rank > 0 and out_ch_layers > 0 else nn.ModuleList()

        # --- Cycle-aware cross-channel attention ---
        if self.no_cycle_memory:
            attn_heads = 0
        if attn_heads > 0:
            attn_dp = getattr(configs, 'attn_dropout', 0.5)
            self.channel_attn = CycleChannelAttn(L, cl, C, num_heads=attn_heads, dropout=dp, attn_dropout=attn_dp)
            self.attn_gate = nn.Parameter(torch.tensor(1.0))
        else:
            self.channel_attn = None

        # --- Temporal MLP backbone ---
        self.backbone = nn.ModuleList([
            TemporalMLP(L, d, dp) for _ in range(nl)])
        self.norm = nn.LayerNorm(L)

        # --- Spectral enhancement ---
        self.adaptive_spectral = bool(getattr(configs, 'adaptive_spectral', 1))
        self.spectral_source = str(getattr(configs, 'spectral_source', 'residual') or 'residual')
        if self.spectral_source not in {'residual', 'raw'}:
            self.spectral_source = 'residual'
        if self.adaptive_spectral:
            self.spectral = AdaptiveSpectralFilter(
                L,
                rank=getattr(configs, 'cycle_spectral_rank', 8),
                dropout=dp,
            )
        else:
            n_spectral = max(getattr(configs, 'n_spectral_layers', 1), 1)
            self.spectral = SpectralFilter(L, n_layers=n_spectral)

        # --- Period-aware Conv1d ---
        pl = self.period_len
        ks = 1 + 2 * (pl // 2)
        self.conv = nn.Conv1d(1, 1, kernel_size=ks, stride=1,
                              padding=pl // 2, padding_mode="zeros", bias=False)

        # --- Multi-period sparse prediction head ---
        self.use_shortcut = bool(getattr(configs, 'pred_shortcut', 0))
        self.period_head = SparsePeriodRouterHead(
            L,
            P,
            self.period_bank,
            d_head,
            dp,
            use_shortcut=self.use_shortcut,
            router=getattr(configs, 'period_router', 'sparsemax'),
            router_temp=getattr(configs, 'period_router_temp', 2.0),
            router_top_k=getattr(configs, 'period_router_top_k', 0),
        )
        self.seg_x = L // self.period_len
        self.padded_P = math.ceil(P / self.period_len) * self.period_len
        self.seg_y = self.padded_P // self.period_len

        self.long_patch_branch_mode = int(getattr(configs, 'long_patch_branch', 0))
        self.use_long_patch_branch = self.long_patch_branch_mode > 0
        if self.use_long_patch_branch:
            self.long_patch = LongCyclePatchBranch(
                input_L,
                P,
                self.long_period_bank,
                getattr(configs, 'long_patch_hidden', 0) or d_head,
                dp,
                gate_init=getattr(configs, 'long_patch_gate', 0.1),
                router=getattr(configs, 'period_router', 'sparsemax'),
                router_temp=getattr(configs, 'period_router_temp', 2.0),
                router_top_k=getattr(configs, 'period_router_top_k', 0),
            )

        # Optional direct seq_len -> pred_len residual path.
        # This gives the model a DLinear-style extrapolation branch that is
        # especially useful when seq_len is fixed to 96 but pred_len is long.
        self.global_shortcut_mode = int(getattr(configs, 'global_shortcut', 0))
        self.use_global_shortcut = self.global_shortcut_mode > 0
        if self.use_global_shortcut:
            self.global_shortcut = nn.Linear(L, P)
            nn.init.zeros_(self.global_shortcut.weight)
            nn.init.zeros_(self.global_shortcut.bias)
            if self.global_shortcut_mode >= 2:
                # Start from a full persistence/NLinear baseline.  Earlier
                # versions reused alpha here, so common runs with alpha=0.2/0.3
                # only added a weak fraction of the last-value baseline.
                gate_init = float(getattr(configs, 'global_shortcut_gate', 1.0))
                self.global_shortcut_gate = nn.Parameter(
                    torch.tensor(gate_init))
            if self.global_shortcut_mode >= 3:
                self.shortcut_mix_logits = nn.Parameter(torch.tensor([0.0, 0.0, -1.0]))

        self.use_seasonal_drift_shortcut = bool(getattr(configs, 'seasonal_drift_shortcut', 0)) and not self.no_cycle_memory
        drift_period = int(getattr(configs, 'seasonal_drift_period', 0) or 0)
        if drift_period <= 0:
            if L % cl == 0 and cl <= L:
                drift_period = cl
            elif L % self.period_len == 0:
                drift_period = self.period_len
            else:
                drift_period = 0
        if drift_period > 0 and L % drift_period == 0:
            self.seasonal_drift_period = drift_period
        else:
            self.seasonal_drift_period = 0
            self.use_seasonal_drift_shortcut = False
        if self.use_seasonal_drift_shortcut:
            self.seasonal_drift_gate = nn.Parameter(
                torch.tensor(float(getattr(configs, 'seasonal_drift_gate', 0.1)))
            )

        self.use_reliability_gate = bool(getattr(configs, 'cycle_reliability_gate', 0))
        if self.use_reliability_gate:
            self.reliability_gate = CycleResidualReliabilityGate(
                num_candidates=4,
                hidden=getattr(configs, 'cycle_reliability_hidden', 32),
                buckets=getattr(configs, 'cycle_reliability_buckets', 1),
                core_bias=getattr(configs, 'cycle_reliability_core_bias', 2.0),
                blend_init=getattr(configs, 'cycle_reliability_blend', 0.1),
                dropout=dp,
            )
        else:
            self.reliability_gate = None

        if self.use_tq_branch:
            self.tq_input_proj = nn.Linear(L, d)
            self.tq_model = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Dropout(dp),
                nn.Linear(d, d),
                nn.GELU(),
            )
            self.tq_output_proj = nn.Sequential(
                nn.Dropout(dp),
                nn.Linear(d, P),
            )
            self.tq_gate = nn.Parameter(torch.tensor(float(getattr(configs, 'alpha', 0.3))))

        if self.use_future_time_features:
            self.future_time_proj = nn.Sequential(
                nn.Linear(self.time_mark_dim, d_time),
                nn.GELU(),
                nn.Dropout(dp),
                nn.Linear(d_time, C),
            )
            nn.init.zeros_(self.future_time_proj[-1].weight)
            nn.init.zeros_(self.future_time_proj[-1].bias)
            self.future_time_gate = nn.Parameter(torch.tensor(float(getattr(configs, 'future_time_gate', 0.1))))

    def _global_shortcut(self, xf):
        if self.global_shortcut_mode == 1:
            return self.global_shortcut(xf)

        last = xf[:, -1:]
        nlinear = self.global_shortcut(xf - last) + last

        if self.global_shortcut_mode >= 3:
            period = max(1, min(self.cycle_len, self.seq_len))
            offsets = torch.arange(self.pred_len, device=xf.device) % period
            idx = self.seq_len - period + offsets
            seasonal = xf[:, idx]

            if period > 1:
                slope = (xf[:, -1:] - xf[:, -period:-(period - 1)]) / float(period - 1)
            else:
                slope = torch.zeros_like(last)
            steps = torch.arange(1, self.pred_len + 1, device=xf.device, dtype=xf.dtype).unsqueeze(0)
            trend = last + steps * slope

            weights = torch.softmax(self.shortcut_mix_logits, dim=0)
            nlinear = weights[0] * nlinear + weights[1] * seasonal + weights[2] * trend

        return self.global_shortcut_gate * nlinear

    def _seasonal_drift_shortcut(self, xf):
        period = self.seasonal_drift_period
        n_cycles = self.seq_len // period
        hist = xf[:, -n_cycles * period:].reshape(xf.shape[0], n_cycles, period)
        last = hist[:, -1, :]

        if n_cycles > 1:
            time = torch.arange(n_cycles, device=xf.device, dtype=xf.dtype)
            time = time - time.mean()
            denom = time.square().sum().clamp_min(1e-6)
            slope = (hist * time.view(1, n_cycles, 1)).sum(dim=1) / denom
        else:
            slope = torch.zeros_like(last)

        offsets = torch.arange(self.pred_len, device=xf.device)
        phase = offsets % period
        # Long horizons make raw linear drift unstable.  A square-root horizon
        # keeps the sign and ordering of the per-phase drift while damping the
        # extrapolation beyond the four observed daily cycles in a 96-step input.
        cycle_steps = torch.sqrt((offsets // period + 1).to(dtype=xf.dtype))
        pred = last[:, phase] + slope[:, phase] * cycle_steps.unsqueeze(0)
        return torch.tanh(self.seasonal_drift_gate).to(xf.dtype) * pred

    def _shortcut_candidate_bank(self, xf):
        # Return residual-space candidates shaped (B*C, P).  They are native
        # PACR stabilizers, not validation-fitted calibration terms.
        last = xf[:, -1:]
        last_full = last.expand(-1, self.pred_len)

        if self.use_global_shortcut:
            if self.global_shortcut_mode == 1:
                nlinear = self.global_shortcut(xf)
            else:
                nlinear = self.global_shortcut(xf - last) + last
        else:
            nlinear = last_full

        period = max(1, min(self.cycle_len, self.seq_len))
        offsets = torch.arange(self.pred_len, device=xf.device) % period
        idx = self.seq_len - period + offsets
        seasonal = xf[:, idx]

        if period > 1:
            slope = (xf[:, -1:] - xf[:, -period:-(period - 1)]) / float(period - 1)
        else:
            slope = torch.zeros_like(last)
        steps = torch.arange(1, self.pred_len + 1, device=xf.device, dtype=xf.dtype).unsqueeze(0)
        trend = last + steps * slope

        if self.use_seasonal_drift_shortcut:
            drift_or_trend = self._seasonal_drift_shortcut(xf)
        else:
            drift_or_trend = trend

        return [nlinear, seasonal, drift_or_trend]

    def _reliability_features(self, xn, phase_shift, spectral_delta, route_weights):
        B = xn.shape[0]
        flat = xn.reshape(B, -1)
        level = flat.mean(dim=-1)
        spread = flat.std(dim=-1, unbiased=False)
        span = max(1, min(self.input_len // 4, xn.shape[1] - 1))
        recent_slope = (xn[:, -1, :] - xn[:, -1 - span, :]).mean(dim=-1) / float(span)

        if phase_shift is None:
            phase_mag = level.new_zeros(B)
        else:
            max_shift = getattr(self.cycle, 'max_shift', 1.0) if self.cycle is not None else 1.0
            phase_mag = phase_shift.abs().to(level.dtype) / float(max(max_shift, 1e-6))

        if spectral_delta is None:
            spectral_energy = level.new_zeros(B)
        else:
            spec = spectral_delta.reshape(B, self.enc_in, self.seq_len)
            spectral_energy = torch.log1p(spec.float().square().mean(dim=(1, 2)).sqrt()).to(level.dtype)

        if route_weights is None or route_weights.shape[-1] <= 1:
            router_entropy = level.new_zeros(B)
        else:
            K = route_weights.shape[-1]
            rw = route_weights.reshape(B, self.enc_in, K).clamp_min(1e-8)
            entropy = -(rw * rw.log()).sum(dim=-1) / math.log(float(K))
            router_entropy = entropy.mean(dim=-1).to(level.dtype)

        return torch.stack([level, spread, recent_slope, phase_mag, spectral_energy, router_entropy], dim=-1)

    def forward(self, x, cycle_index, x_mark=None, y_mark=None):
        B, input_L, C = x.shape

        # RevIN is optional and disabled for selected datasets.
        if self.use_revin:
            mu  = x.mean(1, keepdim=True)
            sig = (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()
            xn  = (x - mu) / sig
            if self.revin_affine:
                weight = self.revin_weight.to(dtype=xn.dtype)
                bias = self.revin_bias.to(dtype=xn.dtype)
                xn = xn * weight + bias
        else:
            mu = sig = None
            xn = x

        # Subtract learned periodic pattern.  The no_cycle ablation removes the
        # recurrent cycle memory and its input/output template paths entirely,
        # leaving the MLP, spectral residual, convolution, and period head.
        if self.no_cycle_memory:
            phase_shift = None
            self.last_phase_shift = None
            xr_long = xn
        else:
            phase_shift = self.cycle.estimate_shift(xn) if self.adaptive_cycle else None
            self.last_phase_shift = phase_shift.detach() if phase_shift is not None else None
            if self.adaptive_cycle:
                cyc_in = self.cycle(cycle_index - input_L, input_L, phase_shift)
            else:
                cyc_in = self.cycle(cycle_index - input_L, input_L)
            xr_long = xn - cyc_in

        if self.use_long_patch_branch:
            xf_long = xr_long.permute(0, 2, 1).reshape(B * C, input_L)
            long_pred = self.long_patch(xf_long)
        else:
            long_pred = None

        if self.cycle_replay is not None:
            replay_pred = self.cycle_replay(xr_long, cycle_index)
        else:
            replay_pred = None

        if self.context_sketch is not None:
            xr = self.context_sketch(xr_long)
        else:
            xr = xr_long

        # Optional low-rank channel mixing helps on high-dimensional
        # multivariate datasets such as Electricity and Traffic.
        for mixer in self.channel_mixers:
            xr = mixer(xr)

        for mixer in self.channel_prototype_mixers:
            xr = mixer(xr)

        # Cycle-aware cross-channel attention: separate temporal query
        # guides cross-variable information aggregation.
        if self.channel_attn is not None:
            xr = xr + self.attn_gate * self.channel_attn(xr, cycle_index - self.seq_len, self.seq_len)

        # Channel-independent: (B, L, C) -> (B*C, L)
        xf = xr.permute(0, 2, 1).reshape(B * C, self.seq_len)
        if self.spectral_source == 'raw':
            raw_for_spectral = xn[:, -self.seq_len:, :].permute(0, 2, 1).reshape(B * C, self.seq_len)
        else:
            raw_for_spectral = None

        if self.use_global_shortcut:
            global_pred = self._global_shortcut(xf)
        else:
            global_pred = None

        if self.use_seasonal_drift_shortcut:
            drift_pred = self._seasonal_drift_shortcut(xf)
        else:
            drift_pred = None

        # Temporal MLP backbone
        h = xf
        for blk in self.backbone:
            h = blk(h)
        h = self.norm(h)

        # Spectral enhancement (residual, starts as identity)
        if self.spectral_source == 'raw':
            spectral_input = raw_for_spectral
        else:
            spectral_input = h
        spectral_delta = self.spectral(spectral_input)
        h = h + spectral_delta

        # Period-aware convolution (residual)
        h = self.conv(h.unsqueeze(1)).squeeze(1) + h

        time_repr = h

        # Input-conditioned mixture of one or more period-sparse heads.
        pred = self.period_head(time_repr)

        # (B*C, P) -> (B, C, P) -> (B, P, C)
        pred = pred.reshape(B, C, self.pred_len).permute(0, 2, 1)

        base_pred = pred

        if global_pred is not None:
            global_pred = global_pred.reshape(B, C, self.pred_len).permute(0, 2, 1)
            base_pred = base_pred + global_pred

        if drift_pred is not None:
            drift_pred = drift_pred.reshape(B, C, self.pred_len).permute(0, 2, 1)
            base_pred = base_pred + drift_pred

        if self.reliability_gate is not None:
            nlinear_pred, seasonal_pred, trend_pred = [
                candidate.reshape(B, C, self.pred_len).permute(0, 2, 1)
                for candidate in self._shortcut_candidate_bank(xf)
            ]
            gate_features = self._reliability_features(
                xn,
                phase_shift,
                spectral_delta,
                self.period_head.last_route_weights,
            )
            # Candidate 0 is the raw PACR path with native additive
            # stabilizers, so enabling the gate starts from the publishable raw
            # model rather than from a weakened core-only path.
            pred = self.reliability_gate(gate_features, [base_pred, pred, seasonal_pred, trend_pred])
            self.last_reliability_weights = self.reliability_gate.last_weights
        else:
            pred = base_pred
            self.last_reliability_weights = None

        if self.temporal_phase_adapter is not None:
            pred = pred + self.temporal_phase_adapter(xr, cycle_index)

        if self.temporal_residual_projector is not None:
            pred = pred + self.temporal_residual_projector(xr)

        if long_pred is not None:
            long_pred = long_pred.reshape(B, C, self.pred_len).permute(0, 2, 1)
            pred = pred + long_pred

        if replay_pred is not None:
            pred = pred + replay_pred

        if self.dynamic_cycle is not None:
            pred = pred + self.dynamic_cycle(xn, cycle_index)

        if self.use_tq_branch:
            tq_in = xr.permute(0, 2, 1)
            tq_hidden = self.tq_input_proj(tq_in)
            tq_hidden = self.tq_model(tq_hidden) + tq_hidden
            tq_pred = self.tq_output_proj(tq_hidden).permute(0, 2, 1)
            pred = pred + self.tq_gate * tq_pred

        if self.use_future_time_features and y_mark is not None:
            future_marks = y_mark[:, -self.pred_len:, :self.time_mark_dim]
            if future_marks.shape[-1] < self.time_mark_dim:
                pad = self.time_mark_dim - future_marks.shape[-1]
                future_marks = F.pad(future_marks, (0, pad))
            elif future_marks.shape[-1] > self.time_mark_dim:
                future_marks = future_marks[:, :, :self.time_mark_dim]
            pred = pred + torch.tanh(self.future_time_gate).to(pred.dtype) * self.future_time_proj(future_marks)

        # Add predicted periodic pattern unless the cycle-memory ablation is on.
        if not self.no_cycle_memory:
            if self.adaptive_cycle:
                cyc_out = self.cycle(cycle_index, self.pred_len, phase_shift)
            else:
                cyc_out = self.cycle(cycle_index, self.pred_len)
            pred = pred + cyc_out
            if self.cycle_template_mod is not None:
                pred = pred + self.cycle_template_mod(xn, cyc_out)

        for mixer in self.output_channel_mixers:
            pred = mixer(pred)

        # RevIN denormalize
        if self.use_revin:
            if self.revin_affine:
                weight = self.revin_weight.to(dtype=pred.dtype)
                bias = self.revin_bias.to(dtype=pred.dtype)
                pred = (pred - bias) / weight.clamp_min(1e-5)
            pred = pred * sig + mu
        return pred
