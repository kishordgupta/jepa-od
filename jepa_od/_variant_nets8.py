"""Networks of the four JEPA versions added to :class:`jepa_od.TSJEPAOD`
after version 0.11.0, from papers of December 2026: ``'rewm'``,
``'migreg'``, ``'apjepa'`` and ``'phasejepa'``.

As in the other ``_variant_nets`` modules, every network offers the
scoring interface of the detector: ``token_embeddings(x)`` and
``multi_mask_errors(x, ctx_idx, tgt_idx)``. They are written from the
papers named in the docstrings, not from released code.
"""
# License: BSD 2 clause

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._regs import rotated_orthogonal_frame
from ._variant_nets import NextLatentCore

PHASE_SCORES = ('error', 'paper')


# ----------------------------------------------------------------------
# ReWorldModel: one predictor for both directions of time
# ----------------------------------------------------------------------
class BidirectionalCore(NextLatentCore):
    """Network of the ``'rewm'`` version: that of ``'lewm'`` with the two
    learned direction embeddings of ReWorldModel (Laitenberger, Haller and
    Akbik, arXiv:2612.34388).

    The same causal Transformer predicts the embedding of the next patch
    from the patches before it, and, reading the window in reversed
    order, the embedding of the previous patch from the patches after it.
    One of the two direction embeddings is added to every input of the
    Transformer and tells it which of the two it is asked for (the paper
    adds it to the embedding of the action, which a series does not have).
    Both start at zero, so the untrained network is that of ``'lewm'``.
    Scoring uses the forward direction only.
    """

    def __init__(self, n_tokens, in_dim, **kwargs):
        super().__init__(n_tokens, in_dim, style='lewm', **kwargs)
        self.direction = nn.Parameter(torch.zeros(2, self.d_model))

    def forward(self, x):
        """As for ``'lewm'``: ``pred`` (B, T-1, D), ``tgt`` (B, T-1, D), the
        list with the patch embeddings (B, T, D), and the Transformer
        output."""
        z = self.tokenizer(x)
        y = self._causal(z + self.direction[0])
        return self.head(y)[:, :-1], z[:, 1:], [z], y

    def predict_previous(self, z):
        """The backward task on patch embeddings ``z`` (B, T, D): the
        predictions of the patches ``T-2 .. 0`` from the patches after
        them, and those embeddings, both (B, T-1, D)."""
        back = z.flip(1)
        y = self._causal(back + self.direction[1])
        return self.head(y)[:, :-1], back[:, 1:]


# ----------------------------------------------------------------------
# MIGReg: orthogonal subspaces and rotated frames
# ----------------------------------------------------------------------
def default_subspace_dim(d_model, largest=8):
    """The largest divisor of ``d_model`` that is at most ``largest``."""
    return max(d for d in range(1, min(largest, d_model) + 1) if d_model % d == 0)


class MIGRegCore(NextLatentCore):
    """Network of the ``'migreg'`` version: that of ``'lewm'`` plus the two
    frozen objects of MIGReg (Yu and Zhao, arXiv:2612.32733).

    ``subspaces`` (K, d, D): the rows of one random orthogonal matrix,
    cut into ``K = D / d`` blocks without overlap (Orthogonal Subspace
    Splitting). ``frame`` (d, R * d): ``R`` orthonormal bases of ``R^d``
    with a small quartic alignment (Rotated Orthogonal Frames). Both are
    buffers; the regulariser that uses them is
    :func:`jepa_od._regs.migreg_loss`. ``subspace_dim`` None is the
    largest divisor of ``d_model`` up to 8.
    """

    def __init__(self, n_tokens, in_dim, subspace_dim=None, n_bases=4, seed=0, **kwargs):
        super().__init__(n_tokens, in_dim, style='lewm', **kwargs)
        dim = self.d_model
        d = default_subspace_dim(dim) if subspace_dim is None else int(subspace_dim)
        if d < 1 or dim % d != 0:
            raise ValueError('subspace_dim must divide d_model (%d), got %r' % (dim, subspace_dim))
        if int(n_bases) < 1:
            raise ValueError('n_bases must be at least 1, got %r' % (n_bases,))
        gen = torch.Generator().manual_seed(seed)
        q = torch.linalg.qr(torch.randn(dim, dim, generator=gen))[0]
        self.register_buffer('subspaces', q.T.reshape(dim // d, d, dim).clone())
        self.register_buffer('frame', rotated_orthogonal_frame(d, int(n_bases)).to(torch.float32).clone())


# ----------------------------------------------------------------------
# AP-JEPA: a diagonal predictor in closed form
# ----------------------------------------------------------------------
class AnisotropicCore(nn.Module):
    """Network of the ``'apjepa'`` version, after AP-JEPA (Wang and Gao,
    arXiv:2612.24874).

    A per-patch encoder, that of ``'lewm'``, and no predictor network: the
    embedding of a patch is predicted from that of the patch before it,
    one coordinate at a time, ``y'_j = r_j y_j``. During training the
    coefficients are those of the batch, in closed form
    (:func:`jepa_od._regs.anisotropic_loss`). ``coef`` holds the
    coefficients that the scores use; the recipe fits them on the training
    windows when training is over.
    """

    def __init__(self, n_tokens, in_dim, d_model=64):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.tokenizer = nn.Sequential(nn.Linear(in_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.register_buffer('coef', torch.zeros(d_model))

    def eval_mask_set(self):
        """Every patch but the first is predicted from the one before it."""
        return (torch.zeros(1, 1, dtype=torch.long), torch.arange(1, self.n_tokens).unsqueeze(0))

    def forward(self, x):
        """The embeddings of the patches ``0 .. T-2``, of the patches that
        follow them, and of all patches."""
        z = self.tokenizer(x)
        return z[:, :-1], z[:, 1:], z

    @torch.no_grad()
    def token_embeddings(self, x):
        return self.tokenizer(x)

    @torch.no_grad()
    def multi_mask_errors(self, x, ctx_idx, tgt_idx):
        """Error of the diagonal predictor at the patches in ``tgt_idx``
        (>= 1), (B, K, m), and the patch embeddings. ``ctx_idx`` is not
        used."""
        y, y_next, z = self.forward(x)
        err = (y_next - self.coef * y).pow(2).mean(-1)  # (B, T-1)
        return err[:, tgt_idx.to(x.device) - 1], z


# ----------------------------------------------------------------------
# PhaseJEPA: complex latents, the predictor is a rotation
# ----------------------------------------------------------------------
class _StridedConv(nn.Module):
    """1-D convolution with kernel 3, stride 2 and zero padding on
    (N, L, C_in), giving (N, ceil(L / 2), C_out). It is computed as a
    matrix product on the unfolded input, which repeats exactly on a GPU;
    the ``Linear`` module holds the weights."""

    def __init__(self, c_in, c_out, kernel=3, stride=2):
        super().__init__()
        self.kernel, self.stride = kernel, stride
        self.linear = nn.Linear(kernel * c_in, c_out)

    def forward(self, x):
        pad = (self.kernel - 1) // 2
        x = F.pad(x, (0, 0, pad, pad)).unfold(1, self.kernel, self.stride)  # (N, L_out, C_in, kernel)
        return self.linear(x.flatten(2))


class PhaseJEPACore(nn.Module):
    """Network of the ``'phasejepa'`` version, after PhaseJEPA (Simethy,
    Ortiz-Arroyo and Durdevic, arXiv:2612.26644).

    One encoder, shared by all channels, maps a stretch of ``patch_len``
    timestamps of one channel to ``n_modes = d_model // 2`` complex
    numbers. Mode ``k`` has a learned angular frequency ``omega_k``, and
    the latent of the same channel ``tau`` timestamps later is predicted
    by turning every mode by ``omega_k * tau``: the predictor is the
    rotation ``exp(i omega tau)`` and has no other weights. The
    frequencies start log-spaced between ``freq_range``, in cycles per
    timestamp. Complex numbers are kept as pairs of real numbers.

    Ours, since the paper does not print the layers of its encoder: two
    strided convolutions (kernel 3, stride 2, width ``d_model``) with a
    GELU after each, and a linear layer on all positions of the result;
    there is no pooling over time, which the paper rules out.

    For scoring, a patch is a stretch. A patch gets the mean squared
    modulus of the error of its latent as predicted from each of the
    patches up to ``max_gap`` timestamps before it (at least the patch
    just before it), over those patches, the channels and the modes. With
    ``pred_score='paper'`` the squared norm of its latent over all
    channels is added, after both terms are standardised with the
    statistics that ``set_score_statistics`` received. The embedding of a
    patch is the modulus of each mode, averaged over the channels.
    Windows are scored a few at a time, so that at most ``max_sequences``
    stretches of one channel are in one pass: a series with many channels
    would otherwise need much memory.
    """

    def __init__(
        self,
        n_tokens,
        patch_len,
        n_channels,
        d_model=64,
        freq_range=(0.005, 0.2),
        max_gap=32,
        pred_score='error',
        max_sequences=65536,
    ):
        super().__init__()
        if pred_score not in PHASE_SCORES:
            raise ValueError('pred_score must be one of %s, got %r' % (PHASE_SCORES, pred_score))
        low, high = float(freq_range[0]), float(freq_range[1])
        if not 0.0 < low <= high:
            raise ValueError('the frequencies must satisfy 0 < freq_min <= freq_max, got %r' % (freq_range,))
        if int(max_gap) < 1:
            raise ValueError('max_gap must be at least 1, got %r' % (max_gap,))
        self.n_tokens = n_tokens
        self.patch_len = patch_len
        self.n_channels = n_channels
        self.d_model = d_model
        self.n_modes = max(1, d_model // 2)
        self.pred_score = pred_score
        self.max_sequences = max_sequences
        # the gap between two neighbouring patches is always among the gaps
        self.max_gap = min(max(int(max_gap), patch_len), (n_tokens - 1) * patch_len)
        self.score_gaps = tuple(k for k in range(1, n_tokens) if k * patch_len <= self.max_gap)
        self.conv1 = _StridedConv(1, d_model)
        self.conv2 = _StridedConv(d_model, d_model)
        self.out = nn.Linear(math.ceil(math.ceil(patch_len / 2) / 2) * d_model, 2 * self.n_modes)
        self.omega = nn.Parameter(
            2.0 * math.pi * torch.logspace(math.log10(low), math.log10(high), self.n_modes, dtype=torch.float32)
        )
        # statistics of the two terms of the paper's score: mean and standard deviation
        self.register_buffer('score_stats', torch.tensor([0.0, 1.0, 0.0, 1.0]))

    def eval_mask_set(self):
        """Every patch but the first is predicted from patches before it."""
        return (torch.zeros(1, 1, dtype=torch.long), torch.arange(1, self.n_tokens).unsqueeze(0))

    def encode(self, w):
        """Stretches of one channel (..., patch_len) -> latents
        (..., n_modes, 2), real and imaginary part."""
        h = F.gelu(self.conv1(w.reshape(-1, w.size(-1), 1)))
        h = F.gelu(self.conv2(h))
        return self.out(h.flatten(1)).view(*w.shape[:-1], self.n_modes, 2)

    def rotate(self, z, tau):
        """The prediction: latents (..., n_modes, 2) moved ``tau``
        timestamps ahead; ``tau`` broadcasts against all but the last two
        dimensions of ``z``."""
        angle = self.omega * tau.unsqueeze(-1)
        c, s = torch.cos(angle), torch.sin(angle)
        re, im = z[..., 0], z[..., 1]
        return torch.stack([re * c - im * s, re * s + im * c], dim=-1)

    def latents(self, x):
        """Windows (B, T, patch_len * C) -> the latents of their patches,
        (B, T, C, n_modes, 2)."""
        B, T, _ = x.shape
        return self.encode(x.view(B, T, self.patch_len, self.n_channels).transpose(2, 3))

    def training_pairs(self, x, n_pairs, gap_limit, generator=None):
        """``n_pairs`` pairs of stretches per window, the second ``tau``
        timestamps after the first, ``tau`` uniform on 1 .. ``gap_limit``
        (at most ``max_gap``) and the place of the pair uniform in the
        window. Returns the prediction of the later latent, that latent
        and the earlier one, each (n_pairs, B, C, n_modes, 2)."""
        B = x.size(0)
        span, length = self.patch_len, self.n_tokens * self.patch_len
        series = x.reshape(B, length, self.n_channels)
        limit = int(min(max(1, gap_limit), self.max_gap))
        tau = torch.randint(1, limit + 1, (n_pairs, B), generator=generator)
        start = (torch.rand(n_pairs, B, generator=generator) * (length - span - tau + 1)).floor().long()
        start = torch.minimum(start, length - span - tau)
        idx = (start.unsqueeze(-1) + torch.arange(span)).to(x.device)  # (n_pairs, B, span)
        tau = tau.to(x.device)
        rows = torch.arange(B, device=x.device).view(1, B, 1)
        earlier = self.encode(series[rows, idx].transpose(2, 3))  # (n_pairs, B, C, n_modes, 2)
        later = self.encode(series[rows, idx + tau.unsqueeze(-1)].transpose(2, 3))
        return self.rotate(earlier, tau.unsqueeze(-1).to(x.dtype)), later, earlier

    @staticmethod
    def one_channel(z, generator=None):
        """For every stretch of ``z`` (n_pairs, B, C, n_modes, 2) the latent
        of one channel drawn at random, as real vectors
        (n_pairs * B, 2 * n_modes)."""
        n, B, C, M, _ = z.shape
        pick = torch.randint(0, C, (n, B), generator=generator).to(z.device)
        return z.gather(2, pick.view(n, B, 1, 1, 1).expand(n, B, 1, M, 2)).reshape(n * B, 2 * M)

    def gap_errors(self, z):
        """Latents of the patches of windows (B, T, C, n_modes, 2) -> the
        prediction error of the patches ``1 .. T-1``, (B, T-1)."""
        B, T = z.shape[:2]
        total = z.new_zeros(B, T - 1)
        count = z.new_zeros(T - 1)
        for k in self.score_gaps:
            tau = z.new_tensor(float(k * self.patch_len))
            err = (self.rotate(z[:, :-k], tau) - z[:, k:]).pow(2).sum(-1).mean(dim=(-2, -1))  # (B, T-k)
            total[:, k - 1 :] += err
            count[k - 1 :] += 1
        return total / count

    @staticmethod
    def squared_norms(z):
        """(B, T, C, n_modes, 2) -> the squared norm of the latent of every
        patch over all channels and modes, (B, T)."""
        return z.pow(2).sum(dim=(-3, -2, -1))

    def set_score_statistics(self, err_mean, err_std, norm_mean, norm_std):
        """Mean and standard deviation of the prediction error and of the
        squared norm on the training windows, for ``pred_score='paper'``."""
        values = [float(err_mean), max(float(err_std), 1e-8), float(norm_mean), max(float(norm_std), 1e-8)]
        self.score_stats.copy_(torch.tensor(values))

    @staticmethod
    def moduli(z):
        return z.pow(2).sum(-1).sqrt().mean(dim=2)  # (B, T, n_modes)

    def _score(self, x):
        z = self.latents(x)
        err = self.gap_errors(z)
        if self.pred_score == 'paper':
            e_mean, e_std, n_mean, n_std = self.score_stats
            err = (err - e_mean) / e_std + (self.squared_norms(z)[:, 1:] - n_mean) / n_std
        return err, self.moduli(z)

    @torch.no_grad()
    def token_embeddings(self, x):
        return self.multi_mask_errors(x, None, torch.arange(1, self.n_tokens).unsqueeze(0))[1]

    @torch.no_grad()
    def multi_mask_errors(self, x, ctx_idx, tgt_idx):
        """The ``pred`` score of the patches in ``tgt_idx`` (>= 1), (B, K, m),
        and the patch embeddings. ``ctx_idx`` is not used."""
        step = max(1, self.max_sequences // (self.n_tokens * self.n_channels))
        out = [self._score(x[i : i + step]) for i in range(0, x.size(0), step)]
        err = torch.cat([o[0] for o in out])
        return err[:, tgt_idx.to(x.device) - 1], torch.cat([o[1] for o in out])
