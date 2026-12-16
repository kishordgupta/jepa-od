"""Networks of the four JEPA versions added to
:class:`jepa_od.TSJEPAOD` after version 0.9.0: GLIMPSE, DecJEPA,
Stroke-JEPA and the LeWorldModel with temporal discrimination and CARE.

As in the other ``_variant_nets`` modules, every network offers the
scoring interface of the detector: ``token_embeddings(x)`` and
``multi_mask_errors(x, ctx_idx, tgt_idx)``. All are written from the
papers named in the docstrings, not from released code.
"""
# License: BSD 2 clause

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._nets import JEPACore, TransformerStack, _gather_tokens
from ._variant_nets import NextLatentCore, _frozen_copy, _repeat_masks


def _plain_norm(h):
    """Layer normalisation without parameters."""
    return F.layer_norm(h, (h.size(-1),))


# ----------------------------------------------------------------------
# GLIMPSE: hidden samples replaced at the input, latent and signal targets
# ----------------------------------------------------------------------
class _PatchTokenizer(nn.Module):
    """A convolution over the time axis of every patch (kernel = stride =
    3, or ``patch_len`` if that is shorter) and a linear layer, after the
    tokenizer of ``'tsjepa'``. Two things differ from that one. A patch
    whose length is no multiple of the kernel is continued with its last
    timestamp (the paper's padding repeats the edge), so that every
    timestamp is read. And the convolution is written as a linear map of
    its pieces, which do not overlap: the gradient of ``Conv1d`` does not
    repeat to the last digit on a GPU."""

    def __init__(self, patch_len, n_channels, out_dim, kernel_size=3):
        super().__init__()
        self.n_channels = n_channels
        self.kernel = max(1, min(kernel_size, patch_len))
        self.pieces = -(-patch_len // self.kernel)
        self.pad = self.pieces * self.kernel - patch_len
        self.conv = nn.Linear(self.kernel * n_channels, out_dim)
        self.fc = nn.Linear(self.pieces * out_dim, out_dim)

    def forward(self, x):
        # x: (B, T, patch_len * n_channels), time-major inside a patch
        x = torch.cat([x] + [x[..., -self.n_channels :]] * self.pad, dim=-1)
        return self.fc(self.conv(x.unflatten(-1, (self.pieces, -1))).flatten(-2))


class _PatchEncoder(nn.Module):
    """Tokenizer, learned positions and Transformer, (B, T, in_dim) ->
    (B, T, D). One module, so that a target network can copy all of it."""

    def __init__(self, n_tokens, patch_len, n_channels, d_model, n_heads, n_layers, dropout, final_norm):
        super().__init__()
        self.tokenizer = _PatchTokenizer(patch_len, n_channels, d_model)
        self.pos = nn.Parameter(torch.randn(n_tokens, d_model) * 0.02)
        self.body = TransformerStack(d_model, n_heads, n_layers, dropout, final_norm=final_norm)

    def forward(self, x):
        return self.body(self.tokenizer(x) + self.pos)


class _CrossBlock(nn.Module):
    """Pre-norm cross-attention and feed-forward layer: the queries attend
    to the memory, not to each other."""

    def __init__(self, d_model, n_heads, dropout=0.0, ff_mult=2):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_m = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_f = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ff_mult * d_model), nn.GELU(), nn.Linear(ff_mult * d_model, d_model))

    def forward(self, q, memory):
        m = self.norm_m(memory)
        q = q + self.attn(self.norm_q(q), m, m, need_weights=False)[0]
        return q + self.ff(self.norm_f(q))


class GlimpseCore(nn.Module):
    """Network of the ``'glimpse'`` version.

    After GLIMPSE (arXiv:2612.22218), an encoder of gaze and pupil series.
    The samples of the hidden patches are replaced, before the tokenizer,
    by a learned value per channel, and the student encodes *all*
    positions of the masked window (I-JEPA's context encoder sees the
    visible patches only). A cross-attention predictor with one learned
    query per position reads the student's outputs and predicts the
    layer-normalised outputs of the teacher, an EMA copy of the whole
    encoder that sees the unmasked window. A decoder reconstructs the
    samples from the student's outputs.

    ``token_embeddings`` are the teacher's outputs for the unmasked window
    without the normalisation of the targets, which is what the paper
    reads out.
    """

    def __init__(
        self,
        n_tokens,
        in_dim,
        patch_len,
        n_channels,
        d_model=64,
        n_heads=4,
        n_layers=2,
        pred_layers=1,
        dropout=0.0,
        encoder_norm=False,
    ):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.patch_len = patch_len
        self.student = _PatchEncoder(
            n_tokens, patch_len, n_channels, d_model, n_heads, n_layers, dropout, final_norm=encoder_norm
        )
        self.teacher = _frozen_copy(self.student)
        self.mask_value = nn.Parameter(torch.randn(n_channels) * 0.02)
        self.query = nn.Parameter(torch.randn(d_model) * 0.02)
        self.query_pos = nn.Parameter(torch.randn(n_tokens, d_model) * 0.02)
        self.predictor = nn.ModuleList([_CrossBlock(d_model, n_heads, dropout) for _ in range(pred_layers)])
        self.pred_out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))
        self.decoder = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, in_dim))

    def mask_input(self, x, tgt_idx):
        """``x`` with the samples of the patches ``tgt_idx`` replaced."""
        hidden = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device).scatter(1, tgt_idx, True)
        # a token is time-major: patch_len times the values of the channels
        return torch.where(hidden.unsqueeze(-1), self.mask_value.repeat(self.patch_len), x)

    def targets(self, x):
        """Layer-normalised teacher outputs (B, T, D), without gradient."""
        return _plain_norm(self.token_embeddings(x))

    def predict(self, h, tgt_idx):
        """Predictions (B, m, D) for the patches ``tgt_idx`` from the
        student's outputs (B, T, D)."""
        q = self.query + self.query_pos[tgt_idx]
        for block in self.predictor:
            q = block(q, h)
        return self.pred_out(q)

    def forward(self, x, tgt_idx):
        """Returns the predictions and the targets of the hidden patches,
        (B, m, D) each, and their reconstructed samples (B, m, in_dim)."""
        h = self.student(self.mask_input(x, tgt_idx))
        target = _gather_tokens(self.targets(x), tgt_idx)
        return self.predict(h, tgt_idx), target, self.decoder(_gather_tokens(h, tgt_idx))

    @torch.no_grad()
    def token_embeddings(self, x):
        return self.teacher(x)

    @torch.no_grad()
    def multi_mask_errors(self, x, ctx_idx, tgt_idx):
        """Squared latent error of the hidden patches of every mask,
        (B, K, m), and the token embeddings (B, T, D)."""
        B = x.size(0)
        K, m = tgt_idx.shape
        h_all = self.token_embeddings(x)
        x_rep, _, tgt = _repeat_masks(x, ctx_idx, tgt_idx)
        pred = self.predict(self.student(self.mask_input(x_rep, tgt)), tgt)
        target = _gather_tokens(_plain_norm(h_all).repeat_interleave(K, dim=0), tgt)
        return (pred - target).pow(2).mean(-1).view(B, K, m), h_all


# ----------------------------------------------------------------------
# DecJEPA: spectral corruption of the context, decoder of the window
# ----------------------------------------------------------------------
def stop_bands(n_bins, centre=3, first=4, growth=1.5, max_step=16):
    """Outer radii of the bands of frequency bins that can be removed.

    The bins ``0 .. centre`` are never removed. The first band ends at bin
    ``first``, and the outer radius grows by the factor ``growth`` but by
    no more than ``max_step`` bins, up to the last bin (the annuli of
    Table S.1 of arXiv:2612.18609). Returns ``[(low, high), ...]``, a band
    being the bins ``low < k <= high``; empty for a window with no bin
    above ``centre``.
    """
    bands = []
    low, radius = float(centre), float(first)
    last = n_bins - 1
    while low < last:
        bands.append((low, min(radius, float(last))))
        low, radius = radius, min(growth * radius, radius + max_step)
    return bands


class DecJEPACore(JEPACore):
    """Network of the ``'decjepa'`` version.

    After DecJEPA (arXiv:2612.18609): the I-JEPA network, whose context
    encoder sees the visible patches of a spectrally corrupted copy of the
    window while the EMA encoder sees the clean one, and a decoder of two
    Transformer layers that reconstructs the whole clean window from the
    context embeddings alone. The error of a hidden patch is the paper's
    latent loss, ``1 - cos`` between prediction and target, computed from
    uncorrupted input.

    :meth:`corrupt` is the paper's two-dimensional filter in one
    dimension: the Fourier transform runs along the window, channel by
    channel, and the distance from the centre of the spectrum is the
    frequency.
    """

    def __init__(self, n_tokens, in_dim, n_channels=1, dec_layers=2, **kwargs):
        super().__init__(n_tokens, in_dim, target_mode='ema', **kwargs)
        d = self.d_model
        self.n_channels = n_channels
        self.dec_in = nn.Linear(d, d)
        self.dec_mask = nn.Parameter(torch.randn(d) * 0.02)
        self.dec_pos = nn.Parameter(torch.randn(n_tokens, d) * 0.02)
        self.decoder = TransformerStack(d, kwargs.get('n_heads', 4), dec_layers, kwargs.get('dropout', 0.0))
        self.dec_out = nn.Linear(d, in_dim)

    def spectral_mask(self, n, length, generator=None, p=0.5, cutoff=(0.15, 0.4)):
        """Filters (n, length // 2 + 1) of zeros and ones, one per window.

        With probability ``p`` a window gets a filter: a low-pass with a
        cutoff drawn from ``cutoff`` (cycles per timestamp) or, equally
        often, a random choice of at least one and at most half of the
        :func:`stop_bands` is removed. The draws are made on the CPU."""
        n_bins = length // 2 + 1
        bins = torch.arange(n_bins, dtype=torch.float32)
        on = torch.rand(n, 1, generator=generator) < p
        low_pass = torch.rand(n, 1, generator=generator) < 0.5
        radius = cutoff[0] + (cutoff[1] - cutoff[0]) * torch.rand(n, 1, generator=generator)
        keep_low = bins / length <= radius
        bands = stop_bands(n_bins)
        keep_band = torch.ones(n, n_bins, dtype=torch.bool)
        if bands:
            K = len(bands)
            inside = torch.stack([(bins > lo) & (bins <= hi) for lo, hi in bands])  # (K, n_bins)
            rank = torch.rand(n, K, generator=generator).argsort(dim=1).argsort(dim=1)
            count = torch.randint(1, (K + 1) // 2 + 1, (n, 1), generator=generator)
            keep_band = ~((rank < count).unsqueeze(-1) & inside).any(dim=1)
        keep = torch.where(low_pass, keep_low, keep_band)
        return torch.where(on, keep, torch.ones_like(keep)).to(torch.float32)

    def corrupt(self, x, generator=None, p=0.5, cutoff=(0.15, 0.4)):
        """A copy of the raw tokens (B, T, in_dim) with some frequencies
        of some windows removed."""
        B = x.size(0)
        series = x.reshape(B, -1, self.n_channels)  # (B, window, C)
        length = series.size(1)
        mask = self.spectral_mask(B, length, generator, p, cutoff).to(x)
        spectrum = torch.fft.rfft(series, dim=1) * mask.unsqueeze(-1)
        return torch.fft.irfft(spectrum, n=length, dim=1).reshape(x.shape)

    def decode(self, h_ctx, ctx_idx):
        """The window (B, T, in_dim) reconstructed from the context
        embeddings; a learned token stands for every hidden patch."""
        tokens = self.dec_mask.expand(h_ctx.size(0), self.n_tokens, -1)
        tokens = tokens.scatter(1, ctx_idx.unsqueeze(-1).expand(-1, -1, self.d_model), self.dec_in(h_ctx))
        return self.dec_out(self.decoder(tokens + self.dec_pos))

    @torch.no_grad()
    def multi_mask_errors(self, x, ctx_idx, tgt_idx):
        B = x.size(0)
        K, m = tgt_idx.shape
        tokens = self.embed(x)
        h_all = self.encode_target(tokens)
        tokens_rep, ctx, tgt = _repeat_masks(tokens, ctx_idx, tgt_idx)
        pred = self.predict(self.encoder(_gather_tokens(tokens_rep, ctx)), ctx, tgt)
        h_tgt = _gather_tokens(h_all.repeat_interleave(K, dim=0), tgt)
        return (1.0 - F.cosine_similarity(pred, h_tgt, dim=-1)).view(B, K, m), h_all


# ----------------------------------------------------------------------
# Stroke-JEPA: causal context encoder, order-free targets
# ----------------------------------------------------------------------
class _SequenceEncoder(nn.Module):
    """Stroke-JEPA's encoder: ``e = LN(f(patch) + Emb(place))``, a learned
    start token and a Transformer that is run causally (context) or with
    full attention (targets)."""

    def __init__(self, n_tokens, in_dim, d_model, n_heads, n_layers, dropout, final_norm):
        super().__init__()
        self.tokenizer = nn.Sequential(nn.Linear(in_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.place = nn.Parameter(torch.randn(n_tokens, d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)
        self.start = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.body = TransformerStack(d_model, n_heads, n_layers, dropout, final_norm=final_norm)

    def tokens(self, x):
        return self.norm(self.tokenizer(x) + self.place)

    def causal(self, x, mask):
        """Outputs (B, T + 1, D) at the start token and the patches."""
        e = self.tokens(x)
        h = torch.cat([self.start.expand(e.size(0), 1, -1), e], dim=1)
        return self.body.norm(self.body.layers(h, mask=mask))

    def forward(self, x):
        """Outputs (B, T, D) with attention over the whole window."""
        return self.body(self.tokens(x))


class StrokeJEPACore(nn.Module):
    """Network of the ``'strokejepa'`` version.

    After Stroke-JEPA (arXiv:2612.18513), without its coarse predictor
    (the paper's "fine only" model, which it uses on QuickDraw). A causal
    context encoder reads the patches in order, after a learned start
    token; its EMA copy attends over the whole window and gives the
    targets, layer-normalised. A causal predictor reads, at every step,
    the context so far joined with a query that says where the next patch
    lies, ``u = LN(W [LN(h); LN(q)])``, and predicts the target of that
    patch. The first patch is predicted from the start token, so every
    patch is a target.

    A stroke has a place on the canvas; a patch has a place in the window.
    The embedding of the place of a token and the query are therefore
    learned tables over the positions of the window.
    """

    def __init__(
        self, n_tokens, in_dim, d_model=64, n_heads=4, n_layers=2, pred_layers=1, dropout=0.0, encoder_norm=False
    ):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.encoder = _SequenceEncoder(n_tokens, in_dim, d_model, n_heads, n_layers, dropout, encoder_norm)
        self.target_encoder = _frozen_copy(self.encoder)
        self.query = nn.Parameter(torch.randn(n_tokens, d_model) * 0.02)
        self.norm_h = nn.LayerNorm(d_model)
        self.norm_q = nn.LayerNorm(d_model)
        self.join = nn.Linear(2 * d_model, d_model)
        self.norm_u = nn.LayerNorm(d_model)
        self.predictor = TransformerStack(d_model, n_heads, pred_layers, dropout)
        self.pred_out = nn.Linear(d_model, d_model)
        n = n_tokens + 1
        self.register_buffer('mask', torch.triu(torch.full((n, n), float('-inf')), diagonal=1))

    def eval_mask_set(self):
        """Every patch is predicted from the ones before it."""
        return (torch.zeros(1, 1, dtype=torch.long), torch.arange(self.n_tokens).unsqueeze(0))

    def predict(self, x):
        """Predictions (B, T, D): that of patch ``t`` reads the patches
        before ``t`` and the place of ``t``."""
        T = self.n_tokens
        h = self.encoder.causal(x, self.mask)[:, :T]  # after the start token and the patches 0 .. T-2
        q = self.norm_q(self.query).expand(h.size(0), -1, -1)
        u = self.norm_u(self.join(torch.cat([self.norm_h(h), q], dim=-1)))
        return self.pred_out(self.predictor.norm(self.predictor.layers(u, mask=self.mask[:T, :T])))

    def forward(self, x):
        """Predictions and targets of all patches, (B, T, D) each."""
        return self.predict(x), self.token_embeddings(x)

    @torch.no_grad()
    def token_embeddings(self, x):
        return _plain_norm(self.target_encoder(x))

    @torch.no_grad()
    def multi_mask_errors(self, x, ctx_idx, tgt_idx):
        """Squared latent error of the patches in ``tgt_idx``, (B, K, m),
        and the token embeddings. ``ctx_idx`` is not used."""
        pred, target = self.forward(x)
        return (pred - target).pow(2).mean(-1)[:, tgt_idx.to(x.device)], target


# ----------------------------------------------------------------------
# Temporal discrimination and CARE on the LeWorldModel network
# ----------------------------------------------------------------------
def _classifier(in_dim, width):
    """A three-layer MLP with one logit."""
    return nn.Sequential(nn.Linear(in_dim, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))


class TDCareCore(NextLatentCore):
    """Network of the ``'tdcare'`` version: that of ``'lewm'`` and two
    classifiers that are used in training only (arXiv:2612.16728). One
    reads the embeddings of two patches and says whether they are
    neighbours or far apart; the other reads the prediction of a patch and
    says whether its error is among the largest of the batch."""

    def __init__(self, n_tokens, in_dim, **kwargs):
        # the classifiers come last, so that the network of 'lewm' starts
        # from the same weights as in 'lewm'
        super().__init__(n_tokens, in_dim, style='lewm', **kwargs)
        self.pair_classifier = _classifier(2 * self.d_model, self.d_model)
        self.error_classifier = _classifier(self.d_model, self.d_model)
