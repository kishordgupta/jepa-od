# -*- coding: utf-8 -*-
"""Networks of the seven JEPA versions added to
:class:`jepa_od.TSJEPAOD` in version 0.7.0.

As in ``_variant_nets.py`` and ``_variant_nets2.py``, every network offers
the scoring interface of the detector: ``token_embeddings(x)`` and
``multi_mask_errors(x, ctx_idx, tgt_idx)``. All are written from the
papers named in the docstrings, not from released code.
"""
# License: BSD 2 clause

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._nets import JEPACore, TransformerStack, _gather_tokens
from ._variant_nets import NextLatentCore, DenseJEPACore, _TokenEncoder


# ----------------------------------------------------------------------
# next-embedding versions on the network of 'lewm'
# ----------------------------------------------------------------------
class LiNDCore(NextLatentCore):
    """LeWorldModel-style network with the two subspaces of LiND-JEPA
    (Shen et al., arXiv:2611.40543).

    The first ``d_lin`` coordinates of a patch embedding follow a learned
    linear map, ``z_lin' = K z_lin`` with ``K`` initialised to the
    identity (the paper's ``K(a) = K0 + sum_i a_i K_i`` without its action
    terms). The other coordinates get an additive update from a causal
    Transformer over their own history, ``z_nl' = z_nl + r(z_nl history)``.
    The paper uses 48 of 192 dimensions for the linear part on three of
    its four tasks (24 on the fourth); ``lin_share`` keeps that quarter.
    """

    def __init__(self, n_tokens, in_dim, lin_share=0.25, **kwargs):
        super().__init__(n_tokens, in_dim, style='lewm', **kwargs)
        D = self.d_model
        self.d_lin = int(min(D - 1, max(1, round(D * lin_share))))
        d_nl = D - self.d_lin
        self.linear_map = nn.Parameter(torch.eye(self.d_lin))
        self.nl_in = nn.Linear(d_nl, D)
        self.head = nn.Linear(D, d_nl)

    def split(self, z):
        return z[..., :self.d_lin], z[..., self.d_lin:]

    def forward(self, x):
        z = self.tokenizer(x)
        z_lin, z_nl = self.split(z)
        y = self._causal(self.nl_in(z_nl))
        pred = torch.cat([z_lin[:, :-1] @ self.linear_map.T,
                          z_nl[:, :-1] + self.head(y)[:, :-1]], dim=-1)
        return pred, z[:, 1:], [z], y


class GatedResidualCore(NextLatentCore):
    """LeWorldModel-style network with the gated residual predictor of
    Slow SVReg (Ren et al., arXiv:2611.35007, Eq. 3):
    ``z_hat' = z + c * f(z history)`` with a learned gate ``c`` per
    dimension, initialised at ``gate_init`` (0.1 in the paper)."""

    def __init__(self, n_tokens, in_dim, gate_init=0.1, **kwargs):
        super().__init__(n_tokens, in_dim, style='lewm', **kwargs)
        self.gate = nn.Parameter(torch.full((self.d_model,),
                                            float(gate_init)))

    def forward(self, x):
        z = self.tokenizer(x)
        y = self._causal(z)
        return (z[:, :-1] + self.gate * self.head(y)[:, :-1], z[:, 1:],
                [z], y)


class SADLCore(NextLatentCore):
    """LeWorldModel-style network with an encoder output ``h`` and an
    endpoint ``z = projector(h)``, the two representations that SADL
    (arXiv:2611.21596) compares. The per-patch encoder gives ``h``; the
    projector is an MLP with batch normalisation, as in the paper's
    models; next-embedding prediction and the Gaussian regulariser act on
    ``z``. ``forward`` returns ``[z, h]`` as the embeddings to regularise.
    """

    def __init__(self, n_tokens, in_dim, **kwargs):
        super().__init__(n_tokens, in_dim, style='lewm', **kwargs)
        d = self.d_model
        self.projector = nn.Sequential(
            nn.Linear(d, 2 * d), nn.BatchNorm1d(2 * d), nn.GELU(),
            nn.Linear(2 * d, d))

    def _endpoint(self, h):
        B, T, D = h.shape
        return self.projector(h.reshape(B * T, D)).view(B, T, -1)

    def forward(self, x):
        h = self.tokenizer(x)
        z = self._endpoint(h)
        y = self._causal(z)
        return self.head(y)[:, :-1], z[:, 1:], [z, h], y

    @torch.no_grad()
    def token_embeddings(self, x):
        return self._endpoint(self.tokenizer(x))


# ----------------------------------------------------------------------
# masked versions with an EMA target
# ----------------------------------------------------------------------
class HITSCore(JEPACore):
    """I-JEPA network whose predictions are layer-normalised, as the
    targets are: JEPA-HITS (arXiv:2611.02489, Eq. 3) compares
    layer-normalised predictions with layer-normalised targets, in
    training and here also in the score."""

    def __init__(self, n_tokens, in_dim, **kwargs):
        super().__init__(n_tokens, in_dim, target_mode='ema', **kwargs)

    def predict(self, h_ctx, ctx_idx, tgt_idx):
        p = super().predict(h_ctx, ctx_idx, tgt_idx)
        return F.layer_norm(p, (p.size(-1),))

    def forward_context(self, x, ctx_idx, tgt_idx):
        """:meth:`forward` plus the online embeddings of the visible
        tokens, (B, T - m, D)."""
        tokens = self.embed(x)
        h_ctx = self.encoder(_gather_tokens(tokens, ctx_idx))
        h_all = self.encode_target(tokens)
        return (self.predict(h_ctx, ctx_idx, tgt_idx),
                _gather_tokens(h_all, tgt_idx), h_all, h_ctx)


class ReJEPACore(DenseJEPACore):
    """Network of the ``'rejepa'`` version, after Re-JEPA
    (arXiv:2611.27299).

    The latent branch is that of :class:`DenseJEPACore`: targets at
    several depths of an EMA encoder, a shared predictor with one output
    head per depth, predictions for visible and hidden tokens. On top,
    the predictions of all depths are fused and two decoders reconstruct,
    for every hidden patch and channel, the Fourier log-amplitudes and the
    unit-circle phases of the patch.

    The paper keeps the 20 to 850 Hz bins of 100 ms patches sampled at
    2 kHz; here every bin but the constant one is kept (``patch_len // 2``
    bins). The decoders have the depth of the predictor (three blocks in
    the paper).
    """

    def __init__(self, n_tokens, in_dim, patch_len, n_channels, d_model=64,
                 n_heads=4, n_layers=2, pred_layers=1, dropout=0.0,
                 encoder_norm=False, max_levels=4):
        super().__init__(n_tokens, in_dim, d_model=d_model, n_heads=n_heads,
                         n_layers=n_layers, pred_layers=pred_layers,
                         dropout=dropout, encoder_norm=encoder_norm,
                         max_levels=max_levels)
        self.patch_len, self.n_channels = int(patch_len), int(n_channels)
        self.n_bins = self.patch_len // 2
        if self.n_bins > 0:
            d, wide = d_model, len(self.levels) * d_model
            out = self.n_channels * self.n_bins
            self.rec_fuse = nn.Sequential(
                nn.LayerNorm(wide), nn.Linear(wide, max(d, wide // 2)),
                nn.GELU(), nn.Linear(max(d, wide // 2), d), nn.LayerNorm(d))
            self.amp_decoder = TransformerStack(d, n_heads, pred_layers,
                                                dropout)
            self.amp_head = nn.Sequential(nn.Linear(d, d), nn.GELU(),
                                          nn.Linear(d, out))
            self.phase_decoder = TransformerStack(d, n_heads, pred_layers,
                                                  dropout)
            self.phase_head = nn.Sequential(nn.Linear(d, d), nn.Tanh(),
                                            nn.Linear(d, 2 * out))
            n = torch.arange(self.patch_len, dtype=torch.float32)
            self.register_buffer(
                'hann', 0.5 - 0.5 * torch.cos(2.0 * math.pi * n
                                              / self.patch_len))
            kappa = torch.full((self.n_bins,), 2.0)
            if self.patch_len % 2 == 0:     # the last bin is Nyquist
                kappa[-1] = 1.0
            self.register_buffer('kappa', kappa)

    @torch.no_grad()
    def spectrum(self, patches, eps=1e-6):
        """Targets of the reconstruction branch for patches of shape
        (B, m, patch_len * C): log-amplitudes (B, m, C, F), unit phases
        (B, m, C, F, 2) and the amplitudes (B, m, C, F)."""
        B, m, _ = patches.shape
        x = patches.reshape(B, m, self.patch_len, self.n_channels)
        x = x.permute(0, 1, 3, 2)                          # (B, m, C, P)
        x = (x - x.mean(dim=-1, keepdim=True)) * self.hann
        spec = torch.fft.rfft(x, dim=-1)[..., 1:]          # without DC
        mag = spec.abs()
        amp = self.kappa * mag / self.hann.sum().clamp_min(eps)
        unit = torch.stack([spec.real, spec.imag], dim=-1) \
            / mag.clamp_min(eps).unsqueeze(-1)
        return torch.log(amp + eps), unit, amp

    def reconstruction_losses(self, x, preds, tgt_idx, n_ctx, phase_cap=4.0,
                              eps=1e-6):
        """Smooth-L1 loss of the log-amplitudes and the amplitude-weighted
        cosine loss of the phases of the hidden patches."""
        if self.n_bins == 0:
            zero = preds[0].sum() * 0.0
            return zero, zero
        r = self.rec_fuse(torch.cat(preds, dim=-1))        # (B, c + m, D)
        B, m = tgt_idx.shape
        shape = (B, m, self.n_channels, self.n_bins)
        a_hat = self.amp_head(self.amp_decoder(r))[:, n_ctx:].reshape(shape)
        u_hat = self.phase_head(self.phase_decoder(r))[:, n_ctx:].reshape(
            shape + (2,))
        u_hat = F.normalize(u_hat, dim=-1, eps=eps)
        log_amp, unit, amp = self.spectrum(_gather_tokens(x, tgt_idx), eps)
        l_amp = F.smooth_l1_loss(a_hat, log_amp)
        w = (amp / amp.mean(dim=-1, keepdim=True).clamp_min(eps)).clamp(
            max=phase_cap)
        l_phase = (w * (1.0 - (u_hat * unit).sum(-1))).sum() \
            / w.sum().clamp_min(eps)
        return l_amp, l_phase


class MADJEPACore(JEPACore):
    """Network of the ``'madjepa'`` version, after MADJEPA
    (arXiv:2611.25194): the I-JEPA network of stage 1, the student of
    stage 2 and the classifier of stage 3.

    The student has half the depth of the encoder (6 of 12 layers in the
    paper) and its own patch embedding. The classifier is the paper's:
    mean-pooled target embeddings, a hidden layer of 128 units with GELU,
    one output.

    The score is the paper's weighted sum of three parts: the latent
    prediction error of stage 1, the distance between the student and the
    frozen target encoder, and the classifier's probability for the
    window. The paper scales each anomaly map to [0, 1]; here each part is
    standardised with its mean and standard deviation on the training
    windows (:meth:`set_component_stats`).
    """

    def __init__(self, n_tokens, in_dim, d_model=64, n_heads=4, n_layers=2,
                 pred_layers=1, dropout=0.0, encoder_norm=False,
                 weights=(0.45, 0.45, 0.10), cls_hidden=128):
        super().__init__(n_tokens, in_dim, d_model=d_model, n_heads=n_heads,
                         n_layers=n_layers, pred_layers=pred_layers,
                         dropout=dropout, target_mode='ema',
                         encoder_norm=encoder_norm)
        self.student = _TokenEncoder(n_tokens, in_dim, d_model, n_heads,
                                     max(1, n_layers // 2), dropout,
                                     encoder_norm)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, cls_hidden), nn.GELU(),
            nn.Linear(cls_hidden, 1))
        w = torch.as_tensor(weights, dtype=torch.float32)
        self.register_buffer('weights', w / w.sum().clamp_min(1e-12))
        self.register_buffer('comp_mean', torch.zeros(3))
        self.register_buffer('comp_std', torch.ones(3))

    def distillation_loss(self, x):
        """Stage 2: per-token squared error between the student and the
        frozen target encoder on an unmasked window."""
        return F.mse_loss(self.student(x), self.token_embeddings(x))

    def classifier_logits(self, x):
        return self.classifier(self.token_embeddings(x).mean(1)).squeeze(-1)

    @torch.no_grad()
    def components(self, x, ctx_idx, tgt_idx):
        """The three parts of the score, each (B, K, m), and the target
        embeddings (B, T, D)."""
        err, h_all = super().multi_mask_errors(x, ctx_idx, tgt_idx)
        kd = (self.student(x) - h_all).pow(2).mean(-1)     # (B, T)
        cls = torch.sigmoid(self.classifier(h_all.mean(1))).view(-1, 1, 1)
        return (err, kd[:, tgt_idx.to(x.device)], cls.expand_as(err)), h_all

    def set_component_stats(self, mean, std):
        self.comp_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.comp_std.copy_(torch.as_tensor(std, dtype=torch.float32)
                            .clamp_min(1e-8))

    @torch.no_grad()
    def multi_mask_errors(self, x, ctx_idx, tgt_idx):
        parts, h_all = self.components(x, ctx_idx, tgt_idx)
        out = 0.0
        for i, p in enumerate(parts):
            out = out + self.weights[i] * (p - self.comp_mean[i]) \
                / self.comp_std[i]
        return out, h_all


def pseudo_anomalies(x, patch_len, generator=None, max_segments=3,
                     shift=(0.5, 2.0)):
    """Pseudo-abnormal copies of windows, for stage 3 of ``'madjepa'``.

    MADJEPA (arXiv:2611.25194) inpaints a union of random ellipses of a
    normal image with a generative image model. Nothing of that carries
    over to a series, so this generator is ours: in a union of one to
    ``max_segments`` random segments (each between one patch and a quarter
    of the window long), the values of a window are replaced by those of
    another window of the batch at the same positions, moved by a level
    shift of ``shift[0]`` to ``shift[1]`` standard deviations of random
    sign.

    ``x`` is (B, T, patch_len * C) on any device; random numbers are drawn
    on the CPU from ``generator``.
    """
    B, T, _ = x.shape
    L = T * patch_len
    v = x.reshape(B, L, -1)
    lo, hi = patch_len, max(patch_len + 1, L // 4 + 1)
    pos = torch.arange(L).unsqueeze(0)
    mask = torch.zeros(B, L, dtype=torch.bool)
    n_seg = torch.randint(1, max_segments + 1, (B,), generator=generator)
    for s in range(max_segments):
        length = torch.randint(lo, hi, (B, 1), generator=generator)
        start = (torch.rand(B, 1, generator=generator)
                 * (L - length + 1).clamp_min(1)).long()
        seg = (pos >= start) & (pos < start + length)
        mask |= seg & (n_seg > s).unsqueeze(1)
    other = torch.randperm(B, generator=generator)
    size = shift[0] + (shift[1] - shift[0]) * torch.rand(
        B, 1, 1, generator=generator)
    sign = torch.where(torch.rand(B, 1, 1, generator=generator) < 0.5,
                       -1.0, 1.0)
    moved = v[other.to(x.device)] + (size * sign).to(x)
    out = torch.where(mask.unsqueeze(-1).to(x.device), moved, v)
    return out.reshape(x.shape)
