"""Networks of the three JEPA versions added to
:class:`jepa_od.TSJEPAOD` after version 0.8.0: Mid-JEPA, Denoising
Predictive Coding and the score-based S-JEPA.

As in the other ``_variant_nets`` modules, every network offers the
scoring interface of the detector: ``token_embeddings(x)`` and
``multi_mask_errors(x, ctx_idx, tgt_idx)``. All are written from the
papers named in the docstrings, not from released code. In all three a
patch of the window takes the place of a frame of the papers' videos, and
a per-patch encoder (that of ``'lewm'``) gives one embedding per patch.
"""
# License: BSD 2 clause

import math

import torch
import torch.nn as nn

from ._nets import TransformerStack
from ._variant_nets import _frozen_copy


def _patch_encoder(in_dim, d_model):
    """The per-patch encoder of ``'lewm'``."""
    return nn.Sequential(nn.Linear(in_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))


def scalar_embedding(t, dim, scale=1.0):
    """Sinusoidal features (..., dim) of the numbers ``t * scale``."""
    half = dim // 2
    freq = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * (-math.log(10000.0) / max(1, half)))
    arg = (t.to(torch.float32) * scale).unsqueeze(-1) * freq
    out = torch.cat([torch.sin(arg), torch.cos(arg)], dim=-1)
    if out.size(-1) < dim:  # odd dim
        out = torch.cat([out, torch.zeros_like(out[..., :1])], dim=-1)
    return out


def _fixed_noise(*shape):
    """Noise for the scores: the same draw for every model and call."""
    return torch.randn(*shape, generator=torch.Generator().manual_seed(0))


# ----------------------------------------------------------------------
# Mid-JEPA: recursive midpoint prediction
# ----------------------------------------------------------------------
class MidJEPACore(nn.Module):
    """Network of the ``'midjepa'`` version.

    After Mid-JEPA (arXiv:2612.03235): an encoder gives one embedding per
    patch, and a midpoint predictor maps the embeddings of the two ends of
    an interval to that of its middle,
    ``M(u, v) = (u + v) / 2 + b([u; v])`` (Eq. 3 of the paper), where ``b``
    is an MLP with two hidden layers, layer normalisation and GELU. ``M``
    is applied recursively to ``(u, M(u, v))`` and ``(M(u, v), v)`` until
    an interval has no patch between its ends (the paper's Algorithm S1);
    the predicted ends are not detached.

    The network has no Transformer: the predictor reads two embeddings
    only, so ``n_heads``, ``n_layers`` and ``pred_layers`` of the detector
    are not used. The hidden layers have ``hidden_mult * d_model`` units
    (512 for 192 dimensions in the paper).

    For scoring, the tree is built over the whole window, and every patch
    but the first and the last gets the squared error of its predicted
    embedding. ``token_embeddings`` are the per-patch embeddings.
    """

    def __init__(self, n_tokens, in_dim, d_model=64, hidden_mult=4):
        super().__init__()
        if n_tokens < 3:
            raise ValueError("variant 'midjepa' needs at least three patches per window")
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.tokenizer = _patch_encoder(in_dim, d_model)
        h = int(hidden_mult * d_model)
        self.midpoint = nn.Sequential(
            nn.Linear(2 * d_model, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Linear(h, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Linear(h, d_model),
        )

    def eval_mask_set(self):
        """Every patch but the two ends of the window is a midpoint."""
        return (torch.zeros(1, 1, dtype=torch.long), torch.arange(1, self.n_tokens - 1).unsqueeze(0))

    def mid(self, u, v):
        return 0.5 * (u + v) + self.midpoint(torch.cat([u, v], dim=-1))

    def tree(self, z, lo, hi):
        """The complete tree of midpoints between the patches ``lo`` and
        ``hi`` of ``z`` (B, T, D).

        Returns one ``(index, prediction)`` pair per depth: the indices
        (n,) of the midpoints of that depth and their predicted embeddings
        (B, n, D).
        """
        levels = []
        nodes = [(lo, hi)]
        ends = (z[:, lo : lo + 1], z[:, hi : hi + 1])
        while True:
            keep = [i for i, (left, right) in enumerate(nodes) if right - left > 1]
            if not keep:
                return levels
            u, v = ends[0][:, keep], ends[1][:, keep]
            w = self.mid(u, v)
            mids = [nodes[i][0] + (nodes[i][1] - nodes[i][0]) // 2 for i in keep]
            levels.append((torch.tensor(mids, device=z.device), w))
            nodes = [pair for i, m in zip(keep, mids) for pair in ((nodes[i][0], m), (m, nodes[i][1]))]
            # the children of node j are (u_j, w_j) and (w_j, v_j)
            ends = (torch.stack([u, w], dim=2).flatten(1, 2), torch.stack([w, v], dim=2).flatten(1, 2))

    def forward(self, x, lo=0, hi=None):
        """Returns the tree between the patches ``lo`` and ``hi`` (the
        whole window by default) and the per-patch embeddings (B, T, D)."""
        z = self.tokenizer(x)
        return self.tree(z, lo, self.n_tokens - 1 if hi is None else hi), z

    @torch.no_grad()
    def token_embeddings(self, x):
        return self.tokenizer(x)

    @torch.no_grad()
    def multi_mask_errors(self, x, ctx_idx, tgt_idx):
        """Midpoint error of the patches in ``tgt_idx`` (1 .. T-2),
        (B, 1, m), and the token embeddings. ``ctx_idx`` is not used."""
        levels, z = self.forward(x)
        err = z.new_zeros(z.size(0), self.n_tokens)
        for idx, w in levels:
            err[:, idx] = (w - z[:, idx]).pow(2).mean(-1)
        return err[:, tgt_idx.to(x.device)], z


# ----------------------------------------------------------------------
# Denoising Predictive Coding: a latent denoiser trained end to end
# ----------------------------------------------------------------------
class _DenoisingHead(nn.Module):
    """Estimate of the clean latent from the backbone output ``h``, the
    noisy latent itself and a condition (the embedded noise level, for the
    skip head plus the embedded offset).

    The paper's head is a small Transformer decoder whose queries are the
    noisy tokens of a frame and whose keys and values are the backbone
    outputs for the same tokens, with the noise level in its layer
    normalisation. Here a frame is one token, so the cross-attention has
    one key; what is left is an MLP on the three inputs.
    """

    def __init__(self, d_model):
        super().__init__()
        self.read = nn.Linear(d_model, d_model)
        self.context = nn.Linear(d_model, d_model)
        self.net = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model)
        )

    def forward(self, h, z_noisy, cond):
        return self.net(self.read(z_noisy) + self.context(h) + cond)


class DPCCore(nn.Module):
    """Network of the ``'dpc'`` version.

    After Denoising Predictive Coding (arXiv:2612.07941), the forecasting
    case, which has no action tokens. A per-patch encoder with a final
    layer normalisation gives the latent ``z_t`` of every patch. A
    Transformer runs over two copies of the
    window, a clean stream and a noisy stream in which every latent is
    mixed with Gaussian noise, ``z_t^tau = (1 - tau) z_t + tau eps``. With
    one patch per block, a clean patch attends to the clean patches up to
    itself, and a noisy patch to the clean patches before it and to
    itself (Eq. 2 of the paper); the first noisy patch has no context. A
    head estimates the clean latent of every noisy patch, and a second
    head (the skip head, used in training only) estimates the latent of
    the patch ``k`` patches ahead of an anchor.

    The noisy stream is built from latents without gradient, so the
    encoder learns only through the clean context (the paper's
    context-only gradient); see :class:`jepa_od._recipes4.DPC`.

    For scoring, every patch but the first is denoised from pure noise
    (``tau = 1``, one fixed draw), which is the model's one-jump
    prediction of that latent from the patches before it, and gets the
    squared distance of the estimate to its encoded latent.
    ``token_embeddings`` are the per-patch latents.
    """

    def __init__(
        self,
        n_tokens,
        in_dim,
        d_model=64,
        n_heads=4,
        n_layers=2,
        dropout=0.0,
        encoder_norm=False,
        score_tau=1.0,
    ):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.score_tau = float(score_tau)
        # the latents are layer-normalised, as the outputs of the paper's
        # ViT encoder are: the noise has unit variance, and the noise
        # levels assume latents of that scale
        self.tokenizer = nn.Sequential(_patch_encoder(in_dim, d_model), nn.LayerNorm(d_model))
        self.inp = nn.Linear(d_model, d_model)
        self.pos = nn.Parameter(torch.randn(n_tokens, d_model) * 0.02)
        self.level = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.offset = nn.Embedding(max(1, n_tokens - 1), d_model)
        self.backbone = TransformerStack(d_model, n_heads, n_layers, dropout, final_norm=encoder_norm)
        self.head = _DenoisingHead(d_model)
        self.skip_head = _DenoisingHead(d_model)
        T = n_tokens
        allowed = torch.zeros(2 * T, 2 * T, dtype=torch.bool)
        allowed[:T, :T] = torch.tril(torch.ones(T, T, dtype=torch.bool))  # clean b -> clean i <= b
        allowed[T:, :T] = torch.tril(torch.ones(T, T, dtype=torch.bool), diagonal=-1)  # noisy b -> clean i < b
        allowed[T:, T:] = torch.eye(T, dtype=torch.bool)  # noisy b -> itself
        mask = torch.zeros(2 * T, 2 * T)
        mask[~allowed] = float('-inf')
        self.register_buffer('mask', mask)
        self.register_buffer('score_eps', _fixed_noise(1, T, d_model))

    def eval_mask_set(self):
        """Every patch but the first is predicted from the ones before it."""
        return (torch.zeros(1, 1, dtype=torch.long), torch.arange(1, self.n_tokens).unsqueeze(0))

    def level_embedding(self, tau):
        """(...,) noise levels in [0, 1] -> (..., D)."""
        return self.level(scalar_embedding(tau, self.d_model, scale=1000.0))

    def denoise(self, z_clean, z_noisy, tau):
        """One pass over the two streams.

        ``z_clean`` (B, T, D) are the latents of the clean stream,
        ``z_noisy`` (B, T, D) the noised latents and ``tau`` (B, T) their
        noise levels. Returns the estimates of the clean latents and the
        backbone outputs of the noisy stream, both (B, T, D).
        """
        T = self.n_tokens
        cond = self.level_embedding(tau)
        clean = self.inp(z_clean) + self.pos + self.level_embedding(torch.zeros_like(tau))
        noisy = self.inp(z_noisy) + self.pos + cond
        h = self.backbone.layers(torch.cat([clean, noisy], dim=1), mask=self.mask)
        h = self.backbone.norm(h)[:, T:]
        return self.head(h, z_noisy, cond), h

    def skip(self, h, z_noisy, tau, k):
        """Estimate of the clean latents ``k`` patches ahead of the anchors
        whose noisy-stream outputs are ``h``."""
        cond = self.level_embedding(tau) + self.offset.weight[k - 1]
        return self.skip_head(h, z_noisy, cond)

    @torch.no_grad()
    def token_embeddings(self, x):
        return self.tokenizer(x)

    @torch.no_grad()
    def multi_mask_errors(self, x, ctx_idx, tgt_idx):
        """Error of the patches in ``tgt_idx`` (>= 1), (B, 1, m), and the
        token embeddings. ``ctx_idx`` is not used."""
        z = self.tokenizer(x)
        tau = z.new_full(z.shape[:2], self.score_tau)
        z_noisy = (1.0 - self.score_tau) * z + self.score_tau * self.score_eps
        z_hat, _ = self.denoise(z, z_noisy, tau)
        err = (z_hat - z).pow(2).mean(-1)
        return err[:, tgt_idx.to(x.device)], z


# ----------------------------------------------------------------------
# S-JEPA (score-based): the predictor is a conditional denoiser
# ----------------------------------------------------------------------
class ScoreJEPACore(nn.Module):
    """Network of the ``'scorejepa'`` version.

    After the S-JEPA of "Planning as Likelihood Evaluation"
    (arXiv:2611.39990), without its action and language inputs. The
    predictor is a conditional denoiser: one Transformer reads the
    embeddings of ``k`` context patches and the noised target
    representation of the patch ``h`` patches ahead,
    ``x_tau = sqrt(abar_tau) x + sqrt(1 - abar_tau) eps`` (a
    variance-preserving schedule of 1000 levels with linear ``beta``), and
    returns an estimate of the clean target. Context patches attend to
    earlier context patches and the target to everything; a sinusoidal
    embedding of the noise level and a learned one of the horizon are
    added to every token.

    The targets come from an EMA copy of the encoder and are standardised
    per dimension, with the statistics of the batch in training and their
    running averages afterwards (the paper estimates them from 60 batches
    and recomputes them from the EMA encoder).

    For scoring, the paper's energy is read at the observed next patch
    (its Eq. 4 with the next patch in place of the goal): the target
    representation of a patch is noised at the levels ``score_levels``
    with one fixed draw per level, and the weighted squared error of the
    denoiser, given the up to ``max_context`` patches before it, is the
    score. The weights are those of a rectangle rule for the paper's
    truncated likelihood bound: half the width of each level's interval of
    the signal-to-noise ratio. ``token_embeddings`` are the per-patch
    embeddings of the online encoder.
    """

    def __init__(
        self,
        n_tokens,
        in_dim,
        d_model=64,
        n_heads=4,
        n_layers=2,
        dropout=0.0,
        encoder_norm=False,
        n_levels=1000,
        beta=(1e-4, 0.02),
        max_context=3,
        max_horizon=5,
        score_levels=(500, 800),
    ):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.n_levels = int(n_levels)
        self.max_context = int(max(1, min(max_context, n_tokens - 1)))
        self.max_horizon = int(max(1, min(max_horizon, n_tokens - 1)))
        self.encoder = _patch_encoder(in_dim, d_model)
        self.target_encoder = _frozen_copy(self.encoder)
        self.target_norm = nn.BatchNorm1d(d_model, affine=False)
        self.inp_context = nn.Linear(d_model, d_model)
        self.inp_target = nn.Linear(d_model, d_model)
        self.pos = nn.Parameter(torch.randn(self.max_context + 1, d_model) * 0.02)
        self.horizon = nn.Embedding(self.max_horizon, d_model)
        self.backbone = TransformerStack(d_model, n_heads, n_layers, dropout, final_norm=encoder_norm)
        self.out = nn.Linear(d_model, d_model)
        n = self.max_context + 1
        self.register_buffer('causal', torch.triu(torch.full((n, n), float('-inf')), diagonal=1))
        betas = torch.linspace(beta[0], beta[1], self.n_levels, dtype=torch.float64)
        alpha_bar = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer('alpha_bar', alpha_bar.to(torch.float32))
        # the levels of the score, from the highest noise down, and the
        # widths of their intervals of the signal-to-noise ratio
        levels = sorted({int(min(max(v, 0), self.n_levels - 1)) for v in score_levels}, reverse=True)
        snr = alpha_bar[levels] / (1.0 - alpha_bar[levels])
        widths = snr - torch.cat([snr.new_zeros(1), snr[:-1]])
        self.register_buffer('score_levels', torch.tensor(levels, dtype=torch.long))
        self.register_buffer('score_weights', (0.5 * widths).to(torch.float32))
        self.register_buffer('score_eps', _fixed_noise(len(levels), d_model))

    def eval_mask_set(self):
        """Every patch but the first is predicted from the ones before it."""
        return (torch.zeros(1, 1, dtype=torch.long), torch.arange(1, self.n_tokens).unsqueeze(0))

    def targets(self, x):
        """Standardised target representations (B, T, D), without gradient."""
        with torch.no_grad():
            z = self.target_encoder(x)
            return self.target_norm(z.reshape(-1, z.size(-1))).view_as(z)

    def noised(self, x, level, eps):
        """Targets (N, D) noised to the levels ``level`` (N,)."""
        a = self.alpha_bar[level].unsqueeze(-1)
        return a.sqrt() * x + (1.0 - a).sqrt() * eps

    def predict(self, context, x_noisy, level, horizon):
        """Estimate (N, D) of the clean target from the context embeddings
        (N, k, D), the noised target (N, D), its levels (N,) and the
        horizon (an int, 1 = the next patch)."""
        k = context.size(1)
        tokens = torch.cat([self.inp_context(context), self.inp_target(x_noisy).unsqueeze(1)], dim=1)
        cond = scalar_embedding(level, self.d_model) + self.horizon.weight[horizon - 1]
        tokens = tokens + self.pos[-(k + 1) :] + cond.unsqueeze(1)
        h = self.backbone.layers(tokens, mask=self.causal[: k + 1, : k + 1])
        return self.out(self.backbone.norm(h)[:, -1])

    @torch.no_grad()
    def token_embeddings(self, x):
        return self.encoder(x)

    @torch.no_grad()
    def multi_mask_errors(self, x, ctx_idx, tgt_idx):
        """Energy of the patches in ``tgt_idx`` (>= 1), (B, 1, m), and the
        token embeddings. ``ctx_idx`` is not used."""
        z = self.encoder(x)
        g = self.targets(x)
        B, T, D = z.shape
        err = z.new_zeros(B, T)
        K = self.max_context
        # the patches 1 .. K-1 have fewer than K patches before them
        groups = [(z[:, :t], g[:, t], slice(t, t + 1)) for t in range(1, min(K, T))]
        if T > K:
            windows = z.unfold(1, K, 1)[:, : T - K].permute(0, 1, 3, 2)  # (B, T-K, K, D)
            groups.append((windows.reshape(-1, K, D), g[:, K:].reshape(-1, D), slice(K, T)))
        for context, goal, where in groups:
            energy = goal.new_zeros(goal.size(0))
            for level, weight, eps in zip(self.score_levels, self.score_weights, self.score_eps):
                lev = level.expand(goal.size(0))
                est = self.predict(context, self.noised(goal, lev, eps), lev, 1)
                energy = energy + weight * (est - goal).pow(2).mean(-1)
            err[:, where] = energy.view(B, -1)
        return err[:, tgt_idx.to(x.device)], z
