"""Training recipes of the three JEPA versions added to
:class:`jepa_od.TSJEPAOD` after version 0.8.0, from papers of November
and December 2026.

The rules are those of ``_recipes.py``: a recipe takes its network, loss
and target from the paper; sizes, optimiser, budget and anomaly scores
stay the detector's own; ``params`` holds the published constants, and a
value the paper does not give is fixed here and marked "ours". None of
the three hides patches, so ``mask_mode`` and ``mask_ratio`` are ignored.
All three papers train on videos with actions; here a patch of the window
takes the place of a frame and there are no actions.
"""
# License: BSD 2 clause

import torch
import torch.nn.functional as F

from ._recipes import Recipe, _token_dim
from ._recipes2 import _CAUSAL, _sizes
from ._regs import variance_loss
from ._sigreg import sigreg_loss
from ._variant_nets4 import DPCCore, MidJEPACore, ScoreJEPACore


def _randint(low, high, gen):
    """An integer in ``[low, high)`` from the generator of the run."""
    return int(torch.randint(low, high, (1,), generator=gen).item())


def shifted_logit_normal(shape, shift=1.0, generator=None):
    """Noise levels in (0, 1): ``s = sigmoid(n)`` with ``n ~ N(0, 1)``,
    moved towards 1 by ``tau = shift * s / (1 + (shift - 1) * s)``."""
    s = torch.sigmoid(torch.randn(shape, generator=generator))
    return shift * s / (1.0 + (shift - 1.0) * s)


def velocity_loss(z_hat, z_noisy, z, eps, tau, tau_min=0.05):
    """Flow-matching loss of an estimate ``z_hat`` of the clean latent.

    The estimate is turned into a velocity,
    ``v_hat = (z_noisy - z_hat) / max(tau, tau_min)``, and compared with
    the velocity ``eps - z`` of the path ``z_noisy = (1 - tau) z + tau eps``
    (Eq. 3 of arXiv:2612.07941). ``tau`` has the shape of ``z`` without
    its last dimension.
    """
    v_hat = (z_noisy - z_hat) / tau.clamp_min(tau_min).unsqueeze(-1)
    return F.mse_loss(v_hat, eps - z)


def mixed_levels(n, n_levels, high_from=0.7, high_share=0.5, generator=None):
    """``n`` noise levels: a share ``high_share`` of them uniform on the
    levels from ``high_from * n_levels`` up, the others uniform on all
    levels (the level sampler of arXiv:2611.39990)."""
    level = torch.randint(0, n_levels, (n,), generator=generator)
    high = torch.randint(int(high_from * n_levels), n_levels, (n,), generator=generator)
    upper = torch.randperm(n, generator=generator) < int(round(high_share * n))
    return torch.where(upper, high, level)


# ----------------------------------------------------------------------
class MidJEPA(Recipe):
    """Mid-JEPA (arXiv:2612.03235) without its action heads: the
    embedding of the middle patch of an interval is predicted from the
    embeddings of its two ends, recursively down to neighbouring patches,
    with the squared error against the stop-gradient embedding of the real
    middle patch at every node; plus SIGReg on the real embeddings at
    weight 0.09. No EMA, no masks. The loss is averaged over the nodes of
    a depth and then over the depths, as in the paper.

    The paper adds two heads that predict the first action and the sum of
    the actions of every interval; a series has no actions, so only the
    midpoint loss and SIGReg are left.

    Ours: the interval of a training step, which is the same for all
    windows of a batch, with its length drawn uniformly from 2 to
    ``n_tokens - 1`` patches and its start uniformly (the paper draws
    lengths of 8 to 1023 frames from bins of doubling width), and the
    width of the predictor's hidden layers (``hidden_mult`` times
    ``d_model``). SIGReg is taken over the batch at every patch position
    of the interval, as for ``'lewm'``."""

    masked = False
    params = dict(sigreg_weight=0.09, hidden_mult=4)

    def build(self, det, n_tokens, n_channels, size, hp):
        return MidJEPACore(
            n_tokens, _token_dim(det, n_channels), d_model=size['d_model'], hidden_mult=hp['hidden_mult']
        )

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        T = model.n_tokens
        length = _randint(2, T, gen)
        lo = _randint(0, T - length, gen)
        levels, z = model(xb, lo, lo + length)
        l_mid = sum(F.mse_loss(w, z[:, idx].detach()) for idx, w in levels) / len(levels)
        real = z[:, lo : lo + length + 1]
        l_reg = sigreg_loss(real.transpose(0, 1), num_slices=det.sigreg_slices, generator=gen)
        return l_mid + hp['sigreg_weight'] * l_reg, l_mid


class DPC(Recipe):
    """Denoising Predictive Coding (arXiv:2612.07941), its forecasting
    case: a denoiser estimates the clean latent of every patch from a
    noised copy and the clean latents of the patches before it, and the
    encoder is trained end to end by that loss alone, through the clean
    context only. The noisy copies and the targets are built from latents
    without gradient (the paper's context-only gradient). The loss is the
    flow-matching loss of the estimate turned into a velocity (weight 1),
    plus the same loss for a skip head that denoises the latent ``k``
    patches ahead of an anchor (weight 1). Noise levels come from a
    logit-normal distribution with shift 13. No EMA, no regulariser, no
    masks; the paper's slow target encoder, which it adds for robot data
    only, is not used.

    Ours: the layer normalisation of the latents (the per-patch encoder
    of ``'lewm'`` has none, and without it the latents are several times
    smaller than the unit noise they are mixed with), ``tau_min`` (0.05,
    the value of the method the paper follows for the conversion to a
    velocity; the paper gives none), the offset ``k``
    of the skip head (one per batch, uniform in 1 to ``n_tokens - 1``),
    the form of the two heads with one token per patch (see
    :class:`jepa_od._variant_nets4.DPCCore`), and the score, since the
    paper has none for anomalies: the one-jump estimate from pure noise
    (``score_tau`` = 1). The paper starts its encoder from DINOv3 weights
    and reports that training from scratch works as well; here every part
    is trained from scratch on the series."""

    masked = False
    params = dict(noise_shift=13.0, tau_min=0.05, latent_weight=1.0, skip_weight=1.0, score_tau=1.0)

    def build(self, det, n_tokens, n_channels, size, hp):
        return DPCCore(n_tokens, _token_dim(det, n_channels), score_tau=hp['score_tau'], **_sizes(size, *_CAUSAL))

    @staticmethod
    def _noised(z, shift, gen):
        tau = shifted_logit_normal(z.shape[:2], shift, gen).to(z.device)
        eps = torch.randn(z.shape, generator=gen).to(z.device)
        return (1.0 - tau).unsqueeze(-1) * z + tau.unsqueeze(-1) * eps, tau, eps

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        z = model.tokenizer(xb)
        z_sg = z.detach()
        T = z.size(1)
        z_noisy, tau, eps = self._noised(z_sg, hp['noise_shift'], gen)
        z_hat, h = model.denoise(z, z_noisy, tau)
        l_z = velocity_loss(z_hat, z_noisy, z_sg, eps, tau, hp['tau_min'])
        loss = hp['latent_weight'] * l_z
        if hp['skip_weight'] > 0:
            k = _randint(1, T, gen)
            target = z_sg[:, k:]
            t_noisy, t_tau, t_eps = self._noised(target, hp['noise_shift'], gen)
            est = model.skip(h[:, : T - k], t_noisy, t_tau, k)
            loss = loss + hp['skip_weight'] * velocity_loss(est, t_noisy, target, t_eps, t_tau, hp['tau_min'])
        return loss, l_z


class ScoreJEPA(Recipe):
    """The S-JEPA of "Planning as Likelihood Evaluation"
    (arXiv:2611.39990) without its action and language inputs: the
    predictor is a conditional denoiser trained by denoising score
    matching on the target representation of a later patch. It predicts
    the clean target (not the noise); half of each batch draws its noise
    level from the upper 30 % of a schedule of 1000 levels and the other
    half from all levels; the context is 1 to 3 patches and the horizon 1
    to 5 patches, drawn per batch. The targets come from an EMA copy of
    the encoder (rate 0.999, fixed), and a variance hinge
    ``max(0, 1 - std)`` on the online context embeddings is added at
    weight 0.1 (the paper's recipe for a jointly trained encoder; its runs
    use 0.1 and 1.0).

    The name: the paper calls its model S-JEPA, a name that ``'sjepa'``
    already has here for another paper.

    Ours: one learning rate for encoder and predictor, the detector's
    (the paper starts from a pretrained encoder and trains it 50 to 500
    times more slowly than the predictor); the standardisation of the
    targets by batch statistics; and the weights of the two levels of the
    score, 500 and 800, which are the paper's levels for planning (see
    :class:`jepa_od._variant_nets4.ScoreJEPACore`)."""

    ema_momentum, ema_schedule = 0.999, 'fixed'
    masked = False
    params = dict(
        n_levels=1000,
        beta=(1e-4, 0.02),
        max_context=3,
        max_horizon=5,
        high_from=0.7,
        high_share=0.5,
        hinge_weight=0.1,
        score_levels=(500, 800),
    )

    def build(self, det, n_tokens, n_channels, size, hp):
        return ScoreJEPACore(
            n_tokens,
            _token_dim(det, n_channels),
            n_levels=hp['n_levels'],
            beta=hp['beta'],
            max_context=hp['max_context'],
            max_horizon=hp['max_horizon'],
            score_levels=hp['score_levels'],
            **_sizes(size, *_CAUSAL),
        )

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        T = model.n_tokens
        k = _randint(1, model.max_context + 1, gen)
        h = _randint(1, min(model.max_horizon, T - k) + 1, gen)
        z = model.encoder(xb)
        x = model.targets(xb)
        B, _, D = z.shape
        n = T - k - h + 1  # the windows of k context patches with a target h patches after them
        context = z.unfold(1, k, 1)[:, :n].permute(0, 1, 3, 2).reshape(B * n, k, D)
        target = x[:, k + h - 1 : k + h - 1 + n].reshape(B * n, D)
        level = mixed_levels(B * n, model.n_levels, hp['high_from'], hp['high_share'], gen).to(z.device)
        eps = torch.randn(B * n, D, generator=gen).to(z.device)
        est = model.predict(context, model.noised(target, level, eps), level, h)
        l_pred = F.mse_loss(est, target)
        hinge = variance_loss(context.reshape(-1, D))
        return l_pred + hp['hinge_weight'] * hinge, l_pred


DEC_RECIPES = {
    'midjepa': MidJEPA(),
    'dpc': DPC(),
    'scorejepa': ScoreJEPA(),
}
