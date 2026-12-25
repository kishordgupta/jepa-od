"""Training recipes of the four JEPA versions added to
:class:`jepa_od.TSJEPAOD` after version 0.11.0, from papers of December
2026.

The rules are those of ``_recipes.py``: a recipe takes its network, loss
and target from the paper; sizes, optimiser, budget and anomaly scores
stay the detector's own; ``params`` holds the published constants, and a
value the paper does not give is fixed here and marked "Ours". None of the
four hides patches: ``mask_mode`` and ``mask_ratio`` are ignored, and the
first patch of a window gets no ``pred`` score.
"""
# License: BSD 2 clause

import torch
import torch.nn.functional as F

from ._recipes import Recipe, _NextLatent, _token_dim
from ._recipes2 import _CAUSAL, _sizes
from ._regs import anisotropic_loss, migreg_loss, pair_sigreg
from ._sigreg import sigreg_loss
from ._variant_nets8 import AnisotropicCore, BidirectionalCore, MIGRegCore, PhaseJEPACore

# the latents that the estimate of tr(M^2) of 'phasejepa' is taken from, at most
_MAX_NORM_SAMPLE = 2048


class ReWM(_NextLatent):
    """ReWorldModel (Laitenberger, Haller and Akbik, arXiv:2612.34388)
    without its action input and its planner: LeWorldModel whose predictor
    also learns the opposite task. The predictor reads the window in
    reversed order and predicts the embedding of the previous patch from
    the patches after it; all its weights are shared between the two
    tasks, and one of two learned direction embeddings tells it which one
    it is asked for. The loss is the forward squared error plus the
    backward squared error at the same weight plus SIGReg at weight 0.18,
    twice the 0.09 that the paper uses for LeWorldModel, so that the
    balance between prediction and SIGReg stays the same. No EMA, no
    stop-gradient, no masks.

    Left out: the planner, which imagines backward from a goal and is the
    paper's main use of the backward task. The paper's own ablation finds
    that a second prediction task of any kind explains most of what the
    backward loss does to the representation.

    Ours: the direction embedding is added to every input of the
    predictor (the paper adds it to the embedding of the action), and both
    embeddings start at zero, so the untrained network is that of
    ``'lewm'``. SIGReg is taken per patch position over the batch, as for
    ``'lewm'``. The ``pred`` score is the forward error, as for
    ``'lewm'``."""

    params = dict(sigreg_weight=0.18, backward_weight=1.0)

    def build(self, det, n_tokens, n_channels, size, hp):
        return BidirectionalCore(n_tokens, _token_dim(det, n_channels), **_sizes(size, *_CAUSAL))

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        pred, target, reg, _ = model(xb)
        z = reg[0]
        l_pred = F.mse_loss(pred, target)
        loss = l_pred + hp['sigreg_weight'] * sigreg_loss(
            z.transpose(0, 1), num_slices=det.sigreg_slices, generator=gen
        )
        if hp['backward_weight'] > 0:
            back, earlier = model.predict_previous(z)
            loss = loss + hp['backward_weight'] * F.mse_loss(back, earlier)
        return loss, l_pred


class MIGReg(_NextLatent):
    """MIGReg (Yu and Zhao, arXiv:2612.32733): LeWorldModel, without its
    action input, with SIGReg replaced by a regulariser of two layers, at
    weight 0.09. Outer layer, Orthogonal Subspace Splitting: the rows of
    one frozen random orthogonal matrix are cut into ``K`` blocks, so the
    embedding space splits into ``K`` subspaces of ``subspace_dim``
    dimensions that do not overlap; each is pushed towards an isotropic
    Gaussian, and the correlations between them stay free. Inner layer,
    Rotated Orthogonal Frames: in every subspace the test runs along the
    vectors of ``n_bases`` orthonormal bases (4), built once so that their
    quartic alignment is small and turned at every step by a fresh random
    rotation per subspace. That gives ``n_bases * d_model`` directions in
    all; ``sigreg_slices`` is not used. The Epps-Pulley statistic is taken
    over the batch at every patch position. No EMA, no stop-gradient, no
    masks.

    Ours: the size of a subspace. The paper has 6 at an embedding of 192
    and 8 at 256 for smooth tasks (and 48 for one task with contacts), and
    a subspace must divide the embedding; ``subspace_dim`` None is the
    largest divisor of ``d_model`` up to 8, which is 8 at the default
    ``d_model=64``. The quadrature of the statistic is that of the
    library's SIGReg."""

    params = dict(reg_weight=0.09, subspace_dim=None, n_bases=4)

    def build(self, det, n_tokens, n_channels, size, hp):
        return MIGRegCore(
            n_tokens,
            _token_dim(det, n_channels),
            subspace_dim=hp['subspace_dim'],
            n_bases=hp['n_bases'],
            seed=det.random_state,
            **_sizes(size, *_CAUSAL),
        )

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        pred, target, reg, _ = model(xb)
        l_pred = F.mse_loss(pred, target)
        l_reg = migreg_loss(reg[0].transpose(0, 1), model.subspaces, model.frame, gen)
        return l_pred + hp['reg_weight'] * l_reg, l_pred


class APJEPA(Recipe):
    """AP-JEPA with PairSIGReg (Wang and Gao, arXiv:2612.24874), the
    paper's model trained from scratch. The dense predictor of a JEPA is
    replaced by a diagonal one: every coordinate of the embedding of a
    patch is predicted from the same coordinate of the patch before it,
    with the regression coefficient of the batch, in closed form. The
    predictor has no weights; the loss is the squared error that it
    leaves (the paper's Eq. 7). PairSIGReg (Eq. 9) at weight 0.01 keeps
    the embeddings from collapsing: mean and covariance of the earlier
    and of the later embeddings are pushed to zero and the identity, and,
    at weight 1 inside the term, each pair of consecutive embeddings is
    tested for joint Gaussianity along ``sigreg_slices`` random
    directions. No EMA, no stop-gradient, no masks.

    The pairs are all pairs of consecutive patches of the batch. The
    network is a per-patch encoder alone, so ``n_heads``, ``n_layers``,
    ``pred_layers``, ``dropout`` and ``encoder_norm`` are not used.

    Ours: the encoder, that of ``'lewm'`` (the paper trains a
    convolutional encoder on images). The loss of the predictor is
    averaged over the coordinates, as a mean squared error; Eq. 7 prints
    it as a sum, and elsewhere the paper writes a mean squared error.
    With the sum, PairSIGReg at the paper's weight did not hold the scale
    of the embeddings on the series tried here: they shrank towards zero.
    With the mean they keep their scale at the default ``d_model``; a
    small ``d_model`` needs a larger ``reg_weight``. The weight 0.01 is
    the one the paper uses on most of its benchmarks; it has 0.03 and 0.1
    on others.
    The measure of the frequencies of the joint test, which the paper does
    not give (see :func:`jepa_od._regs.pair_sigreg`). For the scores, the
    coefficients are fitted once more, in closed form, on the windows the
    network was trained on, when training is over; the ``pred`` score of a
    patch is the mean squared error of the diagonal predictor over the
    coordinates."""

    masked = False
    params = dict(reg_weight=0.01, pair_weight=1.0)

    def build(self, det, n_tokens, n_channels, size, hp):
        return AnisotropicCore(n_tokens, _token_dim(det, n_channels), d_model=size['d_model'])

    def ema_pairs(self, model):
        return []

    @staticmethod
    def _pairs(model, xb):
        y, y_next, _ = model(xb)
        return y.reshape(-1, y.size(-1)), y_next.reshape(-1, y.size(-1))

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        y, y_next = self._pairs(model, xb)
        l_pred = anisotropic_loss(y, y_next)[0] / y.size(-1)
        reg = pair_sigreg(y, y_next, hp['pair_weight'], det.sigreg_slices, generator=gen)
        return l_pred + hp['reg_weight'] * reg, l_pred

    def finish(self, det, model, make_loader, device, gen, hp):
        model.eval()
        cross = torch.zeros(model.d_model, dtype=torch.float64)
        square = torch.zeros(model.d_model, dtype=torch.float64)
        with torch.no_grad():
            for (xb,) in make_loader():
                y, y_next = self._pairs(model, xb.to(device))
                cross += (y * y_next).sum(0).double().cpu()
                square += y.pow(2).sum(0).double().cpu()
            model.coef.copy_((cross / square.clamp_min(1e-12)).to(model.coef))


class PhaseJEPA(Recipe):
    """PhaseJEPA (Simethy, Ortiz-Arroyo and Durdevic, arXiv:2612.26644), a
    JEPA for multivariate time series. One encoder, shared by all
    channels and by the two stretches of a pair, maps a stretch of one
    channel to complex latents, one number per mode. The predictor has no
    network: the latent of the stretch ``tau`` timestamps later is the
    earlier one with every mode turned by its learned frequency times
    ``tau``. The loss is 0.1 times the complex squared error plus 0.9
    times SIGReg on the latents as real vectors. The frequencies start
    log-spaced between 0.005 and 0.2 cycles per timestamp, and the gap of
    a pair is uniform up to 32 timestamps. No EMA, no stop-gradient, no
    masks. At the default ``d_model=64`` the network has the paper's 32
    modes and 64 hidden units.

    Left out: the paper's other loss (an energy score with a learned
    spread), its encoder for irregular sampling, damping, and the
    frequencies that depend on the modulus.

    Ours: a stretch is ``patch_len`` timestamps long (the paper has 64,
    and 16 on TSB-AD), and a step draws ``n_pairs`` pairs of stretches
    from every window, at any place in it. The layers of the encoder,
    which the paper does not print (see
    :class:`jepa_od._variant_nets8.PhaseJEPACore`). The paper names a
    curriculum over the gap without its shape: here the largest gap grows
    linearly from 1 to ``max_gap`` over the first ``curriculum`` share of
    the steps. ``max_gap`` is never smaller than a patch, so that
    neighbouring patches are a pair that was trained on. SIGReg runs on
    the latent of one channel per stretch, drawn at random, so that the
    size of its sample does not depend on the number of channels (the
    paper does not say over which latents it runs), along
    ``sigreg_slices`` directions (the paper: 64). Its statistic is not
    multiplied by the size of the sample, as it is for the other
    versions: with that factor the regulariser outweighs the prediction
    loss several hundred times at the paper's weights, and the network
    did not learn to predict a series of pure tones; without it, it does.

    The ``pred`` score of a patch is the first term of the paper's
    anomaly score, the prediction error over several gaps. The paper adds
    the squared norm of the latent, whose law on normal data it matches
    by a scaled chi-squared with the moments ``tr M`` and ``2 tr(M^2)``,
    ``M`` the second-moment matrix of the latents; how the two terms are
    put together is not said. ``pred_score='paper'`` adds them after
    standardising each on the windows the network was trained on, the
    error with its mean and standard deviation and the norm with the two
    matched moments (ours)."""

    masked = False
    params = dict(
        pred_weight=0.1,
        sigreg_weight=0.9,
        freq_min=0.005,
        freq_max=0.2,
        max_gap=32,
        n_pairs=4,
        curriculum=0.5,
        pred_score='error',
    )

    def build(self, det, n_tokens, n_channels, size, hp):
        if int(hp['n_pairs']) < 1:
            raise ValueError('n_pairs must be at least 1, got %r' % (hp['n_pairs'],))
        return PhaseJEPACore(
            n_tokens,
            det.patch_len,
            n_channels,
            d_model=size['d_model'],
            freq_range=(hp['freq_min'], hp['freq_max']),
            max_gap=hp['max_gap'],
            pred_score=hp['pred_score'],
        )

    def ema_pairs(self, model):
        return []

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        ramp = 1.0 if hp['curriculum'] <= 0 else min(1.0, state['frac'] / hp['curriculum'])
        limit = 1 + int(round((model.max_gap - 1) * ramp))
        pred, later, earlier = model.training_pairs(xb, int(hp['n_pairs']), limit, gen)
        l_pred = (pred - later).pow(2).sum(-1).mean()
        sample = torch.cat([model.one_channel(earlier, gen), model.one_channel(later, gen)])
        reg = sigreg_loss(sample, num_slices=det.sigreg_slices, generator=gen) / sample.size(0)
        return hp['pred_weight'] * l_pred + hp['sigreg_weight'] * reg, l_pred

    def finish(self, det, model, make_loader, device, gen, hp):
        if hp['pred_score'] != 'paper':
            return
        model.eval()
        errors, norms, kept = [], [], []
        loader = make_loader()
        per_batch = max(1, -(-_MAX_NORM_SAMPLE // max(1, len(loader))))
        with torch.no_grad():
            for (xb,) in loader:
                z = model.latents(xb.to(device))
                errors.append(model.gap_errors(z).reshape(-1).double().cpu())
                norms.append(model.squared_norms(z).reshape(-1).double().cpu())
                flat = z.reshape(z.size(0) * z.size(1), -1)
                pick = torch.randperm(flat.size(0), generator=gen)[:per_batch]
                kept.append(flat[pick.to(device)].double().cpu())
        errors, norms, kept = torch.cat(errors), torch.cat(norms), torch.cat(kept)[:_MAX_NORM_SAMPLE]
        # tr(M^2) is the mean of the squared inner products of two independent latents
        gram = (kept @ kept.T).pow(2)
        n = kept.size(0)
        trace_sq = (gram.sum() - gram.diagonal().sum()) / max(1, n * (n - 1)) if n > 1 else norms.var()
        model.set_score_statistics(
            errors.mean(), errors.std(unbiased=False), norms.mean(), torch.sqrt(2.0 * trace_sq.clamp_min(0.0))
        )


LATE_DEC_2026_RECIPES = {
    'rewm': ReWM(),
    'migreg': MIGReg(),
    'apjepa': APJEPA(),
    'phasejepa': PhaseJEPA(),
}
