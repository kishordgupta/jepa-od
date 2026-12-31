"""Training recipes of the four JEPA versions added to
:class:`jepa_od.TSJEPAOD` after version 0.13.1, three from papers of
December 2026 and one from September 2026.

The rules are those of ``_recipes.py``: a recipe takes its network, loss
and target from the paper; sizes, optimiser, budget and anomaly scores
stay the detector's own; ``params`` holds the published constants, and a
value the paper does not give is fixed here and marked "Ours". ``'pireg'``
hides patches as ``'lejepa'`` does. The other three hide none:
``mask_mode`` and ``mask_ratio`` are ignored, and the first patch of a
window gets no ``pred`` score.
"""
# License: BSD 2 clause

import torch.nn.functional as F

from ._recipes import Recipe, _NextLatent, _token_dim
from ._recipes2 import _CAUSAL, _sizes
from ._regs import predictive_isotropy, relational_loss, wem_reg
from ._sigreg import sigreg_loss
from ._variant_nets9 import AnchoredLatentCore, LorentzCore, LowRankOperatorCore, PredictiveIsotropyCore


class PIReg(Recipe):
    """Predictive isotropy ("On JEPA Isotropy", Hu et al.,
    arXiv:2612.47036): the network, the masks and the squared error
    against stop-gradient targets of ``'lejepa'``, with the test for a
    standard Gaussian moved from the embeddings to the predictions. The
    paper shows, for a linear JEPA, that the excess risk is smallest when
    the predictions, and not the embeddings, are isotropic, and that an
    isotropic embedding then follows under weight decay.

    The regulariser (the paper's Eq. 4.3 and D.1) is the squared distance
    between the characteristic function of the centred predictions along a
    direction and that of a standard Gaussian, at the frequencies 0.5, 1,
    1.5 and 2, averaged over the coordinate axes and ``sigreg_slices``
    random directions that stay fixed during training, plus, at weight
    ``cov_weight`` (1), the mean square of the mean of the predictions and
    of the difference between their covariance and the identity. It runs
    on the predictions of all hidden patches of a batch as one sample.
    ``sigreg_weight`` is not used. No EMA.

    Ours: the weight of the regulariser. The paper picks it per dataset by
    validation, on images from the grid 0.08, 0.24, 0.8, 2.4, 8, 24. The
    2.4 here is the value of that grid nearest to the strength that SIGReg
    has in ``'lejepa'`` at the default settings: 0.05 / 0.95 times the
    batch of 64, since the statistic of SIGReg is multiplied by the size
    of the batch and this one is not. The targets are the embeddings of
    the shared encoder, as for ``'lejepa'``; the paper tests its
    regulariser with targets that are fixed beforehand, and its theory
    assumes such targets.

    On the synthetic series tried here the predictions did not become
    isotropic at any weight of the grid: a hidden patch is predicted only
    in part, and the standard deviation of the predictions stayed between
    0.4 and 0.6 while that of the embeddings stayed above 1."""

    params = dict(reg_weight=2.4, cov_weight=1.0)

    def build(self, det, n_tokens, n_channels, size, hp):
        return PredictiveIsotropyCore(
            n_tokens, _token_dim(det, n_channels), n_directions=det.sigreg_slices, seed=det.random_state, **size
        )

    def ema_pairs(self, model):
        return []

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        pred, h_tgt, _ = model(xb, ctx, tgt)
        l_pred = F.mse_loss(pred, h_tgt.detach())
        reg = predictive_isotropy(pred.reshape(-1, pred.size(-1)), model.directions, hp['cov_weight'])
        return l_pred + hp['reg_weight'] * reg, l_pred


class ATLAS(_NextLatent):
    """ATLAS (Fang, Yao and Cheng, arXiv:2609.36333) without its action
    input: LeWorldModel with two changes to its loss. SIGReg is replaced
    by WEMReg at weight 3: the squared Wasserstein-2 distance between the
    projections of the embeddings on a random direction and a standard
    Gaussian, which in one dimension is a comparison of the sorted
    projections with the quantiles of the Gaussian. And a relational term
    at weight 0.1 (the paper's OOD-recovery): the scaled pairwise
    distances of the embeddings are pulled to those of an anchor
    representation from earlier in the encoder, which gets no gradient
    from this term. Both terms are taken over the batch at every patch
    position. No EMA, no stop-gradient on the prediction target, no masks.
    ``relational_weight=0`` is LeWorldModel with WEMReg alone.

    Ours: the anchor. The paper's is the mean of the patch tokens of the
    last layer of its image encoder; here it is the hidden layer of the
    per-patch encoder (see
    :class:`jepa_od._variant_nets9.AnchoredLatentCore`). The directions
    of WEMReg are ``sigreg_slices`` many (the paper: 1024). The pairs of
    the relational term are the patches at the same place in the windows
    of a batch, so that the number of pairs does not grow with the square
    of the window (the paper does not say which frames of a batch it
    pairs)."""

    params = dict(reg_weight=3.0, relational_weight=0.1)

    def build(self, det, n_tokens, n_channels, size, hp):
        return AnchoredLatentCore(n_tokens, _token_dim(det, n_channels), **_sizes(size, *_CAUSAL))

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        pred, target, z, anchor = model.forward_anchored(xb)
        l_pred = F.mse_loss(pred, target)
        loss = l_pred + hp['reg_weight'] * wem_reg(z.transpose(0, 1), det.sigreg_slices, gen)
        if hp['relational_weight'] > 0:
            loss = loss + hp['relational_weight'] * relational_loss(z.transpose(0, 1), anchor.transpose(0, 1))
        return loss, l_pred


class L2WM(Recipe):
    """L2WM, the Locally Linear World Model ("The Geometry of
    Action-Induced Change in World Models", arXiv:2612.39633), without its
    action input. The predictor is not a Transformer: the next embedding
    is the present one plus an update of low rank, whose directions two
    small networks choose from the last 3 states (see
    :class:`jepa_od._variant_nets9.LowRankOperatorCore`). The model is
    trained on rollouts of up to 5 steps, in which every predicted state
    enters the history of the next step, with the squared error against
    the embeddings of the patches and WEMReg (see ``'atlas'``) at weight 3
    over the batch at every patch position. No EMA, no stop-gradient, no
    masks. ``n_heads``, ``n_layers``, ``pred_layers``, ``dropout`` and
    ``encoder_norm`` are not used.

    Left out: the action. In the paper a network turns the action into
    the matrix that mixes the features read from the state; here the
    hidden layer of that network is a learned vector.

    Ours: the encoder, that of ``'lewm'`` (the paper trains an image
    encoder). A rollout starts at every patch of a window but the last and
    stops at the end of the window. The rank of the update, the multiple
    of the number of heads nearest to a sixth of ``d_model``: 12 at the
    default ``d_model=64`` (the paper: 32 at 192). The directions of
    WEMReg are ``sigreg_slices`` many (the paper: 1024). The ``pred``
    score of a patch is the mean squared error of the rollouts that reach
    it, one for each number of steps.

    The operator learns slowly at the detector's budget. On the synthetic
    series tried here, after the default 10 epochs its one-step error was
    still about 0.9 of that of a predictor that returns the present
    state, against about 0.25 for the Transformer of ``'lewm'``, and
    about 0.5 after 30 epochs; the ``pred`` score was no better than
    chance after 10 epochs. The scores that use the embeddings do not
    depend on the predictor."""

    masked = False
    params = dict(reg_weight=3.0, rank=None, n_op_heads=4, history=3, rollout=5)

    def build(self, det, n_tokens, n_channels, size, hp):
        return LowRankOperatorCore(
            n_tokens,
            _token_dim(det, n_channels),
            d_model=size['d_model'],
            rank=hp['rank'],
            n_op_heads=hp['n_op_heads'],
            history=hp['history'],
            rollout=hp['rollout'],
        )

    def ema_pairs(self, model):
        return []

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        z, pairs = model(xb)
        l_pred = sum((p - t).pow(2).sum() for p, t in pairs) / sum(p.numel() for p, _ in pairs)
        return l_pred + hp['reg_weight'] * wem_reg(z.transpose(0, 1), det.sigreg_slices, gen), l_pred


class Ananke(_NextLatent):
    """Ananke-WM ("Ananke-WorldModel via Contractive 4D Lorentz
    Dynamics", arXiv:2612.43483) without its action input. The state of a
    patch is a set of points on unit hyperboloids, one for every four
    numbers of the embedding, each with a log radius. A causal Transformer
    gives every point a rotation and a boost, which move it in closed
    form, and the log radii decay at learned rates (see
    :class:`jepa_od._variant_nets9.LorentzCore`). The loss of a predicted
    state is the squared chordal dissimilarity of the points plus 0.25
    times the squared error of the log radii. Training adds, at weight one
    half each, the loss of the one-step predictions and the mean loss of a
    rollout over the last 4 patches of the window, in which every
    predicted state takes the place of the observed one. The regulariser
    is that of the paper's learned embedding (H-SIGReg): SIGReg on the
    logarithms of the points, over the batch at every patch position,
    plus half the mean square of the log radii, at weight
    ``reg_weight * ref_batch / batch size`` (0.09 * 128 / B). No EMA, no
    stop-gradient, no masks. ``d_model`` must be a multiple of 4.

    Left out: the paper's fixed embedding and its default, the residual
    one, both of which start from the features of a frozen, pretrained
    image encoder, and its circular coordinates for periodic motion.

    Ours: the one-step loss is taken at every patch of the window (the
    paper: at the three context frames of a clip of seven), since the
    ``pred`` score is the one-step loss of every patch. SIGReg runs along
    ``sigreg_slices`` directions (the paper: 512), with the quadrature of
    the library's SIGReg."""

    params = dict(reg_weight=0.09, ref_batch=128, radial_weight=0.25, rollout=4)

    def build(self, det, n_tokens, n_channels, size, hp):
        return LorentzCore(
            n_tokens,
            _token_dim(det, n_channels),
            radial_weight=hp['radial_weight'],
            rollout=hp['rollout'],
            **_sizes(size, *_CAUSAL),
        )

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        X, z, y = model.encode(xb)
        X_pred, z_pred = model.one_step(X, z, y)
        l_step = model.state_loss(X_pred, z_pred, X[:, 1:], z[:, 1:]).mean()
        l_roll = model.rollout_loss(X, z, y)
        reg = sigreg_loss(y.transpose(0, 1), num_slices=det.sigreg_slices, generator=gen) + 0.5 * z.pow(2).mean()
        weight = hp['reg_weight'] * hp['ref_batch'] / xb.size(0)
        return 0.5 * l_step + 0.5 * l_roll + weight * reg, l_step


END_DEC_2026_RECIPES = {
    'pireg': PIReg(),
    'atlas': ATLAS(),
    'l2wm': L2WM(),
    'ananke': Ananke(),
}
