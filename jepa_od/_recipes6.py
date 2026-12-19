"""Training recipe of the JEPA version added to
:class:`jepa_od.TSJEPAOD` after version 0.10.0: ``'intact-4od-jepa'``.

The rules are those of ``_recipes.py``: sizes, optimiser, budget and
anomaly scores stay the detector's own; ``params`` holds the published
constants, and a value the paper does not give is fixed here and marked
"Ours". Unlike the other versions, this one is not a paper's model with
its action input removed: the paper's model is trained on actions
throughout, and here a quantity of the series takes their place. The
version hides no patches and ignores ``mask_mode`` and ``mask_ratio``.
"""
# License: BSD 2 clause

import torch.nn.functional as F

from ._recipes import Recipe, _token_dim
from ._recipes2 import _CAUSAL, _sizes
from ._sigreg import sigreg_loss
from ._variant_nets6 import Intact4ODCore


class Intact4OD(Recipe):
    """INTACT (Sun et al., arXiv:2607.26056) carried over to series
    without actions, for outlier detection. INTACT is a world model for
    robot control. To the two terms of LeWorldModel, next-embedding
    squared error and SIGReg (at weight 0.02), it adds one operator that
    reads the embedding of a frame, an intent and the previous action and
    gives a Gaussian law of the action that was taken. The intent is a
    move in latent space: to the next frame (local), or to the last frame
    of the clip (goal; the goal's embedding gets no gradient). The same
    operator is trained on both, by the negative log-likelihood of the
    action, at weight 0.1 (local) and 0.05 (goal). No EMA, no masks.

    Ours: the action. A series has none, and with the action parts taken
    out, as for the other versions that come from control, this model
    would be ``'lewm'``. Here the change of the series from one patch to
    the next, in the standardised units of the detector, is the action of
    the first of the two, and the change before it is the previous action
    (zero for the first patch of a window; the paper takes the true one
    where a clip starts inside an episode).
    The paper did not test this, which is why the version has a name of
    its own and not the paper's. Also ours: the predictor is not told the
    action, which would show it the next patch; the width of the operator,
    ``head_width``, None for four times ``d_model`` (the paper has 1024 at
    an embedding of 192), and the place of its two layer normalisations;
    the likelihood is averaged over the values of a patch (the paper does
    not say); SIGReg is taken per patch position over the batch, as for
    ``'lewm'``; and ``pred_score``. With ``'latent'`` the ``pred`` score is
    the next-embedding error, as for ``'lewm'``. With ``'action'`` it is
    the negative log-likelihood of the observed change under the operator,
    called with the move that the predictor expects (the predicted next
    embedding minus the present one), so the score is in the units of the
    series; the operator is trained on observed moves only. Where the
    operator overflows, because a series has left the range of its
    training part by many orders of magnitude, that score is a large
    finite value."""

    masked = False
    params = dict(sigreg_weight=0.02, inv_weight=0.1, goal_weight=0.05, head_width=None, pred_score='latent')

    def build(self, det, n_tokens, n_channels, size, hp):
        return Intact4ODCore(
            n_tokens,
            _token_dim(det, n_channels),
            head_width=hp['head_width'],
            pred_score=hp['pred_score'],
            **_sizes(size, *_CAUSAL),
        )

    def ema_pairs(self, model):
        return []

    @staticmethod
    def intent_losses(model, xb, z):
        """Negative log-likelihood of the actions of a batch under the
        operator, with the local and with the goal intent."""
        action, previous = model.changes(xb)
        here = z[:, :-1]
        local = model.action_nll(here, z[:, 1:] - here, previous, action).mean()
        goal = model.action_nll(here, z[:, -1:].detach() - here, previous, action).mean()
        return local, goal

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        pred, target, reg, _ = model(xb)
        z = reg[0]
        l_pred = F.mse_loss(pred, target)
        loss = l_pred + hp['sigreg_weight'] * sigreg_loss(
            z.transpose(0, 1), num_slices=det.sigreg_slices, generator=gen
        )
        if hp['inv_weight'] > 0 or hp['goal_weight'] > 0:
            local, goal = self.intent_losses(model, xb, z)
            loss = loss + hp['inv_weight'] * local + hp['goal_weight'] * goal
        return loss, l_pred


INTACT_RECIPES = {
    'intact-4od-jepa': Intact4OD(),
}
