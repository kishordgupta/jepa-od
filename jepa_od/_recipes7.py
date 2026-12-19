"""Training recipe of the JEPA version added to
:class:`jepa_od.TSJEPAOD` after ``'intact-4od-jepa'``: ``'adajepa'``.

The rules are those of ``_recipes.py``: sizes, optimiser, budget and
anomaly scores stay the detector's own; ``params`` holds the published
constants, and a value the paper does not give is fixed here and marked
"Ours". This version does not change how the network is trained. It
changes what happens while a series is scored: the network keeps
learning from the series. The version hides no patches and ignores
``mask_mode`` and ``mask_ratio``.
"""
# License: BSD 2 clause

from ._recipes import _token_dim
from ._recipes2 import _CAUSAL, Straightening, _sizes
from ._variant_nets7 import AdaJEPACore


class AdaJEPA(Straightening):
    """AdaJEPA (Wang, Bounou, LeCun and Ren, arXiv:2606.32026) without its
    action input and its planner. AdaJEPA is a latent world model for
    control that adapts while it is used: after every step of the
    controller the transition just observed is added to a buffer of the 5
    most recent ones, and one gradient step on their prediction loss, with
    a stop-gradient on the target, updates the last Transformer block of
    the predictor (rate 5e-4) and the last stage of the encoder (rate
    1e-5). Every episode starts from the trained model. The model that the
    paper adapts is that of temporal straightening, which is ``'straight'``
    here: this version is trained exactly like ``'straight'`` and has its
    weights after ``fit``.

    Here a series is an episode and a patch is a frame. While a series is
    scored, its windows are read in the order of time; each is scored with
    the weights of the moment, and after every new patch the newest window
    gives the update, on its last 5 transitions. The fitted weights come
    back when the series is done, so ``decision_function`` returns the same
    scores every time, and the statistics that the scores are standardised
    with are those of the fitted, unadapted network. ``adapt_steps=0`` is
    ``'straight'``.

    From the released code, where the paper is silent: the step is that of
    a newly made Adam (the paper writes a plain gradient step and names no
    optimiser), and the loss is a squared error. Ours: an episode of the
    paper has at most 30 steps, a series can have thousands, and nothing
    limits how far the weights go in one series. The last stage of the
    paper's encoder is a head of the form linear, GELU, linear; the
    per-patch encoder here is such a module and is adapted as a whole. The
    linear layer after the predictor's Transformer is adapted with its
    last block. The network stays in evaluation mode during an update.
    ``adapt_every``: update after every so many new patches."""

    params = dict(curv_weight=0.1, adapt_lr=5e-4, adapt_encoder_lr=1e-5, adapt_steps=1, buffer=5, adapt_every=1)

    def build(self, det, n_tokens, n_channels, size, hp):
        return AdaJEPACore(
            n_tokens,
            _token_dim(det, n_channels),
            adapt_lr=hp['adapt_lr'],
            adapt_encoder_lr=hp['adapt_encoder_lr'],
            adapt_steps=hp['adapt_steps'],
            buffer=hp['buffer'],
            adapt_every=hp['adapt_every'],
            **_sizes(size, *_CAUSAL),
        )


ADAPTIVE_RECIPES = {
    'adajepa': AdaJEPA(),
}
