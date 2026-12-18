"""Network of the JEPA version added to :class:`jepa_od.TSJEPAOD` after
version 0.10.0: ``'intact-4od-jepa'``, INTACT carried over to series
without actions.

As in the other ``_variant_nets`` modules, the network offers the scoring
interface of the detector: ``token_embeddings(x)`` and
``multi_mask_errors(x, ctx_idx, tgt_idx)``. It is written from the paper
named in the docstring, not from released code.
"""
# License: BSD 2 clause

import math

import torch
import torch.nn as nn

from ._variant_nets import NextLatentCore

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
# the score of a patch at which the operator overflows: the largest number whose square is a finite float32, so that
# the detector can still standardise it
OVERFLOW_SCORE = float(torch.finfo(torch.float32).max) ** 0.5
PRED_SCORES = ('latent', 'action')


class Intact4ODCore(NextLatentCore):
    """Network of the ``'intact-4od-jepa'`` version: that of ``'lewm'``,
    an embedding of the previous action and the intent-to-action operator
    of INTACT (Sun et al., arXiv:2607.26056).

    The operator reads the embedding ``z`` of a patch, an intent ``m`` (a
    move in latent space), their product and the embedded previous action,
    ``[z; m; z * m; A(a_prev)]``, and returns the mean and the logarithm of
    the standard deviation, clipped to [-5, 2], of a diagonal Gaussian law
    of the action. A series has no actions: the action of a patch is the
    change of the series from it to the next patch (``changes``).

    ``pred_score`` says what the detector's ``pred`` score reads: with
    ``'latent'`` the next-embedding error, as for ``'lewm'``; with
    ``'action'`` the negative log-likelihood of the observed change under
    the operator, called with the predicted move ``pred - z``. Where the
    values of a series are so far outside the range of the training series
    that the operator overflows, that score is set to ``OVERFLOW_SCORE``,
    a large finite value: such a patch counts as most surprising.
    """

    def __init__(self, n_tokens, in_dim, head_width=None, pred_score='latent', **kwargs):
        if pred_score not in PRED_SCORES:
            raise ValueError('pred_score must be one of %s, got %r' % (PRED_SCORES, pred_score))
        # the two new modules come last, so that the network of 'lewm'
        # starts from the same weights as in 'lewm'
        super().__init__(n_tokens, in_dim, style='lewm', **kwargs)
        d = self.d_model
        width = 4 * d if head_width is None else int(head_width)
        self.in_dim = in_dim
        self.pred_score = pred_score
        self.action_embedding = nn.Linear(in_dim, d)
        self.operator = nn.Sequential(
            nn.Linear(4 * d, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, 2 * in_dim),
        )

    @staticmethod
    def changes(x):
        """The actions of a batch of windows (B, T, in_dim): the change
        from every patch to the next, (B, T-1, in_dim), and for each of
        them the change before it, zero for the first patch."""
        action = x[:, 1:] - x[:, :-1]
        previous = torch.cat([torch.zeros_like(action[:, :1]), action[:, :-1]], dim=1)
        return action, previous

    def action_law(self, z, intent, previous):
        """Mean and log standard deviation of the action, given the
        embedding of a patch, an intent and the previous action."""
        u = self.operator(torch.cat([z, intent, z * intent, self.action_embedding(previous)], dim=-1))
        mean, log_std = u.chunk(2, dim=-1)
        return mean, log_std.clamp(-5.0, 2.0)

    def action_nll(self, z, intent, previous, action):
        """Negative log-likelihood of ``action``, averaged over the values
        of a patch; one number per patch."""
        mean, log_std = self.action_law(z, intent, previous)
        return (0.5 * ((action - mean) / log_std.exp()).pow(2) + log_std + _HALF_LOG_2PI).mean(-1)

    @torch.no_grad()
    def multi_mask_errors(self, x, ctx_idx, tgt_idx):
        """The ``pred`` score of the patches in ``tgt_idx`` (>= 1), (B, K, m),
        and the token embeddings. ``ctx_idx`` is not used."""
        pred, tgt, reg, _ = self.forward(x)
        z = reg[0]
        if self.pred_score == 'action':
            action, previous = self.changes(x)
            err = self.action_nll(z[:, :-1], pred - z[:, :-1], previous, action)  # (B, T-1)
            # the product of an embedding and a move overflows for values many orders of magnitude outside
            # the training range, and the likelihood is then infinite or not a number
            err = torch.nan_to_num(err, nan=OVERFLOW_SCORE, posinf=OVERFLOW_SCORE).clamp(max=OVERFLOW_SCORE)
        else:
            err = (pred - tgt).pow(2).mean(-1)
        return err[:, tgt_idx.to(x.device) - 1], z
