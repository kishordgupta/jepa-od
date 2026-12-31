"""Networks of the four JEPA versions added to :class:`jepa_od.TSJEPAOD`
after version 0.13.1: ``'pireg'``, ``'atlas'``, ``'l2wm'`` and
``'ananke'``.

As in the other ``_variant_nets`` modules, every network offers the
scoring interface of the detector: ``token_embeddings(x)`` and
``multi_mask_errors(x, ctx_idx, tgt_idx)``. They are written from the
papers named in the docstrings, not from released code, with one
exception: that the test directions of ``'pireg'`` stay fixed during
training is taken from the code released with its paper.
"""
# License: BSD 2 clause

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._nets import JEPACore
from ._regs import axes_and_random_directions
from ._variant_nets import NextLatentCore


# ----------------------------------------------------------------------
# predictive isotropy: the network of 'lejepa' and fixed test directions
# ----------------------------------------------------------------------
class PredictiveIsotropyCore(JEPACore):
    """Network of the ``'pireg'`` version: that of ``'lejepa'`` plus the
    directions along which the predictions are tested ("On JEPA
    Isotropy", Hu et al., arXiv:2612.47036).

    ``directions`` (d_model + n_directions, d_model) holds the coordinate
    axes and ``n_directions`` random unit vectors. They are drawn once,
    from ``seed``, and stay fixed during training, as in the paper's
    released code; they are a buffer, so the weights of the untrained
    network are those of ``'lejepa'``.
    """

    def __init__(self, n_tokens, in_dim, n_directions=128, seed=0, **kwargs):
        super().__init__(n_tokens, in_dim, target_mode='sigreg', **kwargs)
        if int(n_directions) < 0:
            raise ValueError('the number of random directions must not be negative, got %r' % (n_directions,))
        self.register_buffer('directions', axes_and_random_directions(self.d_model, int(n_directions), seed))


# ----------------------------------------------------------------------
# ATLAS: 'lewm' with the anchor of its relational term
# ----------------------------------------------------------------------
class AnchoredLatentCore(NextLatentCore):
    """Network of the ``'atlas'`` version: that of ``'lewm'``, which also
    hands out the anchor of the relational term of ATLAS (Fang, Yao and
    Cheng, arXiv:2609.36333).

    The paper's anchor is the mean of the patch tokens of the last layer
    of its image encoder, a representation of the frame from before the
    projection to the latent that the predictor works in. The per-patch
    encoder here is linear, GELU, linear; the anchor is its hidden layer,
    the representation of a patch before the last linear map (ours).
    Scoring is that of ``'lewm'``.
    """

    def __init__(self, n_tokens, in_dim, **kwargs):
        super().__init__(n_tokens, in_dim, style='lewm', **kwargs)

    def forward_anchored(self, x):
        """``pred`` (B, T-1, D), ``tgt`` (B, T-1, D), the patch embeddings
        (B, T, D) and the anchor (B, T, D)."""
        hidden = self.tokenizer[:-1](x)
        z = self.tokenizer[-1](hidden)
        return self.head(self._causal(z))[:, :-1], z[:, 1:], z, hidden


# ----------------------------------------------------------------------
# L2WM: a low-rank update whose directions depend on the recent history
# ----------------------------------------------------------------------
# the largest absolute value of a coordinate of a predicted state: its square still fits a 32-bit float
_STATE_LIMIT = 1e15


def largest_divisor(n, limit):
    """The largest divisor of ``n`` that is at most ``limit``."""
    return max(d for d in range(1, max(1, min(int(limit), n)) + 1) if n % d == 0)


def default_rank(d_model, heads):
    """The multiple of ``heads`` nearest to a sixth of ``d_model`` (the
    paper has rank 32 at an embedding of 192), at least ``heads``."""
    return heads * max(1, round(d_model / (6 * heads)))


class LowRankOperatorCore(nn.Module):
    """Network of the ``'l2wm'`` version: the Multi-Head Low-Rank Operator
    of L2WM ("The Geometry of Action-Induced Change in World Models",
    arXiv:2612.39633, Eq. 6) on the per-patch encoder of ``'lewm'``,
    without the action input.

    With ``z_t`` the embedding of a patch and ``h_t`` the last ``history``
    states, newest first, the next state is

        ``z_{t+1} = z_t + U(h_t) D V(h_t) z_t``.

    ``V`` reads ``rank`` features from ``z_t`` and ``U`` writes them back;
    both are block diagonal over ``heads`` groups of channels, so a head
    reads ``rank / heads`` features from ``d_model / heads`` channels and
    writes into the same channels. Each is the output of a network
    ``history * d_model -> d_model -> d_model * rank / heads`` on ``h_t``.
    ``D`` (rank, rank) mixes the features of all heads. In the paper ``D``
    is the output of a network that reads the action through one hidden
    layer with a SiLU. A series has no action, so the hidden layer is a
    learned vector here, of ``d_model`` numbers (ours), and ``D`` is the
    output layer applied to its SiLU. The output layer starts at zero, so
    the untrained predictor is the identity, and its output is multiplied
    by the paper's factor ``4 / (rank * sqrt(d_model))``. (With ``D`` as a
    plain matrix of weights the predictor did not leave the identity
    within the detector's budget on the series tried here: a weight moves
    much more slowly than the output of a layer.)

    A rollout starts at a patch with its state repeated ``history`` times,
    as the paper pads the history at the start of a rollout, and every
    predicted state enters the history of the next step. ``rollouts``
    starts one at every patch of a window but the last and runs it for up
    to ``rollout`` steps, stopping at the end of the window.

    For scoring, a patch gets the mean squared error of its embedding as
    predicted by the rollouts that reach it, one for each number of steps
    up to ``rollout``. The embedding of a patch is ``z``.

    Ours, where the paper is silent: SiLU in the two networks (the paper
    names it for the action network), and ``rank`` None is
    :func:`default_rank`. ``n_op_heads`` is lowered to the largest divisor
    of ``d_model`` below it when it does not divide ``d_model``. The
    coordinates of a predicted state are kept within ``+-1e15``: the
    update is a product of three factors that all grow with the input, and
    a patch far outside the training data would otherwise overflow.
    """

    def __init__(self, n_tokens, in_dim, d_model=64, rank=None, n_op_heads=4, history=3, rollout=5):
        super().__init__()
        if int(history) < 1 or int(rollout) < 1 or int(n_op_heads) < 1:
            raise ValueError(
                'history, rollout and n_op_heads must be at least 1, got %r, %r and %r' % (history, rollout, n_op_heads)
            )
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.heads = largest_divisor(d_model, n_op_heads)
        self.rank = default_rank(d_model, self.heads) if rank is None else int(rank)
        if self.rank < self.heads or self.rank % self.heads != 0:
            raise ValueError('rank must be a multiple of the %d heads of the operator, got %r' % (self.heads, rank))
        self.history = int(history)
        self.steps = min(int(rollout), n_tokens - 1)
        self.mix_scale = 4.0 / (self.rank * math.sqrt(d_model))
        self.tokenizer = nn.Sequential(nn.Linear(in_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        out = d_model * self.rank // self.heads
        self.read = nn.Sequential(nn.Linear(self.history * d_model, d_model), nn.SiLU(), nn.Linear(d_model, out))
        self.write = nn.Sequential(nn.Linear(self.history * d_model, d_model), nn.SiLU(), nn.Linear(d_model, out))
        self.no_action = nn.Parameter(torch.randn(d_model))
        self.mix = nn.Linear(d_model, self.rank * self.rank)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)

    def eval_mask_set(self):
        """Every patch but the first is predicted from patches before it."""
        return (torch.zeros(1, 1, dtype=torch.long), torch.arange(1, self.n_tokens).unsqueeze(0))

    def mixer(self):
        """The matrix ``D`` that mixes the features of the heads, (rank, rank)."""
        return self.mix_scale * self.mix(F.silu(self.no_action)).view(self.rank, self.rank)

    def step(self, hist):
        """One application of the operator. ``hist`` (..., history *
        d_model) holds the last states, newest first; returns the next
        state (..., d_model)."""
        lead, h, d = hist.shape[:-1], self.heads, self.d_model
        z = hist[..., :d]
        v = self.read(hist).view(*lead, h, self.rank // h, d // h)
        u = self.write(hist).view(*lead, h, d // h, self.rank // h)
        feats = (v @ z.reshape(*lead, h, d // h, 1)).reshape(*lead, self.rank)
        mixed = feats @ self.mixer().T
        out = z + (u @ mixed.view(*lead, h, self.rank // h, 1)).reshape(*lead, d)
        # an input far outside the training data can overflow in the products; such a state is kept finite
        return torch.nan_to_num(out, nan=_STATE_LIMIT, posinf=_STATE_LIMIT, neginf=-_STATE_LIMIT).clamp(
            -_STATE_LIMIT, _STATE_LIMIT
        )

    def rollouts(self, z):
        """Patch embeddings ``z`` (B, T, D) -> for ``k = 1 .. steps`` the
        pair of the states that the rollouts predict after ``k`` steps and
        the embeddings of the patches they are predictions of, each
        (B, T - k, D): entry ``s`` of the pair ``k`` belongs to the rollout
        that started at patch ``s`` and is a prediction of patch
        ``s + k``."""
        n_tokens = z.size(1)
        states = [z[:, : n_tokens - 1]] * self.history
        pairs = []
        for k in range(1, self.steps + 1):
            n = n_tokens - k
            states = [s[:, :n] for s in states]
            pred = self.step(torch.cat(states, dim=-1))
            pairs.append((pred, z[:, k:]))
            states = [pred] + states[:-1]
        return pairs

    def forward(self, x):
        """The patch embeddings (B, T, D) and :meth:`rollouts` of them."""
        z = self.tokenizer(x)
        return z, self.rollouts(z)

    @torch.no_grad()
    def token_embeddings(self, x):
        return self.tokenizer(x)

    @torch.no_grad()
    def multi_mask_errors(self, x, ctx_idx, tgt_idx):
        """The ``pred`` score of the patches in ``tgt_idx`` (>= 1),
        (B, K, m), and the patch embeddings. ``ctx_idx`` is not used."""
        z, pairs = self.forward(x)
        total = z.new_zeros(z.size(0), self.n_tokens - 1)
        count = z.new_zeros(self.n_tokens - 1)
        for k, (pred, target) in enumerate(pairs, start=1):
            total[:, k - 1 :] += (pred - target).pow(2).mean(-1)
            count[k - 1 :] += 1
        return (total / count)[:, tgt_idx.to(x.device) - 1], z


# ----------------------------------------------------------------------
# Ananke-WM: states on a product of hyperboloids
# ----------------------------------------------------------------------
# constants of the lift and of the step (arXiv:2612.43483, Eq. 4 to 10)
_C_MAX = 6.0
_LIFT_EPS = 1e-4
_BETA_MIN = 0.05
_BETA_START = 0.5
_BOOST_MAX = 0.9
_CLIP = 20.0
_LOG_SMALL = 1e-5
# below this squared argument the functions of the step are their Taylor series of fourth order (ours: the
# paper names the series, not where it takes over)
_SERIES_BELOW = 1e-2


def _even(x2, exact, c0, c1, c2, below=_SERIES_BELOW):
    """An even function of ``x``, evaluated from ``x2 = x^2``: ``exact(x)``
    away from zero and ``c0 + c1 x^2 + c2 x^4`` near it. Its gradient is
    finite at zero, where that of ``sqrt`` is not."""
    small = x2 < below
    x = torch.where(small, torch.ones_like(x2), x2).sqrt()
    return torch.where(small, c0 + x2 * (c1 + c2 * x2), exact(x))


def bounded(x, limit):
    """``b_a(x) = a tanh(|x| / a) x / |x|`` on the last dimension: the
    vector is shortened to a length below ``limit``, its direction kept."""
    u2 = x.pow(2).sum(-1, keepdim=True) / limit**2
    return x * _even(u2, lambda u: torch.tanh(u) / u, 1.0, -1.0 / 3.0, 2.0 / 15.0)


def tangent_coordinates(X):
    """Spatial coordinates ``X`` (..., K, 3) of points on the unit
    hyperboloid -> their logarithm at the origin, times ``sqrt(3)``
    (Eq. 12), as one vector (..., 3 K)."""
    r2 = X.pow(2).sum(-1, keepdim=True)
    psi = _even(r2, lambda r: torch.asinh(r) / r, 1.0, -1.0 / 6.0, 3.0 / 40.0, below=_LOG_SMALL)
    return (math.sqrt(3.0) * psi * X).flatten(-2)


def lorentz_step(X, raw):
    """One step of the directions (Eq. 7 to 10). ``X`` (..., K, 3) are the
    spatial coordinates of points on the unit hyperboloid, ``raw``
    (..., K, 6) the boost and the rotation of every block before they are
    bounded. The point is turned (Rodrigues' formula), then boosted, and
    its coordinates are clipped to ``[-20, 20]``."""
    phi = bounded(raw[..., :3], _BOOST_MAX)
    theta = bounded(raw[..., 3:], math.pi)
    p2 = phi.pow(2).sum(-1, keepdim=True)
    t2 = theta.pow(2).sum(-1, keepdim=True)
    u0 = torch.sqrt(1.0 + X.pow(2).sum(-1, keepdim=True))
    cos = _even(t2, torch.cos, 1.0, -0.5, 1.0 / 24.0)
    sinc = _even(t2, lambda t: torch.sin(t) / t, 1.0, -1.0 / 6.0, 1.0 / 120.0)
    cosc = _even(t2, lambda t: (1.0 - torch.cos(t)) / t**2, 0.5, -1.0 / 24.0, 1.0 / 720.0)
    turned = cos * X + sinc * torch.cross(theta, X, dim=-1) + cosc * (theta * X).sum(-1, keepdim=True) * theta
    sinhc = _even(p2, lambda p: torch.sinh(p) / p, 1.0, 1.0 / 6.0, 1.0 / 120.0)
    coshc = _even(p2, lambda p: (torch.cosh(p) - 1.0) / p**2, 0.5, 1.0 / 24.0, 1.0 / 720.0)
    moved = turned + (u0 * sinhc + coshc * (phi * turned).sum(-1, keepdim=True)) * phi
    return moved.clamp(-_CLIP, _CLIP)


def chordal(X, V):
    """Squared chordal dissimilarity of points on the unit hyperboloid
    (Eq. 17), from their spatial coordinates (..., K, 3): ``-2 <u, v> - 2``
    in the form that does not subtract two nearly equal time coordinates.
    (..., K)."""
    u0 = torch.sqrt(1.0 + X.pow(2).sum(-1))
    v0 = torch.sqrt(1.0 + V.pow(2).sum(-1))
    diff = X - V
    return (diff.pow(2).sum(-1) - ((diff * (X + V)).sum(-1) / (u0 + v0)).pow(2)).clamp_min(0.0)


class LorentzCore(NextLatentCore):
    """Network of the ``'ananke'`` version, after Ananke-WM ("Ananke-
    WorldModel via Contractive 4D Lorentz Dynamics", arXiv:2612.43483),
    without the action input.

    The per-patch encoder gives ``d_model`` numbers, cut into
    ``K = d_model / 4`` blocks of four. A block becomes a point on the
    unit hyperboloid ``H^3`` (three spatial coordinates ``X``; the time
    coordinate is ``sqrt(1 + |X|^2)``) and a log radius (Eq. 4 to 6). The
    state of a patch is the ``K`` points and ``K`` log radii.

    A causal Transformer reads the points of the patches so far through
    their logarithm at the origin, times ``sqrt(3)``, and gives for every
    block a rotation and a boost, each a vector of three numbers that is
    bounded in length (by pi and by 0.9). The next point is the present
    one turned and then boosted, in closed form; the next log radius is
    the present one times ``exp(-beta)`` with a learned rate ``beta`` per
    block, at least 0.05. The layer that gives the rotations and boosts
    starts at zero, so the untrained predictor leaves every point where it
    is.

    The loss of a predicted state against the state of the patch it
    predicts is the squared chordal dissimilarity of the points, averaged
    over the blocks, plus ``radial_weight`` times the mean squared
    difference of the log radii (Eq. 18). That loss of the one-step
    prediction is the ``pred`` score of a patch. The embedding of a patch
    is the vector that the Transformer reads, followed by the log radii:
    ``d_model`` numbers.

    Ours: the encoder (the paper lifts the features of a frozen image
    encoder; here the per-patch encoder of ``'lewm'`` is the paper's
    learned two-layer embedding and reads the patch itself), and the
    Transformer reads the whole window so far (three steps in the paper).
    """

    def __init__(self, n_tokens, in_dim, radial_weight=0.25, rollout=4, **kwargs):
        super().__init__(n_tokens, in_dim, style='lewm', **kwargs)
        if self.d_model % 4 != 0:
            raise ValueError("d_model must be a multiple of 4 for the 'ananke' version, got %d" % self.d_model)
        if int(rollout) < 1:
            raise ValueError('rollout must be at least 1, got %r' % (rollout,))
        self.n_blocks = self.d_model // 4
        self.radial_weight = float(radial_weight)
        self.steps = min(int(rollout), n_tokens - 1)
        self.inp = nn.Linear(3 * self.n_blocks, self.d_model)
        self.head = nn.Linear(self.d_model, 6 * self.n_blocks)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # the rates of the log radii, before the softplus: of the encoder and of the predictor
        self.beta = nn.Parameter(torch.full((2, self.n_blocks), _BETA_START))

    def rates(self):
        """The decay rates of the log radii, (2, K): encoder, predictor."""
        return F.softplus(self.beta) + _BETA_MIN

    def encode(self, x):
        """Patches (B, T, in_dim) -> the spatial coordinates of their
        points (B, T, K, 3), their log radii (B, T, K) and the vector that
        the Transformer reads (B, T, 3 K)."""
        v = self.tokenizer(x).view(x.size(0), x.size(1), self.n_blocks, 4)
        r0 = torch.sqrt(F.softplus(v[..., 0]).pow(2) + _LIFT_EPS)
        X = _C_MAX * torch.tanh(v[..., 1:] / _C_MAX) / r0.unsqueeze(-1)
        return X, torch.exp(-self.rates()[0]) * torch.log(r0), tangent_coordinates(X)

    def updates(self, y):
        """The window as the Transformer reads it (B, T, 3 K) -> the
        boosts and rotations before they are bounded, (B, T, K, 6)."""
        return self.head(self._causal(self.inp(y))).view(y.size(0), y.size(1), self.n_blocks, 6)

    def one_step(self, X, z, y):
        """The states of the patches ``1 .. T-1``, each predicted from the
        patches before it: points (B, T-1, K, 3), log radii (B, T-1, K)."""
        return lorentz_step(X[:, :-1], self.updates(y)[:, :-1]), torch.exp(-self.rates()[1]) * z[:, :-1]

    def state_loss(self, X_pred, z_pred, X, z):
        """The loss of predicted states against observed ones (Eq. 18),
        one value per state."""
        return chordal(X_pred, X).mean(-1) + self.radial_weight * (z_pred - z).pow(2).mean(-1)

    def rollout_loss(self, X, z, y):
        """The last ``steps`` patches of a window, predicted one after the
        other from the patches before them: each predicted state takes the
        place of the observed one in what the Transformer reads. The mean
        of the losses of the steps."""
        first = self.n_tokens - self.steps - 1  # the last patch that is observed
        X_cur, z_cur, seen = X[:, first], z[:, first], y
        decay = torch.exp(-self.rates()[1])
        total = X.new_zeros(())
        for h in range(self.steps):
            i = first + h
            # the causal mask keeps the patches after i out of the update at i
            X_cur = lorentz_step(X_cur, self.updates(seen)[:, i])
            z_cur = decay * z_cur
            total = total + self.state_loss(X_cur, z_cur, X[:, i + 1], z[:, i + 1]).mean()
            if h + 1 < self.steps:
                seen = torch.cat([seen[:, : i + 1], tangent_coordinates(X_cur).unsqueeze(1), seen[:, i + 2 :]], dim=1)
        return total / self.steps

    @torch.no_grad()
    def token_embeddings(self, x):
        _, z, y = self.encode(x)
        return torch.cat([y, z], dim=-1)

    @torch.no_grad()
    def multi_mask_errors(self, x, ctx_idx, tgt_idx):
        """The ``pred`` score of the patches in ``tgt_idx`` (>= 1),
        (B, K, m), and the patch embeddings. ``ctx_idx`` is not used."""
        X, z, y = self.encode(x)
        X_pred, z_pred = self.one_step(X, z, y)
        err = self.state_loss(X_pred, z_pred, X[:, 1:], z[:, 1:])  # (B, T-1)
        return err[:, tgt_idx.to(x.device) - 1], torch.cat([y, z], dim=-1)
