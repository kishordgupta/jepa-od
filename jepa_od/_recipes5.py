"""Training recipes of the four JEPA versions added to
:class:`jepa_od.TSJEPAOD` after version 0.9.0, from papers of December
2026.

The rules are those of ``_recipes.py``: a recipe takes its network, loss
and target from the paper; sizes, masking, optimiser, budget and anomaly
scores stay the detector's own; ``params`` holds the published constants,
and a value the paper does not give is fixed here and marked "Ours".
``'glimpse'`` and ``'decjepa'`` hide patches with the detector's
``mask_mode`` and ``mask_ratio``; ``'strokejepa'`` and ``'tdcare'`` hide
none and ignore both.
"""
# License: BSD 2 clause

import torch
import torch.nn.functional as F

from ._nets import _gather_tokens
from ._recipes import Recipe, _token_dim
from ._recipes2 import _CAUSAL, _sizes
from ._regs import variance_loss
from ._sigreg import sigreg_loss
from ._variant_nets5 import DecJEPACore, GlimpseCore, StrokeJEPACore, TDCareCore


def distant_partners(n_windows, n_tokens, gap, generator=None):
    """For every patch of ``n_windows`` windows, a patch of the same window
    at least ``gap`` positions away, uniform among those there are.

    Returns ``(partner, valid)``, both (n_windows, n_tokens); ``valid`` is
    False for a patch that has no partner."""
    pos = torch.arange(n_tokens)
    allowed = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs() >= gap  # (T, T)
    draw = torch.rand(n_windows, n_tokens, n_tokens, generator=generator)
    partner = draw.masked_fill(~allowed, -1.0).argmax(dim=-1)
    return partner, allowed.any(dim=-1).expand(n_windows, n_tokens)


# ----------------------------------------------------------------------
class GLIMPSE(Recipe):
    """GLIMPSE (arXiv:2612.22218), an encoder of gaze and pupil series
    trained by latent prediction and masked reconstruction together. The
    samples of the hidden patches are replaced by a learned value per
    channel before the tokenizer, and the student encodes the whole masked
    window. Loss: smooth L1 between the predictions and the
    layer-normalised teacher outputs at the hidden patches, plus the
    squared error of the reconstructed samples there, both at weight 1.
    The teacher is an EMA copy of the whole encoder, momentum 0.996 to
    0.9999.

    Left out: the third term of the paper, a cross-entropy at weight 0.01
    that tells recorded from missing samples, since the detector accepts
    no missing values (the paper's "no validity BCE" model).

    Ours: the schedule of the momentum between its two values (linear);
    one mask per window, the detector's (the paper: four, a contiguous
    span or random tokens with equal probability, at a ratio drawn from
    0.3 to 0.6); the tokenizer, one convolution inside each patch, after
    that of ``'tsjepa'`` (the paper's three convolutional stages cross the
    borders of its tokens), and a plain Transformer (the paper passes
    attention maps from one layer to the next through a gate); and the
    decoder, an MLP per patch (upsampling convolutions in the
    paper)."""

    ema_momentum, ema_schedule, ema_end = 0.996, 'linear', 0.9999
    params = dict(signal_weight=1.0)

    def build(self, det, n_tokens, n_channels, size, hp):
        return GlimpseCore(
            n_tokens, _token_dim(det, n_channels), patch_len=det.patch_len, n_channels=n_channels, **size
        )

    def ema_pairs(self, model):
        return [(model.teacher, model.student)]

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        pred, target, signal = model(xb, tgt)
        l_pred = F.smooth_l1_loss(pred, target)
        l_signal = F.mse_loss(signal, _gather_tokens(xb, tgt))
        return l_pred + hp['signal_weight'] * l_signal, l_pred


class DecJEPA(Recipe):
    """DecJEPA (arXiv:2612.18609), I-JEPA for ultrasound images with a
    pixel decoder and a spectral corruption of the context. With
    probability 0.5 the context encoder sees a filtered copy of the
    window: a low-pass with a cutoff uniform in 0.15 to 0.4, or, equally
    often, a copy without some randomly chosen frequency bands. The EMA
    encoder (momentum 0.99925 to 1) sees the clean window. Loss: ``1 -
    cos`` between prediction and target at the hidden patches, plus the
    squared error of the whole clean window reconstructed from the context
    embeddings, at weight 1. ``pred`` is the first term.

    Ours: the filter in one dimension, along the window and channel by
    channel; the unit of the cutoff (cycles per timestamp, so that 0.5 is
    the highest frequency; the paper gives the numbers only); the outer
    radii of the bands, which grow by the paper's factor 1.5 but by no
    more than its 16 bins, and how many bands are removed (at least one
    and at most half of them; the paper gives no number); the schedule of
    the momentum (linear); the learned token for the hidden patches at the
    input of the decoder. The paper's crops, flips and erased rectangles
    are augmentations of images and are left out."""

    ema_momentum, ema_schedule = 0.99925, 'linear'
    params = dict(recon_weight=1.0, p_corrupt=0.5, cutoff=(0.15, 0.4), dec_layers=2)

    def build(self, det, n_tokens, n_channels, size, hp):
        return DecJEPACore(
            n_tokens, _token_dim(det, n_channels), n_channels=n_channels, dec_layers=hp['dec_layers'], **size
        )

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        corrupted = model.corrupt(xb, gen, p=hp['p_corrupt'], cutoff=hp['cutoff'])
        h_ctx = model.encoder(_gather_tokens(model.embed(corrupted), ctx))
        target = _gather_tokens(model.encode_target(model.embed(xb)), tgt)
        l_pred = (1.0 - F.cosine_similarity(model.predict(h_ctx, ctx, tgt), target, dim=-1)).mean()
        l_rec = F.mse_loss(model.decode(h_ctx, ctx), xb)
        return l_pred + hp['recon_weight'] * l_rec, l_pred


class StrokeJEPA(Recipe):
    """Stroke-JEPA (arXiv:2612.18513), trained on sketches stroke by
    stroke; here a patch takes the place of a stroke. A causal encoder
    reads the patches so far and a causal predictor, told where the next
    patch lies, predicts its embedding in an EMA copy of the encoder that
    attends over the whole window (momentum 0.996 to 1). Loss: smooth L1
    to the layer-normalised targets of all patches, plus a floor of 0.5 on
    the standard deviation of every dimension of the online encoder's
    outputs under full attention, at weight 0.1.

    This is the paper's "fine only" model, which it uses on its larger
    data set. The second level of its hierarchy predicts whole parts of a
    sketch, whose borders are the jumps of the pen; a series has none.

    Ours: the place of a patch is its position in the window (the paper:
    the point on the canvas where a stroke begins), so both the embedding
    of the place and the query of the predictor are learned tables over
    positions; a per-patch MLP, that of ``'lewm'``, in place of the
    paper's Transformer over the points of a stroke."""

    ema_momentum, ema_schedule = 0.996, 'linear'
    masked = False
    params = dict(var_weight=0.1, gamma=0.5)

    def build(self, det, n_tokens, n_channels, size, hp):
        return StrokeJEPACore(n_tokens, _token_dim(det, n_channels), **size)

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        pred, target = model(xb)
        l_pred = F.smooth_l1_loss(pred, target)
        full = model.encoder(xb)
        l_var = variance_loss(full.reshape(-1, full.size(-1)), gamma=hp['gamma'])
        return l_pred + hp['var_weight'] * l_var, l_pred


class TDCare(Recipe):
    """LeWorldModel with the two auxiliary tasks of "Mitigating Feature
    Suppression in JEPA through Temporal Discrimination and Difficulty
    Prediction" (arXiv:2612.16728), the paper's model for video, without
    its action input. To the objective of ``'lewm'`` it adds, at weight 8,
    temporal discrimination: a classifier reads the embeddings of two
    patches of a window and says whether they are neighbours or far apart;
    and, at weight 1, CARE: a classifier reads the prediction of a patch
    and says whether its squared error is among the largest 30 % of the
    batch. The labels carry no gradient; both tasks train the encoder.

    Ours: the smallest distance of a far pair, which the paper sets to 8
    frames of a whole video. A window here has ``n_tokens`` patches (10 by
    default), so ``gap`` None is half of them, the largest distance at
    which every patch has a partner, and at least 2; a window of two
    patches has no far pair and no such term. Also ours: the width of the
    two classifiers (``d_model``) and the three layers of the first (the
    paper gives them for the second only). The
    threshold is the quantile of the batch itself (the paper's Eq. 9; its
    code tracks it with a running estimate)."""

    masked = False
    params = dict(sigreg_weight=0.1, temp_weight=8.0, care_weight=1.0, hard_share=0.3, gap=None)

    def build(self, det, n_tokens, n_channels, size, hp):
        return TDCareCore(n_tokens, _token_dim(det, n_channels), **_sizes(size, *_CAUSAL))

    def ema_pairs(self, model):
        return []

    @staticmethod
    def temporal_loss(model, z, gap, gen):
        """Cross-entropy of the pair classifier, the two classes weighted
        equally; 0 when no patch has a partner ``gap`` positions away."""
        B, T, _ = z.shape
        partner, valid = distant_partners(B, T, gap, gen)
        if not valid.any():
            return z.new_zeros(())
        partner, valid = partner.to(z.device), valid.to(z.device)
        near = model.pair_classifier(torch.cat([z[:, :-1], z[:, 1:]], dim=-1)).squeeze(-1)
        # a product with one-hot rows, not a gather: a patch can be the partner of several others, and
        # the gradient of such a gather is summed in no fixed order on a GPU
        other = F.one_hot(partner, T).to(z.dtype) @ z
        far = model.pair_classifier(torch.cat([z, other], dim=-1)).squeeze(-1)[valid]
        l_near = F.binary_cross_entropy_with_logits(near, torch.ones_like(near))
        l_far = F.binary_cross_entropy_with_logits(far, torch.zeros_like(far))
        return 0.5 * (l_near + l_far)

    @staticmethod
    def care_loss(model, pred, target, hard_share):
        """Cross-entropy of the error classifier on the predictions."""
        err = (pred - target).detach().pow(2).mean(-1)
        hard = (err >= torch.quantile(err.reshape(-1), 1.0 - hard_share)).to(pred.dtype)
        return F.binary_cross_entropy_with_logits(model.error_classifier(pred).squeeze(-1), hard)

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        pred, target, reg, _ = model(xb)
        z = reg[0]
        l_pred = F.mse_loss(pred, target)
        loss = l_pred + hp['sigreg_weight'] * sigreg_loss(
            z.transpose(0, 1), num_slices=det.sigreg_slices, generator=gen
        )
        if hp['temp_weight'] > 0:
            gap = max(2, model.n_tokens // 2) if hp['gap'] is None else int(hp['gap'])
            loss = loss + hp['temp_weight'] * self.temporal_loss(model, z, gap, gen)
        if hp['care_weight'] > 0:
            loss = loss + hp['care_weight'] * self.care_loss(model, pred, target, hp['hard_share'])
        return loss, l_pred


LATE_DEC_RECIPES = {
    'glimpse': GLIMPSE(),
    'decjepa': DecJEPA(),
    'strokejepa': StrokeJEPA(),
    'tdcare': TDCare(),
}
