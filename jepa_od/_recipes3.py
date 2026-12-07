# -*- coding: utf-8 -*-
"""Training recipes of the seven JEPA versions added to
:class:`jepa_od.TSJEPAOD` in version 0.7.0, all from papers of November
2026.

The rules are those of ``_recipes.py``: a recipe takes its network, loss
and target from the paper; masking, sizes, optimiser, budget and anomaly
scores stay the detector's own; ``params`` holds the published constants,
and a value the paper does not give is fixed here and marked "ours".
"""
# License: BSD 2 clause

import torch
import torch.nn.functional as F

from ._nets import _gather_tokens
from ._recipes import Recipe, _NextLatent, _token_dim
from ._recipes2 import _sizes, _CAUSAL
from ._regs import (variance_loss, covariance_loss, log_cosh,
                    sliced_variance_floor, slowness, squared_variance_hinge,
                    correlation_loss, sadl_supply)
from ._sigreg import sigreg_loss
from ._variant_nets3 import (LiNDCore, GatedResidualCore, SADLCore, HITSCore,
                             ReJEPACore, MADJEPACore, pseudo_anomalies)


def _sigreg_per_position(det, z, gen):
    """SIGReg over the batch at every patch position, as for ``'lewm'``."""
    return sigreg_loss(z.transpose(0, 1), num_slices=det.sigreg_slices,
                       generator=gen)


# ----------------------------------------------------------------------
class LogCosh(_NextLatent):
    """ReJEPA (Lin et al., arXiv:2611.31910): the squared error of the
    latent prediction is replaced by the element-wise ``log cosh``, which
    is quadratic for small residuals and linear for large ones and has no
    threshold to set. The paper applies it to LeWorldModel, temporal
    straightening and V-JEPA 2.1 and changes nothing else; this version
    is ``'lewm'`` with that loss. At inference the paper keeps the squared
    distance, and so does the score here."""
    style = 'lewm'
    params = dict(sigreg_weight=0.1)

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        pred, target, reg, _ = model(xb)
        l_pred = log_cosh(pred - target).mean()
        return (l_pred + hp['sigreg_weight']
                * _sigreg_per_position(det, reg[0], gen)), l_pred


class LiNDJEPA(_NextLatent):
    """LiND-JEPA (Shen et al., arXiv:2611.40543) without its action input:
    a quarter of the embedding follows a learned linear map and is
    regularised by a squared variance hinge (weight 0.10) and a
    correlation penalty (0.01); the rest gets an additive update from the
    causal Transformer and SIGReg (0.09). The variance is pooled over
    patch positions and batch, the correlation and SIGReg are taken per
    patch position, as in the paper. No EMA, no stop-gradient, no masks.
    The Transformer sees the whole window so far, as that of ``'lewm'``
    here (three steps in the paper)."""
    params = dict(lin_share=0.25, var_weight=0.10, corr_weight=0.01,
                  sigreg_weight=0.09)

    def build(self, det, n_tokens, n_channels, size, hp):
        return LiNDCore(n_tokens, _token_dim(det, n_channels),
                        lin_share=hp['lin_share'], **_sizes(size, *_CAUSAL))

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        pred, target, reg, _ = model(xb)
        l_pred = F.mse_loss(pred, target)
        z_lin, z_nl = model.split(reg[0])
        lin_reg = (hp['var_weight'] * squared_variance_hinge(
            z_lin.reshape(-1, z_lin.size(-1)))
            + hp['corr_weight'] * correlation_loss(z_lin.transpose(0, 1)))
        return (l_pred + lin_reg + hp['sigreg_weight']
                * _sigreg_per_position(det, z_nl, gen)), l_pred


class SlowSVReg(_NextLatent):
    """Slow SVReg (Ren et al., arXiv:2611.35007): next-embedding
    prediction without stop-gradient, a floor of 1 on the standard
    deviation of the embeddings along random directions (SVReg), a
    variance-normalised slowness term on the last eighth of the embedding
    (weight 1), and the gated residual predictor (gate 0.1). The paper
    sets the weight of SVReg per task, between 1 and 100; 10 is the value
    of its sensitivity figure and ours as a default. The floor is taken
    over all patch embeddings of a batch and along ``sigreg_slices``
    directions (the paper gives neither)."""
    params = dict(reg_weight=10.0, slow_weight=1.0, slow_share=0.125,
                  gate_init=0.1)

    def build(self, det, n_tokens, n_channels, size, hp):
        return GatedResidualCore(n_tokens, _token_dim(det, n_channels),
                                 gate_init=hp['gate_init'],
                                 **_sizes(size, *_CAUSAL))

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        pred, target, reg, _ = model(xb)
        z = reg[0]
        l_pred = F.mse_loss(pred, target)
        loss = l_pred + hp['reg_weight'] * sliced_variance_floor(
            z.reshape(-1, z.size(-1)), num_slices=det.sigreg_slices,
            generator=gen)
        n_slow = int(round(z.size(-1) * hp['slow_share']))
        if n_slow > 0 and hp['slow_weight'] > 0:
            loss = loss + hp['slow_weight'] * slowness(z[..., -n_slow:])
        return loss, l_pred


class SADL(_NextLatent):
    """SADL (arXiv:2611.21596) on a LeWorldModel-style network:
    next-embedding prediction on the projector output ``z``, SIGReg on
    ``z`` as the Demand Regularizer (weight 0.03) and the paper's Supply
    Regularizer on the encoder output ``h`` (weight 0.01, ``alpha`` 0.5,
    ``gamma`` 9, ``rho`` 0.001). The supply term is computed over all
    patch embeddings of a batch, flattened in batch-time order as in the
    paper. No EMA, no stop-gradient on the prediction target, no masks."""
    params = dict(sigreg_weight=0.03, supply_weight=0.01, alpha=0.5,
                  gamma=9.0, rho=1e-3, eps=1e-6)

    def build(self, det, n_tokens, n_channels, size, hp):
        return SADLCore(n_tokens, _token_dim(det, n_channels),
                        **_sizes(size, *_CAUSAL))

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        pred, target, reg, _ = model(xb)
        z, h = reg
        l_pred = F.mse_loss(pred, target)
        demand = _sigreg_per_position(det, z, gen)
        # the regulariser on an all-zero endpoint of the same shape; it
        # does not depend on the directions, so one direction is enough
        zero = sigreg_loss(z.new_zeros(z.size(1), z.size(0), 1),
                           num_slices=1,
                           generator=torch.Generator().manual_seed(0))
        supply = sadl_supply(
            h.reshape(-1, h.size(-1)), z.reshape(-1, z.size(-1)),
            (demand.detach() / zero.clamp_min(hp['eps'])).item(),
            alpha=hp['alpha'], gamma=hp['gamma'], rho=hp['rho'],
            eps=hp['eps'])
        return (l_pred + hp['sigreg_weight'] * demand
                + hp['supply_weight'] * supply), l_pred


# ----------------------------------------------------------------------
class HITSJEPA(Recipe):
    """JEPA-HITS (arXiv:2611.02489), a JEPA for industrial sensor series:
    an EMA target from momentum 0.99, a Huber loss between
    layer-normalised predictions and targets, a variance and covariance
    term against collapse, and a spectral term, the L1 distance between
    ``log(1 + |rFFT|)`` of the predicted and the target embeddings.

    The paper leaves open what is fixed here (ours): the Huber threshold
    (1), the schedule of the momentum (linear to 1), the weight of the
    spectral term (0.1; the paper sets 0.01 to 1.0 per domain), the axis
    of the Fourier transform (along the hidden patches of a window, in
    their order of time) and the form of the anti-collapse term (VICReg's
    variance and covariance terms on the online embeddings of the visible
    patches, at weight 1). The paper feeds every channel on its own
    through one encoder; the patches here hold all channels."""
    ema_momentum, ema_schedule = 0.99, 'linear'
    params = dict(spec_weight=0.1, ac_weight=1.0, huber_delta=1.0)

    def build(self, det, n_tokens, n_channels, size, hp):
        return HITSCore(n_tokens, _token_dim(det, n_channels), **size)

    @staticmethod
    def _spectrum(z):
        return torch.log1p(torch.fft.rfft(z, dim=1).abs())

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        pred, h_tgt, _, h_ctx = model.forward_context(xb, ctx, tgt)
        h_tgt = h_tgt.detach()
        l_pred = F.huber_loss(pred, h_tgt, delta=hp['huber_delta'])
        l_spec = (self._spectrum(pred) - self._spectrum(h_tgt)).abs().mean()
        flat = h_ctx.reshape(-1, h_ctx.size(-1))
        l_ac = variance_loss(flat) + covariance_loss(flat)
        return (l_pred + hp['ac_weight'] * l_ac
                + hp['spec_weight'] * l_spec), l_pred


class ReJEPA(Recipe):
    """Re-JEPA (arXiv:2611.27299), a JEPA for surface EMG that couples
    latent prediction with signal reconstruction: Smooth-L1 between the
    predictions and the layer-normalised EMA targets at several encoder
    depths; a context term on the visible patches weighted by
    ``0.5 / sqrt(distance to the nearest hidden patch)``; variance and
    covariance terms on the predictions at weights 0.001 and 0.0001; and
    the reconstruction of the Fourier log-amplitudes (Smooth-L1) and
    unit-circle phases (cosine loss weighted by the relative amplitude,
    capped at 4) of the hidden patches, each at weight 1. The auxiliary
    terms are ramped up linearly over the first 2.5 % of training (ten of
    400 epochs in the paper). EMA momentum 0.996 to 1, linear."""
    ema_momentum, ema_schedule = 0.996, 'linear'
    params = dict(context_weight=0.5, var_weight=1e-3, cov_weight=1e-4,
                  amp_weight=1.0, phase_weight=1.0, phase_cap=4.0,
                  warmup=0.025, max_levels=4)

    def build(self, det, n_tokens, n_channels, size, hp):
        return ReJEPACore(n_tokens, _token_dim(det, n_channels),
                          patch_len=det.patch_len, n_channels=n_channels,
                          max_levels=hp['max_levels'], **size)

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        preds, targets = model(xb, ctx, tgt)
        c = ctx.size(1)
        ramp = 1.0 if hp['warmup'] <= 0 else min(1.0,
                                                 state['frac'] / hp['warmup'])
        dist = (ctx.unsqueeze(2) - tgt.unsqueeze(1)).abs().min(dim=2).values
        w = (1.0 / dist.clamp_min(1).to(xb.dtype).sqrt()).unsqueeze(-1)
        l_lat = l_ctx = l_var = l_cov = 0.0
        for pred, h_all in zip(preds, targets):
            hidden = pred[:, c:]
            l_lat = l_lat + F.smooth_l1_loss(hidden,
                                             _gather_tokens(h_all, tgt))
            l_ctx = l_ctx + (w * F.smooth_l1_loss(
                pred[:, :c], _gather_tokens(h_all, ctx),
                reduction='none')).mean()
            flat = hidden.reshape(-1, hidden.size(-1))
            l_var = l_var + variance_loss(flat)
            l_cov = l_cov + covariance_loss(flat)
        n = len(preds)
        l_lat = l_lat / n
        aux = (hp['context_weight'] * l_ctx + hp['var_weight'] * l_var
               + hp['cov_weight'] * l_cov) / n
        l_amp, l_phase = model.reconstruction_losses(
            xb, preds, tgt, c, phase_cap=hp['phase_cap'])
        return (l_lat + hp['amp_weight'] * l_amp
                + hp['phase_weight'] * l_phase + ramp * aux), l_lat


class MADJEPA(Recipe):
    """MADJEPA (arXiv:2611.25194), a three-stage JEPA for anomaly
    detection, here on windows of a series instead of medical images.

    Stage 1 is I-JEPA with a Smooth-L1 loss and an EMA target (momentum
    0.996 to 1). Stage 2 trains a student of half the depth to reproduce
    the frozen target encoder on unmasked windows (squared error). Stage 3
    trains a small classifier on the mean-pooled frozen target embeddings
    to tell training windows from pseudo-abnormal ones. The score is the
    paper's weighted sum of the three parts, at 0.45 / 0.45 / 0.10 (the
    paper sets the weights per dataset; these are its values for two of
    six).

    Ours: the split of the epochs between the stages (0.4 / 0.5 / 0.1 of
    ``epochs``, each at least one; the paper trains stage 2 longer than
    stage 1 and gives no length for stage 3), the standardisation of the
    three parts by their statistics on the training windows, and the
    pseudo-abnormal windows, which the paper makes with a generative image
    model (see :func:`jepa_od._variant_nets3.pseudo_anomalies`). The paper
    starts from pretrained DINOv3 and I-JEPA weights; here every part is
    trained from scratch on the series."""
    ema_momentum, ema_schedule = 0.996, 'linear'
    params = dict(stage_shares=(0.4, 0.5, 0.1), weights=(0.45, 0.45, 0.10),
                  max_segments=3, shift=(0.5, 2.0))

    def build(self, det, n_tokens, n_channels, size, hp):
        return MADJEPACore(n_tokens, _token_dim(det, n_channels),
                           weights=hp['weights'], **size)

    @staticmethod
    def stage_epochs(det, hp):
        """Epochs of the three stages."""
        if det.epochs <= 0:
            return 0, 0, 0
        s1, _, s3 = hp['stage_shares']
        e1 = max(1, int(round(det.epochs * s1)))
        e3 = max(1, int(round(det.epochs * s3)))
        return e1, max(1, det.epochs - e1 - e3), e3

    def train_epochs(self, det, hp):
        return self.stage_epochs(det, hp)[0]

    def loss(self, det, model, xb, ctx, tgt, gen, state, hp):
        pred, h_tgt, _ = model(xb, ctx, tgt)
        loss = F.smooth_l1_loss(pred, h_tgt.detach())
        return loss, loss

    @staticmethod
    def _run(det, params, n_epochs, make_loader, device, step_loss, name):
        if n_epochs <= 0:
            return
        params = list(params)
        loader = make_loader()
        opt = torch.optim.AdamW(params, lr=det.lr,
                                weight_decay=det.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=n_epochs, eta_min=det.lr * 0.05)
        for epoch in range(n_epochs):
            run = []
            for (xb,) in loader:
                opt.zero_grad()
                loss = step_loss(xb.to(device))
                loss.backward()
                if det.grad_clip:
                    torch.nn.utils.clip_grad_norm_(params, det.grad_clip)
                opt.step()
                run.append(loss.item())
            sched.step()
            if det.verbose:
                print('%s epoch %d/%d, loss=%.4f'
                      % (name, epoch + 1, n_epochs,
                         sum(run) / max(1, len(run))))

    def finish(self, det, model, make_loader, device, gen, hp):
        _, e2, e3 = self.stage_epochs(det, hp)
        model.train()
        self._run(det, model.student.parameters(), e2, make_loader, device,
                  model.distillation_loss, 'Distillation')

        def classify(xb):
            fake = pseudo_anomalies(xb, det.patch_len, gen,
                                    max_segments=hp['max_segments'],
                                    shift=hp['shift'])
            logits = model.classifier_logits(torch.cat([xb, fake]))
            labels = torch.cat([torch.zeros(len(xb)), torch.ones(len(fake))])
            return F.binary_cross_entropy_with_logits(logits,
                                                      labels.to(logits))

        self._run(det, model.classifier.parameters(), e3, make_loader,
                  device, classify, 'Classifier')
        # statistics of the three parts of the score on the training windows
        model.eval()
        ctx, tgt = det._eval_mask_set()
        total, sq, count = torch.zeros(3), torch.zeros(3), 0
        with torch.no_grad():
            for (xb,) in make_loader():
                parts, _ = model.components(xb.to(device), ctx, tgt)
                for i, p in enumerate(parts):
                    total[i] += p.double().sum().item()
                    sq[i] += p.double().pow(2).sum().item()
                count += parts[0].numel()
        mean = total / max(1, count)
        std = (sq / max(1, count) - mean.pow(2)).clamp_min(0.0).sqrt()
        model.set_component_stats(mean, std)


NEW_RECIPES = {
    'logcosh': LogCosh(), 'lindjepa': LiNDJEPA(), 'svreg': SlowSVReg(),
    'sadl': SADL(), 'hitsjepa': HITSJEPA(), 'rejepa': ReJEPA(),
    'madjepa': MADJEPA(),
}
