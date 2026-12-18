"""Network of the JEPA version added to :class:`jepa_od.TSJEPAOD` after
``'intact-4od-jepa'``: ``'adajepa'``, a latent world model that adapts
while it is used.

As in the other ``_variant_nets`` modules, the network offers the scoring
interface of the detector: ``token_embeddings(x)`` and
``multi_mask_errors(x, ctx_idx, tgt_idx)``. Unlike the others it changes
some of its weights during a scoring pass; ``begin_pass`` and ``end_pass``
frame such a pass. It is written from the paper named in the docstring;
two things the paper leaves open were read from its released code.
"""
# License: BSD 2 clause

import torch
import torch.nn.functional as F

from ._variant_nets import NextLatentCore

_BETA1, _BETA2, _EPS = 0.9, 0.999, 1e-8  # the defaults of Adam


class AdaJEPACore(NextLatentCore):
    """Network of the ``'adajepa'`` version: that of ``'lewm'``, with the
    test-time adaptation of AdaJEPA (Wang, Bounou, LeCun and Ren,
    arXiv:2606.32026) while a series is scored.

    A scoring pass goes through the windows of a series in the order of
    time. Every window is scored with the weights of the moment. After
    every ``stride`` windows, when the series has brought one more patch,
    the newest window gives one update: the squared error between the
    predicted and the observed embeddings of its last ``buffer`` patches,
    without gradient to the observed ones, and ``adapt_steps`` steps of a
    newly made Adam on the end of the predictor (its last Transformer
    layer, the normalisation and the linear layer after it; rate
    ``adapt_lr``) and on the per-patch encoder (rate ``adapt_encoder_lr``).
    Everything else stays as fitted. ``end_pass`` puts the fitted weights
    back, so every series starts from them.

    Outside a pass, and with ``adapt_steps=0``, the network scores like
    ``'lewm'`` does.
    """

    def __init__(
        self, n_tokens, in_dim, adapt_lr=5e-4, adapt_encoder_lr=1e-5, adapt_steps=1, buffer=5, adapt_every=1, **kwargs
    ):
        if adapt_lr < 0 or adapt_encoder_lr < 0:
            raise ValueError('adapt_lr and adapt_encoder_lr must not be negative')
        if int(adapt_steps) < 0 or int(buffer) < 1 or int(adapt_every) < 1:
            raise ValueError('adapt_steps must be at least 0, buffer and adapt_every at least 1')
        super().__init__(n_tokens, in_dim, style='lewm', **kwargs)
        self.adapt_lr = float(adapt_lr)
        self.adapt_encoder_lr = float(adapt_encoder_lr)
        self.adapt_steps = int(adapt_steps)
        self.buffer = int(buffer)
        self.adapt_every = int(adapt_every)
        self._fitted = None  # the weights to go back to, during a pass
        self._stride = 1
        self._seen = 0

    def adapted_parameters(self):
        """The weights that change during a pass: those at the end of the
        predictor and those of the per-patch encoder."""
        last = self.backbone.layers.layers[-1]
        predictor = [*last.parameters(), *self.backbone.norm.parameters(), *self.head.parameters()]
        return predictor, list(self.tokenizer.parameters())

    def begin_pass(self, windows_per_patch=1):
        """Start a scoring pass over the windows of one series, in the
        order of time. ``windows_per_patch`` windows bring one new patch."""
        self.end_pass()
        self._stride = max(1, int(windows_per_patch)) * self.adapt_every
        self._seen = 0
        if self.adapt_steps > 0:
            self._fitted = [(p, p.detach().clone()) for group in self.adapted_parameters() for p in group]

    @torch.no_grad()
    def end_pass(self):
        """End a pass: the weights are those of the fit again."""
        if self._fitted is not None:
            for p, fitted in self._fitted:
                p.copy_(fitted)
        self._fitted = None

    def adapt(self, x):
        """The update of the paper on the newest window ``x`` (1, T,
        in_dim). Returns the loss before the last step."""
        predictor, encoder = self.adapted_parameters()
        params = predictor + encoder
        rates = [self.adapt_lr] * len(predictor) + [self.adapt_encoder_lr] * len(encoder)
        first = [torch.zeros_like(p) for p in params]
        second = [torch.zeros_like(p) for p in params]
        loss = x.new_zeros(())
        with torch.enable_grad():
            for step in range(1, self.adapt_steps + 1):
                pred, target, _, _ = self.forward(x)
                k = min(self.buffer, pred.size(1))  # the most recent transitions
                loss = F.mse_loss(pred[:, -k:], target[:, -k:].detach())
                grads = torch.autograd.grad(loss, params, allow_unused=True)
                with torch.no_grad():
                    for p, g, m, v, rate in zip(params, grads, first, second, rates):
                        if g is None or rate == 0:
                            continue
                        m.mul_(_BETA1).add_(g, alpha=1 - _BETA1)
                        v.mul_(_BETA2).addcmul_(g, g, value=1 - _BETA2)
                        p.sub_(rate * (m / (1 - _BETA1**step)) / ((v / (1 - _BETA2**step)).sqrt() + _EPS))
        return float(loss.detach())

    @torch.no_grad()
    def multi_mask_errors(self, x, ctx_idx, tgt_idx):
        """Next-latent error of the patches in ``tgt_idx`` (>= 1), (B, K, m),
        and the token embeddings, for windows ``x`` that follow those of
        the last call. During a pass the weights change as described in the
        class. ``ctx_idx`` is not used."""
        if self._fitted is None:
            return super().multi_mask_errors(x, ctx_idx, tgt_idx)
        errors, embeddings, at = [], [], 0
        while at < len(x):
            n = min(len(x) - at, self._stride - self._seen % self._stride)  # the windows until an update is due
            err, h = super().multi_mask_errors(x[at : at + n], ctx_idx, tgt_idx)
            errors.append(err)
            embeddings.append(h)
            at += n
            self._seen += n
            if self._seen % self._stride == 0:
                self.adapt(x[at - 1 : at])
        return torch.cat(errors), torch.cat(embeddings)
