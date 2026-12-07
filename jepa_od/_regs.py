# -*- coding: utf-8 -*-
"""Anti-collapse regularisers of the JEPA versions that do not use SIGReg.

All functions take embeddings ``z`` of shape ``(N, D)`` or ``(G, N, D)``;
with a leading group dimension (one group per token position) the term
is computed per group and averaged, as :func:`jepa_od._sigreg.sigreg_loss`
does. They are written from the formulas of the papers named in each
docstring, not from released code.
"""
# License: BSD 2 clause

import math

import torch
import torch.nn.functional as F


def _groups(z):
    return z.unsqueeze(0) if z.dim() == 2 else z


def _covariance(z):
    """(G, N, D) -> (G, D, D) unbiased covariance over the N samples."""
    zc = z - z.mean(dim=1, keepdim=True)
    return zc.transpose(1, 2) @ zc / max(1, z.size(1) - 1)


def variance_loss(z, gamma=1.0, eps=1e-4):
    """VICReg variance term: hinge on the per-dimension standard deviation.

    ``mean_j max(0, gamma - sqrt(Var(z_j) + eps))`` (Bardes, Ponce and
    LeCun, 2022).
    """
    z = _groups(z)
    std = torch.sqrt(z.var(dim=1) + eps)
    return F.relu(gamma - std).mean()


def covariance_loss(z, pairwise=False):
    """VICReg covariance term: squared off-diagonal covariances.

    Divided by ``D`` as in VICReg, C-JEPA and CF-JEPA, or by
    ``D * (D - 1)`` when ``pairwise`` is True, as in EB-JEPA.
    """
    z = _groups(z)
    D = z.size(-1)
    cov = _covariance(z)
    off = cov.pow(2).sum(dim=(1, 2)) - cov.diagonal(dim1=1, dim2=2).pow(2).sum(1)
    return (off / (D * max(1, D - 1) if pairwise else D)).mean()


def cw_mmd(z, sigma=1.0, gamma=None):
    """Cramer-Wold MMD between the embeddings and ``N(0, sigma^2 I)``.

    The closed form of KerJEPA (Zimmermann et al., arXiv:2512.19605,
    Theorem 4): the Gaussian-kernel MMD of every 1-D projection, averaged
    over all directions, with the average over directions replaced by its
    large-dimension inverse-multiquadric approximation. No random slices
    are drawn. The bandwidth follows Silverman's rule for the group size
    when ``gamma`` is None. The estimate of the first term leaves out the
    diagonal, so the value is about zero for Gaussian embeddings and can be
    slightly negative.
    """
    z = _groups(z)
    G, N, D = z.shape
    if N < 2:
        return z.sum() * 0.0
    if gamma is None:
        h = (4.0 / (3.0 * N)) ** 0.2 * sigma
        gamma = 1.0 / (2.0 * h * h)
    a = 4.0 * gamma / max(1, 2 * D - 3)
    s = 1.0 + 2.0 * gamma * sigma ** 2
    sq = z.pow(2).sum(-1)                                   # (G, N)
    d2 = (sq.unsqueeze(2) + sq.unsqueeze(1)
          - 2.0 * z @ z.transpose(1, 2)).clamp_min(0.0)     # (G, N, N)
    k = (1.0 + a * d2).rsqrt()
    within = (k.sum(dim=(1, 2)) - k.diagonal(dim1=1, dim2=2).sum(1)) \
        / (N * (N - 1))
    cross = (1.0 + (a / s) * sq).rsqrt().mean(1) / math.sqrt(s)
    const = 1.0 / math.sqrt(1.0 + 4.0 * gamma * sigma ** 2)
    return (within - 2.0 * cross + const).mean()


def rectified_gn_sample(shape, p=1.0, mean_shift=0.0, generator=None):
    """Samples of the rectified generalised Gaussian target of Rectified
    LpJEPA: ``relu(mean_shift + sigma_p * e)`` with ``e`` of unit variance,
    Laplace for ``p = 1`` and Gaussian for ``p = 2`` (drawn on CPU)."""
    if p == 2.0:
        e = torch.randn(shape, generator=generator)
    elif p == 1.0:
        u = torch.rand(shape, generator=generator).clamp(1e-7, 1 - 1e-7) - 0.5
        e = -torch.sign(u) * torch.log1p(-2.0 * u.abs()) / math.sqrt(2.0)
    else:
        raise ValueError("p must be 1.0 or 2.0")
    return F.relu(mean_shift + e)


def rdm_reg(z, p=1.0, mean_shift=0.0, num_slices=128, generator=None):
    """RDMReg of Rectified LpJEPA (Kuang et al., arXiv:2602.01456).

    Sliced two-sample match between the (rectified) embeddings and samples
    of a rectified generalised Gaussian: both are projected on random unit
    directions, each projection is sorted over the samples, and the squared
    differences are averaged.
    """
    z = _groups(z)
    G, N, D = z.shape
    A = torch.randn(D, num_slices, generator=generator)
    A = (A / A.norm(dim=0, keepdim=True).clamp_min(1e-12)).to(z)
    y = rectified_gn_sample((G, N, D), p, mean_shift, generator).to(z)
    zs = (z @ A).sort(dim=1).values
    ys = (y @ A).sort(dim=1).values
    return (zs - ys).pow(2).mean()


def sac_reg(z, eps=1e-4, generator=None):
    """SACReg of lambda-JEPA (Demirel et al., arXiv:2609.35288).

    ``0.5 * (|mu|^2 + tr(S) - logdet(S + eps I) - d) / d``: the divergence
    between the Gaussian fitted to the embeddings and ``N(0, I)``, per
    dimension. ``z`` is ``(N, D)``. With fewer than ``2 D`` samples the
    embeddings are first projected on ``N // 2`` random orthonormal
    directions so that the covariance has full rank.
    """
    N, D = z.shape
    if N < 2:
        return z.sum() * 0.0
    if N < 2 * D:
        k = max(1, N // 2)
        q, _ = torch.linalg.qr(torch.randn(D, k, generator=generator))
        z = z @ q.to(z)
        D = k
    mu = z.mean(0)
    cov = _covariance(z.unsqueeze(0))[0]
    cov = cov + eps * torch.eye(D, device=z.device, dtype=z.dtype)
    logdet = torch.linalg.eigvalsh(cov).clamp_min(1e-12).log().sum()
    return 0.5 * (mu.pow(2).sum() + cov.diagonal().sum() - logdet - D) / D


# ----------------------------------------------------------------------
# terms of the versions added in 0.7.0
# ----------------------------------------------------------------------
def log_cosh(u):
    """Element-wise ``log cosh(u)`` in the overflow-free form of ReJEPA
    (Lin et al., arXiv:2611.31910, Eq. 8):
    ``|u| + softplus(-2 |u|) - log 2``."""
    a = u.abs()
    return a + F.softplus(-2.0 * a) - math.log(2.0)


def sliced_variance_floor(z, num_slices=128, floor=1.0, generator=None):
    """SVReg (Ren et al., arXiv:2611.35007, Eq. 1): a one-sided floor on
    the standard deviation of the embeddings along random unit directions,
    ``E_u max(0, floor - std(z . u))^2``. ``z`` is ``(N, D)``; the
    directions are drawn anew at every call."""
    A = torch.randn(z.size(-1), num_slices, generator=generator)
    A = (A / A.norm(dim=0, keepdim=True).clamp_min(1e-12)).to(
        device=z.device, dtype=z.dtype)
    if z.size(0) < 2:
        return z.sum() * 0.0
    return F.relu(floor - (z @ A).std(dim=0)).pow(2).mean()


def slowness(b, eps=1e-8):
    """Variance-normalised slowness of Slow SVReg (arXiv:2611.35007,
    Eq. 2): ``E_t |b_{t+1} - b_t|^2 / (2 tr Var(b))`` for ``b`` of shape
    ``(B, T, d)``, the variance taken over all ``B * T`` embeddings."""
    if b.size(1) < 2:
        return b.sum() * 0.0
    step = (b[:, 1:] - b[:, :-1]).pow(2).sum(-1).mean()
    var = b.reshape(-1, b.size(-1)).var(dim=0, unbiased=False).sum()
    return step / (2.0 * var.clamp_min(eps))


def squared_variance_hinge(z, gamma=1.0, eps=1e-4):
    """Variance term of LiND-JEPA (Shen et al., arXiv:2611.40543, Eq. 5):
    ``mean_j max(0, gamma - sqrt(Var(z_j) + eps))^2`` for ``z`` of shape
    ``(N, D)``."""
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    return F.relu(gamma - std).pow(2).mean()


def correlation_loss(z, eps=1e-8):
    """Correlation term of LiND-JEPA (arXiv:2611.40543, Eq. 6): the mean
    squared off-diagonal entry of the correlation matrix of the columns,
    per group of ``z`` (``(N, D)`` or ``(G, N, D)``) and averaged."""
    z = _groups(z)
    D = z.size(-1)
    if D < 2:
        return z.sum() * 0.0
    x = z - z.mean(dim=1, keepdim=True)
    x = x / x.std(dim=1, unbiased=False, keepdim=True).clamp_min(eps)
    corr = x.transpose(1, 2) @ x / z.size(1)
    off = corr.pow(2).sum(dim=(1, 2)) \
        - corr.diagonal(dim1=1, dim2=2).pow(2).sum(1)
    return (off / (D * (D - 1))).mean()


def _centred_cov(u):
    """(N, d) -> centred rows and the covariance with divisor N."""
    uc = u - u.mean(dim=0, keepdim=True)
    return uc, uc.T @ uc / u.size(0)


def excitation(u, gamma=9.0, eps=1e-6):
    """Excitation capacity of SADL (arXiv:2611.21596, Eq. 2 and 3):
    ``logdet(I + gamma S / e) / (m log(1 + gamma d / m))`` with ``S`` the
    covariance of the rows of ``u`` (N, d), ``e`` their mean square and
    ``m = min(d, N - 1)``. It is 1 for isotropic rows and near 0 when
    they lie on a line."""
    N, d = u.shape
    _, cov = _centred_cov(u)
    e = (u.pow(2).sum() / (N * d)).clamp_min(eps)
    m = max(1, min(d, N - 1))
    eye = torch.eye(d, device=u.device, dtype=u.dtype)
    logdet = torch.linalg.slogdet(eye + gamma * cov / e)[1]
    return logdet / (m * math.log(1.0 + gamma * d / m))


def transmission(h, z, gamma=9.0, rho=1e-3, eps=1e-6):
    """Transmission capacity of SADL (arXiv:2611.21596, Eq. 4 and 5):
    ``logdet(I + gamma K'K) / (m log(1 + gamma))`` with
    ``K = A_h^{-1/2} S_hz A_z^{-1/2}`` the regularised canonical
    correlations of the rows of ``h`` (N, d_h) and ``z`` (N, d_z). The
    determinant is taken of the similar matrix
    ``I + gamma A_z^{-1} S_zh A_h^{-1} S_hz``, which needs no matrix
    square root."""
    N = h.size(0)
    hc, s_h = _centred_cov(h)
    zc, s_z = _centred_cov(z)
    s_hz = hc.T @ zc / N
    d_h, d_z = h.size(1), z.size(1)

    def ridge(s, d):
        tau = (s.diagonal().sum() / d).clamp_min(eps)
        return s + rho * tau * torch.eye(d, device=s.device, dtype=s.dtype)

    inner = s_hz.T @ torch.linalg.solve(ridge(s_h, d_h), s_hz)
    eye = torch.eye(d_z, device=z.device, dtype=z.dtype)
    logdet = torch.linalg.slogdet(
        eye + gamma * torch.linalg.solve(ridge(s_z, d_z), inner))[1]
    m = max(1, min(d_h, d_z, N - 1))
    return logdet / (m * math.log(1.0 + gamma))


def sadl_supply(h, z, demand_ratio, alpha=0.5, gamma=9.0, rho=1e-3,
                eps=1e-6):
    """Supply Regularizer of SADL (arXiv:2611.21596, Eq. 6 to 9).

    ``h`` (N, d_h) is the encoder output and ``z`` (N, d_z) the endpoint
    after the projector, rows aligned. ``demand_ratio`` is ``D(z) / D(0)``
    for the Demand Regularizer ``D`` of the model (here SIGReg). The
    demand ``q`` is read from the detached endpoint, the supply ``k`` is
    the smaller of the excitation of ``h`` and its transmission to the
    endpoint, and the term ``max(0, log((q + eps) / (k + eps)))^2`` is
    zero whenever the supply meets the demand.
    """
    zs = z.detach()
    with torch.no_grad():
        q_reg = (1.0 - torch.as_tensor(demand_ratio, dtype=zs.dtype,
                                       device=zs.device)).clamp(0.0, 1.0)
        q_exc = excitation(zs, gamma, eps)
        q = torch.exp((1.0 - alpha) * torch.log(q_reg + eps)
                      + alpha * torch.log(q_exc.clamp_min(0.0) + eps))
    k = torch.minimum(excitation(h, gamma, eps),
                      transmission(h, zs, gamma, rho, eps))
    return F.relu(torch.log((q + eps) / (k.clamp_min(0.0) + eps))).pow(2)
