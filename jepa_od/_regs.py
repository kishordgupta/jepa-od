# -*- coding: utf-8 -*-
"""Anti-collapse regularisers of the JEPA versions that do not use SIGReg.

All functions take embeddings ``z`` of shape ``(N, D)`` or ``(G, N, D)``;
with a leading group dimension (one group per token position) the term
is computed per group and averaged, as :func:`jepa_od._sigreg.sigreg_loss`
does. They are written from the formulas of the papers named in each
docstring, not from released code.
"""
# License: BSD 2 clause

import functools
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


# ----------------------------------------------------------------------
# terms of the versions added after version 0.11.0 (copied from commit 75b2d72 of the library, branch
# feature/four-variants-late-dec-2026)
# ----------------------------------------------------------------------
def epps_pulley(proj, n_points=17, t_max=5.0):
    """The statistic of :func:`jepa_od._sigreg.sigreg_loss` for 1-D
    projections that are given, not drawn: ``proj`` is (G, N, M), ``N``
    samples of ``M`` projections in ``G`` groups. Returns the mean over
    groups and projections."""
    t = torch.linspace(-t_max, t_max, n_points, device=proj.device, dtype=proj.dtype)
    window = torch.exp(-0.5 * t**2)
    x_t = proj.unsqueeze(-1) * t  # (G, N, M, T)
    err = ((torch.cos(x_t).mean(1) - window) ** 2 + torch.sin(x_t).mean(1) ** 2) * window
    return (torch.trapezoid(err, t, dim=-1) * proj.size(1)).mean()


def haar_rotations(n, d, generator=None, dtype=torch.float32):
    """``n`` rotations of ``R^d`` drawn uniformly (Haar measure on
    ``SO(d)``), (n, d, d), on CPU: the QR decomposition of a Gaussian
    matrix, with the signs of the diagonal of ``R`` moved into ``Q`` and
    one column flipped where the determinant is -1."""
    q, r = torch.linalg.qr(torch.randn(n, d, d, generator=generator, dtype=dtype))
    diag = torch.diagonal(r, dim1=-2, dim2=-1)
    q = q * torch.where(diag < 0, -1.0, 1.0).to(dtype).unsqueeze(-2)
    flip = torch.where(torch.linalg.det(q) < 0, -1.0, 1.0).to(dtype)
    return torch.cat([q[:, :, :1] * flip.view(n, 1, 1), q[:, :, 1:]], dim=2)


def cross_quartic(bases):
    """Mean cross-basis quartic potential of MIGReg (Yu and Zhao,
    arXiv:2612.32733, Eq. 6) of ``R`` orthonormal bases (R, d, d), the
    vectors of a basis in its columns: the mean over the pairs of bases of
    the sum of the fourth powers of the inner products of their vectors."""
    n = bases.size(0)
    if n < 2:
        return bases.sum() * 0.0
    q = torch.einsum('rij,sik->rsjk', bases, bases).pow(4).sum(dim=(-2, -1))  # (R, R)
    return (q.sum() - q.diagonal().sum()) / (n * (n - 1))


@functools.cache
def rotated_orthogonal_frame(d, n_bases=4, n_draws=256, seed=0, max_iter=200):
    """The frame of the Rotated Orthogonal Frames of MIGReg
    (arXiv:2612.32733, section III-C): ``n_bases`` orthonormal bases of
    ``R^d`` side by side, (d, n_bases * d), in float64, built once.

    The first basis is the identity. Each further one is the draw, among
    ``n_draws`` Haar rotations, with the smallest quartic alignment with
    the bases chosen so far. All but the first are then moved on
    ``SO(d)``, ``B_r = exp(S_r) B_r^(0)`` with ``S_r`` skew-symmetric, by
    L-BFGS with a strong-Wolfe line search on :func:`cross_quartic`. The
    result is cached per argument set; callers must not change it in
    place."""
    gen = torch.Generator().manual_seed(seed)
    bases = [torch.eye(d, dtype=torch.float64)]
    for _ in range(1, n_bases):
        cand = haar_rotations(n_draws, d, gen, torch.float64)
        cost = torch.einsum('rij,nik->nrjk', torch.stack(bases), cand).pow(4).sum(dim=(1, 2, 3))
        bases.append(cand[cost.argmin()])
    start = torch.stack(bases)  # (R, d, d)
    best = start
    if n_bases > 1 and d > 1 and max_iter > 0:
        with torch.enable_grad():
            s = torch.zeros(n_bases - 1, d, d, dtype=torch.float64, requires_grad=True)
            opt = torch.optim.LBFGS([s], max_iter=max_iter, line_search_fn='strong_wolfe')

            def moved():
                return torch.cat([start[:1], torch.linalg.matrix_exp(s - s.transpose(1, 2)) @ start[1:]])

            def closure():
                opt.zero_grad()
                loss = cross_quartic(moved())
                loss.backward()
                return loss

            opt.step(closure)
            final = moved().detach()
        if cross_quartic(final) <= cross_quartic(start):
            best = final
    return torch.cat(list(best), dim=1)


def migreg_loss(z, subspaces, frame, generator=None):
    """MIGReg (arXiv:2612.32733, Eq. 7) on embeddings ``z`` (G, N, D), one
    group per patch position.

    ``subspaces`` (K, d, D) are the blocks of the rows of one orthogonal
    matrix, so the ``K`` subspaces do not overlap and fill the space;
    ``frame`` (d, R * d) is :func:`rotated_orthogonal_frame`. At every
    call each subspace turns the frame by a rotation of its own, drawn
    anew, and the Epps-Pulley statistic is taken along the ``R * D``
    directions that result, over the ``N`` samples of a group."""
    k, d, dim = subspaces.shape
    turned = haar_rotations(k, d, generator).to(z) @ frame.to(z)  # (K, d, R d)
    directions = torch.einsum('kdD,kdm->Dkm', subspaces.to(z), turned).reshape(dim, -1)
    return epps_pulley(_groups(z) @ directions)


def anisotropic_loss(y, y_next, eps=1e-8):
    """Prediction loss of AP-JEPA (Wang and Gao, arXiv:2612.24874, Eq. 7)
    for pairs of consecutive embeddings ``y``, ``y_next`` (N, D): a
    diagonal predictor whose coefficients are the regression coefficients
    of the batch, ``r_j = E[y_j y'_j] / E[y_j^2]``, leaves
    ``sum_j (E[y'_j^2] - E[y_j y'_j]^2 / E[y_j^2])``. Returns that loss and
    ``r`` (D,). The gradient passes through the coefficients."""
    cross = (y * y_next).mean(0)
    r = cross / y.pow(2).mean(0).clamp_min(eps)
    return (y_next.pow(2).mean(0) - cross * r).sum(), r


def pair_sigreg(y, y_next, pair_weight=1.0, num_slices=128, n_points=17, t_max=5.0, generator=None):
    """PairSIGReg of AP-JEPA (arXiv:2612.24874, Eq. 9) for pairs of
    consecutive embeddings ``y``, ``y_next`` (N, D).

    For each of the two: the squared norm of the mean plus the squared
    Frobenius distance of the covariance from the identity. Then, at
    weight ``pair_weight``, the stacked pair ``u = [y; y_next]`` is tested
    for joint Gaussianity: along random unit directions ``v`` of
    ``R^{2D}``, the squared distance between the empirical characteristic
    function of ``v . (u - E u)`` and that of a Gaussian of the same
    variance. The covariance between the two times is therefore fitted,
    not prescribed. The paper does not give the measure of the
    frequencies; here it is the standard normal density on the quadrature
    of :func:`jepa_od._sigreg.sigreg_loss`."""
    n, dim = y.shape
    if n < 2:
        return y.sum() * 0.0
    eye = torch.eye(dim, device=y.device, dtype=y.dtype)
    moments = y.new_zeros(())
    for w in (y, y_next):
        moments = moments + w.mean(0).pow(2).sum() + (_covariance(w.unsqueeze(0))[0] - eye).pow(2).sum()
    u = torch.cat([y, y_next], dim=1)
    u = u - u.mean(0, keepdim=True)
    a = torch.randn(2 * dim, num_slices, generator=generator)
    a = (a / a.norm(dim=0, keepdim=True).clamp_min(1e-12)).to(device=y.device, dtype=y.dtype)
    proj = u @ a  # (N, M)
    t = torch.linspace(-t_max, t_max, n_points, device=y.device, dtype=y.dtype)
    x_t = proj.unsqueeze(-1) * t  # (N, M, T)
    gauss = torch.exp(-0.5 * proj.var(dim=0, unbiased=False).unsqueeze(-1) * t**2)  # (M, T)
    gap = (torch.cos(x_t).mean(0) - gauss) ** 2 + torch.sin(x_t).mean(0) ** 2
    density = torch.exp(-0.5 * t**2) / math.sqrt(2.0 * math.pi)
    return moments + pair_weight * torch.trapezoid(gap * density, t, dim=-1).mean()


# ----------------------------------------------------------------------
# terms of the versions added after version 0.13.1
# ----------------------------------------------------------------------
@functools.cache
def gaussian_cell_means(n):
    """The mean of a standard Gaussian over each of its ``n`` cells of
    equal probability, ``m_i = n * int_{(i-1)/n}^{i/n} Phi^{-1}(p) dp``
    for ``i = 1 .. n`` (ATLAS, arXiv:2609.36333, Lemma 4). In closed form
    ``m_i = n * (phi(q_{i-1}) - phi(q_i))`` with ``q_i = Phi^{-1}(i / n)``
    and ``phi`` the density. (n,), float64, on CPU; cached per ``n``, and
    callers must not change it in place."""
    q = math.sqrt(2.0) * torch.erfinv(2.0 * torch.arange(1, n, dtype=torch.float64) / n - 1.0)
    density = torch.exp(-0.5 * q**2) / math.sqrt(2.0 * math.pi)
    edges = torch.cat([density.new_zeros(1), density, density.new_zeros(1)])
    return n * (edges[:-1] - edges[1:])


def wem_reg(z, num_slices=128, generator=None):
    """WEMReg, Wasserstein embedding matching (ATLAS, Fang, Yao and Cheng,
    arXiv:2609.36333, Eq. 2 and Lemma 4), on embeddings ``z`` (N, D) or
    (G, N, D): the squared Wasserstein-2 distance between the projections
    of the ``N`` embeddings on a random unit direction and a standard
    Gaussian, averaged over ``num_slices`` directions (and groups). In one
    dimension the distance has a closed form: with the projections sorted,
    ``kappa_N + mean_i (x_(i) - m_i)^2``, ``m`` being
    :func:`gaussian_cell_means` and ``kappa_N = 1 - mean_i m_i^2``. The
    directions are drawn anew at every call and shared by the groups."""
    z = _groups(z)
    n, dim = z.shape[1:]
    a = torch.randn(dim, num_slices, generator=generator)
    a = (a / a.norm(dim=0, keepdim=True).clamp_min(1e-12)).to(device=z.device, dtype=z.dtype)
    cells = gaussian_cell_means(n)
    proj = torch.sort(z @ a, dim=1).values  # (G, N, M)
    return 1.0 - float(cells.pow(2).mean()) + (proj - cells.to(z).view(1, n, 1)).pow(2).mean()


def _scaled_distances(x, eps):
    """(G, N, D) -> (G, N, N): Euclidean distances between the rows after
    each coordinate is divided by its standard deviation over the rows,
    divided by their mean over all pairs."""
    x = x / (x.std(dim=1, keepdim=True, unbiased=False) + eps)
    sq = x.pow(2).sum(-1)
    d2 = sq.unsqueeze(2) + sq.unsqueeze(1) - 2.0 * x @ x.transpose(1, 2)
    # the clamp has no gradient where it acts, so a pair of equal rows passes none
    d = d2.clamp_min(1e-12).sqrt()
    return d / d.mean(dim=(1, 2), keepdim=True).clamp_min(eps)


def relational_loss(z, anchor, eps=1e-8):
    """The relational term of ATLAS (arXiv:2609.36333, Eq. 3 and 9), which
    the paper calls OOD-recovery: the mean squared difference between the
    scaled pairwise distances of the embeddings ``z`` (N, D) or (G, N, D)
    and those of the anchor representation ``anchor`` (N, E) or (G, N, E)
    of the same samples. Both sets of distances are taken after every
    coordinate is divided by its standard deviation over the samples, and
    are divided by their mean, so neither the scale of a coordinate nor
    that of a representation matters. The anchor is a fixed target: no
    gradient passes through it."""
    z, anchor = _groups(z), _groups(anchor.detach())
    if z.size(1) < 2:
        return z.sum() * 0.0
    return (_scaled_distances(z, eps) - _scaled_distances(anchor, eps)).pow(2).mean()


def axes_and_random_directions(dim, count, seed=0):
    """The directions of :func:`predictive_isotropy`, (dim + count, dim):
    the coordinate axes, then ``count`` random unit vectors."""
    rand = torch.randn(count, dim, generator=torch.Generator().manual_seed(seed))
    return torch.cat([torch.eye(dim), rand / rand.norm(dim=1, keepdim=True).clamp_min(1e-12)])


def predictive_isotropy(p, directions, cov_weight=1.0):
    """The regulariser of "On JEPA Isotropy" (Hu et al., arXiv:2612.47036,
    Eq. 4.3 and D.1) on predictions ``p`` (N, D), which pushes them
    towards a standard Gaussian.

    First term: the centred predictions are projected on the rows of
    ``directions`` (M, D), and the squared distance between the empirical
    characteristic function of each projection and that of a standard
    Gaussian is averaged over the frequencies 0.5, 1, 1.5 and 2 and over
    the directions. Second term, at weight ``cov_weight``: the mean square
    of the mean of the predictions plus the mean squared difference
    between their covariance and the identity. The statistic is not
    multiplied by the number of samples."""
    n, dim = p.shape
    if n < 2:
        return p.sum() * 0.0
    mean = p.mean(0)
    centred = p - mean
    t = p.new_tensor([0.5, 1.0, 1.5, 2.0])
    angles = (centred @ directions.to(p).T).unsqueeze(-1) * t  # (N, M, 4)
    gap = (torch.cos(angles).mean(0) - torch.exp(-0.5 * t**2)).pow(2) + torch.sin(angles).mean(0).pow(2)
    cov = centred.T @ centred / (n - 1)
    moments = mean.pow(2).mean() + (cov - torch.eye(dim, device=p.device, dtype=p.dtype)).pow(2).mean()
    return gap.mean() + cov_weight * moments
