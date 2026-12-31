# The versions of `TSJEPAOD`

`TSJEPAOD(variant=...)` selects the JEPA recipe that trains the network: its target mechanism, its loss
and, for some versions, its network. The scores, the model sizes, the optimiser, the training budget and
the interface are the detector's own and the same for every version.

```python
import jepa_od

jepa_od.VARIANTS                 # all 51 names
jepa_od.STABLE_VARIANTS          # the 16 that the stability policy covers
jepa_od.EXPERIMENTAL_VARIANTS    # the 35 that may change or go in a minor release
```

The versions fall into four groups:

- **S**: one shared encoder and a regulariser against collapse, hidden patches as targets;
- **E**: targets from an EMA copy or a frozen teacher, hidden patches as targets;
- **N**: prediction of the next patches or, for `'midjepa'`, of the patches between two ends; no hidden
  patches (`mask_mode` and `mask_ratio` do not apply);
- **C**: predictions as distributions over a codebook.

| `variant` | status | group | what trains the network | source |
|---|---|---|---|---|
| `'lejepa'` (default) | stable | S | per-patch linear tokenizer, learned positions, encoder without a final norm; SIGReg; squared error | [LeJEPA](https://arxiv.org/abs/2511.08544) |
| `'vicreg'` | stable | S | `'lejepa'` with VICReg variance and covariance terms in place of SIGReg | [EB-JEPA](https://arxiv.org/abs/2602.03604) |
| `'kerjepa'` | stable | S | a closed-form kernel discrepancy in place of SIGReg, standardised targets | [KerJEPA](https://arxiv.org/abs/2512.19605) |
| `'lpjepa'` | stable | S | non-negative embeddings matched to a rectified Laplace distribution | [Rectified LpJEPA](https://arxiv.org/abs/2602.01456) |
| `'lambdajepa'` | stable | S | a Gaussian divergence (SACReg) in place of SIGReg | [lambda-JEPA](https://arxiv.org/abs/2609.35288) |
| `'pireg'` | experimental | S | `'lejepa'` with the test for a standard Gaussian moved from the embeddings to the predictions: the characteristic function of the predictions of the hidden patches is compared with a Gaussian's along the coordinate axes and random directions that stay fixed, and their mean and covariance are pushed to zero and the identity; weight 2.4 | [On JEPA Isotropy](https://arxiv.org/abs/2612.47036) |
| `'ijepa'` | stable | E | the network of `'lejepa'`; EMA target encoder, normalised targets; squared error | I-JEPA |
| `'tsjepa'` | stable | E | convolutional patch tokenizer, sinusoidal positions, encoder with a final LayerNorm; EMA copy of the whole encoder, normalised targets; absolute error | [TS-JEPA](https://arxiv.org/abs/2509.25449) |
| `'tjepa'` | stable | E | linear tokenizer, sinusoidal positions, [REG] token, post-norm encoder with a normalised output; EMA copy of the whole encoder; squared error | [T-JEPA](https://arxiv.org/abs/2410.05016), a tabular method applied to patch tokens |
| `'vjepa'` | stable | E | `'ijepa'` with an absolute-error loss | [V-JEPA](https://arxiv.org/abs/2404.08471) |
| `'vjepa21'` | stable | E | also predicts the visible patches, at several encoder depths | [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) |
| `'cjepa'` | stable | E | `'ijepa'` plus VICReg terms on the context embeddings | [C-JEPA](https://arxiv.org/abs/2410.19560) |
| `'sjepa'` | stable | E | `'ijepa'` with a Gaussian latent for the predictor and a KL term | [stochastic-latent JEPA](https://arxiv.org/abs/2611.09302) |
| `'salt'` | stable | E | a teacher trained by masked reconstruction, then frozen, provides the targets | [SALT](https://arxiv.org/abs/2509.24317) |
| `'njepa'` | experimental | E | `'ijepa'` with a second predictor whose mask tokens carry Gaussian noise | [N-JEPA](https://arxiv.org/abs/2507.15216) |
| `'gmmjepa'` | experimental | E | `'ijepa'` plus a cluster head trained on the soft posteriors of a frozen Gaussian mixture of the patches | [GMM-anchored JEPA](https://arxiv.org/abs/2602.09040) (speech) |
| `'variational'` | experimental | E | the predictor returns a Gaussian; `pred` is a negative log-likelihood | [VJEPA](https://arxiv.org/abs/2601.14354) |
| `'phijepa'` | experimental | E | two prediction stages, towards a corrupted and then the clean view; cosine distance | [PhiJEPA](https://arxiv.org/abs/2611.27516) |
| `'ststjepa'` | experimental | E | the targets come from an EMA copy of the tokenizer, not of the encoder, and are not normalised; a reconstruction term on the predictions | [STST-JEPA](https://arxiv.org/abs/2607.06629) (EEG) |
| `'harjepa'` | experimental | E | an EMA target that is not normalised; VICReg terms and a norm term on the predictions | [HAR-JEPA](https://arxiv.org/abs/2607.16350) (wearable sensors) |
| `'hitsjepa'` | experimental | E | Huber loss between layer-normalised predictions and targets, a spectral term on the embeddings, VICReg terms on the online embeddings | [JEPA-HITS](https://arxiv.org/abs/2611.02489) (industrial sensor series) |
| `'rejepa'` | experimental | E | the network of `'vjepa21'` plus two decoders that reconstruct the Fourier amplitudes and phases of the hidden patches | [Re-JEPA](https://arxiv.org/abs/2611.27299) (surface EMG) |
| `'madjepa'` | experimental | E | three stages: `'ijepa'` with a smooth L1 loss, a student distilled from the frozen target encoder, a classifier of pseudo-abnormal windows; `pred` is the weighted sum of the three parts | [MADJEPA](https://arxiv.org/abs/2611.25194) (anomaly detection in medical images) |
| `'glimpse'` | experimental | E | the samples of the hidden patches are replaced by a learned value before the tokenizer and the encoder reads the whole masked window; a cross-attention predictor of the outputs of an EMA copy of the whole encoder (smooth L1) and a decoder of the hidden samples; the paper's term for missing samples is left out | [GLIMPSE](https://arxiv.org/abs/2612.22218) (gaze and pupil series) |
| `'decjepa'` | experimental | E | `'ijepa'` with a cosine loss; some frequencies of the context are removed at random (low-pass or bands), and a decoder reconstructs the clean window from the context embeddings; `pred` is the cosine distance | [DecJEPA](https://arxiv.org/abs/2612.18609) (ultrasound images) |
| `'lenepa'` | stable | N | a causal Transformer predicts the embedding of the next patch; SIGReg per window | [LeNEPA](https://arxiv.org/abs/2607.00958) |
| `'lewm'` | stable | N | next-patch embedding prediction with SIGReg per patch position; the paper's action input is removed | [LeWorldModel](https://arxiv.org/abs/2603.19312) |
| `'subjepa'` | experimental | N | `'lewm'` with SIGReg in frozen random subspaces | [Sub-JEPA](https://arxiv.org/abs/2605.09241) |
| `'straight'` | experimental | N | next-patch prediction with a stop-gradient and a curvature term on the embedding path | [temporal straightening](https://arxiv.org/abs/2603.12231) |
| `'motionjepa'` | experimental | N | `'lewm'` plus an embedding of the difference of consecutive patches (DISReg) | [MotionJEPA](https://arxiv.org/abs/2609.23881) |
| `'hepa'` | experimental | N | a causal encoder and a horizon-conditioned predictor predict the embedding of the next 1, 2, 4, ... patches; SIGReg on the predictions | [HEPA](https://arxiv.org/abs/2605.11130) (event prediction in time series) |
| `'cfjepa'` | stable | N | crops as context, forward prediction of three zones, convolutional encoder | [CF-JEPA](https://arxiv.org/abs/2606.07031) |
| `'logcosh'` | experimental | N | `'lewm'` with `log cosh` of the prediction error in place of its square | [ReJEPA](https://arxiv.org/abs/2611.31910) |
| `'lindjepa'` | experimental | N | `'lewm'` with a quarter of the embedding following one learned linear map and the rest an additive update from the Transformer | [LiND-JEPA](https://arxiv.org/abs/2611.40543) |
| `'svreg'` | experimental | N | a floor on the spread of the embeddings along random directions in place of SIGReg, slow channels and a gated residual predictor | [Slow SVReg](https://arxiv.org/abs/2611.35007) |
| `'sadl'` | experimental | N | `'lewm'` with a projector, and a penalty when the encoder output supplies less than the projected embedding demands | [SADL](https://arxiv.org/abs/2611.21596) |
| `'midjepa'` | experimental | N | the embedding of the middle patch of an interval is predicted from those of its two ends, recursively down to neighbouring patches; SIGReg; the paper's action heads are removed | [Mid-JEPA](https://arxiv.org/abs/2612.03235) |
| `'dpc'` | experimental | N | a denoiser estimates the latent of a patch from a noised copy and the clean latents of the patches before it; the encoder learns through the clean context only, with no regulariser; `pred` is the error of the estimate from pure noise | [Denoising Predictive Coding](https://arxiv.org/abs/2612.07941), its forecasting case |
| `'scorejepa'` | experimental | N | the predictor is a conditional denoiser of the target representation of the next patches, trained by denoising score matching; EMA targets and a variance hinge; `pred` is the paper's energy of the observed next patch; the paper's action and language inputs are removed | the S-JEPA of [Planning as Likelihood Evaluation](https://arxiv.org/abs/2611.39990); not `'sjepa'` |
| `'strokejepa'` | experimental | N | a causal encoder and a causal predictor, told the place of the next patch, predict its embedding in an EMA copy of the encoder that reads the whole window in both directions; smooth L1 and a floor on the spread of the embeddings; the paper's coarse level over parts of a sketch is left out | [Stroke-JEPA](https://arxiv.org/abs/2612.18513) (sketches) |
| `'tdcare'` | experimental | N | `'lewm'` with two auxiliary classifiers: whether two patches of a window are neighbours or far apart (temporal discrimination), and whether the prediction of a patch is among the worst 30 % of the batch (CARE) | [temporal discrimination and difficulty prediction](https://arxiv.org/abs/2612.16728) |
| `'intact-4od-jepa'` | experimental | N | `'lewm'` with SIGReg at weight 0.02 and the intent-to-action operator of a world model for robot control: from the embedding of a patch, a move in latent space (to the next patch, or to the last patch of the window) and the previous action, one shared network gives a Gaussian law of the action. A series has no actions: the change of the series from one patch to the next stands in for them, which is this library's choice and not the paper's | [INTACT](https://arxiv.org/abs/2607.26056), carried over to series without actions; not the paper's model |
| `'adajepa'` | experimental | N | trained like `'straight'`. While a series is scored the network keeps learning from it: after every new patch, one step of Adam on the prediction loss of the newest window (its last 5 transitions, stop-gradient on the target) updates the last block of the predictor and the per-patch encoder. Every series starts from the fitted weights; the paper's action input and planner are removed | [AdaJEPA](https://arxiv.org/abs/2606.32026) (a world model for control that adapts at test time) |
| `'rewm'` | experimental | N | `'lewm'` whose predictor also learns the opposite task: it reads the window in reversed order and predicts the embedding of the previous patch from the patches after it. All weights are shared, and one of two learned direction embeddings says which task is asked for. Forward and backward error at the same weight, SIGReg at weight 0.18; the paper's action input and its planner are removed, and the scores use the forward direction | [ReWorldModel](https://arxiv.org/abs/2612.34388) |
| `'migreg'` | experimental | N | `'lewm'` with SIGReg replaced by MIGReg at weight 0.09: the embedding space is split into subspaces that do not overlap, each is pushed towards an isotropic Gaussian, and in each the test runs along the vectors of four orthonormal bases that a fresh random rotation turns at every step | [MIGReg](https://arxiv.org/abs/2612.32733) |
| `'apjepa'` | experimental | N | a per-patch encoder and no predictor network: every coordinate of the embedding of a patch is predicted from the same coordinate of the patch before it, with the regression coefficient of the batch in closed form. PairSIGReg at weight 0.01 pushes mean and covariance of the embeddings to zero and the identity and tests the pairs of consecutive embeddings for joint Gaussianity | [AP-JEPA](https://arxiv.org/abs/2612.24874), trained from scratch with PairSIGReg |
| `'phasejepa'` | experimental | N | one encoder, shared by all channels, maps a patch of one channel to complex latents. The predictor has no network: the latent some timestamps later is the earlier one with every mode turned by its learned frequency times the gap. Complex squared error at weight 0.1 and SIGReg at 0.9; `pred` is the prediction error over the gaps up to 32 timestamps | [PhaseJEPA](https://arxiv.org/abs/2612.26644) (multivariate time series) |
| `'atlas'` | experimental | N | `'lewm'` with SIGReg replaced by WEMReg at weight 3: the sorted projections of the embeddings on random directions are compared with the quantiles of a standard Gaussian (a Wasserstein distance). A relational term at weight 0.1 pulls the scaled pairwise distances of the embeddings to those of the hidden layer of the per-patch encoder; the paper's action input is removed | [ATLAS](https://arxiv.org/abs/2609.36333) |
| `'l2wm'` | experimental | N | a per-patch encoder and a predictor without a Transformer: the next embedding is the present one plus an update of low rank (12 at the default size), whose directions two small networks choose from the last 3 states. Trained on rollouts of up to 5 steps with WEMReg at weight 3; `pred` is the error of the rollouts that reach a patch; the paper's action input is removed | [L2WM](https://arxiv.org/abs/2612.39633) (the Locally Linear World Model) |
| `'ananke'` | experimental | N | the embedding of a patch is a set of points on hyperboloids, one for every four numbers, each with a log radius. A causal Transformer gives every point a rotation and a boost, which move it in closed form, and the log radii decay at learned rates. One-step loss and a rollout over the last 4 patches, SIGReg on the logarithms of the points; `pred` is the paper's loss of the one-step prediction; the paper's action input is removed | [Ananke-WM](https://arxiv.org/abs/2612.43483) |
| `'scjepa'` | experimental | C | the first half of a window predicts the second half, one variable at a time, as distributions over the prototypes of a soft codebook; EMA copies of the encoder and the codebook give the targets; a decoder reconstructs the first half | [SC-JEPA](https://arxiv.org/abs/2602.04643), first published as MTS-JEPA |

## What the table does not say

- Every version is written from its paper. None is the authors' code, and where a paper leaves a
  constant or a step open it was fixed before any benchmark was run. `variant_params` overrides the
  constants of a version, for example `TSJEPAOD(variant='vicreg', variant_params={'cov_weight': 40.0})`.
  [](#how-close-each-version-is-to-its-paper) lists, version by version, what is left out of a paper
  and what is the library's own.
- With two exceptions none of the papers defines an unsupervised anomaly score: the scores are this
  library's. One exception is MADJEPA, and `'madjepa'` uses its weighted sum of three parts with
  pseudo-abnormal windows of the library's own making. The other is PhaseJEPA, see below. `'scorejepa'`
  uses the energy that its paper defines for planning, read at the observed next patch.
- `'midjepa'`, `'dpc'` and `'scorejepa'` come from papers on videos with actions. Here a patch takes the
  place of a frame and there are no actions, as for `'lewm'`. `'midjepa'` gives no `pred` score to the
  first and the last patch of a window and needs windows of at least three patches.
- `'intact-4od-jepa'`: the other versions from papers on control leave the actions
  out. That does not work for INTACT, which is trained on recorded actions throughout: without them it
  would be `'lewm'`. So the change of the series from one patch to the next is taken as the action. The
  paper did not test this, which is why the version has a name of its own. With `score='pred'` and
  `variant_params={'pred_score': 'action'}` the score is how unlikely the operator finds the observed
  change, given the move the predictor expects; where a series is so far outside the range of its training
  part that the operator overflows, that score is a large finite value. [](choosing.md) says what the
  benchmark found.
- `'adajepa'` is the only version that changes the scoring and not the training. After
  `fit` it has the weights of `'straight'`. `decision_function` then reads a series in the order of time
  and updates some weights as it goes, so a lasting change of the series raises the scores for a while and
  then no longer; the fitted weights come back at the end, and the same series gets the same scores every
  time. Scoring takes much longer than for the other versions, one update per patch of the series: in a
  test on a laptop, 6 seconds for 12,000 timestamps against 0.2 seconds for `'straight'`.
  `variant_params={'adapt_steps': 0}` turns the updates off. In the paper an episode has at most 30 steps;
  a series has many more, and nothing limits how far the weights go within one. [](choosing.md) says what
  the benchmark found.
- `'rewm'`, `'migreg'`, `'apjepa'` and `'phasejepa'` come from papers of December 2026.
  [](choosing.md) says what their benchmark found. What to know about each:
  - `'rewm'`: the paper uses the backward task for a planner, which a detector has no use for. What is left
    is a second prediction task, and the paper's own ablation finds that a second task of any kind explains
    most of what the backward loss does to the representation. Its untrained network is that of `'lewm'`.
  - `'migreg'`: a subspace must divide the embedding. The paper has subspaces of 6 dimensions at an
    embedding of 192 and of 8 at 256; here `subspace_dim` is the largest divisor of `d_model` up to 8
    unless `variant_params` sets it. `sigreg_slices` is not used: the test runs along `4 * d_model`
    directions. Its untrained network is that of `'lewm'`.
  - `'apjepa'`: the network is a per-patch encoder alone, so `n_heads`, `n_layers`, `pred_layers`, `dropout`
    and `encoder_norm` are not used, and a patch is predicted from the one patch before it. The loss of
    the predictor is averaged over the coordinates. With the sum that the paper prints, PairSIGReg at the
    paper's weight did not hold the scale of the embeddings on the series tried: they shrank towards zero.
    With a small `d_model` they still shrink; raise `reg_weight` then.
  - `'phasejepa'`: the paper does not print the layers of its encoder and its code was not public when
    this version was written, so the encoder is this library's (two strided convolutions and a linear
    layer). Its SIGReg term is not multiplied by the size of the sample, as it is for the other versions:
    with that factor the network did not learn to predict a series of pure tones at the paper's weights,
    without it it does. The paper trains for 1,000 to 3,000 updates; the detector's default budget gives
    fewer on a short series, and in the benchmark, with ten epochs, the trained network scored like the
    untrained one. The paper has an anomaly score of its own, the prediction error plus the
    squared norm of the latent; `pred` is its first term, and `variant_params={'pred_score': 'paper'}` adds
    the second (it has an effect with `score='pred'` or `'combined'` only), both standardised on the training windows (how the paper puts them together is not said).
    The paper itself reports that on TSB-AD its score is below dedicated detectors and weak on level shifts.
- `'pireg'`, `'atlas'`, `'l2wm'` and `'ananke'` are the newest versions, three from papers of December 2026
  and one from September 2026. [](choosing.md) says what their benchmark found. What to know about each:
  - `'pireg'`: the paper argues, for a linear JEPA, that the predictions and not the embeddings should be
    isotropic. Its weight for the regulariser is picked per dataset by validation, which a detector cannot
    do; the 2.4 here is the value of the paper's grid nearest to the strength of SIGReg in `'lejepa'`. The
    paper tests the regulariser with targets that are fixed beforehand; here the targets come from the
    shared encoder, as for `'lejepa'`. On the synthetic series tried, the predictions did not become
    isotropic at any weight of the grid. The untrained network is that of `'lejepa'`, and
    `sigreg_weight` is not used.
  - `'atlas'`: the paper's anchor for the relational term is the mean of the patch tokens of an image
    encoder. A series has no such tokens; the hidden layer of the per-patch encoder takes their place.
    `variant_params={'relational_weight': 0}` leaves `'lewm'` with WEMReg alone. The untrained network is
    that of `'lewm'`.
  - `'l2wm'`: in the paper the action decides how the features that are read from the state are mixed.
    Without an action, the hidden layer of the network that gives the mixing matrix is a learned vector.
    The predictor has no Transformer, so
    `n_heads`, `n_layers`, `pred_layers`, `dropout` and `encoder_norm` are not used. It learns slowly at
    the detector's budget: on the synthetic series tried, after the default 10 epochs its one-step error
    was still about 0.9 of that of a predictor that returns the present state (about 0.25 for `'lewm'`),
    and the `pred` score was no better than chance; raise `epochs` if you use `pred`. In the benchmark,
    with ten epochs, the trained network was level with the untrained one on the multivariate series of
    TSB-AD and behind it on the univariate ones. The scores that use the embeddings do not depend on the
    predictor.
  - `'ananke'`: `d_model` must be a multiple of 4. Of the paper's three ways to embed a frame, this is the
    learned one; the other two, among them the paper's default, start from the features of a frozen,
    pretrained image encoder. The one-step loss is taken at every patch of a window, because the `pred`
    score is that loss.
- The status says how firmly a version is kept ([](stability.md)), not how well it detects
  ([](choosing.md)); [](leaderboard.md) has 47 of the versions on TSB-AD with three seeds.
- `help(TSJEPAOD)` and the [API reference](api.md) describe each version in more detail.
- A variant of your own can be added as a recipe and run against the stored results of 47 versions:
  [](benchmark.md) has the steps.

## How close each version is to its paper

No version repeats the whole setup of its paper. Four things hold for all 51:

- Each is written from the paper and not from the authors' code. `'tsjepa'` and `'tjepa'` also follow the
  defaults of their released code, and `'lpjepa'`, `'adajepa'` and `'pireg'` take single details from
  released code.
- A version takes its network, its loss and its target from the paper. The masking, the model sizes, the
  optimiser and the training budget are the detector's and the same for all versions, and every network
  is trained from scratch on the series. The masking of TS-JEPA's paper, for example, is
  `mask_mode='random', mask_ratio=0.7`, not the detector's default.
- The scores are the library's, with the exceptions named above.
- A constant or a schedule that a paper does not give was fixed before any benchmark was run. The
  docstrings of the recipes (`jepa_od/_recipes.py` to `_recipes9.py`) mark each of them as "ours".

Beyond that, 30 versions leave a part of their paper out or put something of the library's in its place.
Most of what is left out has nothing to act on in a series: actions, a planner, augmentations of images
or speech. One of the 30, `'intact-4od-jepa'`, is not its paper's model at all.

| `variant` | left out of the paper | the library's own in place of the paper's |
|---|---|---|
| `'tjepa'` | | a method for tabular data, applied here to the patches of a window |
| `'cjepa'` | | the VICReg terms compare two mask draws of the same window (the paper: the mask blocks of the same image) |
| `'njepa'` | | one noise level per window (the paper: one per mask block, four blocks per image); the three terms of the loss are summed without weights |
| `'gmmjepa'` | the noise and mixing augmentations of speech | 32 mixture components fitted on patches of the training windows (the paper: 1024 on log-mel frames of speech) |
| `'variational'` | | the target distribution, the weight of the KL term and the networks, all of which the paper leaves open |
| `'phijepa'` | | the corruptions of a series and their strengths |
| `'harjepa'` | the variance and covariance terms on the targets, which have no gradient under an EMA target | |
| `'hitsjepa'` | | a patch holds all channels (the paper feeds every channel on its own through one encoder); the form of the term against collapse and the axis of the Fourier transform, which the paper leaves open |
| `'madjepa'` | the pretrained weights that the paper starts from | the pseudo-abnormal windows (the paper makes them with a generative image model); the split of the epochs between the three stages |
| `'glimpse'` | the loss term that tells recorded from missing samples | the tokenizer, a plain Transformer (the paper passes attention maps from layer to layer through a gate) and an MLP decoder; one mask per window (the paper: four) |
| `'decjepa'` | the crops, flips and erased rectangles, which are augmentations of images | the filter runs in one dimension, along the window and channel by channel; how many bands are removed |
| `'lewm'` | the action input | |
| `'hepa'` | the instance normalisation of every context (the detector standardises the series once) | how many split points and horizons a step draws |
| `'lindjepa'` | the action input | the Transformer reads the whole window so far (the paper: three steps) |
| `'midjepa'` | the two action heads | how the interval of a training step is drawn |
| `'dpc'` | the actions; the slow target encoder, which the paper adds for robot data only; the pretrained weights that the paper's encoder starts from; the paper's cases other than forecasting | a layer normalisation of the latents; the form of the two heads; the score |
| `'scorejepa'` | the action and language inputs; the pretrained encoder that the paper starts from | one learning rate for encoder and predictor (the paper trains the encoder 50 to 500 times more slowly); targets standardised by the statistics of the batch |
| `'strokejepa'` | the second level of the paper's hierarchy, over parts of a sketch (this is the paper's "fine only" model) | the place of a patch is its position in the window (the paper: the point on the canvas where a stroke begins); a per-patch MLP in place of the paper's Transformer over the points of a stroke |
| `'tdcare'` | the action input | the smallest distance of a far pair is half the window (the paper: 8 frames of a whole video) |
| `'intact-4od-jepa'` | the recorded actions, on which the paper's model is trained throughout | the change of the series from one patch to the next stands in for the action, and the predictor is not told the action. **Not the paper's model** |
| `'adajepa'` | the action input and the planner | a series is one episode: an episode of the paper has at most 30 steps, a series can have thousands, and nothing limits how far the weights go; the per-patch encoder is adapted as a whole (the paper: the last stage of its encoder) |
| `'rewm'` | the action input and the planner, the paper's main use of the backward task | the direction embedding is added to every input of the predictor (the paper: to the embedding of the action) |
| `'migreg'` | the action input | the size of a subspace is the largest divisor of `d_model` up to 8 (the paper: 6 at an embedding of 192, 8 at 256) |
| `'apjepa'` | | the encoder of `'lewm'` (the paper trains a convolutional encoder on images); the loss of the predictor is a mean over the coordinates (the paper's Eq. 7 prints a sum) |
| `'phasejepa'` | the paper's other loss (an energy score with a learned spread), its encoder for irregular sampling, damping, and frequencies that depend on the modulus | the layers of the encoder, which the paper does not print; a stretch is one patch long (the paper: 64 timestamps, and 16 on TSB-AD); SIGReg runs on one channel per stretch and is not multiplied by the size of the sample |
| `'pireg'` | | the weight of the regulariser (the paper picks it per dataset by validation); the targets come from the shared encoder (the paper tests with targets that are fixed beforehand) |
| `'atlas'` | the action input | the anchor of the relational term is the hidden layer of the per-patch encoder (the paper: the mean of the patch tokens of an image encoder); the pairs of that term are the patches at the same place in the windows of a batch |
| `'l2wm'` | the action input | the matrix that mixes the features read from the state comes from a learned vector (the paper: from a network that reads the action); the rank of the update, 12 at the default size (the paper: 32 at an embedding of 192); a rollout starts at every patch of a window |
| `'ananke'` | the action input; the paper's fixed and residual embeddings, which start from a frozen, pretrained image encoder; its circular coordinates for periodic motion | the per-patch encoder is the paper's learned embedding and reads the patch itself; the one-step loss is taken at every patch (the paper: at the three context frames of a clip); the Transformer reads the whole window so far (the paper: three steps) |
| `'scjepa'` | the classifier that the paper trains on labels | the two halves of a window stand for the paper's two consecutive windows; an MLP per patch as tokenizer (the paper: a residual CNN) and a linear decoder; the scores |

For the other 21 versions the recipes name no part that is left out or replaced: `'lejepa'`, `'vicreg'`,
`'kerjepa'`, `'lpjepa'`, `'lambdajepa'`, `'ijepa'`, `'tsjepa'`, `'vjepa'`, `'vjepa21'`, `'sjepa'`,
`'salt'`, `'ststjepa'`, `'rejepa'`, `'lenepa'`, `'subjepa'`, `'straight'`, `'motionjepa'`, `'cfjepa'`,
`'logcosh'`, `'svreg'` and `'sadl'`. Five of them, `'subjepa'`, `'straight'`, `'motionjepa'`, `'logcosh'`
and `'sadl'`, have the network of `'lewm'` or are built on it, and so have no action input either.

The table is a summary of the docstrings of the recipes, which give the constants and the reasons. It
says what differs, not what the difference costs: no version was run side by side with its authors'
code.
