# JEPA-OD: Can Joint-Embedding Predictive Architectures Detect Outliers?

*Research study, design and prototype for a PyOD-compatible JEPA outlier detector (tabular and time series).*
*Date: 2026-11-20; updated 2026-11-21 with the T-JEPA family and an untrained control (Section 7.5), and with the full ADBench suite and the time-series control (Section 7.6), which revise the headline results, and with selectable JEPA versions for the time-series detector (Sections 4.8 and 7.7); updated 2026-11-22 with twelve further versions (Sections 4.9 and 7.8) and 2026-11-24 with the TSB-AD benchmark on a GPU (Section 7.9) and its confirmation on 540 further series (Section 7.10); updated 2026-11-25 with ten more versions (Sections 4.10 and 7.11) and all nine TSB-AD measures with a leaderboard (Section 7.12, `LEADERBOARD.md`); updated 2026-11-28 with SC-JEPA as a 27th version (Sections 4.11 and 7.13) and with PyOD's own time-series detectors on all of TSB-AD (Section 7.14), which revises the reading of Section 7.9; updated 2026-11-29 with the cause of the loss on ECG and UCR series (Section 7.15, exploratory) and with scores of whole windows, version 0.6.0, tested on all of TSB-AD (Section 7.16) and on the small benchmarks (Section 7.17); updated 2026-12-06 with seven versions from papers of November 2026, version 0.7.0 (Sections 4.12 and 7.18); updated 2026-12-10 with three further versions from papers of November and December 2026 (Sections 4.13 and 7.19). Code: `jepa_od/`, benchmarks: `benchmarks/`, raw results: `results/`.*

---

## 1. Executive summary

**Question.** JEPA (Joint-Embedding Predictive Architecture) models learn by predicting the *representation* of a hidden part of the input from the visible part. Can that mechanism be turned into an unsupervised outlier detector that fits the PyOD API, for tabular rows and for time series?

**Answer.** It can be built and it works, but the full benchmark does not show that it is better than what PyOD already has, or that JEPA training is what makes it work (see the last bullets and the verdict). The natural score is the **latent prediction error**: a normal sample has internal structure (feature dependencies, temporal continuity) that the predictor has learned, so its hidden parts are predictable in representation space; an outlier breaks that structure. Four 2026 papers already use exactly this signal in narrow domains (medical images, SAR satellite stacks, automotive telemetry, multivariate telemetry), but none provides a generic, library-ready detector. We built one:

* **`JEPAOD`** (tabular) subclasses PyOD's `BaseDeepLearningDetector`; **`TSJEPAOD`** (time series) follows PyOD 3.6's time-series detector pattern (`LSTMAD`, `TimeSeriesOD`). A third class, **`TJEPAOD`**, trains the recipe of T-JEPA (Thimonier et al., ICLR 2025), the closest prior tabular JEPA, and scores rows with the same scores (Section 7.5). All three pass PyOD-style unit tests (92 tests), are deterministic, picklable and `sklearn.clone`-able.
* The architecture is a small *token transformer* (features or time patches are tokens) with an I-JEPA style predictor. Representation collapse is prevented with **SIGReg** from LeJEPA (Balestriero & LeCun, 2025) instead of an EMA teacher: one loss weight, no stop-gradient tricks, and, crucially for outlier detection, the embedding distribution of normal data becomes a *known isotropic Gaussian*. That gives a second score for free, the **Mahalanobis distance of each token embedding** to the training Gaussian, which can be fused with the prediction error. Section 7.5 qualifies this last point: on the tabular benchmark that score is just as good on an untrained network, so the Gaussian shaping is not what makes it work there.
* Two design lessons were found empirically and are, to our knowledge, not reported in the JEPA anomaly literature: (i) the SIGReg-trained encoder must **not** end in a LayerNorm, otherwise extreme inputs saturate to a direction that is *trivially predictable* and outliers score as *more normal* than inliers (on a 2-feature toy problem with the final defaults: mean ROC-AUC 0.29 with the LayerNorm, 0.87 without it; KNN, IForest and AutoEncoder reach 0.98 to 1.00 there); (ii) a pooled (mean) row embedding is a poor density score because an outlier's token embeddings are incoherent and *average out to the origin*; per-token Mahalanobis fixes this. Lesson (i) is specific to this network: the T-JEPA recipe normalises its encoder output and does not show the failure (Section 7.5).
* **Results (Section 7).** Tabular, all 47 ADBench datasets, 5 seeds (Section 7.6): `JEPAOD` is mid-table at ROC-AUC 0.736 / AP 0.353, significantly behind IForest (0.763 / 0.384) and not ahead of AutoEncoder (0.748 / 0.333). The first sweep, on 16 of those datasets with 3 seeds (Section 7.1), had `JEPAOD` as the best deep detector (0.760 / 0.438 vs AutoEncoder 0.746 / 0.375) behind KNN (0.786) and IForest (0.767); that ranking did not carry over to the other 31 datasets. Time series: best of all detectors on PyOD's synthetic series (0.95 vs LSTMAD 0.87), level with LSTMAD on SKAB under a strong train/test regime shift (0.83-0.86), but behind windowed IForest / AutoEncoder on NAB's sustained level shifts (0.63 vs 0.83) where a prediction error only fires at the transition and transductive training absorbs the anomalous regime. Inside the `JEPAOD` network SIGReg beats the EMA teacher in every setting.
* **T-JEPA comparison and untrained control (Section 7.5, added 2026-11-21).** T-JEPA publishes no outlier scores, so its recipe was re-implemented and scored like `JEPAOD`. On the 16 datasets of Section 7.1 `TJEPAOD` reaches ROC-AUC 0.782 / AP 0.412: a higher mean ROC-AUC than `JEPAOD` (ahead on 10 of 16 datasets), a lower AP, about 2.5 times the fit time, and neither difference is statistically significant (p = 0.30 and 0.94). A zero-epoch control changes how all the tabular numbers should be read: with **no training** the `embed` score reaches 0.746 on the `JEPAOD` network and 0.770 on the T-JEPA network, level with the trained models. Training is needed only for the prediction-error score (T-JEPA network: 0.466 untrained, 0.762 trained), and on 16 datasets the trained `combined` scores cannot be told apart from the untrained controls. τ-JEPA, a working paper on fraud detection, could not be read (login required); it is cited and not implemented.
* **Full suite and time-series control (Section 7.6, added 2026-11-21).** On all 47 ADBench datasets with 5 seeds the zero-epoch controls score at least as high as the trained models: `JEPAOD` 0.751 untrained against 0.736 trained (the control is better on 32 of 47 datasets; p = 0.055 before and 0.66 after correction for the 17 planned comparisons), and the untrained `embed` score of the T-JEPA network reaches 0.768 against 0.732 for trained `TJEPAOD`, which cannot be separated from `JEPAOD`. That untrained score is level with IForest (0.763) and more than a hundred times slower. For time series, training is what makes the default prediction-error score work on synthetic series (0.941 trained against 0.798 untrained, better on all 15 series), and it adds nothing measurable on SKAB (0.825 against 0.831) or NAB (0.628 against 0.671).
* **JEPA versions of the time-series detector (Sections 4.8 and 7.7, added 2026-11-21).** `TSJEPAOD(variant=...)` selects which JEPA trains the network: `'lejepa'` (SIGReg, the default and the detector described above), `'ijepa'` (EMA target), `'tsjepa'` (the recipe of TS-JEPA, Ennadir et al.) or `'tjepa'` (the T-JEPA recipe on patch tokens). No version beats the default: on the synthetic series the `pred` score is 0.941 for `lejepa`, 0.931 for `tsjepa`, 0.928 for `tjepa` and 0.885 for `ijepa`, and on SKAB, where the test data are in another regime, the three EMA versions fall to 0.43 to 0.67 against 0.825. `tjepa` is numerically ahead on NAB (0.684 against 0.628, not significant).
* **Twelve further versions (Sections 4.9 and 7.8, added 2026-11-22).** `variant` also accepts `'vjepa'`, `'vjepa21'`, `'cjepa'`, `'sjepa'`, `'salt'`, `'vicreg'`, `'kerjepa'`, `'lpjepa'`, `'lambdajepa'`, `'lenepa'`, `'lewm'` and `'cfjepa'`, each written from its paper, with every choice the papers leave open listed in Section 4.9. One of them, `kerjepa` (a closed-form kernel regulariser in place of SIGReg), is level with the default in all three groups (0.950 / 0.829 / 0.633 against 0.941 / 0.825 / 0.628) at about half the fitting time; the margins are under 0.01. Across the sixteen versions the split on SKAB follows the normalisation of the prediction target: the five versions with an un-normalised target from a shared encoder score 0.825 to 0.829 whatever their regulariser, and the seven new versions that normalise their targets score 0.21 to 0.62. Training still pays only on the synthetic series.
* **TSB-AD, 530 longer series (Section 7.9, added 2026-11-24).** The PyOD port of the time-series detector was run at its class defaults, untuned, on the two evaluation lists of TSB-AD (180 multivariate and 350 univariate series, 37.7 million timestamps) for all sixteen versions, trained and untrained, on a GPU. Mean VUS-PR of the default version is 0.351 on the multivariate list, above all 23 published means (best 0.313), and 0.378 on the univariate list, seventh of 33 (best 0.423). The lead on the multivariate list is a lead in the mean and not per series (better on 87 of 180, p = 0.11), about 0.011 of it comes from an accident of the scaling, and the published numbers are taken as published. Training adds a significant but small part of the default score (+0.004 and +0.032); the untrained network places the same on the multivariate list, and a Mahalanobis distance on raw patches with no network matches the `embed` score (0.345 and 0.465 against 0.353 and 0.461). `vicreg`, `lambdajepa` and `lewm` are significantly ahead of the default on both lists. The highest scores, 0.434 and 0.530, come from the `embed` score of the `cfjepa` encoder, on the multivariate list with or without training; that cell was picked after the results were seen.
* **Confirmation on 540 series no run had used (Section 7.10, added 2026-11-24).** With the comparisons and tests fixed beforehand, everything was run again on the rest of TSB-AD: its two tuning lists (20 multivariate and 48 univariate series) and the 472 univariate series outside its evaluation and tuning lists. Ten of the 18 tests hold, seven have the expected sign without being significant (five of them on the 20 multivariate series) and one is reversed. `vicreg`, `lambdajepa` and `lewm` are ahead of the default version again on all three lists, and training again adds 0.03 to the default score on univariate series. The `embed` score of `cfjepa` is ahead of the default detector again (+0.16 to +0.17), but it is not the best configuration in general: on the 472 series it is 0.21 below a Mahalanobis distance of raw patches with no network, which there is above all sixteen versions with every score type. Per source dataset the numbers repeat those of the evaluation list; `cfjepa` `embed` gains on UCR, the ECG sets, SMAP and NAB and loses on YAHOO, which is 224 of the 472 series. On univariate series the default score `pred` is 0.08 to 0.22 below `combined` on all three lists.
* **Ten more versions, 26 in all (Sections 4.10 and 7.11, added 2026-11-25).** Ten further recipes were implemented in the prototype and run on all 1070 TSB-AD series, with 100 tests fixed before any result was read. Against the default version 11 of 50 tests are ahead, 9 behind and 30 not separated. The versions that predict the next patch lead on the multivariate series: `straight` (temporal straightening) is ahead of the default on all five lists, with three seeds, and `hepa` on both evaluation lists. Neither is a general recommendation. The lead of `straight` over `lewm`, whose network it has, is one source dataset (GHL: 0.348 against 0.045 or less for every other version; without it 0.441 against 0.446), where its embeddings collapse to about two dimensions, and it is weak on SKAB. `hepa` gains on the ECG sets and SMAP and loses on YAHOO and WSD. The four new versions with normalised EMA targets end below the default on the evaluation lists. Two new versions with an EMA target that is not normalised keep SKAB, which shows that the normalisation of the targets, not the EMA teacher, fails under that regime shift. The default was not changed.
* **All nine measures of TSB-AD (Section 7.12, `LEADERBOARD.md`, added 2026-11-25).** `jepa_od.metrics` computes TSB-AD's nine measures with numpy and agrees with TSB-AD's own code to 3e-15. Every run of Sections 7.9 to 7.11 now has them. AUC-PR and Standard-F1 rank the versions like VUS-PR; VUS-ROC and AUC-ROC do not; PA-F1 turns the multivariate table around (TSB-AD's own PCA has the highest PA-F1 of all rows). The comparisons this report rests on hold under all nine: `vicreg`, `lewm` and `straight` are above the default, and training the default helps. On the 870 univariate series the control without a network is first on two of the nine measures, VUS-PR included. The default version is 26th of 51 by VUS-PR on the multivariate set and 29th on the univariate set (the section and `LEADERBOARD.md` hold all 51 versions since 2026-12-31; among the 27 versions of November the control led on four measures and the default was 10th on both sets).
* **SC-JEPA as a 27th version (Sections 4.11 and 7.13, added 2026-11-28).** `scjepa` is the recipe of SC-JEPA (MTS-JEPA), the one JEPA of the survey built for anomalies in multivariate series, with the constants of its paper. As an unsupervised detector with our scores it is the weakest of the 27 versions with the default score (VUS-PR 0.12 to 0.18 on the five TSB-AD lists; default 0.18 to 0.38), behind the default in all five tests fixed in advance. The reason is the paper's normalisation of every window by its own mean and scale, which hides changes of level: on SKAB it is at chance (0.48), and 0.78 with the normalisation switched off, and on four of the five TSB-AD lists that switch about doubles its VUS-PR, to 0.03 to 0.09 below the default. The paper uses the model differently, with a classifier trained on labels; nothing here tests that.
* **PyOD's own time-series detectors on TSB-AD (Section 7.14, added 2026-11-28).** Fourteen time-series detectors of PyOD 3.6.9 were run at their class defaults on all 1070 series with the protocol of the JEPA runs, with 28 tests fixed and pushed before the runs. The default JEPA detector is in the middle: on the 200 multivariate and on the 870 univariate series it is ahead of five PyOD detectors, behind five and not separated from four. PyOD's `TimeSeriesOD` wrapper with `KNN`, `AutoEncoder` or `LOF` is ahead on both sets (VUS-PR 0.452, 0.440 and 0.423 against 0.352 on the multivariate series; 0.404, 0.408 and 0.372 against 0.267 on the univariate ones). Most of the multivariate loss is on the 49 ECG recordings. These PyOD classes score far above the numbers TSB-AD publishes for the same algorithms, which TSB-AD runs without a training prefix, so the first place among the published multivariate numbers (Section 7.9) is not a first place among PyOD's detectors.
* **Why it loses on ECG and UCR series (Section 7.15, added 2026-11-29, exploratory).** The classes score one patch of 10 timestamps at a time. Without any network a Gaussian on patches of 10 timestamps has VUS-PR 0.154 on the 49 multivariate ECG recordings, and 0.444 on whole windows of 100. From the same trained JEPA network, scoring whole windows in place of single tokens gives 0.508 in place of 0.165 there and 0.489 in place of 0.101 on a sample of UCR series, above PyOD's `KNN` on the same series. The existing setting `patch_len=50` recovers much of it. The price is paid on point anomalies (YAHOO: 0.651 on tokens, 0.315 on windows), and the period of a series says which unit fits. Nothing here was fixed in advance or tested, and the classes were not changed.
* **Scores of whole windows, version 0.6.0 (Section 7.16, added 2026-11-29).** `TSJEPAOD(score='window')` scores a whole window of token embeddings at once and `score='multiscale'` averages it with `embed`; the default `pred` is unchanged. With 26 tests fixed and pushed before the runs, on all 1070 TSB-AD series: `window`, `multiscale` and `embed` with `patch_len=50` are all ahead of the default score on both sets (VUS-PR 0.472, 0.461 and 0.446 against 0.352 on the multivariate series; 0.459, 0.478 and 0.452 against 0.267 on the univariate ones). All three are ahead of PyOD's `TimeSeriesOD` with `KNN` and with `AutoEncoder` on the univariate series; on the multivariate series `window` is ahead of `AutoEncoder` and not separated from `KNN`. The network is not what does it: a Gaussian on raw windows of 100 timestamps, with no network, is not separated from `window` (0.465 and 0.471), and training adds 0.01 to 0.03. `multiscale` does not keep the point anomalies it was meant to keep (YAHOO: 0.332 against 0.601 for `embed`).
* **The same scores on the small benchmarks (Section 7.17, added 2026-11-29).** With 26 tests and a rule for reading them fixed and pushed before the runs, five seeds: on the 15 synthetic series `window` and `multiscale` are behind the default score `pred` (ROC-AUC 0.823 and 0.913 against 0.941), on the 16 SKAB files they are ahead (0.874 and 0.850 against 0.825), and the 7 NAB series decide nothing (0.614 and 0.685 against 0.628). By the rule this speaks against making either the default, and `pred` stays. No score is best on every kind of data: short anomalies go to the scores of one patch, long ones to the score of a window. Outside the plan, a Gaussian on raw patches without any network has 0.956 on the synthetic series and 0.862 on SKAB, above the default detector on both.
* **Seven versions from papers of November 2026, 34 in all (Sections 4.12 and 7.18, added 2026-12-06, version 0.7.0).** `variant` also accepts `'logcosh'`, `'lindjepa'`, `'svreg'`, `'sadl'`, `'hitsjepa'`, `'rejepa'` and `'madjepa'`, each written from its paper. With 90 tests on the 1070 TSB-AD series and 54 on the small benchmarks fixed before the runs: five of the seven are ahead of the default version on one to four of the five TSB-AD lists and behind on none (`sadl` on four, `madjepa` on three, `lindjepa` and `svreg` on two, `logcosh` on one); `rejepa` is behind on three lists and `hitsjepa` on one. Four of the five change `lewm`, which was ahead of the default already, and against `lewm` they gain on univariate series only: `lindjepa` and `svreg` through the YAHOO series, where their untrained networks score as high, and `sadl` on ECG and UCR series; `logcosh` is slightly behind `lewm`. On SKAB six of the seven are behind the default and `sadl` falls below chance after training (ROC-AUC 0.295); `madjepa`, the one recipe of the seven written for anomaly detection, is ahead there too (0.840 against 0.825) and is never behind the default. None of the seven is first on any list, and the best pooled means (0.401 multivariate, 0.338 univariate, `lindjepa`) stay below PyOD's windowed `KNN` and `AutoEncoder` and below the default version with `score='window'`. The default version and score are unchanged.
* **Three further versions, 37 in all (Sections 4.13 and 7.19, added 2026-12-10).** `variant` also accepts `'midjepa'` (Mid-JEPA without its action heads: the middle patch of an interval predicted from its two ends), `'dpc'` (Denoising Predictive Coding: the predictor is a denoiser and the encoder learns through the clean context only) and `'scorejepa'` (the S-JEPA of "Planning as Likelihood Evaluation": a denoising predictor scored by the paper's energy), each written from its paper and run without the actions that the papers have. With 45 tests on the 1070 TSB-AD series and 27 on the small benchmarks fixed before the runs: all three are ahead of the default version on one list, the 472 further univariate series (by 0.064 to 0.139), where their lead is on YAHOO and WSD, and on no other; `midjepa` and `scorejepa` are not separated from the default on the other four lists, and `dpc` is behind on both evaluation lists. Against `lewm`, the plain next-embedding version on the same encoder, none of the three gains anywhere but on those 472 series. Pooled, `midjepa` has the third highest mean of the 37 versions on the univariate series (0.335) and the sixth highest on the multivariate ones (0.391), and `dpc` is next to last on the multivariate ones (0.218). On SKAB all three are behind the default (0.764, 0.520 and 0.280 against 0.825), and `dpc` falls below chance after training. None of the three is first on any list, and none reaches PyOD's windowed `KNN` or the default version with `score='window'`. The default version and score are unchanged.
* **Four further versions, 41 in all (Sections 4.14 and 7.21, added 2026-12-15).** `variant` also accepts `'glimpse'` (GLIMPSE: hidden samples replaced at the input, latent prediction plus reconstruction), `'decjepa'` (DecJEPA: I-JEPA with a cosine loss, a spectral corruption of the context and a decoder), `'strokejepa'` (Stroke-JEPA: causal prediction towards a target that reads the whole window) and `'tdcare'` (`'lewm'` with temporal discrimination and CARE). With 60 tests on the five TSB-AD lists, 16 on the two pooled sets and 36 on the small benchmarks fixed before the runs: `tdcare` is ahead of the default on both multivariate lists, by as much as `lewm` is, to which its two auxiliary tasks add nothing; `glimpse` and `strokejepa` are ahead of the default on the 472 further univariate series only; `decjepa` is ahead on no list and behind on one; on SKAB all four are behind the default. `glimpse` is ahead of `ijepa`, the version it is built on, on three lists. With two more seeds (Section 7.22) five of the eight comparisons with the default read the same and none is reversed; the univariate lead of `glimpse` is gone. The default is unchanged. The leaderboard and Section 7.12 hold all 41 versions.
* **`intact-4od-jepa`, 42 in all (Sections 4.15 and 7.23, added 2026-12-18).** `variant` also accepts `'intact-4od-jepa'`: INTACT, a world model for robot control, with the change of the series from one patch to the next in the place of the actions that the paper trains on. The stand-in is this library's and the paper did not test it, so nothing here is a result about INTACT. With 35 tests on the five TSB-AD lists and 14 on the two pooled sets with seed 42, 14 on the pooled sets with the seeds 0 and 1 and 21 on the small benchmarks, fixed before the runs: with its default score the version is ahead of the default version on both sets with every seed (0.393 against 0.352 and 0.314 against 0.267 with seed 42; robust to sources). Most of that is the lead of `lewm`: against `lewm` it is level on the multivariate series and ahead on the univariate ones by 0.016 to 0.018. Read from its operator (`pred_score='action'`), the `pred` score has the highest mean of the 42 versions on the univariate series (0.388), through YAHOO and WSD and not robust to sources; most of it is there without training, and on the multivariate series that score is behind `lewm` by 0.080. On SKAB both readings are behind the default version. Both stay below PyOD's windowed `KNN` and the default version with `score='window'`. The default is unchanged. The leaderboard and Section 7.12 hold the version since 2026-12-19.
* **`adajepa`, 43 in all (Sections 4.16 and 7.24, added 2026-12-18).** `variant` also accepts `'adajepa'`: AdaJEPA, a world model for control that adapts while it is used, without its actions and its planner. The version is trained exactly like `straight` and keeps learning from a series while it scores it, with one update after every new patch. Nothing here is a result about AdaJEPA. With 20 tests on the five TSB-AD lists and 8 on the two pooled sets with seed 42, 8 on the pooled sets with the seeds 0 and 1 and 12 on the small benchmarks, fixed before the runs: against `straight`, which is the same fitted weights without the adaptation, the version is behind on the multivariate series (0.394 against 0.429 with seed 42) and ahead on the univariate ones (0.357 against 0.308), with every seed and not robust to sources. Each of the two is one source dataset: without GHL the multivariate difference is +0.008, and without YAHOO the univariate one is -0.003. The adaptation gains where anomalies are short and loses where an anomaly is a change that lasts; on SKAB it turns the order of the scores around (ROC-AUC 0.368 against 0.632). The version has the highest mean of the default `pred` score of the 43 versions on the univariate series and is ahead of the default version on both sets, neither robustly; it is behind the default version on the synthetic series and on SKAB, and scoring takes 19 times as long as for `straight`. The default is unchanged. The leaderboard and Section 7.12 hold both versions since 2026-12-19.
* **Four versions from papers of the second half of December 2026, 47 in all (Sections 4.17 and 7.25, added 2026-12-25).** `variant` also accepts `'rewm'` (ReWorldModel without its actions and planner: `lewm` whose predictor also learns to predict the previous patch), `'migreg'` (MIGReg: `lewm` with the Gaussian test in rotated subspaces in place of SIGReg), `'apjepa'` (AP-JEPA with PairSIGReg: no predictor network, every coordinate of an embedding predicted from the same coordinate of the patch before it) and `'phasejepa'` (PhaseJEPA, a JEPA for time series: complex latents and a predictor that is a rotation by learned frequencies). Nothing here is a result about those papers. With 85 tests on the five TSB-AD lists and 34 on the two pooled sets with seed 42, 34 on the pooled sets with the seeds 0 and 1 and 51 on the small benchmarks, fixed before the runs: `migreg` cannot be told from `lewm` on any list; `rewm` is behind `lewm` by about 0.01 on both sets, robust to sources; both keep the lead of `lewm` over the default version on the multivariate series. `apjepa` has the highest mean of the default `pred` score on the univariate series with seed 42 (0.373 against 0.267 for the default version) through YAHOO and WSD, not robust to sources and mostly there without training (0.348); on the multivariate series it is ahead of the default version (0.371 against 0.352, robust) and behind `lewm`. `phasejepa` is not separated from its untrained network on any list, is behind the default version on the univariate series, and its paper's own score changes little. On the synthetic series three of the five readings are behind the default version and none is ahead; on SKAB the three highest means of all versions are `phasejepa` with its paper's score (0.880, ahead of the default version's 0.825), `apjepa` (0.867) and `phasejepa` (0.845). 28 of the 34 readings on the pooled sets repeat with the other seeds and none is reversed. The default is unchanged. Since 2026-12-25 the leaderboard and Section 7.12 hold all 47 versions.
* **Two real datasets outside TSB-AD: ASD and HAI (Section 7.26, added 2026-12-25).** The default version, `lewm` and the four versions of Section 4.17 were run on 21 further real, multivariate series: the 12 servers of ASD and nine test recordings of the industrial-control testbed HAI (versions 21.03 and 22.04), with three seeds and with 17 tests per reading fixed before any run. On the 21 series no version is separated from the default version; `rewm` is behind `lewm`, as on TSB-AD. The two datasets put the versions in opposite orders: on HAI `phasejepa` and `apjepa` are above the default version on all nine recordings (0.508 and 0.410 against 0.220 on HAI 21.03) and `phasejepa` gains from training there, which it did not on TSB-AD; on ASD both are behind it and the versions with the network of `lewm` lead. A Gaussian on raw windows without a network is above every version on all three datasets (0.338 over the 21 series against 0.171 for the best version), and PyOD's windowed `KNN` and `AutoEncoder` are above the default version (0.158 and 0.168 against 0.121). The detector multiplies a channel that is constant in the training data and moves later by 1e8. On ASD that is a correct alarm on eight of the twelve servers and raises every version (default 0.183 against 0.103 with such channels scaled by 1); on HAI 22.04, where such channels have another value in every row of the test recordings, it makes the scores say little. The default is unchanged.
* **A setting for channels that are constant in the training data (Section 7.27, added 2026-12-25).** `TSJEPAOD(constant_channels=...)` chooses what happens to a channel that has one value in all of the training data: `'amplify'`, the rule of before and the default, multiplies a later change by 1e8; `'unit'` divides such a channel by 1; `'alarm'` divides it by 1 and raises every window in which such a channel has another value by the spread of the scores of the training data. With 16 tests and a rule for the default fixed before the runs, four versions and three seeds, on the 71 multivariate series of TSB-AD where the rules can differ and on the 21 series of ASD and HAI, where they can on 17: the alarm is ahead of unit in all eight tests (0.382 against 0.305 for the default version on TSB-AD, 0.189 against 0.121 on ASD and HAI); against the rule of before it is ahead for the default version (0.382 against 0.334) and `apjepa` on TSB-AD, not separated in the other six tests and behind in none. The lead over the rule of before on TSB-AD is the source dataset SMAP; without it the two are level, and on MSL the rule of before is better. By the rule of the plan the alarm is the recommended default with `pred`; the default is unchanged, since the series are those the alarm was designed on, except eight, and a change would move stored scores on 71 of the 200 multivariate series of TSB-AD for every version. An addendum repeats the test with the score `multiscale`, which the library's main branch now has by default: there the alarm is not separated from the rule of before in any test (0.406 against 0.412 for the default version on TSB-AD, 0.215 against 0.190 on ASD and HAI), it is ahead of unit for two versions on TSB-AD only, and two of the four conditions of the plan fail. So the alarm is the better rule with `pred` on these series and not with `multiscale`, and the default rule stays `'amplify'`.
* **Four versions from papers of the end of December 2026 and of September 2026, 51 in all (Sections 4.18 and 7.28, added 2026-12-31).** `variant` also accepts `'pireg'` (predictive isotropy: `lejepa` with the Gaussian test moved from the embeddings to the predictions), `'atlas'` (ATLAS without its actions: `lewm` with WEMReg in place of SIGReg and a relational term), `'l2wm'` (L2WM without its actions: a predictor without a Transformer that adds a low-rank update to the present state, trained on rollouts) and `'ananke'` (Ananke-WM without its actions: latents on hyperboloids, moved by rotations and boosts). Nothing here is a result about those papers. With 75 tests on the five TSB-AD lists and 30 on the two pooled sets with seed 42, 30 on the pooled sets with the seeds 0 and 1 and 45 on the small benchmarks, fixed before the runs: `atlas` cannot be told from `lewm` on any list, with or without its relational term, and keeps the lead of `lewm` over the default version (0.393 against 0.352 on the multivariate series, robust to sources). `pireg` is behind the default version on the univariate series (0.249 against 0.267, robust to sources) and level with it on the multivariate ones; on SKAB it is ahead of it (0.846 against 0.825). `l2wm` is ahead of the default version on both sets (0.388 against 0.352 and 0.310 against 0.267), not robust to sources, and on the univariate series its trained network is behind its untrained one (0.310 against 0.328). `ananke` has the third highest mean of the `pred` score on the univariate series with seed 42 (0.353) through YAHOO and WSD, not robust to sources, mostly there without training (0.332) and lower with one of the three seeds (0.287); on the multivariate series it is behind `lewm`. On the synthetic series no reading is ahead of the default version. 23 of the 30 readings on the pooled sets repeat with the other seeds and none is reversed. The default is unchanged. Since 2026-12-31 the leaderboard and Section 7.12 hold all 51 versions.

**Verdict for the library goal (revised after Section 7.6).** The evidence does not support adding the tabular detector to PyOD on performance grounds: on the full ADBench suite it is a mid-table detector, significantly behind IForest, not ahead of AutoEncoder and about 40 times slower than it, and a network with no training scores at least as well. The time-series detector has one supported strength, anomalies that break temporal structure, where training is what makes its default score work. On the two real benchmarks training adds nothing, and the known weak spots remain (sustained level shifts, large raw-space deviations that a windowed KNN already finds). The earlier verdict, "the highest mean among the deep models on the tabular sweep", described the 16-dataset subset and is withdrawn. The code in this repo is structured to drop into `pyod/models/jepa.py` and `pyod/models/ts_jepa.py` (Section 6). PyOD's inclusion policy requires an accepted issue first and, for a new method, a two-year maintenance commitment. Section 7.9 adds to the verdict for the time-series detector: on TSB-AD it is competitive with the published detectors at its defaults, which is a reason to include it that the earlier benchmarks did not give, and the evidence that JEPA training is what makes it work stays weak. Section 7.10 confirms the comparison of versions on series that were not used to find it, and takes back the reading of `cfjepa` with the `embed` score as the best configuration. Sections 7.11 to 7.13 widen the family to 27 versions and the evaluation to nine measures without changing this verdict: several versions are ahead of the default on TSB-AD, each on particular kinds of series, and on univariate series no version beats a Mahalanobis distance of raw patches. Section 7.14 takes back part of what Section 7.9 added: run with the same protocol, PyOD's own `TimeSeriesOD` wrapper with `KNN`, `AutoEncoder` or `LOF` is significantly ahead of the default time-series detector on both the multivariate and the univariate series of TSB-AD, at a similar cost and without a GPU. "Competitive with the published detectors" remains true and is not a performance reason to add the detector to PyOD, which already has stronger detectors for this benchmark. Sections 7.15 and 7.16 change the second half of that for one setting: scored on whole windows (`score='window'`, version 0.6.0) the detector is ahead of PyOD's leading windowed detectors on the univariate series of TSB-AD and level with them on the multivariate ones, in tests fixed in advance. They do not change the first concern of this verdict: the same score on raw windows, without a network, is not separated from it, so the benchmark still does not show that the JEPA network is what makes the detector work. Section 7.17 adds the small benchmarks: the window scores lose to the default score on the synthetic series and win on SKAB, so the default stays `pred` and the window scores stay an option for data whose anomalies outlast a patch; and a Gaussian on raw patches, without a network, matches or passes the default detector on the synthetic series and on SKAB too.

---

## 2. The JEPA family: what we learned

### 2.1 Core idea

LeCun's 2022 position paper (*A Path Towards Autonomous Machine Intelligence*) proposes to learn world models by predicting in **embedding space** rather than reconstructing pixels or tokens. Two views of an input, `x` (context) and `y` (target), are embedded by encoders; a predictor maps the context embedding (plus a latent / conditioning variable) to the target embedding. Because the loss lives in representation space, the model is free to **discard unpredictable detail** (sensor noise, texture) and keep what is predictable (structure). That is also precisely why it is attractive for anomaly detection: an anomaly is a violation of learned structure, not a large pixel residual.

The central difficulty is **representation collapse**: the trivial solution where every embedding is constant makes the prediction error zero. All JEPA variants are defined by how they avoid it.

### 2.2 Variants studied

| Model | Modality | Context / target | Collapse prevention | Key facts |
|---|---|---|---|---|
| **I-JEPA** (Assran et al., CVPR 2023) | images | one large context block, 4 target blocks of patches | EMA target encoder + stop-gradient, narrow predictor | smooth-L1 latent loss; targets are *contextualised* patch embeddings of the full image |
| **V-JEPA / V-JEPA 2 / 2.1** (Meta 2024-2026) | video | spatio-temporal tube masking; V-JEPA 2-AC conditions on robot actions | EMA teacher | V-JEPA 2 predicts embeddings of later frames; used for planning via latent prediction |
| **TS-JEPA** "Joint Embeddings Go Temporal" (Ennadir, Golkar, Sarra; arXiv 2509.25449) | univariate series, 10 patches | uniform 70 % patch masking | EMA m = 0.998 only | 1-D CNN patch embedding + sin-cos positions, transformer encoder/predictor (dim 128, 2 heads), **L1** latent loss; evaluated on classification / forecasting, *not* anomaly detection |
| **T-JEPA** (Thimonier et al., ICLR 2025; arXiv 2410.05016) | tabular rows, one token per feature | a small feature subset as context (20-40 % in the code defaults), 4 target subsets drawn among the other features | EMA teacher (0.996 → 1) plus a learned **[REG] token**, without which the authors report an early collapse | post-norm Transformer whose output passes LayerNorm → Linear → LayerNorm; squared-L2 latent loss; evaluated on classification / regression (7 datasets) with supervised models on the embeddings; anomaly detection is named as future work |
| **CF-JEPA** (Lee & Sim, arXiv 2606.07031) | time series | mask-free: random crop as context, predict short/mid/long-horizon *future* representations with one linear predictor per horizon | EMA teacher (cosine from 0.983) + VICReg variance / covariance on pooled crop embeddings + a multi-scale invariance term across crops | dilated depthwise-convolution encoder, one embedding per time step, L1 loss on unit-normalised vectors; online encoder is higher-rank (use for classification), EMA encoder smoother (use for forecasting *and anomaly detection*, kNN on embeddings) |
| **MTS-JEPA** (He, Wen, Wang, Ma; arXiv 2602.04643; renamed SC-JEPA in v2) | multivariate series, next-window prediction | fine (5×20) and coarse (1×20 block-averaged) views of the next window | **soft codebook** (K=128 prototypes, τ=0.1) + batch-entropy + **reconstruction anchor** + EMA 0.996 | ablation: removing the codebook or reconstruction collapses to near-random; plain TS-JEPA "suffers from optimization instability" |
| **LeJEPA** (Balestriero & LeCun, arXiv 2511.08544) | images (60+ architectures) | multi-view invariance; predictor removed | **SIGReg**: Epps-Pulley test on random 1-D projections → N(0, I) | *no* EMA, *no* stop-gradient, one hyper-parameter λ = 0.05; proves isotropic Gaussian embeddings minimise worst-case downstream risk; training loss correlates ~0.85 Spearman with downstream accuracy (label-free model selection) |

### 2.3 Collapse-prevention mechanisms and what they mean for outlier detection

1. **EMA teacher + stop-gradient** (I-JEPA, TS-JEPA, automotive JEPA). Works, but the target scale drifts during training, so absolute prediction errors are not comparable across checkpoints (T-SAR-JEPA reports the mean score dropping from 6.89 to 0.45 after unfreezing the encoder, a 15× shift with no check that detection improved, consistent with partial collapse). Needs the momentum schedule as an extra knob.
2. **Codebook bottleneck + reconstruction** (MTS-JEPA). Robust but heavy (K, τ, five loss weights, a decoder), and the discrete codes blur small deviations, which is the wrong bias for subtle anomalies.
3. **SIGReg** (LeJEPA). Forces each random 1-D projection of the embeddings to be standard normal, which by Cramér-Wold means the embedding cloud is isotropic Gaussian. For OD this is ideal: (a) the latent prediction error has a fixed scale (a perfectly uninformative predictor has expected squared error 2 per dimension, a perfect one 0); (b) *distance to the Gaussian* is itself a calibrated anomaly score; (c) there is one knob. We adopt it.

One subtlety not covered by LeJEPA (which has no predictor and symmetric views): with *masked* prediction the encoder can cheat by making its own targets predictable, i.e. encoding each token from its neighbours rather than from its own value. SIGReg does not prevent that ("too invariant" regime noted by MADJEPA). We therefore keep a **stop-gradient on the targets** while still back-propagating SIGReg through the full-row embeddings, and offer an optional MTS-JEPA style **linear reconstruction anchor** (`recon_weight`).

---

## 3. Prior work on JEPA for anomaly / outlier detection

| Paper | Domain | Anomaly score | Result | Lesson |
|---|---|---|---|---|
| **MADJEPA** (Stoian et al., arXiv 2611.25194) | medical images, train on healthy only | 3 fused scores: I-JEPA latent error map (N=30 resampled masks), teacher-student distillation discrepancy, pseudo-anomaly classifier | image AUROC 82-97 on 6 BMAD datasets; I-JEPA-alone 65-89 | I-JEPA alone can "over-penalise unseen healthy structures or become too invariant to subtle pathologies"; **average many masks**, fuse scores with per-dataset weights |
| **T-SAR-JEPA** (arXiv 2606.05700) | SAR satellite amplitude stacks | L2 distance between predicted and actual ViT embedding of the next acquisition (K=7 context) | ROC-AUC 77.0 vs ≈50 for RX, PaDiM, linear AR, LSTM | latent one-step prediction error works where raw-space baselines fail; use **L2 for scoring even if trained with smooth-L1** ("preserves outlier magnitude"); no collapse safeguards → scale drift |
| **Online monitoring with JEPA embeddings** (arXiv 2602.09985) | automotive object tracks (nuScenes) | classical detector (ABOD, LOF, GMM) on max-pooled 32-d JEPA embeddings | TPR 52.9 % at 5 % FPR vs raw features "not able to solve the task" | **embeddings + classical OD** is a viable second route; L1 latent loss "more stable" |
| **CF-JEPA** (arXiv 2606.07031) | KPI / Yahoo series | kNN (k = 5) or Gaussian distance of EMA-encoder embeddings to training embeddings, threshold at mean + 4 sd | delay-adjusted F1 0.685 / 0.317 with kNN (tied best average rank of 10 self-supervised methods); second to TimesURL with Gaussian scoring; TS-JEPA is last of the ten under both | the *smoother* (EMA) encoder is the better one for AD |
| **MTS-JEPA** (arXiv 2602.04643) | MSL / SMAP / SWaT / PSM | *supervised* MLP on frozen code distributions (anomaly *prediction*) | F1 33.6 / 33.6 / 72.9 / 61.6 (best of 10) | collapse diagnostics matter; cross-domain pre-training transfers |
| **AV safety survey** (Comput. Ind. 2026) | autonomous vehicles | lists anomaly / intrusion detection as JEPA use-cases | survey | demand exists, no library implementation |
| **T-JEPA** (arXiv 2410.05016, ICLR 2025) | tabular (Adult, Higgs, Helena, Jannis, ALOI, California housing, MNIST) | none: representation learning, evaluated with supervised classifiers / regressors on the embeddings | downstream models improve; ResNet + T-JEPA has the best average rank in its Table 2 | the closest prior architecture to `JEPAOD` (feature tokens, masked latent prediction). It has no outlier score and no label-free evaluation. Section 7.5 runs its recipe as a detector |
| **τ-JEPA** (working paper on the Institut Louis Bachelier call-for-papers site) | tabular fraud detection | supervised classifiers on the pre-trained embeddings, according to its indexed abstract | abstract: embeddings help downstream fraud classifiers, most when labels are scarce | **not read in full** (the PDF is behind a login), so it is listed from its indexed title and abstract only and is not re-implemented here |

**Gap.** JEPA has reached tabular data with T-JEPA, but as representation learning for supervised tasks: neither T-JEPA nor τ-JEPA (as far as its abstract shows) scores rows without labels. We found no label-free tabular JEPA outlier detector, no PyOD/DeepOD-style implementation, and no time-series work that scores *timestamps* through the standard sliding-window protocols of PyOD / TSB-AD. All anomaly papers above except MTS-JEPA use the latent prediction error or embedding density, which is what JEPA-OD generalises. An earlier version of this report did not cite T-JEPA; that omission is corrected here (2026-11-21).

### 3.1 Relation to existing self-supervised OD methods

* **AutoEncoder / VAE (PyOD):** reconstruction error in *input* space; penalises unpredictable noise and generalises to anomalies. JEPA replaces the decoder with a latent predictor.
* **Masked-feature / internal-contrastive methods** (ICL, Shenkar & Wolf ICLR 2022; GOAD; NeuTraL-AD; SLAD in DeepOD): also split features into context/target but use *contrastive* objectives with negatives. JEPA-OD is the *regression-in-latent-space* counterpart with SIGReg instead of negatives, which scales to many masks and gives per-token calibrated errors.
* **Forecasting detectors (PyOD `LSTMAD`):** raw-space next-step error with a Mahalanobis fit on residuals. `TSJEPAOD(mask_mode='forecast')` is the latent-space analogue and additionally supports bidirectional ('block') context.
* **Deep SVDD / DIF / LUNAR:** one-class or isolation objectives on learned features; JEPA's objective is predictive, so the representation is shaped by *what is predictable*, not by a hypersphere.

---

## 4. JEPA-OD design

### 4.1 Tokenisation (one network for both data types)

| data | token | token input dim | count |
|---|---|---|---|
| tabular row with `d` features | one feature (or `ceil(d / max_tokens)` consecutive features when `d > max_tokens`, zero-padded) | 1 (or group size) | `T = min(d, max_tokens)`, default ≤ 64 |
| time-series window of `window_size` steps × `C` channels | a patch of `patch_len` steps, all channels flattened | `patch_len · C` | `P = window_size / patch_len` |

Each token gets its own affine embedding (`x_t W_t + b_t`, FT-Transformer style) plus a learned token-identity / position vector.

### 4.2 Architecture (`jepa_od/_nets.py::JEPACore`)

* **Encoder**: pre-norm Transformer, `n_layers=2`, `d_model=64`, 4 heads, GELU, **no final LayerNorm** (see 4.6).
* **Predictor**: narrow Transformer (`d_model/2`, 1 layer) fed with the encoded context tokens plus learnable *mask tokens* carrying the target positions (I-JEPA design).
* **Targets**: the same encoder applied to the *full* input (contextualised target embeddings, as in I-JEPA), gathered at the masked positions; `target_mode='ema'` swaps in an I-JEPA EMA teacher with LayerNorm'ed targets for comparison.
* Parameters: ≈ 70 k for the defaults, CPU-friendly (a 3 000-step series trains in ~4 s on a laptop CPU).

### 4.3 Masking

| mode | tabular | time series | use |
|---|---|---|---|
| `random` | random feature subset (default) | random patches | generic |
| `block` | – | one contiguous run of patches at a random position (default) | bidirectional context, detection |
| `forecast` | – | always the last patches | causal / online monitoring (T-SAR-JEPA, CF-JEPA style) |
| `mixed` | – | coin flip block / forecast per window | both behaviours in one model |

`mask_ratio = 0.3` by default (`1 ≤ m ≤ T−1` enforced). Training samples one mask per row per step; **inference uses a fixed, seeded mask set shared by all rows**: for block modes *every* block position is enumerated (complete, deterministic coverage), for `random` permutations are chopped into disjoint groups so every feature is masked about equally often (`n_mask_samples = 8`). This is MADJEPA's "average N masks" made deterministic, which PyOD needs for reproducible `decision_function`.

### 4.4 Training objective

```
L = (1 − λ) · MSE( Pred(Enc(x_ctx)), sg(Enc(x))_tgt ) + λ · SIGReg( Enc(x) )  [+ ρ · MSE(LinearDecoder(Enc(x)), x)]
```

* `sg` = stop-gradient on the targets (prevents the "make my own targets predictable" shortcut).
* `SIGReg` (`jepa_od/_sigreg.py`): 128 random unit directions resampled each step, Epps-Pulley statistic `N ∫ |φ̂(t) − e^{−t²/2}|² e^{−t²/2} dt` with 17 trapezoid knots on [−5, 5], computed **per token position** across the batch so every feature / patch embedding is individually pushed to N(0, I). λ = 0.05 (LeJEPA default).
* Optional reconstruction anchor ρ (`recon_weight`, default 0) and I-JEPA EMA alternative.
* AdamW-style weight decay 1e-4, cosine LR decay, gradient clipping 1.0, batch 64; 30 epochs for tabular data, and for time series 10 epochs over at most 5 000 randomly chosen training windows (a bounded gradient budget: longer transductive training on a long, contaminated series absorbs the anomalous regime, Section 7.2).

### 4.5 Scoring

1. **`pred`** (time-series default) – per-target-token squared latent error `e_j = mean_k (pred_jk − h_jk)²`, **z-normalised per token** with training mean / std (so an intrinsically unpredictable feature does not dominate; analogous to `LSTMAD`'s Mahalanobis on residuals), averaged over masked tokens and over the mask set.
2. **`embed`** – Mahalanobis distance of each contextualised token embedding to a Gaussian fitted on training embeddings (per-token mean, covariance shared across tokens), averaged over tokens. With SIGReg the training embeddings are close to a known Gaussian, which was the motivation for this score (Section 7.5 shows that on the tabular benchmark it is as good on an untrained network, so that shaping is not what makes it work there); for time series it is computed per patch and localises anomalies **without the temporal smearing** that prediction-based scores have.
3. **`combined`** (tabular default) – both components z-normalised with their training statistics and averaged (MADJEPA-style fusion, but label-free). On the ADBench sweep it beats either component alone; under distribution shift the `embed` term is fragile, so the time-series detector defaults to `pred`.

**Time-series mapping.** Each (window, mask, masked patch) error is assigned to the `patch_len` timestamps that patch covers and aggregated (`mean` default, `max` optional) over all windows with stride `step`. Timestamps never covered (e.g. the first `window_size − m·patch_len` in `forecast` mode) are filled with `threshold_`, exactly as PyOD's `TimeSeriesOD` / `LSTMAD` do.

### 4.6 Two failure modes discovered while building it

1. **Final LayerNorm saturation ⇒ inverted scores.** With a final LayerNorm on the encoder, an extreme standardised value (|x| ≫ 1) produces an embedding ≈ `normalize(W_t)`: constant for all large values. The predictor learns "if the context is saturated, predict the saturated direction", so outliers get *lower* latent error than inliers (mean ROC-AUC 0.29 over three seeds of PyOD's 2-feature `generate_data`, 600 training rows, default 30 epochs). Removing the final norm lets the residual stream keep input magnitude; SIGReg bounds the *normal* embeddings instead. With the final code the same setting gives a mean ROC-AUC of 0.87 without the norm (0.94 with 5 epochs), and the 20- and 300-feature toy problems reach 1.0. The first version of this fix measured 0.19 before and 0.98 after on an earlier iteration of the code; the figures here are the ones the committed code reproduces. Two features remain a weak case: KNN, IForest and AutoEncoder score 0.98 to 1.00 on the same data, and longer training lowers the JEPA score (0.94 at 5 epochs, 0.87 at 30). The same saturation appears for *shifted* time series: on SKAB, whose test files run in a different operating regime from the training recording, a final LayerNorm turns the `embed` score upside down (AUC 0.20) and halves the `pred` score (0.58 vs 0.83), see Section 7. This is a caveat for the SIGReg-trained network of `JEPAOD` / `TSJEPAOD` and is worth stating in the PyOD docstring. It is not general to latent-prediction scores: `TJEPAOD`, whose encoder output is normalised, does not show it on the same toy problem (Section 7.5).
2. **Pooled embeddings cancel.** The mean over tokens of an outlier's embeddings is *closer* to the origin than an inlier's (incoherent directions average out), so Mahalanobis on the pooled vector was anti-correlated with anomaly (AUC 0.17). Per-token Mahalanobis with a shared covariance solves it.

### 4.7 Complexity

Training `O(epochs · n · T² · d_model)`; inference `O(n · K · T² · d_model)` with `K` masks. With `max_tokens = 64` the attention cost is bounded regardless of `d`; a 6 000 × 300 PyOD unit-test dataset trains 5 epochs in ≈ 8 s on CPU.

### 4.8 JEPA versions of the time-series detector (`variant`)

*Added 2026-11-21.* `TSJEPAOD` is a family: `variant` selects the JEPA that trains the network. Masking, scores, model sizes, optimiser, training budget and the PyOD interface are the same for every version. Results: Section 7.7.

| `variant` | network | target and collapse prevention | training loss | source |
|---|---|---|---|---|
| `'lejepa'` (default) | per-patch linear tokenizer, learned positions, pre-norm encoder without a final norm, predictor half as wide as the encoder | one shared encoder, SIGReg | squared error | LeJEPA; this is the detector of Sections 4.1 to 4.5 |
| `'ijepa'` | the same network | EMA copy of the encoder (momentum 0.996 → 1), layer-normalised targets | squared error | I-JEPA; formerly `target_mode='ema'` |
| `'tsjepa'` | convolutional patch tokenizer shared by all positions, sinusoidal positions, pre-norm encoder with a final LayerNorm, predictor as wide as the encoder | EMA copy of the whole encoder, tokenizer included (0.998 → 1), layer-normalised targets | absolute error | TS-JEPA (Ennadir et al.), re-implemented from the paper and the defaults of its released code |
| `'tjepa'` | per-patch linear tokenizer, sinusoidal positions, one [REG] token, post-norm ReLU encoder whose output passes LayerNorm → Linear → LayerNorm | EMA copy of the whole encoder (0.996 → 1) | squared error | T-JEPA (Thimonier et al.), a tabular method, applied here to patch tokens |

What the versions do **not** take from their papers:

* **Masking.** All versions use the detector's `mask_mode` and `mask_ratio` (default: one block of 30 % of the patches), because the scores map masked patches back to timestamps. TS-JEPA masks 70 % of the patches at random, which is available as `mask_mode='random', mask_ratio=0.7` and is benchmarked in Section 7.7. T-JEPA's small context with four target subsets is not implemented for time series.
* **Sizes, optimiser, budget.** Width 64, 4 heads, 2 encoder layers, AdamW at 1e-3 with cosine decay, 10 epochs over at most 5 000 windows. TS-JEPA's paper uses width 128, 2 heads and batch size 32, and does not state the depth.
* **Scores.** None of the four papers defines an anomaly score. `pred`, `embed` and `combined` are computed as in Section 4.5 for every version, with the squared error for `pred` whatever the training loss.
* **Multivariate input.** TS-JEPA's reference tokenizer is univariate. Here the convolution takes the channels of a patch as its input channels, which is the same operation for one channel.

`encoder_norm=None` and `ema_momentum=None` resolve to each version's published value (no normalised output for `'lejepa'` and `'ijepa'`, as found in Section 4.6). `variant` replaces the former `target_mode` of `TSJEPAOD` (`'sigreg'` is `'lejepa'`, `'ema'` is `'ijepa'`); the scores of both are bit-identical to the previous code on the series we compared.
### 4.9 Twelve further versions

*Added 2026-11-22.* `JEPA_VERSIONS_SURVEY.md` lists the published JEPA recipes that fit this detector. Twelve of them are implemented as further values of `variant` (code: `jepa_od/_recipes.py`, `_variant_nets.py`, `_regs.py`; results: Section 7.8). Each is written from its paper, not from released code. The column "ours" names every constant or step that the paper does not fix and that was therefore set here, before any benchmark was run. All constants can be overridden with `variant_params`.

| `variant` | source | network | target and collapse prevention | training loss | ours |
|---|---|---|---|---|---|
| `'vjepa'` | V-JEPA, arXiv 2404.08471 | as `'ijepa'` | EMA 0.998 → 1, layer-normalised targets | absolute error | nothing |
| `'vjepa21'` | V-JEPA 2.1, arXiv 2603.14482 | `'ijepa'` network; the layer-normalised outputs of up to four encoder depths (two at the default depth) are fused by an MLP; the predictor returns one prediction per depth for every patch | EMA held at 0.99925 | absolute error on the hidden patches plus the visible patches weighted 0.5 / sqrt(distance to the nearest hidden patch), at every depth | the weight of the visible patches is ramped up over the first half of training (the paper ramps it, shape not given); the depths are averaged |
| `'cjepa'` | C-JEPA, arXiv 2410.19560 | `'ijepa'` network plus a two-layer projector | EMA 0.996 → 1, plus VICReg (weights 25 / 25 / 1, overall 0.001) on the projected mean context embeddings | squared error | the two views are two mask draws of the same window (the paper: the mask blocks of one image), so a step has two passes |
| `'sjepa'` | stochastic-latent JEPA, arXiv 2611.09302 | `'ijepa'` network; a Gaussian latent (prior from the context, posterior from context and target) is given to the predictor as a prefix token | EMA 0.996 → 1 | squared error plus KL(posterior ‖ prior) | KL weight 1, latent size `d_model / 4`, scoring with the prior mean |
| `'salt'` | SALT, arXiv 2509.24317 | student: `'lejepa'` network; teacher: its own tokenizer and encoder with a reconstruction decoder | the teacher is trained first, then frozen; its layer-normalised outputs are the targets; no regulariser | stage 1 (2 of 10 epochs): squared error on the values of the hidden patches; stage 2 (8 epochs): absolute error | rounding of the 1 : 5 split; `embed` uses the student |
| `'vicreg'` | EB-JEPA, arXiv 2602.03604 | `'lejepa'` network | one shared encoder; VICReg variance (weight 1) and covariance (weight 80) per patch position | squared error | the stop-gradient on the targets is kept as in `'lejepa'` (EB-JEPA has none); no projector |
| `'kerjepa'` | KerJEPA, arXiv 2512.19605 | `'lejepa'` network | one shared encoder; closed-form Cramér-Wold MMD to N(0, I) at weight 7.5, bandwidth by Silverman's rule; targets standardised by running estimates of the embedding mean and variance | squared error | momentum 0.99 of the running estimates |
| `'lpjepa'` | Rectified LpJEPA, arXiv 2602.01456 | `'lejepa'` network with a ReLU on the encoder output | one shared encoder; RDMReg to a rectified Laplace distribution (p = 1, no shift) | squared error | weight 5 (the ratio of the released code's two weights); `sigreg_slices` projections |
| `'lambdajepa'` | lambda-JEPA, arXiv 2609.35288 | `'lejepa'` network | one shared encoder; SACReg over all patch embeddings of the batch | squared error | weight 1 (the paper calibrates its weights per model) |
| `'lenepa'` | LeNEPA, arXiv 2607.00958 | one linear patch embedding, a causal Transformer, a projector (MLP with batch norm, 64-d output) | no EMA, no stop-gradient; SIGReg for every window over its own patches, on the projected input and output of the Transformer, at weight 20 | summed squared error between the projected output at patch t and the projected embedding of patch t + 1 | learned positions (the paper: rotary), projector width |
| `'lewm'` | LeWorldModel, arXiv 2603.19312 | a per-patch MLP encoder and a causal Transformer predictor | no EMA, no stop-gradient; SIGReg over the batch at every patch position, weight 0.1 | squared error to the embedding of the next patch | **no action input** (the paper reports no such run); an MLP per patch where the paper has a ViT per frame |
| `'cfjepa'` | CF-JEPA, arXiv 2606.07031 | five blocks of dilated depthwise convolutions (kernels 3, 9, 15) with one embedding per time step; three linear predictors | EMA of the encoder, cosine schedule from 0.983; VICReg variance and covariance (0.081, 0.076) on the mean crop embeddings; multi-scale invariance across four crops (1.101) | absolute error between unit-normalised predictions and targets of three forward zones, with a weight that falls to zero over the epochs | a prediction is average-pooled along time to its zone's length (not specified in the paper); one crop position per crop and step for the whole batch |

For all twelve:

* **Sizes, optimiser, budget** are the detector's (Section 4.8). The CF-JEPA encoder is 64 wide where the paper has 256 / 320.
* **Masking.** The nine versions that hide patches use the detector's `mask_mode` and `mask_ratio`. `'lenepa'`, `'lewm'` and `'cfjepa'` hide nothing and ignore both.
* **Scores.** `pred` is the squared latent prediction error of the hidden patches, as for the first four, with two exceptions: for `'lenepa'` and `'lewm'` it is the error of predicting each patch from the patches before it, and the first patch of a window gets none; for `'cfjepa'` the leading patches are the context (about 40 % of a window of 50 or more time steps, the middle of the paper's crop range) and every later patch gets the mean absolute error of its time steps. `embed` is the Mahalanobis distance of the patch embeddings: target-encoder embeddings for the EMA versions, the student's for `'salt'`, the Transformer output for `'lenepa'`, the per-patch embeddings for `'lewm'`, and the EMA encoder's per-time-step embeddings averaged within a patch for `'cfjepa'` (CF-JEPA's own protocol also scores with the EMA encoder).
* **Not implemented** from the survey: MTS-JEPA / SC-JEPA (codebook and a supervised head), CHARM (text descriptions), the ECG, EEG and audio models (per-channel tokens), Var-JEPA (a variational model with decoders), UR-JEPA.

### 4.10 Ten more versions

*Added 2026-11-25 (version 0.5.0).* A second pass over the larger of the two curated paper lists of `JEPA_VERSIONS_SURVEY.md` (404 entries on 2026-11-25) looked for recipes the first pass had judged from their titles only: 24 abstracts and the method sections of 11 papers were read (from the arXiv HTML pages; appendices mostly not). Ten recipes are implemented as further values of `variant` (code: `jepa_od/_recipes2.py`, `_variant_nets2.py`; results: Section 7.11). They exist in the prototype only, not in the PyOD branch. The rules are those of Section 4.9: written from the paper, constants as published, and every choice the paper leaves open named under "ours" and fixed before any benchmark run (commit 2bea204).

| `variant` | source | network | target and collapse prevention | training loss | ours |
|---|---|---|---|---|---|
| `'ststjepa'` | STST-JEPA, arXiv 2607.06629 (EEG) | `'lejepa'` network; a projection head `W2 GELU(W1 LayerNorm(.))` on the predictor output; a reconstruction head | the targets are the outputs of an **EMA copy of the tokenizer** (0.9996 → 0.9999); the encoder has no EMA twin | squared error to the EMA tokenizer's output of the hidden patches, plus 0.35 × smooth L1 between the values of the hidden patches and their reconstruction from the predictions | the momentum rises over the whole training (the paper: over 12,000 steps, then held); the detector's predictor and patch tokens (the paper: a cross-attention predictor and per-channel patches pooled by attention) |
| `'hepa'` | HEPA, arXiv 2605.11130 (event prediction in time series) | one linear patch embedding, sinusoidal positions, a causal Transformer; the predictor is a two-layer MLP of the causal summary and the horizon | the target of an interval is the **same encoder** without the causal mask on that interval alone, attention-pooled; no EMA, no stop-gradient; SIGReg on the predictions | 0.9 × absolute error + 0.1 × SIGReg | the horizon enters as a learned embedding added to the summary; four (split point, horizon) pairs per step, the horizon log-uniform up to the end of the window; interval positions restart at zero; no per-context instance normalisation |
| `'subjepa'` | Sub-JEPA, arXiv 2605.09241 | `'lewm'` network | SIGReg in frozen row-orthonormal random subspaces (QR of Gaussian matrices), over all patch embeddings of the batch, weight 0.1 | squared error to the embedding of the next patch | the subspace dimension of the paper is kept (6: its 32 subspaces at 192 dimensions), which gives 11 subspaces at 64 dimensions; no action input |
| `'straight'` | temporal straightening, arXiv 2603.12231 | `'lewm'` network | a stop-gradient on the target, nothing else | squared error to the embedding of the next patch plus 0.1 × (1 − cosine of two consecutive embedding differences) | no action input |
| `'motionjepa'` | MotionJEPA, arXiv 2609.23881 | `'lewm'` network, an encoder of the difference of two consecutive patches, and a predictor of that embedding from the two patch embeddings (two-layer MLPs) | no EMA, no stop-gradient; DISReg: 0.25 SIGReg(z) + 2 SIGReg(d) + 0.5 MSE(d, predicted d) | DISReg plus the squared error to the embedding of the next patch | patches in place of video frames; SIGReg per patch position as in `'lewm'`; module sizes |
| `'njepa'` | N-JEPA, arXiv 2507.15216 | `'ijepa'` network and a second predictor with its own parameters and mask token | EMA 0.996 → 1, layer-normalised targets | smooth L1 of both predictions to the targets plus the squared error between them; the second predictor's mask tokens carry Gaussian noise with ln σ ~ N(−1.2, 1.2²) | one noise level per window (the paper: per mask block, four blocks per image); the three terms weighted equally |
| `'gmmjepa'` | GMM-anchored JEPA, arXiv 2602.09040 (speech) | `'ijepa'` network and a linear cluster head | EMA 0.996 → 1; a diagonal Gaussian mixture fitted once on the patches gives frozen soft targets for the cluster head | squared error plus w × KL(mixture posterior ‖ cluster head) at the hidden patches, w falling linearly from 1 to 0.01 | 32 components fitted on at most 10,000 patches (the paper: 1024 on log-mel frames); the head reads the predictor's output; no noise or mixing augmentation; the momentum |
| `'variational'` | VJEPA, arXiv 2601.14354 | `'ijepa'` network with a second output for a log-variance | EMA 0.996 → 1 | negative log-likelihood of a sample of the target distribution under the predicted diagonal Gaussian, plus β × KL(target distribution ‖ N(0, I)) | most of it: the paper is a framework without fixed networks or constants. Target distribution: a Gaussian of standard deviation 0.1 around the EMA target; the KL term acts on the online encoder's embeddings (the EMA branch has no gradient); β = 0.01 |
| `'phijepa'` | PhiJEPA, arXiv 2611.27516 | `'ijepa'` network and a token-wise MLP (width 8/3 of the model width) | EMA 0.996 → 1 | cosine distance (2 − 2 cos) of the predictor's output to the target of an **independently corrupted** view, plus 0.5 × the cosine distance of the MLP's output to the target of the clean view | the corruptions of a series (gain and offset per channel, a three-point moving average, additive noise) and their strengths; the momentum; the detector's masking |
| `'harjepa'` | HAR-JEPA, arXiv 2607.16350 (wearable sensors) | `'ijepa'` network with EMA targets that are **not normalised** | EMA 0.996 → 1; on the predictions: variance hinge with threshold 0.5 (weight 5), squared off-diagonal correlations (0.2), and a norm term (‖z‖ − τ)² with τ = 1 + 0.3 (√d − 1) (0.1) | smooth L1 plus the three terms | dispersion 0.3 (the paper's best for its Transformer encoder); the paper's variance and covariance terms on the targets are left out (no gradient under an EMA target); the momentum's start |

For all ten:

* **Sizes, optimiser, budget** are the detector's (Section 4.8).
* **Masking.** Six versions hide patches with the detector's `mask_mode` and `mask_ratio`. `'hepa'`, `'subjepa'`, `'straight'` and `'motionjepa'` hide nothing and ignore both, like `'lenepa'`, `'lewm'` and `'cfjepa'`.
* **Scores.** `pred` is the squared latent prediction error of the hidden patches, with these exceptions: for `'variational'` it is the negative log-likelihood of the EMA target under the predicted Gaussian, so a patch the model expects to be hard to predict is penalised less; for `'phijepa'` it is the cosine distance of the second stage to the clean target, from uncorrupted input; for `'subjepa'`, `'straight'` and `'motionjepa'` it is the next-patch error of `'lewm'`; for `'hepa'` every interval of 1, 2, 4 and 8 patches that starts after the first patch is predicted and a patch gets the mean absolute error of the intervals that contain it. `embed` is the Mahalanobis distance of: the encoder's embeddings for `'ststjepa'`, the causal summaries for `'hepa'`, the per-patch embeddings for the three versions on the `'lewm'` network, and the target encoder's embeddings for the five EMA versions (not normalised for `'harjepa'`).
* **Untrained controls.** `'subjepa'`, `'straight'` and `'motionjepa'` add buffers or modules to the `'lewm'` network without changing its initialisation, so their zero-epoch scores are those of `'lewm'` (a unit test checks it).
* **Read and not implemented.** SC-JEPA (MTS-JEPA, arXiv 2602.04643), the one JEPA built for anomalies in multivariate series, was left out here with the remark that the text read gives none of its loss weights. That was wrong: they are in the paper's Appendix B.1, which had not been read. It is implemented since version 0.5.1 (Section 4.11). W-JEPA (wavelet tokens that cover different time spans), Flow-JEPA, DSeq-JEPA, Gaussian Joint Embeddings, LEF-JEPA and SADL need more than a recipe change. "Gaussian Embeddings" (arXiv 2510.05949) proposes an outlier *score* from the encoder's Jacobian, not a version; it is not implemented (one Jacobian per window).

### 4.11 SC-JEPA (`scjepa`)

*Added 2026-11-28 (version 0.5.1).* SC-JEPA (He et al., arXiv 2602.04643; its first version is named MTS-JEPA) is the one JEPA of the survey that its authors built for anomalies in multivariate series. It is the 27th value of `variant` (code: `SCJEPA` in `jepa_od/_recipes2.py`, `SCJEPACore` in `_variant_nets2.py`; results: Section 7.13).

**The paper's method.** From the current window of 100 time steps the model predicts the next, non-overlapping one. Every variable is processed on its own; variables with zero variance in training are removed, and each window is normalised per variable (RevIN). A window is cut into five patches of 20 steps. A shared encoder embeds the patches; a soft codebook turns every embedding into a distribution over 128 prototypes (softmax of cosine similarities at temperature 0.1) and into the expected prototype. Two predictors read the code distributions of the current window: a fine one returns the code distributions of the five patches of the next window, a coarse one (a learned query attending to the history) the code distribution of one coarse view of the next window, its average over every five time steps. EMA copies of the encoder and the codebook (decay 0.996) give the targets. A decoder reconstructs the current window from its expected prototypes. The loss is

`1.0 (KL_fine + 0.1 MSE_fine) + 0.5 KL_coarse + 1.0 L_emb + 0.25 L_com + 0.005 E[H(p)] − 0.01 H(E[p]) + λ_r L_rec`, with λ_r falling linearly from 0.5 to 0.1.

For anomaly prediction the paper freezes the encoder and codebook and trains an MLP on labels, on the code distributions max-pooled over the variables.

**What `scjepa` takes from the paper:** all of the above objective with its constants, the processing of one variable at a time, the removal of constant variables, the normalisation, the codebook, the two predictors, the EMA targets and the reconstruction.

**What is ours:**

* The two halves of the detector's window stand for the paper's two consecutive windows. At the defaults that is five patches of ten time steps each, where the paper has five patches of twenty.
* The tokenizer is an MLP per patch (the paper: a residual CNN), positions are sinusoidal, the decoder is linear, and the normalisation has no learned affine map. Sizes, optimiser and budget are the detector's (64 dimensions and two layers where the paper has 256 and six; 10 epochs where it has up to 100).
* The scores, since the paper has a supervised classifier instead. `pred` of a patch of the second half is, per variable, the training's predictive terms (the KL divergence of its code distribution, 0.1 times the squared error of its expected prototype, 0.5 times the coarse KL divergence of its window), and the largest value over the variables. The patches of the first half get none. `embed` is the Mahalanobis distance of the EMA branch's code distributions (128 values per patch, the largest probability over the variables for every code), the features the paper gives its classifier.

One consequence of the paper's normalisation matters for the results: each half is normalised by its own mean and standard deviation, so a level or scale that differs from the training data, or between the two halves, never reaches the network. `variant_params={'instance_norm': False}` switches the normalisation off; that is an ablation, not the paper's method.

### 4.12 Seven versions from papers of November 2026

*Added 2026-12-06 (version 0.7.0).* A third pass looked for JEPA papers that appeared after the second one. Two sources were read on 2026-12-06: the larger curated list of `JEPA_VERSIONS_SURVEY.md` (422 entries, 404 on 2026-11-25; 60 of them with arXiv numbers of November or December 2026) and arXiv's own listing of papers that name JEPA, back to 16 November 2026 (88 papers; the days before were not reached). For 86 of the 88 the abstract was read, as a summary of two sentences on the method, and for ten papers the method section. Seven recipes are implemented as further values of `variant` (code: `jepa_od/_recipes3.py`, `_variant_nets3.py`, new terms in `_regs.py`; results: Section 7.18). The rules are those of Sections 4.9 and 4.10: written from the paper, constants as published, and every choice the paper leaves open named under "ours" and fixed before any benchmark run. ReJEPA and LiND-JEPA were read from the text of their PDF files; SVReg and SADL from the arXiv HTML pages, with a second read of the formulas; Re-JEPA, MADJEPA and JEPA-HITS from the HTML pages, their appendices partly through summaries.

| `variant` | source | network | target and collapse prevention | training loss | ours |
|---|---|---|---|---|---|
| `'logcosh'` | ReJEPA, arXiv 2611.31910 (latent world models) | `'lewm'` network | as `'lewm'`: no EMA, no stop-gradient, SIGReg at weight 0.1 | the element-wise `log cosh` of the next-embedding error in place of its square: quadratic for small residuals, linear for large ones, no threshold | nothing but the choice of the base: the paper applies the loss to LeWorldModel, temporal straightening and V-JEPA 2.1, and this version is its LeWorldModel case. The paper keeps the squared distance at inference, and so does the score |
| `'lindjepa'` | LiND-JEPA, arXiv 2611.40543 (latent world models) | `'lewm'` network with the embedding split in two: the first quarter follows **one learned linear map** (initialised to the identity), the rest gets an **additive update** from the causal Transformer, which reads only that part | no EMA, no stop-gradient; on the linear part a squared variance hinge (threshold 1, weight 0.10) and a penalty on off-diagonal correlations (0.01); SIGReg on the nonlinear part (0.09) | squared error to the embedding of the next patch plus the three terms | no action input, so the paper's map `K0 + sum a_i K_i` is `K0` alone; a quarter of the embedding for the linear part (48 of 192 in the paper, on three of its four tasks); the Transformer sees the whole window so far, as that of `'lewm'` here (three steps in the paper) |
| `'svreg'` | Slow SVReg, arXiv 2611.35007 (latent world models) | `'lewm'` network with a **gated residual predictor**: the prediction is the current embedding plus a learned gate per dimension (initialised at 0.1) times the Transformer's output | no EMA, no stop-gradient, no SIGReg; **SVReg**, a one-sided floor of 1 on the standard deviation of the embeddings along random directions | squared error to the next embedding, plus λ × SVReg, plus 1 × a variance-normalised slowness term on the last eighth of the embedding | λ = 10 (the paper sets it per task, between 1 and 100; 10 is the value of its sensitivity figure); the floor is taken over all patch embeddings of a batch and along `sigreg_slices` directions (the paper gives neither); no action input |
| `'sadl'` | SADL, arXiv 2611.21596 | `'lewm'` network with a **projector** (an MLP with batch normalisation) between the per-patch encoder and the predictor: the encoder output is `h`, the projector output `z` | no EMA, no stop-gradient; SIGReg on `z` at weight 0.03 (the paper's Demand Regularizer) and the **Supply Regularizer** on `h` at weight 0.01: a penalty when `h` is less spread out, or passes less of itself on to `z`, than the regularised `z` demands (α = 0.5, γ = 9, ρ = 0.001) | squared error to the next `z`, plus the two terms | the projector's size (twice the width, one hidden layer); the supply term over all patch embeddings of a batch in batch-time order, as the paper flattens sequences; the determinant of the transmission term is taken of a similar matrix, which avoids matrix square roots and gives the same value |
| `'hitsjepa'` | JEPA-HITS, arXiv 2611.02489 (industrial sensor series) | `'ijepa'` network whose predictions are layer-normalised | EMA from 0.99; VICReg variance and covariance terms | Huber loss between layer-normalised predictions and targets, plus the anti-collapse term at weight 1, plus 0.1 × the L1 distance between `log(1 + abs(rFFT))` of the predicted and the target embeddings | much: the paper gives neither the Huber threshold (1 here), nor the schedule of the momentum (linear to 1), nor the axis of the Fourier transform (here: along the hidden patches of a window, in their order of time), nor the form of the anti-collapse term (here: VICReg's two terms on the online embeddings of the visible patches); it sets the weight of the spectral term per domain (0.01 to 1.0). The paper feeds every channel on its own through one encoder; the patches here hold all channels |
| `'rejepa'` | Re-JEPA, arXiv 2611.27299 (surface EMG) | the network of `'vjepa21'` (targets at several depths, one predictor head per depth, predictions for visible patches too) plus a fusion of the predictions and **two decoders** for the Fourier log-amplitudes and the unit-circle phases of every hidden patch and channel | EMA 0.996 → 1, layer-normalised targets; variance and covariance terms on the predictions at 0.001 and 0.0001 | smooth L1 of the hidden patches at every depth; 0.5 × the same on the visible patches, divided by the square root of the distance to the nearest hidden patch; smooth L1 of the log-amplitudes; a cosine loss of the phases weighted by the relative amplitude (capped at 4); the auxiliary terms ramped up over the first 2.5 % of training | every Fourier bin but the constant one is reconstructed (the paper keeps 20 to 850 Hz of 100 ms patches at 2 kHz); the decoders have the depth of the predictor (three blocks in the paper); the phase predictions are normalised to the unit circle; the distance to a hidden patch counts patches in time only (the paper: channels and time, with one channel per token) |
| `'madjepa'` | MADJEPA, arXiv 2611.25194 (anomaly detection in medical images) | `'ijepa'` network, a **student** of half the depth with its own patch embedding, and a classifier on the mean-pooled target embeddings (128 hidden units) | EMA 0.996 → 1 | three stages: (1) I-JEPA with a smooth L1 loss; (2) the student learns to reproduce the frozen target encoder on unmasked windows (squared error); (3) the classifier learns to tell training windows from pseudo-abnormal ones (cross-entropy) | the split of the epochs (0.4 / 0.5 / 0.1, each stage at least one epoch; the paper trains stage 2 longer than stage 1 and gives no length for stage 3); **the pseudo-abnormal windows**, which the paper makes by inpainting with a generative image model: here, in one to three random segments, the values are replaced by those of another window of the batch, shifted by 0.5 to 2 standard deviations; training from scratch (the paper starts from DINOv3 and I-JEPA weights) |

For all seven:

* **Sizes, optimiser, budget** are the detector's (Section 4.8).
* **Masking.** `'hitsjepa'`, `'rejepa'` and `'madjepa'` hide patches with the detector's `mask_mode` and `mask_ratio`. The other four hide nothing and ignore both, like `'lewm'`.
* **Scores.** `pred` is the squared latent prediction error (of the next patch for the four versions on the `'lewm'` network, of the hidden patches for `'hitsjepa'` and, at the last depth, for `'rejepa'`), with one exception: for `'madjepa'` it is the paper's weighted sum of three parts, the prediction error of stage 1, the squared distance between student and target encoder at the patch, and the classifier's probability for the window, at weights 0.45 / 0.45 / 0.10. The paper sets these weights per dataset with labels (these are its values for two of six datasets) and scales every part to [0, 1] per image; here every part is standardised with its mean and standard deviation on the training windows. `embed` is the Mahalanobis distance of the per-patch embeddings (`z` for `'sadl'`), as for the versions they build on.
* **Untrained controls.** `'logcosh'` is the `'lewm'` network, so its zero-epoch scores are those of `'lewm'` (a unit test checks it). The other six have their own networks. With zero epochs every stage of `'madjepa'` is skipped, and its score is the sum for random networks.
* **A hook.** A recipe can now train further stages after the main loop (`Recipe.finish`); `'madjepa'` uses it.
* **Names.** Two of the papers have nearly the same name: `'rejepa'` is Re-JEPA (EMG, arXiv 2611.27299) and `'logcosh'` is ReJEPA (bounded predictive regulation, arXiv 2611.31910).
* **Read and not implemented.** Func-JEPA (arXiv 2611.19542) embeds symbolic functions with an exact function-space inner product as target geometry, which a series does not have. Market-Conditioned JEPA (2611.13572) conditions the predictor on the mean target of the other assets of a panel observed at the same times. BRepJEPA (2611.35067) is for CAD graphs; the part of its recipe that would carry over (EMA targets averaged over depths, SIGReg on the online embeddings) combines what `'vjepa21'` and `'lejepa'` already have. SADL was left out of 0.5.0 because the `'lewm'` network has no projector; it is added here with one.
* **Judged from the abstract only.** About seventy of the 88 papers are about planning with a trained world model, action-conditioned models, images, video, text or graphs. Not read beyond the abstract, though a recipe may be in them: "Planning as Likelihood Evaluation" (2611.39990, a predictor trained by denoising score matching), PACE-WM (2611.27173, several horizons predicted in parallel), ActField (2611.30659, continuous-time latent dynamics) and Mid-JEPA (2612.03235, midpoint prediction). Of the older papers that the survey lists as known from their titles, none was read in this pass.

### 4.13 Three versions from papers of November and December 2026

*Added 2026-12-10.* A fourth pass looked for JEPA papers that appeared after the third one. arXiv's listing of papers that name JEPA was read on 2026-12-10 for the papers published since the third pass: 20 papers (arXiv 2612.06840 to 2612.14476), judged by their abstracts. Of these 20 and of the four papers that the third pass had set aside after their abstracts (Section 4.12, last item), the method section was read for six, from the arXiv HTML pages. Three recipes are implemented as further values of `variant`, 37 in all (code: `jepa_od/_recipes4.py`, `_variant_nets4.py`; results: Section 7.19). The rules are those of Sections 4.9 and 4.10: written from the paper, constants as published, and every choice the paper leaves open named under "ours" and fixed before any benchmark run. All three papers train on videos with actions. Here a patch of the window takes the place of a frame and there are no actions, as for `'lewm'`; a per-patch encoder (that of `'lewm'`) gives one embedding per patch.

| `variant` | source | network | target and collapse prevention | training loss | ours |
|---|---|---|---|---|---|
| `'midjepa'` | Mid-JEPA, arXiv 2612.03235 (goal-conditioned control from offline trajectories) | the per-patch encoder and a **midpoint predictor**, `M(u, v) = (u + v) / 2 + b([u; v])`, where `b` is an MLP with two hidden layers, layer normalisation and GELU. No Transformer: the predictor reads two embeddings only, so `n_heads`, `n_layers` and `pred_layers` are not used | no EMA; stop-gradient on the embedding of the real middle patch; SIGReg on the real embeddings at weight 0.09 | `M` is applied to the two ends of an interval, then recursively to `(u, M(u, v))` and `(M(u, v), v)` until neighbouring patches are reached (the paper's Algorithm S1; predicted ends are not detached); squared error at every node, averaged over the nodes of a depth and then over the depths | **the action heads are left out**: the paper adds the errors of predicting the first action and the sum of the actions of every interval, which is what it calls its supervision, and a series has no actions. The interval of a training step (one per batch; length uniform in 2 to `n_tokens - 1` patches, start uniform; the paper draws 8 to 1023 frames from bins of doubling width); the width of the hidden layers (4 × `d_model`; 512 for 192 dimensions in the paper); SIGReg over the batch at every patch position, as for `'lewm'` |
| `'dpc'` | Denoising Predictive Coding, arXiv 2612.07941, its forecasting case (the case without action tokens) | the per-patch encoder **with a final layer normalisation**; a Transformer over two copies of the window, a clean stream and a noisy stream in which every latent is mixed with Gaussian noise, `(1 - τ) z + τ ε`. A clean patch attends to the clean patches up to itself, a noisy patch to the clean patches before it and to itself (the paper's Eq. 2 with one patch per block). A head estimates the clean latent of every noisy patch; a second head (the skip head, training only) estimates the latent `k` patches ahead of an anchor | no EMA, no regulariser. The noisy copies and the targets are built from latents without gradient, so the encoder learns only as context of later patches (the paper's context-only gradient). The paper's slow target encoder, which it adds for robot data only, is not used | the flow-matching loss of the estimate turned into a velocity, `‖(z^τ - ẑ) / max(τ, τ_min) - (ε - z)‖²`, at weight 1, plus the same for the skip head at weight 1; `τ` from a logit-normal distribution with shift 13 | **the layer normalisation of the latents**, added after the check on a toy series named in the plan (without it the latents were about six times smaller than the unit noise, and the loss stayed at the level of predicting the mean); `τ_min` = 0.05 (the value of the method the paper follows for this conversion; the paper gives none); the offset `k` (one per batch, uniform in 1 to `n_tokens - 1`); the two heads, which with one token per patch are MLPs on the noisy latent, the backbone output and an embedding of the noise level (a small Transformer decoder with adaptive layer normalisation in the paper); training from scratch (the paper starts from DINOv3 weights and reports that training from scratch also works) |
| `'scorejepa'` | "Planning as Likelihood Evaluation", arXiv 2611.39990 (its model S-JEPA; planning with a frozen or jointly trained video encoder) | the per-patch encoder and an EMA copy of it; a **conditional denoiser**: one Transformer reads the embeddings of `k` context patches (1 to 3, drawn per batch) and the noised target representation of the patch `h` patches ahead (1 to 5, drawn per batch), `sqrt(ᾱ) x + sqrt(1 - ᾱ) ε` on a variance-preserving schedule of 1000 levels with linear `β` from 0.0001 to 0.02, and returns an estimate of the clean target. A sinusoidal embedding of the level and a learned one of the horizon are added to every token | targets from the EMA encoder (rate 0.999, fixed), standardised per dimension; a variance hinge `max(0, 1 - std)` on the online context embeddings at weight 0.1 (the paper's recipe for a jointly trained encoder; its runs use 0.1 and 1.0) | squared error of the estimate of the clean target (not of the noise); half of each batch draws its level from the upper 30 % of the schedule, the other half from all levels | **no action and no language input**; one learning rate for encoder and predictor, the detector's (the paper starts from a pretrained encoder and trains it 50 to 500 times more slowly than the predictor); the standardisation of the targets by the statistics of the batch, with running averages afterwards (the paper estimates them from 60 batches); the weights of the two levels of the score (below) |

For all three:

* **Sizes, optimiser, budget** are the detector's (Section 4.8).
* **Masking.** None of the three hides patches; `mask_mode` and `mask_ratio` are ignored, as for `'lewm'`.
* **Scores.** `pred` is, for `'midjepa'`, the squared error of the predicted embedding of every patch but the first and the last of a window, in the tree over the whole window (so a window needs at least three patches, and the first and the last patch of a series get no `pred` score). For `'dpc'` every patch but the first is denoised from pure noise (`τ = 1`, one fixed draw), which is the model's prediction of that latent from the patches before it in one jump, and `pred` is the squared distance of the estimate to the encoded latent; the paper has no anomaly score, and its planner uses a one-jump prediction in the same way. For `'scorejepa'` `pred` is the paper's energy (its Eq. 4) read at the observed next patch in place of a goal: the target representation of a patch is noised at the levels 500 and 800, the paper's levels for planning, with one fixed draw per level, and the squared errors of the denoiser, given up to three patches before it, are added with the weights of a rectangle rule for the paper's truncated likelihood bound (half the width of each level's interval of the signal-to-noise ratio; the paper names a two-point quadrature without its weights). `embed` is the Mahalanobis distance of the per-patch embeddings, as for `'lewm'`.
* **Untrained controls.** Each of the three has its own network and so its own zero-epoch control. The untrained midpoint predictor of `'midjepa'` is close to the mean of the two ends, so its untrained `pred` score is close to the curvature of the path of random embeddings.
* **Names.** The paper of `'scorejepa'` calls its model S-JEPA; `'sjepa'` is the stochastic-latent JEPA of arXiv 2611.09302 (Section 4.9).
* **Read and not implemented.** ActField (arXiv 2611.30659) models latent dynamics as a vector field integrated over time; it is built on a frozen pretrained encoder whose features it reconstructs, and the part of the field that is its own is the action term. PACE-WM (2611.27173) predicts several future embeddings in parallel from the current embedding and a memory of executed actions; without actions its predictor has only the current embedding to read. The Wireless World Model (2612.14476) regularises its embeddings with a kernel computed from a user's trajectory, speed and carrier frequency.
* **Judged from the abstract only.** PAST-WM (2612.06840) needs actions and language; CALI (2612.07779) needs views with visual distractors and actions; GT-JEPA (2612.11450) is a tabular model that needs the rows mapped to groups of an ontology; LURIA (2612.09329) learns from cognitive test scores. The other 13 of the 20 papers are about planning with a trained world model, its evaluation, or other subjects.

### 4.14 Four versions from papers of the middle of December 2026

*Added 2026-12-15.* A fifth pass looked for JEPA papers of the week after the fourth one. The arXiv interface was asked on 2026-12-15 for the newest papers under 18 search terms around JEPA, latent prediction and latent world models, and one of the two curated lists of `JEPA_VERSIONS_SURVEY.md` was read for entries of December. Papers submitted from 7 to 14 December (up to arXiv 2612.22806) were judged by title and abstract, and for ten the method section was read from the arXiv HTML pages. Four recipes are implemented as further values of `variant`, 41 in all (code: `jepa_od/_recipes5.py`, `_variant_nets5.py`; results: Section 7.21). The rules are those of Sections 4.9 and 4.10: written from the paper, constants as published, and every choice the paper leaves open named under "ours" and fixed before any benchmark run.

| `variant` | source | network | target and collapse prevention | training loss | ours |
|---|---|---|---|---|---|
| `'glimpse'` | GLIMPSE, arXiv 2612.22218 (an encoder of gaze and pupil series) | the samples of the hidden patches are replaced by **a learned value per channel before the tokenizer**, and the student encodes **all** positions of the masked window (the context encoder of `'ijepa'` sees the visible patches only); a predictor of cross-attention with one learned query per position; a decoder of the samples | layer-normalised outputs of an EMA copy of the whole encoder, tokenizer included, for the unmasked window; momentum 0.996 to 0.9999 | smooth L1 to the targets of the hidden patches plus the squared error of their reconstructed samples, both at weight 1 | **left out:** the cross-entropy at weight 0.01 that tells recorded from missing samples, since the detector accepts no missing values (the paper has a model without it). The linear schedule of the momentum; one mask per window, the detector's (four in the paper, spans or random tokens at ratios of 0.3 to 0.6); one convolution inside each patch as tokenizer (three stages that cross the borders of the tokens in the paper); a plain Transformer (a gate between the attention maps in the paper); an MLP per patch as decoder |
| `'decjepa'` | DecJEPA, arXiv 2612.18609 (ultrasound images) | `'ijepa'` network plus **a decoder** of two Transformer layers that reconstructs the whole window from the context embeddings alone | EMA encoder, momentum 0.99925 to 1; it sees the clean window, while the context encoder sees, with probability 0.5, a copy with **some frequencies removed**: a low-pass with a cutoff uniform in 0.15 to 0.4 or, equally often, a copy without some randomly chosen bands | `1 - cos` at the hidden patches plus the squared error of the reconstructed clean window, at weight 1 | the filter in one dimension, along the window and channel by channel; the unit of the cutoff (cycles per timestamp); how many bands are removed (one to half of them; the paper gives no number) and the reading of its table for their radii; the linear schedule of the momentum; the learned token for hidden patches at the input of the decoder. The paper's crops, flips and erased rectangles are left out |
| `'strokejepa'` | Stroke-JEPA, arXiv 2612.18513 (sketches, stroke by stroke) | **a causal encoder** after a learned start token and a causal predictor that is told the place of the next patch, `u = LN(W [LN(h); LN(q)])` | an EMA copy of the encoder that **attends over the whole window in both directions**, layer-normalised, momentum 0.996 to 1; a floor of 0.5 on the standard deviation of the online encoder's outputs under full attention, at weight 0.1 | smooth L1 to the targets of all patches, the first one included | **left out:** the second level of the hierarchy, which predicts whole parts of a sketch, whose borders are jumps of the pen (the paper's "fine only" model, which it uses on its larger data set). The place of a patch is its position in the window (the paper: the point where a stroke begins); the per-patch encoder of `'lewm'` in place of a Transformer over the points of a stroke |
| `'tdcare'` | "Mitigating Feature Suppression in JEPA through Temporal Discrimination and Difficulty Prediction", arXiv 2612.16728, its model for video | `'lewm'` network plus **two classifiers** used in training only | as `'lewm'`: no EMA, no stop-gradient, SIGReg at weight 0.1 | that of `'lewm'` plus, at weight 8, the cross-entropy of telling neighbouring patches of a window from patches far apart (temporal discrimination) and, at weight 1, that of telling from the prediction of a patch whether its error is among the largest 30 % of the batch (CARE) | no action input; the smallest distance of a far pair, half of the window (the paper: 8 frames of a whole video; a window here has ten patches); the width of the classifiers |

For all four:

* **Sizes, optimiser, budget** are the detector's (Section 4.8).
* **Masking.** `'glimpse'` and `'decjepa'` hide patches with the detector's `mask_mode` and `mask_ratio`. The other two hide nothing and ignore both.
* **Scores.** `pred` is the squared error between the predicted and the target embedding for `'glimpse'` (hidden patches), `'strokejepa'` (every patch) and `'tdcare'` (every patch but the first, as `'lewm'`), and the paper's `1 - cos` for `'decjepa'`. `embed` is the Mahalanobis distance of the target network's embeddings for the first three (without the final normalisation for `'glimpse'`, which is what its paper reads out) and of the per-patch embeddings for `'tdcare'`.
* **Untrained controls.** `'tdcare'` starts from the network of `'lewm'`, so its zero-epoch scores are those of `'lewm'` (a unit test checks it). The other three have their own networks.
* **Repeating a fit on a GPU.** Two details were written so that a fit repeats to the last digit there: the convolution of `'glimpse'` as a linear map, since the gradient of `Conv1d` does not repeat, and the choice of the second patch of a pair of `'tdcare'` as a matrix product, since a gather with repeated indices does not either. On the way it was seen that the existing version `'tsjepa'`, whose tokenizer is a `Conv1d`, does not repeat exactly on a GPU: eight fits with one seed gave eight results, with a largest difference of 0.0006 on a score range of 3.8. It is left as it is.
* **Read and not implemented.** JEPA-SAE (arXiv 2612.19921) trains a sparse dictionary on the activations of a frozen forecasting model. Drift-JEPA (2612.22331) trains the predictor of a frozen encoder further on its own rollouts, with actions, and leaves its constants to a supplement. Spinner (2612.19736) gives the predictor of LeWorldModel a memory that reads the many image tokens of a frame; a patch has one token. The temporal ordering of 2612.19374 assumes trajectories that head for a goal. 360°-JEPA (2612.22573) aligns the targets of rotated panoramas along the rays of the camera; without rotations what is left, an L1 loss on hidden and visible patches with an EMA target, is close to `'vjepa21'`. The latent world model of 2612.14630, for anomaly detection across two plants, needs the actuation and regimes of both and decodes its state into the sensors.
* **Judged from the title and the abstract only.** The other papers are about planning with a trained world model, its evaluation, robot control, images, language, or other subjects.

### 4.15 `intact-4od-jepa`: INTACT carried over to series without actions

*Added 2026-12-18.* This version is the only one that is not a paper's model with parts left out. INTACT ("Isomorphic Intent-to-Action Learning for Search-Free World Models", arXiv 2607.26056, second version of 3 December 2026) is a world model for robot control in the line of LeWorldModel: its training objective is that of LeWorldModel with one term added. It was looked for under the name "Intact-JEPA"; no paper of that name was found on arXiv, and INTACT is the nearest. The method and the constants were read from the paper (Section III and the table of settings in its appendix); it names no code. The version is the 42nd value of `variant` (code: `jepa_od/_recipes6.py`, `_variant_nets6.py`; results: Section 7.23).

**The paper's model.** An encoder and a causal predictor are trained as in LeWorldModel: squared error of the predicted next embedding plus SIGReg, here at weight 0.02, without an EMA copy or a stop-gradient. The predictor is told the actions. Added to it is one *intent-to-action operator*: a network that reads the embedding `z` of a frame, an intent `m`, their product and the embedded previous action, `[z; m; z * m; A(a_prev)]`, and returns the mean and the logarithm of the standard deviation (clipped to [-5, 2]) of a diagonal Gaussian law of the action that was taken. The intent is a move in latent space: to the next frame, `z_next - z` (local), or to the last frame of the clip, `sg(z_goal) - z` (goal; the goal's embedding gets no gradient). The same operator is trained on both, by the negative log-likelihood of the recorded action, at weight 0.1 (local) and 0.05 (goal). At use, the operator turns a goal into actions without a search.

**Why it cannot be carried over like the others.** Everything that INTACT adds to LeWorldModel is trained on recorded actions. `'lewm'`, `'midjepa'`, `'dpc'`, `'scorejepa'` and `'tdcare'` also come from papers with actions, and there the action input was removed. Removed here, nothing of INTACT is left: the model is `'lewm'`.

**What is ours.** A stand-in for the action, so that the operator has something to learn: the change of the series from one patch to the next, `x_next - x`, in the standardised units of the detector, is the action of a patch, and the change before it is the previous action. For the first patch of a window the previous action is zero; the paper takes the true one where a clip starts inside an episode, and zeros at the start of an episode. The paper did not test this, and nothing in this report is a result about INTACT; the version has a name of its own for that reason.

| `variant` | source | network | target and collapse prevention | training loss | ours |
|---|---|---|---|---|---|
| `'intact-4od-jepa'` | INTACT, arXiv 2607.26056 (robot control from images), with the change of the series in place of the action | `'lewm'` network plus **an embedding of the previous action** (linear) and **the operator**, a three-layer MLP with layer normalisation and GELU that returns mean and log standard deviation of the action | as `'lewm'`: no EMA, no stop-gradient; SIGReg at the paper's weight 0.02 (`'lewm'`: 0.1) | that of `'lewm'` plus the negative log-likelihood of the action under the operator, at weight 0.1 with the local intent and 0.05 with the goal intent (the last patch of the window, without gradient to it) | **the action** (see above); the predictor is not told the action, which would show it the next patch; the width of the operator, four times `d_model` (the paper: 1024 at an embedding of 192), and the place of its two layer normalisations; the likelihood is averaged over the values of a patch (the paper does not say); SIGReg per patch position over the batch, as for `'lewm'`; the `pred` score with `pred_score='action'` |

* **Sizes, optimiser, budget** are the detector's (Section 4.8). The version hides no patches and ignores `mask_mode` and `mask_ratio`.
* **Scores.** By default `pred` is the squared error between the predicted and the observed embedding of the next patch, as for `'lewm'`, and `embed` the Mahalanobis distance of the per-patch embeddings. With `variant_params={'pred_score': 'action'}` the `pred` score is read from the operator instead: the negative log-likelihood of the observed change of the series, given the move that the predictor expects (the predicted next embedding minus the present one). This score is in the units of the series and has its own spread for every value. The operator is trained on observed moves only, so the predicted move is an input it has not seen in training; that is ours as well. The network and its training are the same for both scores.
* **Where the operator overflows.** The planned benchmark found that the score `action` was not a number at many timestamps of 11 multivariate series, whose values leave the range of their training part by many orders of magnitude: the product of an embedding and a move overflows there. Since then the score of such a patch is a large finite value (the largest whose square is a finite 32-bit number), so that the patch counts as most surprising. Scores that were finite did not change. Section 7.23 has the planned results, which were made before this change, and what the change does.
* **Untrained control.** With its default score the version starts from the network of `'lewm'`, so its zero-epoch scores are those of `'lewm'` (a unit test checks it on the CPU, and the check before the benchmark found the same on a GPU). With the score `action` it has a control of its own, the untrained operator.

### 4.16 `adajepa`: a version that keeps learning from the series it scores

*Added 2026-12-18.* AdaJEPA (arXiv 2606.32026, by Wang, Bounou, LeCun and Ren) is a latent world model for control that adapts while it is used. It is the only version here that changes the scoring and not the training. The method and its constants were read from the paper, and two things that the paper leaves open were read from its released code. The version is the 43rd value of `variant` (code: `jepa_od/_recipes7.py`, `_variant_nets7.py`; results: Section 7.24).

**The paper's model.** A model trained with temporal straightening, which is `'straight'` here (Section 4.10), plans by model-predictive control. After every step of the controller the transition just observed joins a buffer of the 5 most recent ones, and one gradient step on their prediction loss, with a stop-gradient on the target, updates the last Transformer block of the predictor with its final normalisation (rate 5e-4) and the last stage of the encoder, a head of the form linear, GELU, linear, normalisation (rate 1e-5). Every episode starts from the trained model again.

**What is carried over.** A series is an episode and a patch is a frame. The version is trained exactly like `'straight'` and has its weights after `fit`. While a series is scored, its windows are read in the order of time; each is scored with the weights of the moment, and after every new patch the newest window gives one update, on its last 5 transitions. The fitted weights come back when the series is done, so `decision_function` returns the same scores every time. There are no actions and no planner, and nothing in this report is a result about AdaJEPA.

| `variant` | source | network and training | while a series is scored | ours |
|---|---|---|---|---|
| `'adajepa'` | AdaJEPA, arXiv 2606.32026 (control from images), without its action input and its planner | those of `'straight'`: the `'lewm'` network, trained with the curvature term at weight 0.1 | after every new patch **one step of a newly made Adam** on the squared error between the predicted and the observed embeddings of the last 5 patches of the newest window, without gradient to the observed ones; rate 5e-4 for the last block of the predictor, its normalisation and the linear layer after it, rate 1e-5 for the per-patch encoder | a series as one episode of any length (an episode of the paper has at most 30 steps), with nothing that limits how far the weights go within it; the per-patch encoder is adapted as a whole (it has the form of the paper's last encoder stage); the linear layer after the predictor is adapted with its last block; the network stays in evaluation mode during an update; `adapt_every`, an update after every so many new patches |

* **From the released code, where the paper is silent:** the step is that of a newly made Adam (the paper writes a plain gradient step and names no optimiser), and the loss is a squared error.
* **Sizes, optimiser, budget** of the fit are the detector's (Section 4.8). The version hides no patches and ignores `mask_mode` and `mask_ratio`.
* **Scores.** `pred` and `embed` are those of `'lewm'`, computed with the weights of the moment. The statistics that they are standardised with are those of the fitted network, without adaptation. The scores of the training part, from which `fit` takes its threshold, come from an adapting pass over that part.
* **What it could do to a detector, said before any result.** A model that follows the series follows a slow drift of it, which would lower the scores of normal data that have moved away from the training part. It also learns from an anomaly while the anomaly lasts, which would lower the scores inside a long one.
* **Cost.** One update per patch. An update of one window is slower on a GPU than on one CPU core (about 16 ms against 3 ms on the machine of the benchmark). In the benchmark, with the updates on a CPU core, scoring took 19 times as long as for `'straight'` (Section 7.24).
* **Controls.** `variant_params={'adapt_steps': 0}` is `'straight'`: the same scores, to the last digit (a unit test checks it on the CPU, and the check before the benchmark found the same on a GPU for six series). With zero epochs the version adapts the untrained network of `'lewm'`.

### 4.17 Four versions from papers of the second half of December 2026

*Added 2026-12-24.* A sixth pass looked for JEPA papers of the week after the fifth one. The arXiv interface was asked on 2026-12-22 for the papers submitted from 14 to 22 December under 20 search terms around JEPA, latent prediction and latent world models. It returned 68 papers (arXiv 2612.21260 to 2612.35523), which were judged by title and abstract; for twelve the method section was read, eleven from the arXiv HTML pages and one from its PDF. Four recipes are implemented as further values of `variant`, 47 in all (code: `jepa_od/_recipes8.py`, `_variant_nets8.py` and the terms at the end of `_regs.py`; results: Section 7.25). The rules are those of Sections 4.9 and 4.10: written from the paper, constants as published, and every choice the paper leaves open named under "ours" and fixed before any benchmark run.

| `variant` | source | network | target and collapse prevention | training loss | ours |
|---|---|---|---|---|---|
| `'rewm'` | ReWorldModel, arXiv 2612.34388 (planning with a latent world model from images) | `'lewm'` network plus **two learned direction embeddings**; one of them is added to every input of the predictor | as `'lewm'`: no EMA, no stop-gradient; SIGReg at weight 0.18, twice the 0.09 that the paper uses for LeWorldModel, so that the balance between prediction and SIGReg stays the same | the forward squared error of `'lewm'` plus, at the same weight, that of **the backward task**: the same predictor reads the window in reversed order and predicts the embedding of the previous patch from the patches after it | **left out:** the action input and the planner, which imagines backward from a goal and is the paper's main use of the backward task. The direction embedding is added to the inputs of the predictor (the paper: to the embedding of the action); both start at zero; SIGReg per patch position, as for `'lewm'`; `pred` is the forward error |
| `'migreg'` | MIGReg, arXiv 2612.32733 (latent world models from images) | `'lewm'` network plus two frozen objects: **an orthogonal matrix whose rows are cut into blocks**, one subspace per block, and **a frame of four orthonormal bases** of a subspace, built once (the best of 256 random rotations per basis, then L-BFGS on their quartic alignment) | no EMA, no stop-gradient; MIGReg in place of SIGReg, at weight 0.09: every subspace is pushed towards an isotropic Gaussian and the correlations between subspaces stay free; in each the Epps-Pulley statistic runs along the vectors of the frame, which a fresh random rotation per subspace turns at every step; `4 * d_model` directions in all | squared error of the next embedding plus that term, per patch position over the batch | no action input; **the size of a subspace** (the paper: 6 at an embedding of 192, 8 at 256, and 48 for one task with contacts): the largest divisor of `d_model` up to 8, which is 8 at the default; the quadrature of the statistic is that of the library's SIGReg |
| `'apjepa'` | AP-JEPA with PairSIGReg, arXiv 2612.24874, its model trained from scratch (images of rendered control tasks and of factor data sets) | the per-patch encoder of `'lewm'` and **no predictor network**: every coordinate of the embedding of a patch is predicted from the same coordinate of the patch before it, `y'_j = r_j y_j` | no EMA, no stop-gradient; PairSIGReg at weight 0.01: mean and covariance of the earlier and of the later embeddings are pushed to zero and the identity, and, at weight 1 inside the term, the pairs of consecutive embeddings are tested for joint Gaussianity along random directions of the stacked pair | the squared error that the diagonal predictor leaves when its coefficients are the regression coefficients of the batch, in closed form (the paper's Eq. 7), **averaged over the coordinates** | **the mean over the coordinates:** Eq. 7 prints a sum, and elsewhere the paper writes a mean squared error; with the sum the embeddings shrank towards zero at the paper's weight (see below). The encoder; the weight 0.01, which the paper uses on most of its benchmarks (it has 0.03 and 0.1 on others); the measure of the frequencies of the joint test (the standard normal density on the quadrature of the library's SIGReg); for the scores the coefficients are fitted once more, in closed form, on the training windows when training is over |
| `'phasejepa'` | PhaseJEPA, arXiv 2612.26644 (multivariate time series) | **one encoder for all channels**: two strided convolutions (kernel 3, stride 2, width `d_model`), a GELU after each, and a linear layer on all positions give `d_model / 2` complex numbers ("modes") for a stretch of `patch_len` timestamps of one channel. **The predictor is a rotation**: the latent `tau` timestamps later is the earlier one with mode `k` turned by `omega_k * tau`; the frequencies `omega` are its only weights and start log-spaced from 0.005 to 0.2 cycles per timestamp | no EMA, no stop-gradient; SIGReg on the latents as real vectors, at weight 0.9 | 0.1 times the complex squared error between the turned earlier latent and the later one, for pairs of stretches whose gap is uniform up to 32 timestamps | **left out:** the paper's other loss (an energy score with a learned spread), its encoder for irregular sampling, damping, and frequencies that depend on the modulus. A stretch is a patch long (the paper: 64 timestamps, and 16 on TSB-AD); a step draws four pairs of stretches from every window, at any place in it; **the layers of the encoder**, which the paper does not print (its code was not public on 2026-12-22); the curriculum over the gap, which the paper names without its shape (the largest gap grows linearly from 1 to 32 over the first half of the steps); SIGReg on the latent of one channel per stretch, drawn at random, and **not multiplied by the size of the sample** (see below) |

For all four:

* **Sizes, optimiser, budget** are the detector's (Section 4.8). `'apjepa'` has no Transformer, so the number of layers and heads, the dropout and the final normalisation are not used. For `'phasejepa'` `d_model` sets the number of modes and the width of the encoder; at the default 64 these are the paper's 32 modes and 64 hidden units.
* **Masking.** None of the four hides patches; `mask_mode` and `mask_ratio` are ignored, and the first patch of a window gets no `pred` score.
* **Scores.** `pred` is the squared error between the predicted and the observed embedding of a patch: from the patches before it for `'rewm'` and `'migreg'` (as `'lewm'`), from the one patch before it for `'apjepa'`, and for `'phasejepa'` from each of the patches up to 32 timestamps before it, averaged over those gaps, the channels and the modes. `embed` is the Mahalanobis distance of the per-patch embeddings; for `'phasejepa'` these are the moduli of the modes, averaged over the channels. PhaseJEPA is the second paper of the 47 with an anomaly score of its own: the prediction error plus the squared norm of the latent, whose law on normal data it matches by a scaled chi-squared. `pred` is its first term. `variant_params={'pred_score': 'paper'}` adds the second after standardising both on the training windows, the error with its mean and standard deviation and the norm with the mean and variance of the matched law; how the paper puts the two together is not said, so that is ours.
* **Untrained controls.** `'rewm'` and `'migreg'` start from the network of `'lewm'`, so their zero-epoch scores are those of `'lewm'` (a unit test checks it). The other two have their own networks.
* **Two losses were changed before the benchmark, after diagnostics on synthetic series** (the addendum of 2026-12-24 of `results/tsb_more_plan.md` has the numbers that were printed). With the loss of `'apjepa'` summed over the coordinates, the standard deviation of a coordinate of its embeddings fell from 0.15 before training to 0.03 after 10 epochs and 0.01 after 30: at the paper's weight the regulariser did not hold their scale. With the mean it rises to 0.33 and 0.45 at the default `d_model`; at `d_model=16` it still falls. With the SIGReg term of `'phasejepa'` multiplied by the size of the sample, as for the other versions, the regulariser outweighed the prediction loss several hundred times and the network did not learn to predict a series of pure tones: the error of its predictor stayed near that of predicting a latent by an unrelated one, also with 2,700 updates. Without the factor it fell to about a twentieth of it, and the learned frequencies moved to those of the tones.
* **Repeating a fit on a GPU.** Three fits with one seed on a made-up series gave the same scores to the last digit for each of the four, for `pred` and `embed` and for both `pred` scores of `'phasejepa'`. The convolutions of `'phasejepa'` are written as matrix products, for the reason given in Section 4.14.
* **Memory.** `'phasejepa'` has one stretch per channel and patch. Its windows are scored a few at a time, at most 65,536 stretches in one pass, so that a series with 248 channels needs about 1 GB on a GPU.
* **Read and not implemented.** DyNeCo (arXiv 2612.28624) is in its first stage `'vjepa21'` with a binary quantisation between encoder and predictor, and its second stage needs several recording fields with stimulus and behaviour inputs. CIB-JEPA (2612.26729) lets a learned selector decide which context patches the encoder sees, and does not describe the selector. S²-JEPA (2612.29447) is a controller on top of `'lpjepa'` that needs a warm-up of ten epochs and about a hundred epochs in all, more than the detector trains. Inertial-JEPA (2612.26477) rests on a frozen, pretrained encoder of objects. Res-JEPA (2612.30832) predicts the change of the latent; without its action and image parts it is `'lewm'` with a skip connection. DeWM (2612.28582) splits an image into a class token and a spatial grid and is driven by actions. The loss of UX-JEPA (2612.28897) needs 65,536 prototypes, text and the position of a cursor. The model of 2612.26213 is proprietary, and its paper does not give the method.
* **Judged from the title and the abstract only.** The other 56 papers are about actions, planning with a trained world model, its evaluation, images, language, theory, or other subjects.

### 4.18 Four versions from papers of the end of December 2026 and of September 2026

*Added 2026-12-31.* A seventh pass looked for JEPA papers of the days after the sixth one. The arXiv interface was asked on 2026-12-31 for the papers submitted from 21 to 30 December under 22 search terms around JEPA, latent prediction and latent world models. It returned 77 papers (arXiv 2612.33834 to 2612.48890), which were judged by title and abstract; for fourteen the method section was read from the arXiv HTML pages. Two older papers were read as well: ATLAS (September 2026), whose regulariser one of the fourteen uses, and PEIRA (May 2026), which a curated list of JEPA papers had added that week. Four recipes are implemented as further values of `variant`, 51 in all (code: `jepa_od/_recipes9.py`, `_variant_nets9.py` and the terms at the end of `_regs.py`; results: Section 7.28). The rules are those of Sections 4.9 and 4.10: written from the paper, constants as published, and every choice the paper leaves open named under "ours" and fixed before any benchmark run.

| `variant` | source | network | target and collapse prevention | training loss | ours |
|---|---|---|---|---|---|
| `'pireg'` | "On JEPA Isotropy", arXiv 2612.47036 (theory of a linear JEPA; a regulariser tested on images) | the network of `'lejepa'`, with the masks of the detector, plus **a fixed set of directions**: the coordinate axes and `sigreg_slices` random unit vectors | stop-gradient targets from the shared encoder, as `'lejepa'`; **the regulariser runs on the predictions, not on the embeddings**: the squared distance between the characteristic function of the centred predictions along a direction and that of a standard Gaussian, at the frequencies 0.5, 1, 1.5 and 2, averaged over the directions, plus the mean square of the mean of the predictions and of the difference between their covariance and the identity (weight 1 inside the term) | squared error against the targets plus 2.4 times the regulariser, over the predictions of all hidden patches of a batch | **the weight 2.4**: the paper picks it per dataset by validation, on images from the grid 0.08, 0.24, 0.8, 2.4, 8, 24; 2.4 is the value of that grid nearest to the strength of SIGReg in `'lejepa'` (see below). The targets come from the shared encoder (the paper tests the regulariser with targets that are fixed beforehand, and its theory assumes such targets). That the directions stay fixed during training is from the code released with the paper |
| `'atlas'` | ATLAS, arXiv 2609.36333 (planning with a latent world model from images) | the network of `'lewm'` | no EMA, no stop-gradient; **WEMReg in place of SIGReg**, at weight 3: the squared Wasserstein-2 distance between the projections of the embeddings on a random direction and a standard Gaussian, which in one dimension compares the sorted projections with the means of the Gaussian over cells of equal probability; and **a relational term** at weight 0.1: the pairwise distances of the embeddings, after every coordinate is divided by its standard deviation and the distances by their mean, are pulled to those of an anchor representation, which gets no gradient from the term | squared error of the next embedding plus the two terms, per patch position over the batch | no action input; **the anchor**: the paper's is the mean of the patch tokens of the last layer of its image encoder, here it is the hidden layer of the per-patch encoder; the pairs of the relational term are the patches at the same place in the windows of a batch; `sigreg_slices` directions (the paper: 1024) |
| `'l2wm'` | L2WM, the Locally Linear World Model, arXiv 2612.39633 (planning with a latent world model from images) | the per-patch encoder of `'lewm'` and **a predictor without a Transformer**: `z' = z + U(h) D V(h) z`, with `h` the last 3 states. `V` reads 12 features from `z` and `U` writes them back, both block diagonal over 4 groups of channels and each the output of a network `3 d_model -> d_model -> d_model * 12 / 4` on `h`; `D` (12 x 12) mixes the features | no EMA, no stop-gradient; WEMReg at weight 3, as `'atlas'` | squared error over **rollouts of up to 5 steps**: a rollout starts at a patch with its state repeated three times, and every predicted state enters the history of the next step | **left out:** the action. In the paper a network turns the action into `D`; here the hidden layer of that network is a learned vector of `d_model` numbers (see below). The rank 12, the multiple of the number of heads nearest to a sixth of `d_model` (the paper: 32 at 192); a rollout starts at every patch of a window but the last; SiLU in the networks of `U` and `V`; `sigreg_slices` directions; the coordinates of a predicted state are kept within +-1e15 |
| `'ananke'` | Ananke-WM, arXiv 2612.43483 (planning with a latent world model from images) | the per-patch encoder of `'lewm'` gives `d_model` numbers, cut into blocks of four. **A block is a point on the unit hyperboloid and a log radius** (the paper's lift, Eq. 4 to 6). A causal Transformer reads the logarithms of the points and gives every block **a rotation and a boost**, bounded in length by pi and 0.9, which move the point in closed form; the log radii decay at learned rates of at least 0.05. The layer that gives rotations and boosts starts at zero | no EMA, no stop-gradient; the regulariser of the paper's learned embedding (H-SIGReg): SIGReg on the logarithms of the points plus half the mean square of the log radii, at weight 0.09 * 128 / batch size | the loss of a predicted state is the squared chordal dissimilarity of the points plus 0.25 times the squared error of the log radii; half the mean of that loss over the one-step predictions plus half its mean over **a rollout of the last 4 patches**, in which each predicted state takes the place of the observed one | **left out:** the action input; the paper's fixed and residual embeddings, which start from the features of a frozen, pretrained image encoder (the residual one is the paper's default); its circular coordinates. The one-step loss is taken at every patch of the window (the paper: at the three context frames of a clip of seven); the Transformer reads the whole window so far (the paper: three steps); `sigreg_slices` directions (the paper: 512) |

For all four:

* **Sizes, optimiser, budget** are the detector's (Section 4.8). `'l2wm'` has no Transformer, so the number of layers and heads, the dropout and the final normalisation are not used. `'ananke'` needs a `d_model` that is a multiple of 4; at the default 64 a patch is 16 points.
* **Masking.** `'pireg'` hides patches as `'lejepa'` does. The other three hide none; `mask_mode` and `mask_ratio` are ignored, and the first patch of a window gets no `pred` score.
* **Scores.** `pred` is the squared error between the predicted and the observed embedding for `'pireg'` (hidden patches, as `'lejepa'`) and `'atlas'` (the next patch, as `'lewm'`). For `'l2wm'` a patch gets the mean squared error of the rollouts that reach it, one for each number of steps up to 5. For `'ananke'` it is the paper's loss of the one-step prediction of the patch. `embed` is the Mahalanobis distance of the per-patch embeddings; for `'ananke'` these are the logarithms of the points followed by the log radii. None of the four papers defines an anomaly score.
* **Untrained controls.** `'pireg'` starts from the network of `'lejepa'` and `'atlas'` from that of `'lewm'`, so their zero-epoch scores are those of the two (a unit test checks it). The untrained predictor of `'l2wm'` returns the present state, and that of `'ananke'` leaves every point where it is.
* **Two things were changed before the benchmark, after diagnostics on synthetic series** (the addendum of 2026-12-31 of `results/tsb_more_plan.md` has the numbers that were printed).
  *The mixing matrix of `'l2wm'`.* As first written, without an action, `D` was a plain matrix of weights with the paper's factor `4 / (rank * sqrt(d_model))`. After the ten epochs of the detector the predictor had not left the identity: its one-step error was 0.99 of that of a predictor that returns the present state. A weight moves by about the learning rate per step, the output of a layer by that times its width, and the paper's factor assumes the second. With `D` as the output of a layer on a learned vector, which is the paper's network without its input, the ratio is about 0.9 after 10 epochs and 0.55 after 30; for the Transformer of `'lewm'` it is about 0.25 and 0.1. So the low-rank operator learns, but slowly, and at the budget of the detector its `pred` score was no better than chance on the generator of the synthetic group. That is known before the benchmark and was not tuned away: a wider vector learned faster and was not taken.
  *The weight of `'pireg'`.* The configuration files of the paper's code have 0.08. At that weight the regulariser changed almost nothing: its value on the predictions was 0.45 with it and 0.48 without it. The weight was set to 2.4 by the rule in the table. At none of the five weights tried from the paper's grid did the predictions become isotropic: their standard deviation stayed between 0.4 and 0.6 (a hidden patch is predicted only in part), while that of the embeddings stayed near 1.2. On the three series tried, `'pireg'` was below `'lejepa'` with `pred` at every weight, and 2.4 had the highest ROC-AUC of the five; the choice is therefore not blind to that generator.
* **Inputs far outside the training data.** The update of `'l2wm'` is a product of three factors that all grow with the input, and in a rollout the result is fed back. With a value of 1e6 in a test series the scores were not finite. A predicted state is now kept within +-1e15 in every coordinate, so such a window gets a very large finite score.
* **Repeating a fit on a GPU.** Three fits with one seed on a made-up series gave the same scores to the last digit for each of the four and for `'atlas'` without its relational term, for `pred` and `embed`. None of the four has a convolution; the sorting in WEMReg repeats as well.
* **Read and not implemented.** PEIRA (arXiv 2605.17671) defines its loss through the closed-form linear regressor between two views; it is probably portable with the two views chosen by this library, and was left for later. State-Readout Decoupling (2612.36436) replaces the predictor of `'lewm'` by a GRU that is advanced by the actions; without them the GRU has no input, and its sizes are not in the paper. Spectral WM (2612.37900) predicts the next latents as four cosine coefficients on a frozen encoder; its paper finds that the cosine form adds a readout between grid points and no accuracy. GP-JEPA (2612.36031) is built from sparse Gaussian processes, and what could be carried over, a Gaussian prediction with a KL loss, is close to `'variational'`. HEP-JEPA2 (2612.48890): what carries over is `'vjepa21'` with the cluster head of `'gmmjepa'`. The Spatial World Model (2612.41156) orders latent directions by the known change of the state, which a series does not have. Palm-JEPA (2612.42200) predicts line descriptors of images. LeJEPA-WM for finance (2612.41421) is an encoder trained as `'lejepa'`, frozen, with a next-window predictor and a trading head. TabJEPA (2612.44082) generates synthetic tables. PINT-JEPA (2612.37399) is for weather fields with a decoder and a seasonal equation. Interaction contrast (2612.48619) needs before-and-after pairs made by a robot's own actions. "Beyond Full Rank" (2612.41268) is an analysis without a new recipe.
* **Judged from the title and the abstract only.** The other 63 papers are about actions, planning with a trained world model, its evaluation, images, language, theory, or other subjects.

---

## 5. API

All three classes (`JEPAOD`, `TJEPAOD`, `TSJEPAOD`) expose the full PyOD contract (`fit`, `decision_function`, `predict`, `predict_proba`, `predict_confidence`, `fit_predict_score`, `decision_scores_`, `threshold_`, `labels_`, `get_params/set_params`, pickling). The two tabular classes also have `token_embeddings(X)`, which returns the per-token embeddings for use with another detector. `TSJEPAOD(variant=...)` selects the JEPA version (Section 4.8). See `README.md` for usage, `tests/` for the behaviour covered.

---

## 6. Integrating into PyOD (and alternatives)

PyOD 3.6.8 (installed) already has: `pyod/models/base_dl.py::BaseDeepLearningDetector` (hooks `build_model`, `training_forward`, `evaluating_forward`, `epoch_update`, `train`, `evaluating_prepare`), a time-series layer (`_ts_utils.py`, `ts_od.py::TimeSeriesOD`, `ts_lstm.py::LSTMAD`, `ts_anomaly_transformer.py`), a string registry `embedding.py::_DETECTOR_SHORTCUTS`, and an LLM model-selector knowledge base `utils/knowledge/algorithms.json`.

`integration/PYOD_PR_CHECKLIST.md` gives the file-by-file map (`pyod/models/jepa.py::JEPA`, `pyod/models/ts_jepa.py::TSJEPA`, `_jepa_utils.py`, tests, docs, examples, registry line, knowledge entry in `integration/pyod_knowledge_entries.json`) and the contribution process (issue first → `accepted` label → PR against `development`; new detectors need a two-year maintenance commitment or 2 years / 50 citations).

**DeepOD** (`deepod.core.base_model.BaseDeepAD`, `data_type='ts'`, `seq_len`, `stride`): `JEPACore` plugs in as `net`; implement `training_prepare/training_forward/inference_prepare/inference_forward` (sketch in the checklist). **TSB-AD**: wrap `TSJEPAOD` like the other `TSB_AD.models` entries (`fit` on train split, `decision_scores_` on test) and report VUS-PR.

Also note that `TimeSeriesOD(detector=JEPAOD(...))` already works unchanged, because `JEPAOD` is a regular PyOD detector; the native `TSJEPAOD` adds patching, causal masking and patch-level localisation.

---

## 7. Experiments

Setup, datasets and full numbers: `benchmarks/bench_tabular.py`, `benchmarks/bench_ts.py`, CSVs in `results/`. All runs on a laptop CPU, default hyper-parameters, no per-dataset tuning. Metrics: ROC-AUC and average precision (AP).

<!-- RESULTS:BEGIN -->

### 7.1 Tabular (ADBench)

**Setup.** 16 ADBench datasets (`data/adbench`, 129 to 20 000 rows after capping `skin` at 20 000, 3 to 1 555 features, 1-36 % outliers), stratified 60/40 split per seed, detectors fitted on the contaminated training split without labels, 3 seeds, ROC-AUC and AP on the test split. Baselines are PyOD 3.6 detectors with default parameters (`AutoEncoder` / `DeepSVDD` at 30 epochs). `JEPAOD` uses its defaults (30 epochs, SIGReg, no encoder norm); one fit per seed is scored three ways.

**Findings.**

* **Among deep detectors JEPA-OD is the strongest on average.** `JEPAOD[combined]` reaches mean ROC-AUC 0.760 / AP 0.438 against `AutoEncoder` 0.746 / 0.375, `DeepSVDD` 0.737 / 0.358, `DIF` 0.733 / 0.383 and `LUNAR` 0.729 / 0.357, and its average rank (6.84 of 15 columns) is second among the deep models, just behind `LUNAR` (6.81).
* **Overall it is third**, behind the two classical references `KNN` (0.786 AUC, rank 4.8) and `IForest` (0.767, rank 5.3). The pattern is the familiar ADBench one: local-density methods win on low-dimensional data with local outliers (`vowels`, `wine`, `Wilt`, `Waveform`, `Ionosphere`), while JEPA-OD wins or ties where outliers break joint feature structure in higher dimension (`musk` 1.000, `satimage-2` 0.992, `WBC` 0.995, `skin` 0.766 best of all, `cardio` 0.90).
* **Weak spots.** `thyroid` (0.89 vs 0.98 for `IForest`), `vowels` (0.79 vs 0.98 for `KNN`), `Ionosphere` (0.80 vs 0.92); these are small, low-dimensional sets where one or two marginal features carry the anomaly and a transformer over feature tokens brings no benefit. `speech` (400-d, 1.7 % outliers) is at chance for every detector.
* **Score components.** `combined` > `pred` ~ `embed` (0.760 / 0.750 / 0.749 AUC; 0.438 / 0.423 / 0.432 AP); the two components are complementary (e.g. `wine`: `pred` 0.85, `embed` 0.61; `thyroid`: `embed` 0.91, `pred` 0.83). `combined` is therefore the tabular default. Under distribution shift `pred` alone is safer (Section 7.2).
* **Collapse prevention.** SIGReg (0.760) edges the I-JEPA EMA teacher (0.750 AUC, 0.422 AP) and needs no momentum schedule; the EMA variant is however ~1.8x faster because the per-token Epps-Pulley statistic (128 projections x 17 knots per token) dominates the step time. Fewer projections or sub-sampling tokens for SIGReg is the obvious optimisation. The reconstruction anchor (`recon_weight=0.1`) changes nothing (0.760).
* **Read with Sections 7.5 and 7.6.** A zero-epoch control added later shows that the `embed` score is as good on an untrained network (0.746 against 0.750), and `combined` 0.750 against 0.760. The lead over the other deep detectors should therefore not be attributed to JEPA training. Section 7.6 repeats the sweep on all 47 ADBench datasets with 5 seeds: there `JEPAOD[combined]` (0.736) is below `AutoEncoder` (0.748) and significantly below `IForest` (0.763), so the ranking of this section holds for these 16 datasets only.

#### ADBench, 16 datasets, 60/40 split, mean of 3 seeds: ROC-AUC

| dataset | JEPAOD[pred] | JEPAOD[embed] | JEPAOD[combined] | AutoEncoder | DeepSVDD | LUNAR | DIF | IForest | KNN | LOF | ECOD | COPOD | PCA | HBOS | OCSVM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| InternetAds | 0.588 | 0.585 | 0.586 | 0.543 | **0.701** | 0.654 | 0.526 | 0.667 | 0.687 | 0.633 | 0.661 | 0.660 | 0.593 | 0.668 | 0.673 |
| Ionosphere | 0.796 | 0.799 | 0.803 | 0.917 | 0.914 | **0.924** | 0.895 | 0.823 | 0.919 | 0.879 | 0.707 | 0.781 | 0.768 | 0.651 | 0.718 |
| Pima | 0.644 | 0.640 | 0.658 | 0.638 | 0.654 | **0.677** | 0.606 | 0.659 | 0.629 | 0.592 | 0.583 | 0.635 | 0.624 | 0.656 | 0.599 |
| WBC | **0.995** | 0.987 | 0.995 | 0.978 | 0.986 | 0.976 | 0.798 | 0.995 | 0.995 | 0.962 | 0.989 | 0.989 | 0.992 | 0.982 | 0.985 |
| Waveform | 0.623 | 0.631 | 0.634 | 0.641 | 0.671 | 0.740 | 0.734 | 0.707 | 0.757 | 0.746 | 0.617 | 0.747 | 0.650 | 0.695 | **0.783** |
| Wilt | 0.572 | 0.666 | 0.649 | 0.575 | 0.675 | 0.509 | 0.375 | 0.453 | 0.701 | **0.771** | 0.389 | 0.339 | 0.430 | 0.393 | 0.655 |
| cardio | 0.873 | 0.904 | 0.897 | 0.797 | 0.727 | 0.605 | 0.926 | 0.935 | 0.736 | 0.581 | 0.941 | 0.927 | **0.962** | 0.836 | 0.941 |
| fault | 0.598 | 0.552 | 0.590 | 0.651 | 0.583 | 0.700 | 0.665 | 0.554 | **0.719** | 0.570 | 0.459 | 0.437 |  | 0.522 | 0.527 |
| magic.gamma | 0.686 | 0.685 | 0.696 | 0.732 | 0.680 | 0.805 | 0.763 | 0.725 | **0.811** | 0.706 | 0.643 | 0.686 | 0.672 | 0.718 | 0.682 |
| musk | 0.989 | **1.000** | 1.000 | 0.923 | 0.991 | 0.520 | 0.975 | 1.000 | 0.534 | 0.456 | 0.950 | 0.941 | 1.000 | 0.999 | 0.188 |
| satimage-2 | 0.991 | 0.985 | 0.992 | 0.950 | 0.781 | 0.858 | **0.995** | 0.989 | 0.948 | 0.486 | 0.946 | 0.959 | 0.963 | 0.957 | 0.882 |
| skin | 0.675 | **0.766** | 0.736 | 0.636 | 0.567 | 0.715 | 0.682 | 0.664 | 0.717 | 0.477 | 0.491 | 0.470 | 0.425 | 0.588 | 0.556 |
| speech | 0.505 | 0.483 | 0.491 | 0.490 | 0.511 | **0.573** | 0.526 | 0.515 | 0.497 | 0.507 | 0.489 | 0.512 | 0.489 | 0.489 | 0.486 |
| thyroid | 0.834 | 0.914 | 0.887 | 0.943 | 0.853 | 0.947 | 0.971 | **0.981** | 0.956 | 0.904 | 0.978 | 0.943 | 0.963 | 0.956 | 0.857 |
| vowels | 0.770 | 0.783 | 0.791 | 0.931 | 0.910 | 0.968 | 0.800 | 0.752 | **0.975** | 0.940 | 0.584 | 0.492 | 0.603 | 0.679 | 0.774 |
| wine | 0.851 | 0.611 | 0.759 | 0.589 | 0.590 | 0.490 | 0.486 | 0.847 | 0.995 | **0.998** | 0.726 | 0.844 | 0.833 | 0.663 | 0.915 |
| **mean** | 0.750 | 0.749 | 0.760 | 0.746 | 0.737 | 0.729 | 0.733 | 0.767 | **0.786** | 0.701 | 0.697 | 0.710 | 0.731 | 0.716 | 0.701 |
| **avg rank** | 7.91 | 8.31 | 6.84 | 8.56 | 8.12 | 6.81 | 7.44 | 5.28 | **4.78** | 8.81 | 10.53 | 9.09 | 8.93 | 9.00 | 9.19 |
| **wins** | 0 | 2 | 0 | 0 | 1 | 3 | 1 | 1 | 3 | 2 | 0 | 0 | 1 | 0 | 1 |

#### ADBench, 16 datasets, 60/40 split, mean of 3 seeds: AP

| dataset | JEPAOD[pred] | JEPAOD[embed] | JEPAOD[combined] | AutoEncoder | DeepSVDD | LUNAR | DIF | IForest | KNN | LOF | ECOD | COPOD | PCA | HBOS | OCSVM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| InternetAds | 0.265 | 0.257 | 0.260 | 0.206 | 0.344 | 0.325 | 0.210 | 0.456 | 0.414 | 0.378 | 0.483 | 0.481 | 0.270 | 0.503 | **0.513** |
| Ionosphere | 0.732 | 0.763 | 0.751 | 0.900 | 0.876 | **0.924** | 0.870 | 0.775 | 0.915 | 0.828 | 0.636 | 0.671 | 0.715 | 0.426 | 0.709 |
| Pima | 0.453 | 0.449 | 0.459 | 0.491 | 0.441 | 0.504 | 0.409 | 0.479 | 0.477 | 0.428 | 0.445 | **0.512** | 0.447 | 0.484 | 0.428 |
| WBC | **0.954** | 0.921 | 0.954 | 0.668 | 0.779 | 0.660 | 0.170 | 0.942 | 0.954 | 0.528 | 0.802 | 0.802 | 0.905 | 0.633 | 0.813 |
| Waveform | 0.055 | 0.049 | 0.051 | 0.054 | 0.097 | 0.112 | 0.092 | 0.059 | 0.160 | 0.107 | 0.046 | 0.064 | 0.052 | 0.055 | **0.165** |
| Wilt | 0.070 | 0.083 | 0.080 | 0.058 | 0.088 | 0.050 | 0.039 | 0.045 | 0.080 | **0.117** | 0.042 | 0.037 | 0.043 | 0.044 | 0.078 |
| cardio | 0.458 | 0.522 | 0.507 | 0.337 | 0.342 | 0.252 | 0.585 | 0.578 | 0.378 | 0.196 | 0.604 | 0.594 | **0.693** | 0.475 | 0.580 |
| fault | 0.445 | 0.388 | 0.432 | 0.482 | 0.433 | 0.512 | 0.507 | 0.402 | **0.527** | 0.386 | 0.322 | 0.305 |  | 0.388 | 0.390 |
| magic.gamma | 0.573 | 0.598 | 0.597 | 0.634 | 0.566 | 0.735 | 0.681 | 0.640 | **0.738** | 0.547 | 0.539 | 0.593 | 0.596 | 0.625 | 0.631 |
| musk | 0.794 | **1.000** | 0.991 | 0.516 | 0.882 | 0.056 | 0.710 | 0.999 | 0.040 | 0.029 | 0.494 | 0.357 | 0.999 | 0.973 | 0.019 |
| satimage-2 | 0.902 | 0.910 | **0.933** | 0.360 | 0.097 | 0.240 | 0.745 | 0.887 | 0.410 | 0.037 | 0.583 | 0.712 | 0.807 | 0.660 | 0.093 |
| skin | 0.265 | **0.330** | 0.303 | 0.254 | 0.213 | 0.291 | 0.261 | 0.251 | 0.290 | 0.187 | 0.183 | 0.178 | 0.166 | 0.231 | 0.222 |
| speech | 0.019 | 0.021 | 0.020 | 0.027 | 0.022 | **0.044** | 0.020 | 0.025 | 0.027 | 0.036 | 0.033 | 0.033 | 0.026 | 0.028 | 0.026 |
| thyroid | 0.181 | 0.302 | 0.242 | 0.454 | 0.143 | 0.296 | 0.552 | **0.601** | 0.321 | 0.246 | 0.511 | 0.194 | 0.428 | 0.576 | 0.187 |
| vowels | 0.142 | 0.123 | 0.133 | 0.351 | 0.250 | **0.617** | 0.179 | 0.147 | 0.502 | 0.397 | 0.089 | 0.036 | 0.068 | 0.105 | 0.172 |
| wine | 0.468 | 0.201 | 0.305 | 0.203 | 0.159 | 0.091 | 0.096 | 0.349 | 0.956 | **0.983** | 0.269 | 0.462 | 0.419 | 0.199 | 0.414 |
| **mean** | 0.423 | 0.432 | 0.438 | 0.375 | 0.358 | 0.357 | 0.383 | **0.477** | 0.449 | 0.339 | 0.380 | 0.377 | 0.442 | 0.400 | 0.340 |
| **avg rank** | 8.19 | 7.69 | 7.62 | 7.88 | 9.12 | 6.69 | 8.44 | 6.06 | **4.94** | 8.94 | 9.72 | 8.97 | 8.53 | 8.38 | 8.44 |
| **wins** | 0 | 2 | 1 | 0 | 0 | 3 | 0 | 1 | 2 | 2 | 0 | 1 | 1 | 0 | 2 |

#### Tabular JEPA-OD variants (mean over datasets and seeds)

| JEPAOD variant | auc | ap | time |
|---|---|---|---|
| JEPAOD-ema[combined] | 0.750 | 0.422 | 10.921 |
| JEPAOD-ema[embed] | 0.723 | 0.386 | 10.921 |
| JEPAOD-ema[pred] | 0.749 | 0.394 | 10.921 |
| JEPAOD-recon[combined] | 0.760 | 0.436 | 19.397 |
| JEPAOD-recon[embed] | 0.750 | 0.428 | 19.397 |
| JEPAOD-recon[pred] | 0.745 | 0.419 | 19.397 |
| JEPAOD[combined] | 0.760 | 0.438 | 19.695 |
| JEPAOD[embed] | 0.749 | 0.432 | 19.695 |
| JEPAOD[pred] | 0.750 | 0.423 | 19.695 |

### 7.2 Time series (synthetic, NAB, SKAB)

**Setup.** Point-wise ROC-AUC / AP. *Synthetic*: PyOD's `generate_ts_data` (3 configurations x 2 seeds, 3 000 training / 1 500 test steps, 5 % contamination; window 60, patch 5). *NAB realKnownCause*: 7 real univariate series (1.9k-22.7k steps), transductive protocol (fit on the whole series, score its own `decision_scores_`), NAB label windows (~10 % of points); window 100, patch 10. *SKAB valve1*: 8-channel industrial test-bed, fit on the `anomaly-free` recording, score each of the 16 valve1 files (~1 150 steps, 35 % anomalous); window 60, patch 5. Baselines are PyOD 3.6 detectors: `LSTMAD`, `AnomalyTransformer` (d_model 64), `MatrixProfile`, `SpectralResidual`, and `TimeSeriesOD` around `IForest`, `KNN`, `AutoEncoder`. `TSJEPAOD` rows: `block` / `forecast` masking x `pred` / `embed` / `combined` score, 20 epochs with the no-norm encoder (the bulk run); `(final)` = the shipped defaults (10 epochs, <= 5 000 training windows); `(LN)` = encoder with a final LayerNorm (ablation).

**Findings.**

* **Synthetic (structure-breaking anomalies):** every `TSJEPAOD` variant (0.93-0.96 AUC) beats all baselines; `LSTMAD`, the raw-space forecasting detector, is next at 0.87, windowed `KNN` / `AutoEncoder` reach 0.78, `AnomalyTransformer` 0.59. Latent prediction error is the right signal when anomalies are violations of temporal structure rather than level excursions.
* **SKAB (train on clean recording, strong regime shift at test time):** `TSJEPAOD-forecast[pred]` 0.859 and `block[pred]` 0.834 are on par with `LSTMAD` (0.853) and far above windowed `AutoEncoder` (0.68) and `IForest` (0.53). Windowed `KNN` is almost perfect (0.994): SKAB anomalies are large raw-space deviations, so plain nearest-neighbour distance on raw windows suffices. The JEPA `embed` score stays valid here (0.82-0.84) *only* with the no-norm encoder; with a final LayerNorm it collapses to 0.20 (inverted) because every shifted patch saturates to the same direction (diagnostic: all test patches, normal and anomalous alike, sit at Mahalanobis ~85 vs ~63 for training patches; one channel differs by ~58 training standard deviations between the recordings).
* **NAB (real univariate, level-shift / regime anomalies, transductive):** windowed `IForest` (0.825) and `AutoEncoder` (0.776) lead; `TSJEPAOD` reaches 0.62-0.67, above `LSTMAD` (0.56), `AnomalyTransformer` (0.46) and `SpectralResidual` (0.46), level with `MatrixProfile` (0.69). Two reasons, both verified in `results/diag_nab.csv`: (i) a sustained level shift is locally *predictable* once inside it, so the prediction error fires at the transition only, whereas a raw-window density method flags the whole shifted segment; (ii) with 10 % of the series anomalous, training on the whole series lets the model absorb the anomalous regime: on `machine_temperature` the `pred` AUC falls from 0.84 (5 epochs) to 0.55 (20 epochs), and fitting on the first half only (inductive) restores 0.93 (IForest: 0.96). This motivated the smaller default training budget.
* **Score choice.** `pred` is the most robust single score across the three protocols (0.95 / 0.83 / 0.63); `embed` wins only in-distribution (synthetic, NAB with LayerNorm) and is fragile under shift; `combined` is rarely the best of the three and never the worst. `pred` stays the default.
* **Masking.** `forecast` (causal) is slightly better than `block` on SKAB and synthetic (0.86 vs 0.83, 0.96 vs 0.95) but worse on NAB (0.59 vs 0.63); `block` stays the default for offline detection, `forecast` is the online option.
* **Training budget.** The shipped defaults (10 epochs, <= 5 000 windows) match the 20-epoch run within 0.01 AUC on all three groups at about half the fit time (`results/budget_experiment.csv`).
* **Read with Section 7.6.** A zero-epoch control with 5 seeds shows what training contributes: it is what makes `pred` work on the synthetic series (0.941 trained against 0.798 untrained), and it adds nothing measurable on SKAB or NAB. The parity with `LSTMAD` on SKAB is reached by an untrained network as well (0.831 and 0.859), and the untrained `embed` score already reaches 0.932 on the synthetic series.
* **Read with Section 7.17 as well.** A control without any network, a Gaussian on raw patches of 5 or 10 timestamps, was first run on these series on 2026-11-29: ROC-AUC 0.956 on the synthetic series, 0.862 on SKAB and 0.617 on NAB, against 0.941, 0.825 and 0.628 for the trained `pred` score with five seeds.

#### ROC-AUC per dataset group

|  | TSJEPAOD(final)-block[pred] | TSJEPAOD(final)-block[combined] | TSJEPAOD-block[pred] | TSJEPAOD-block[embed] | TSJEPAOD-block[combined] | TSJEPAOD-forecast[pred] | TSJEPAOD-forecast[embed] | TSJEPAOD-forecast[combined] | TSJEPAOD(LN)-block[pred] | TSJEPAOD(LN)-block[embed] | TSJEPAOD(LN)-forecast[pred] | LSTMAD | AnomalyTransformer | TSOD-AutoEncoder | TSOD-IForest | TSOD-KNN | MatrixProfile | SpectralResidual |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NAB (7 series) | 0.622 | 0.626 | 0.631 | 0.628 | 0.628 | 0.585 | 0.619 | 0.626 | 0.666 | 0.661 | 0.572 | 0.556 | 0.458 | 0.776 | **0.825** | 0.741 | 0.691 | 0.457 |
| SKAB (16 series) | 0.827 | 0.825 | 0.834 | 0.817 | 0.826 | 0.859 | 0.844 | 0.819 | 0.582 | 0.197 | 0.468 | 0.853 | 0.496 | 0.680 | 0.530 | **0.994** |  | 0.472 |
| synthetic (3 series) | 0.952 | 0.946 | 0.954 | 0.932 | 0.945 | **0.962** | 0.934 | 0.958 | 0.943 | 0.918 | 0.930 | 0.866 | 0.586 | 0.780 | 0.727 | 0.781 |  | 0.819 |

#### AP per dataset group

|  | TSJEPAOD(final)-block[pred] | TSJEPAOD(final)-block[combined] | TSJEPAOD-block[pred] | TSJEPAOD-block[embed] | TSJEPAOD-block[combined] | TSJEPAOD-forecast[pred] | TSJEPAOD-forecast[embed] | TSJEPAOD-forecast[combined] | TSJEPAOD(LN)-block[pred] | TSJEPAOD(LN)-block[embed] | TSJEPAOD(LN)-forecast[pred] | LSTMAD | AnomalyTransformer | TSOD-AutoEncoder | TSOD-IForest | TSOD-KNN | MatrixProfile | SpectralResidual |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NAB (7 series) | 0.282 | 0.282 | 0.269 | 0.286 | 0.281 | 0.248 | 0.281 | 0.279 | 0.239 | 0.245 | 0.198 | 0.164 | 0.119 | **0.492** | 0.486 | 0.442 | 0.453 | 0.113 |
| SKAB (16 series) | 0.637 | 0.626 | 0.649 | 0.604 | 0.625 | 0.706 | 0.699 | 0.620 | 0.397 | 0.226 | 0.356 | 0.757 | 0.327 | 0.541 | 0.439 | **0.991** |  | 0.332 |
| synthetic (3 series) | 0.587 | 0.576 | 0.591 | 0.558 | 0.575 | 0.603 | 0.556 | 0.592 | 0.623 | 0.600 | 0.575 | **0.657** | 0.073 | 0.133 | 0.123 | 0.135 |  | 0.582 |

#### NAB per-series ROC-AUC

| series | TSJEPAOD(final)-block[pred] | TSJEPAOD(final)-block[combined] | TSJEPAOD-block[pred] | TSJEPAOD-block[embed] | TSJEPAOD-block[combined] | TSJEPAOD-forecast[pred] | TSJEPAOD-forecast[embed] | TSJEPAOD-forecast[combined] | TSJEPAOD(LN)-block[pred] | TSJEPAOD(LN)-block[embed] | TSJEPAOD(LN)-forecast[pred] | LSTMAD | AnomalyTransformer | TSOD-AutoEncoder | TSOD-IForest | TSOD-KNN | MatrixProfile | SpectralResidual |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ambient_temperature_system_failure | 0.543 | 0.558 | 0.539 | 0.567 | 0.554 | 0.439 | 0.560 | 0.501 | 0.662 | 0.732 | 0.301 | 0.756 | 0.518 | 0.849 | **0.881** | 0.672 | 0.459 | 0.502 |
| cpu_utilization_asg_misconfiguration | 0.939 | 0.926 | 0.949 | 0.914 | 0.937 | 0.867 | 0.917 | 0.935 | 0.918 | 0.890 | 0.748 | 0.676 | 0.602 | 0.885 | **0.974** | 0.854 | 0.880 | 0.543 |
| ec2_request_latency_system_failure | 0.558 | 0.561 | 0.567 | 0.563 | 0.565 | 0.575 | 0.562 | 0.569 | 0.639 | 0.592 | 0.683 | 0.495 | 0.496 | **0.983** | 0.846 | 0.982 | 0.823 | 0.478 |
| machine_temperature_system_failure | 0.658 | 0.730 | 0.579 | 0.803 | 0.692 | 0.361 | 0.712 | 0.572 | 0.521 | 0.794 | 0.317 | 0.557 | 0.389 | 0.833 | **0.882** | 0.653 | 0.325 | 0.468 |
| nyc_taxi | 0.560 | 0.519 | 0.646 | 0.462 | 0.544 | 0.833 | 0.494 | 0.731 | 0.771 | 0.556 | 0.798 | 0.511 | 0.361 | 0.879 | 0.821 | **0.982** | 0.968 | 0.399 |
| rogue_agent_key_hold | 0.491 | 0.478 | 0.530 | 0.483 | 0.498 | 0.438 | 0.483 | 0.458 | 0.518 | 0.436 | 0.566 | 0.417 | 0.462 | 0.402 | **0.818** | 0.437 |  | 0.521 |
| rogue_agent_key_updown | 0.604 | 0.608 | 0.604 | 0.608 | 0.606 | 0.586 | 0.607 | 0.612 | **0.630** | 0.623 | 0.593 | 0.478 | 0.379 | 0.600 | 0.550 | 0.609 |  | 0.291 |

#### SKAB per-series ROC-AUC

| series | TSJEPAOD(final)-block[pred] | TSJEPAOD(final)-block[combined] | TSJEPAOD-block[pred] | TSJEPAOD-block[embed] | TSJEPAOD-block[combined] | TSJEPAOD-forecast[pred] | TSJEPAOD-forecast[embed] | TSJEPAOD-forecast[combined] | TSJEPAOD(LN)-block[pred] | TSJEPAOD(LN)-block[embed] | TSJEPAOD(LN)-forecast[pred] | LSTMAD | AnomalyTransformer | TSOD-AutoEncoder | TSOD-IForest | TSOD-KNN | SpectralResidual |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| valve1_0 | 0.886 | 0.877 | 0.887 | 0.874 | 0.877 | 0.916 | 0.912 | 0.882 | 0.752 | 0.174 | 0.797 | 0.899 | 0.497 | 0.928 | 0.509 | **0.966** | 0.412 |
| valve1_1 | 0.700 | 0.702 | 0.712 | 0.702 | 0.706 | 0.728 | 0.726 | 0.697 | 0.531 | 0.268 | 0.515 | 0.706 | 0.474 | 0.560 | 0.620 | **0.988** | 0.472 |
| valve1_10 | 0.943 | 0.948 | 0.948 | 0.938 | 0.948 | 0.972 | 0.961 | 0.936 | 0.881 | 0.140 | 0.872 | 0.993 | 0.468 | 0.907 | 0.496 | **1.000** | 0.450 |
| valve1_11 | 0.830 | 0.829 | 0.832 | 0.823 | 0.827 | 0.858 | 0.855 | 0.823 | 0.450 | 0.214 | 0.256 | 0.855 | 0.507 | 0.708 | 0.491 | **0.999** | 0.491 |
| valve1_12 | 0.890 | 0.891 | 0.898 | 0.880 | 0.891 | 0.921 | 0.924 | 0.890 | 0.784 | 0.084 | 0.733 | 0.912 | 0.481 | 0.805 | 0.469 | **0.997** | 0.483 |
| valve1_13 | 0.799 | 0.803 | 0.805 | 0.801 | 0.804 | 0.826 | 0.831 | 0.800 | 0.281 | 0.159 | 0.113 | 0.832 | 0.499 | 0.330 | 0.412 | **1.000** | 0.498 |
| valve1_14 | 0.888 | 0.893 | 0.892 | 0.888 | 0.894 | 0.922 | 0.897 | 0.884 | 0.428 | 0.158 | 0.352 | 0.927 | 0.514 | 0.653 | 0.609 | **0.999** | 0.425 |
| valve1_15 | 0.968 | 0.954 | 0.967 | 0.941 | 0.953 | 0.972 | 0.977 | 0.960 | 0.907 | 0.129 | 0.616 | 0.983 | 0.493 | 0.970 | 0.465 | **1.000** | 0.499 |
| valve1_2 | 0.724 | 0.716 | 0.731 | 0.705 | 0.717 | 0.757 | 0.738 | 0.709 | 0.720 | 0.259 | 0.728 | 0.783 | 0.513 | 0.744 | 0.582 | **0.960** | 0.497 |
| valve1_3 | 0.711 | 0.711 | 0.731 | 0.705 | 0.715 | 0.767 | 0.710 | 0.702 | 0.344 | 0.246 | 0.228 | 0.722 | 0.488 | 0.386 | 0.364 | **0.999** | 0.468 |
| valve1_4 | 0.641 | 0.634 | 0.654 | 0.630 | 0.637 | 0.689 | 0.647 | 0.626 | 0.502 | 0.358 | 0.483 | 0.651 | 0.523 | 0.572 | 0.678 | **1.000** | 0.465 |
| valve1_5 | 0.808 | 0.809 | 0.812 | 0.801 | 0.809 | 0.840 | 0.822 | 0.801 | 0.488 | 0.195 | 0.228 | 0.861 | 0.493 | 0.701 | 0.619 | **0.996** | 0.486 |
| valve1_6 | 0.809 | 0.803 | 0.826 | 0.795 | 0.808 | 0.848 | 0.817 | 0.793 | 0.550 | 0.293 | 0.497 | 0.795 | 0.515 | 0.614 | 0.618 | **1.000** | 0.483 |
| valve1_7 | 0.900 | 0.897 | 0.904 | 0.884 | 0.895 | 0.929 | 0.920 | 0.891 | 0.635 | 0.152 | 0.327 | 0.926 | 0.520 | 0.895 | 0.519 | **1.000** | 0.463 |
| valve1_8 | 0.943 | 0.940 | 0.950 | 0.927 | 0.939 | 0.976 | 0.959 | 0.933 | 0.732 | 0.146 | 0.607 | 0.980 | 0.473 | 0.770 | 0.505 | **0.999** | 0.463 |
| valve1_9 | 0.786 | 0.791 | 0.792 | 0.782 | 0.789 | 0.821 | 0.806 | 0.782 | 0.329 | 0.173 | 0.141 | 0.815 | 0.477 | 0.338 | 0.520 | **1.000** | 0.498 |

### 7.3 Ablations and diagnostics

`results/ablation_results.csv` (block masking, `combined`-trained models scored three ways; tabular: 8 small ADBench sets, seed 0; time series: 3 synthetic + 7 NAB series):

* **SIGReg vs EMA teacher.** Inside the `JEPAOD` network SIGReg wins everywhere (the EMA-based T-JEPA recipe of Section 7.5 is a different network and is not worse than SIGReg): tabular mean AUC 0.77-0.81 vs 0.67-0.75 (EMA), time series 0.72-0.77 vs 0.69-0.71. The EMA variant is also the one whose `embed` score is weakest, consistent with target-scale drift.
* **Encoder final LayerNorm.** Off is better for tabular data (0.804 vs 0.762 `combined`), on is better *in-distribution* for time series (0.767 vs 0.725) but catastrophic under shift (SKAB above). Both detectors ship with it off; the switch (`encoder_norm`) is kept for reproducibility.
* **Reconstruction anchor** (`recon_weight=0.1`, tabular bulk run): no gain over plain SIGReg (see 7.2), so it stays off.

#### Ablation: encoder final LayerNorm x collapse prevention (mean ROC-AUC / AP)

|  | kind | encoder_norm | target_mode | score | auc | ap |
|---|---|---|---|---|---|---|
| 0 | tabular | False | ema | combined | 0.717 | 0.313 |
| 1 | tabular | False | ema | embed | 0.674 | 0.240 |
| 2 | tabular | False | ema | pred | 0.746 | 0.386 |
| 3 | tabular | False | sigreg | combined | 0.804 | 0.433 |
| 4 | tabular | False | sigreg | embed | 0.810 | 0.431 |
| 5 | tabular | False | sigreg | pred | 0.766 | 0.410 |
| 6 | tabular | True | ema | combined | 0.717 | 0.310 |
| 7 | tabular | True | ema | embed | 0.676 | 0.238 |
| 8 | tabular | True | ema | pred | 0.745 | 0.383 |
| 9 | tabular | True | sigreg | combined | 0.762 | 0.349 |
| 10 | tabular | True | sigreg | embed | 0.750 | 0.324 |
| 11 | tabular | True | sigreg | pred | 0.739 | 0.351 |
| 12 | ts | False | ema | combined | 0.707 | 0.337 |
| 13 | ts | False | ema | embed | 0.702 | 0.336 |
| 14 | ts | False | ema | pred | 0.695 | 0.332 |
| 15 | ts | False | sigreg | combined | 0.725 | 0.367 |
| 16 | ts | False | sigreg | embed | 0.719 | 0.365 |
| 17 | ts | False | sigreg | pred | 0.731 | 0.364 |
| 18 | ts | True | ema | combined | 0.707 | 0.336 |
| 19 | ts | True | ema | embed | 0.703 | 0.336 |
| 20 | ts | True | ema | pred | 0.694 | 0.332 |
| 21 | ts | True | sigreg | combined | 0.767 | 0.381 |
| 22 | ts | True | sigreg | embed | 0.744 | 0.365 |
| 23 | ts | True | sigreg | pred | 0.751 | 0.368 |

### 7.4 Runtime

Laptop CPU (4 threads per run). `JEPAOD` (30 epochs, 8 inference masks, 3 scoring passes inside `fit`) is the slowest tabular detector in the comparison, roughly 10x `AutoEncoder`; `epoch_num=10-15` or `device='mps'/'cuda'` bring it to a few seconds. `TSJEPAOD` with the final defaults fits a 20k-step series in ~10 s, between `TimeSeriesOD(AutoEncoder)` and `AnomalyTransformer`.

#### Tabular: Mean fit+score time per dataset split (s)

| model | seconds |
|---|---|
| KNN | 0.030 |
| HBOS | 0.040 |
| LOF | 0.050 |
| COPOD | 0.050 |
| ECOD | 0.060 |
| IForest | 0.080 |
| PCA | 0.150 |
| DeepSVDD | 0.570 |
| OCSVM | 0.820 |
| LUNAR | 2.030 |
| AutoEncoder | 2.340 |
| DIF | 2.720 |
| JEPAOD-ema[embed] | 10.920 |
| JEPAOD-ema[combined] | 10.920 |
| JEPAOD-ema[pred] | 10.920 |
| JEPAOD-recon[embed] | 19.400 |
| JEPAOD-recon[pred] | 19.400 |
| JEPAOD-recon[combined] | 19.400 |
| JEPAOD[combined] | 19.700 |
| JEPAOD[embed] | 19.700 |
| JEPAOD[pred] | 19.700 |

#### Time series: Mean fit time per series (s)

| model | seconds |
|---|---|
| SpectralResidual | 0.000 |
| TSOD-KNN | 0.340 |
| TSOD-IForest | 0.380 |
| MatrixProfile | 0.920 |
| TSOD-AutoEncoder | 3.680 |
| TSJEPAOD(final)-forecast[pred] | 8.310 |
| TSJEPAOD(final)-forecast[embed] | 8.310 |
| TSJEPAOD(final)-forecast[combined] | 8.310 |
| TSJEPAOD(final)-block[embed] | 10.320 |
| TSJEPAOD(final)-block[combined] | 10.320 |
| TSJEPAOD(final)-block[pred] | 10.320 |
| TSJEPAOD-forecast[combined] | 15.340 |
| TSJEPAOD-forecast[embed] | 15.340 |
| TSJEPAOD-forecast[pred] | 15.340 |
| TSJEPAOD(LN)-forecast[embed] | 15.360 |
| TSJEPAOD(LN)-forecast[combined] | 15.360 |
| TSJEPAOD(LN)-forecast[pred] | 15.360 |
| TSJEPAOD-block[combined] | 16.720 |
| TSJEPAOD-block[embed] | 16.720 |
| TSJEPAOD-block[pred] | 16.720 |
| TSJEPAOD(LN)-block[pred] | 16.870 |
| TSJEPAOD(LN)-block[embed] | 16.870 |
| TSJEPAOD(LN)-block[combined] | 16.870 |
| AnomalyTransformer | 45.940 |
| LSTMAD | 72.750 |

<!-- RESULTS:END -->

<!-- TJEPA:BEGIN -->

### 7.5 T-JEPA family: the T-JEPA recipe as a detector, and an untrained control

*Added 2026-11-21. Code: `jepa_od/tjepa.py`, `jepa_od/_tjepa_nets.py`. Benchmarks: `benchmarks/bench_tjepa.py`, `benchmarks/toy_two_features.py`, tables by `benchmarks/make_tjepa_tables.py`. Raw results: `results/tjepa_results.csv`, `results/toy_two_features.csv`.*

**What can be compared.** T-JEPA publishes no outlier-detection numbers. Its paper reports the accuracy and regression error of supervised models trained on the embeddings, and none of those figures can be set against a ROC-AUC. τ-JEPA could not be read (Section 3). The comparison that is possible is to train the T-JEPA recipe on the same data and score rows with the same scores as `JEPAOD`. `jepa_od.TJEPAOD` does that. It is a subclass of `JEPAOD` that replaces the network and the training step and inherits the scores and the PyOD interface.

**How close `TJEPAOD` is to T-JEPA.** It is a re-implementation written from the paper and the defaults of the released code, not the authors' code.

| | T-JEPA (paper and released code) | `TJEPAOD` |
|---|---|---|
| tokens | one per feature, linear tokenizer, fixed sinusoidal positions, a learned [REG] token | the same; tables wider than 64 features are grouped into 64 tokens (`max_tokens`) and categorical features are treated as numeric |
| encoder | post-norm ReLU Transformer, output passed through LayerNorm → Linear → LayerNorm | the same, at the code defaults (4 layers, 8 heads, width 64, feed-forward 256, dropout 0.1), not the sizes tuned per dataset (16 layers in the released launch script) |
| target | EMA copy of the encoder, momentum 0.996 → 1 | the same |
| masking | context share and target share drawn per batch, 4 target subsets among the features outside the context | the same, at the code-default ranges (20-40 % each) |
| predictor | Transformer with a mask token and fixed positions | the same, at the code defaults (2 layers, width 64, 4 heads) |
| loss, optimiser | squared error; AdamW, warm-up and cosine decay, gradients clipped by value | squared error; Adam with zero weight decay (the launch script also sets it to zero), warm-up and cosine decay, gradients clipped by norm |
| training budget | batch 512, learning rate 1e-4, 100 epochs by default; 300 epochs in the launch script; hyper-parameters tuned per dataset with labels | the budget of `JEPAOD`: batch 64, learning rate 1e-3, 30 epochs, 1 warm-up epoch |
| use of the model | embeddings are the input of supervised models | **not part of T-JEPA:** latent prediction error over 8 fixed masks (`pred`), per-token Mahalanobis distance of the target-encoder embeddings (`embed`), and both (`combined`) |

**Variants and controls.** `TJEPAOD-nonorm` (`encoder_norm=False`: pre-norm blocks, no output LayerNorms), `TJEPAOD-noreg` (`n_reg_tokens=0`), `TJEPAOD-repoopt` (T-JEPA's optimiser defaults: batch 512, learning rate 1e-4, 100 epochs, 5 warm-up epochs), and two zero-epoch controls, `JEPAOD-untrained` and `TJEPAOD-untrained` (`epoch_num=0`: the network keeps its random initial weights, and only the score statistics are fitted on the training split). Every fit is scored four ways: `pred`, `embed`, `combined`, and `emb+KNN`, which is PyOD's `KNN` on the flattened token embeddings, the label-free analogue of T-JEPA's protocol of feeding embeddings to a downstream model.

**Setup.** As in Section 7.1: the same 16 datasets, splits and 3 seeds, no tuning. `JEPAOD` was re-run alongside as a reference. Of its 144 rows, 106 are identical to the stored results and 125 agree to 0.001; on the two largest datasets (`magic.gamma`, `skin`) single rows differ by up to 0.021 ROC-AUC, and the means over datasets agree to 0.001. The cause is the thread count: this benchmark ran with 3 threads per job and Section 7.1 with 4, and re-running `magic.gamma` with 4 threads reproduces the stored rows exactly. Results are deterministic for a fixed seed and thread count, not across thread counts. The five benchmark jobs ran in parallel, so fit times are comparable within this section only (`JEPAOD` takes 28 s here and 20 s in Section 7.4). The p-values are two-sided Wilcoxon signed-rank tests on the 16 per-dataset means. They are not corrected for the 18 comparisons made; only the first comparison of finding 5 would survive a Bonferroni correction.

**Findings.**

1. **`TJEPAOD` against `JEPAOD`: higher mean ROC-AUC, lower mean AP, neither difference significant.** `TJEPAOD[combined]` reaches 0.782 / 0.412 and `JEPAOD[combined]` 0.760 / 0.438. `TJEPAOD` is ahead on 10 of 16 datasets and in each of the three seeds, but the paired test gives p = 0.30 for ROC-AUC and p = 0.94 for AP, and the per-seed means of a single detector vary by 0.04 to 0.05, more than the gap between the two. The differences are large in both directions and specific to datasets: `Waveform` 0.870 against 0.634, `skin` 0.858 against 0.748 and `vowels` 0.883 against 0.791 in favour of `TJEPAOD`; `fault` 0.451 against 0.590 and `musk` 0.874 against 1.000 in favour of `JEPAOD`. `TJEPAOD` takes about 2.5 times as long to fit. Its mean ROC-AUC is level with `KNN` (0.786) and above `IForest` (0.767), but `IForest` is the better of the two on 11 of the 16 datasets and both classical detectors have a higher AP (0.449 and 0.477).
2. **T-JEPA's two stabilisers do not change the scores at this budget.** Without the [REG] token `combined` is 0.782, without the output normalisation 0.777 (p = 0.82 and 0.86 against the full recipe). We did not measure the rank of the representations, so this does not contradict the collapse that the T-JEPA authors report without the [REG] token over much longer training. It says that the outlier scores do not depend on the token here.
3. **T-JEPA's own optimiser settings are not better for detection.** With batch 512, learning rate 1e-4 and 100 epochs, `combined` is 0.752 and `pred` 0.725, at twice the fit time (p = 0.35 against the 30-epoch budget).
4. **Untrained control: the `embed` score does not need training.** With zero epochs `embed` reaches 0.770 on the T-JEPA network and 0.746 on the `JEPAOD` network. The trained networks reach 0.763 and 0.750 (8 / 8 and 7 / 9 datasets, p = 0.86 and 0.94). The per-token Mahalanobis distance on the embeddings of a randomly initialised token transformer is therefore a competitive detector by itself, at 2 to 4 s per fit: 0.770 is above every trained deep baseline of Section 7.1, and on the 15 datasets where `PCA` ran it is above `PCA` (0.790 against 0.731, 12 / 3 datasets, p = 0.008 uncorrected), so it is more than a linear Mahalanobis score. This contradicts the reading in earlier versions of Sections 1 and 4.5 that SIGReg's Gaussian shaping is what makes `embed` a good score. On this benchmark the score is equally good with no shaping at all.
5. **Training matters for the prediction error only.** `pred` needs a trained predictor on the T-JEPA network: 0.466 untrained, 0.762 trained, better on all 16 datasets (p < 0.001). On the `JEPAOD` network the gain is smaller and not significant: 0.696 untrained, 0.749 trained (10 / 5 datasets, p = 0.09). We did not investigate why an untrained `JEPAOD` predictor is this far above chance. The trained `combined` scores cannot be told apart from the untrained controls: `TJEPAOD[combined]` 0.782 against `TJEPAOD-untrained[embed]` 0.770 (7 / 9 datasets, p = 1.0), and `JEPAOD[combined]` 0.760 against `JEPAOD-untrained[combined]` 0.750 (9 / 7, p = 0.86).
6. **Embeddings plus a classical detector is the weaker route, and SIGReg training makes it worse.** `emb+KNN` scores 0.68 to 0.70 for the trained T-JEPA variants with a normalised output, below their own `embed` score and below `KNN` on the raw features (0.786); without the output normalisation it reaches 0.761. For `JEPAOD`, `KNN` on the trained embeddings (0.675) is worse than on the untrained ones (0.757; 13 / 2 datasets, p = 0.005 uncorrected). This is consistent with the transductive contamination of Section 8: SIGReg pushes the embeddings of the unlabelled outliers in the training split towards the same Gaussian as the inliers.
7. **Two-feature toy problem (Section 4.6; last table below).** The LayerNorm failure reproduces for `JEPAOD`: `combined` is 0.33 with a final LayerNorm (an earlier run of this problem, quoted in Sections 1 and 4.6, gave 0.29) and 0.87 without. It does **not** occur for `TJEPAOD`, whose encoder output is normalised by default (0.96, and 0.99 without the normalisation). The rule "no final LayerNorm" therefore holds for the SIGReg-trained network and is not a general property of latent-prediction scores. We did not isolate which difference (EMA target, tokenizer, masking) removes the failure. The untrained `JEPAOD` control scores 0.97 here against 0.87 after 30 epochs, in line with the observation in Section 4.6 that more training lowers the score on this problem.

**What this changes.**

* `TJEPAOD` is a usable second tabular member of the family, with the numerically highest mean ROC-AUC of the deep detectors here. It is not a demonstrated improvement over `JEPAOD`, which is about 2.5 times faster and has the higher AP. The benchmark does not separate the two.
* The benchmark does not support the claim that JEPA *training* is why these detectors work on tabular data. What it supports is narrower: (a) a per-token Mahalanobis score on the features of a random token transformer is a strong and cheap detector; (b) training adds a prediction-error score that is clearly better than its untrained counterpart on the T-JEPA network, and adding it raises the mean by about 0.01, which is within the noise of 16 datasets.
* The untrained control was not run for `TSJEPAOD` in this section. Section 7.6 runs it.
* A mean difference of 0.02 ROC-AUC is not detectable with 16 datasets and 3 seeds. Separating the family members, or showing a benefit of training, needs the full ADBench sweep and more seeds. Section 7.6 is that sweep: on 47 datasets the two family members are level, both are mid-table, and the controls score at least as high as the trained models. Where this section and Section 7.6 disagree, Section 7.6 is the better evidence.

Reference check: 144 JEPAOD rows of this run against results/tabular_results.csv: 106 identical, 125 within 0.001, largest absolute ROC-AUC difference 0.021. Datasets with a difference of 0.001 or more: 22_magic.gamma (0.021), 33_skin (0.019), 31_satimage-2 (0.003).

#### T-JEPA family, 16 ADBench datasets, mean of 3 seeds: mean ROC-AUC / AP per score

| variant | pred | embed | combined | emb+KNN | combined ROC-AUC by seed | fit time (s) |
|---|---|---|---|---|---|---|
| JEPAOD | 0.749 / 0.422 | 0.750 / 0.432 | 0.760 / 0.438 | 0.675 / 0.321 | 0.769 / 0.735 / 0.776 | 28.1 |
| TJEPAOD | 0.762 / 0.390 | 0.763 / 0.410 | 0.782 / 0.412 | 0.681 / 0.369 | 0.811 / 0.759 / 0.778 | 68.9 |
| TJEPAOD-nonorm | 0.765 / 0.381 | 0.761 / 0.452 | 0.777 / 0.444 | 0.761 / 0.386 | 0.782 / 0.749 / 0.801 | 68.4 |
| TJEPAOD-noreg | 0.766 / 0.393 | 0.770 / 0.425 | 0.782 / 0.410 | 0.698 / 0.375 | 0.803 / 0.737 / 0.806 | 65.9 |
| TJEPAOD-repoopt | 0.725 / 0.411 | 0.770 / 0.429 | 0.752 / 0.428 | 0.685 / 0.352 | 0.755 / 0.733 / 0.767 | 143.8 |
| JEPAOD-untrained | 0.696 / 0.406 | 0.746 / 0.414 | 0.750 / 0.435 | 0.757 / 0.397 | 0.745 / 0.743 / 0.761 | 2.4 |
| TJEPAOD-untrained | 0.466 / 0.190 | 0.770 / 0.435 | 0.641 / 0.324 | 0.667 / 0.332 | 0.653 / 0.615 / 0.654 | 3.8 |

#### All detectors ranked by mean ROC-AUC (20 columns; PCA has 15 datasets)

| detector | mean ROC-AUC | mean AP | avg rank | wins |
|---|---|---|---|---|
| KNN | 0.786 | 0.449 | 6.97 | 3 |
| TJEPAOD[combined] | 0.782 | 0.412 | 9.38 | 1 |
| TJEPAOD-noreg[combined] | 0.782 | 0.410 | 8.69 | 0 |
| TJEPAOD-nonorm[combined] | 0.777 | 0.444 | 8.22 | 0 |
| TJEPAOD-untrained[embed] | 0.770 | 0.435 | 8.75 | 0 |
| IForest | 0.767 | 0.477 | 7.16 | 2 |
| TJEPAOD[embed] | 0.763 | 0.410 | 9.25 | 1 |
| TJEPAOD-nonorm[embed] | 0.761 | 0.452 | 9.47 | 0 |
| JEPAOD[combined] | 0.760 | 0.438 | 10.41 | 0 |
| JEPAOD-untrained[combined] | 0.750 | 0.435 | 11.47 | 0 |
| AutoEncoder | 0.746 | 0.375 | 12.06 | 0 |
| DeepSVDD | 0.737 | 0.358 | 11.06 | 1 |
| DIF | 0.733 | 0.383 | 10.50 | 1 |
| PCA | 0.731 | 0.442 | 12.60 | 1 |
| LUNAR | 0.729 | 0.357 | 9.44 | 3 |
| HBOS | 0.716 | 0.400 | 12.84 | 0 |
| COPOD | 0.710 | 0.377 | 12.44 | 0 |
| OCSVM | 0.701 | 0.340 | 12.81 | 0 |
| LOF | 0.701 | 0.339 | 11.62 | 2 |
| ECOD | 0.697 | 0.380 | 14.41 | 0 |

#### Per-dataset ROC-AUC (mean of seeds; best of the row in bold)

| dataset | JEPAOD[combined] | TJEPAOD[combined] | TJEPAOD[embed] | TJEPAOD-nonorm[combined] | TJEPAOD-noreg[combined] | TJEPAOD-untrained[embed] | JEPAOD-untrained[combined] | AutoEncoder | IForest | KNN |
|---|---|---|---|---|---|---|---|---|---|---|
| fault | 0.590 | 0.451 | 0.442 | 0.564 | 0.449 | 0.465 | 0.443 | 0.651 | 0.554 | **0.719** |
| InternetAds | 0.586 | 0.639 | 0.637 | 0.595 | 0.631 | 0.641 | 0.592 | 0.543 | 0.667 | **0.687** |
| Ionosphere | 0.803 | 0.769 | 0.802 | 0.772 | 0.771 | 0.799 | 0.813 | 0.917 | 0.823 | **0.919** |
| magic.gamma | 0.684 | 0.685 | 0.584 | 0.748 | 0.761 | 0.713 | 0.701 | 0.732 | 0.725 | **0.811** |
| musk | 1.000 | 0.874 | 0.786 | 0.999 | 0.868 | 0.991 | 1.000 | 0.923 | **1.000** | 0.534 |
| Pima | 0.658 | 0.653 | 0.667 | 0.669 | 0.662 | **0.671** | 0.645 | 0.638 | 0.659 | 0.629 |
| satimage-2 | **0.993** | 0.976 | 0.969 | 0.979 | 0.979 | 0.971 | 0.976 | 0.950 | 0.989 | 0.948 |
| skin | 0.748 | **0.858** | 0.782 | 0.768 | 0.771 | 0.785 | 0.610 | 0.636 | 0.664 | 0.717 |
| speech | 0.491 | 0.505 | 0.505 | 0.496 | 0.491 | 0.505 | 0.485 | 0.490 | **0.515** | 0.497 |
| thyroid | 0.887 | 0.930 | 0.960 | 0.957 | 0.937 | 0.971 | 0.937 | 0.943 | **0.981** | 0.956 |
| vowels | 0.791 | 0.883 | 0.852 | 0.826 | 0.858 | 0.822 | 0.785 | 0.931 | 0.752 | **0.975** |
| Waveform | 0.634 | 0.870 | **0.900** | 0.828 | 0.858 | 0.689 | 0.677 | 0.641 | 0.707 | 0.757 |
| WBC | **0.995** | 0.987 | 0.982 | **0.995** | 0.984 | 0.981 | 0.994 | 0.978 | **0.995** | **0.995** |
| Wilt | 0.649 | 0.661 | 0.544 | 0.492 | 0.684 | 0.529 | 0.631 | 0.575 | 0.453 | **0.701** |
| wine | 0.759 | 0.825 | 0.844 | 0.823 | 0.852 | 0.839 | 0.764 | 0.589 | 0.847 | **0.995** |
| cardio | 0.897 | 0.953 | **0.955** | 0.927 | 0.953 | 0.948 | 0.944 | 0.797 | 0.935 | 0.736 |
| **mean** | 0.760 | 0.782 | 0.763 | 0.777 | 0.782 | 0.770 | 0.750 | 0.746 | 0.767 | 0.786 |

#### Paired comparisons over the 16 datasets (two-sided Wilcoxon signed-rank on the per-dataset means, not corrected for multiple comparisons)

|  | A | B | ROC-AUC A / B | datasets A / B better | p (ROC-AUC) | AP A / B | p (AP) |
|---|---|---|---|---|---|---|---|
| 1 | TJEPAOD[combined] | JEPAOD[combined] | 0.782 / 0.760 | 10 / 6 | 0.298 | 0.412 / 0.438 | 0.940 |
| 2 | TJEPAOD[embed] | JEPAOD[embed] | 0.763 / 0.750 | 10 / 6 | 0.562 | 0.410 / 0.432 | 0.860 |
| 3 | TJEPAOD[pred] | JEPAOD[pred] | 0.762 / 0.749 | 10 / 6 | 0.562 | 0.390 / 0.422 | 0.980 |
| 4 | TJEPAOD-nonorm[combined] | TJEPAOD[combined] | 0.777 / 0.782 | 8 / 8 | 0.860 | 0.444 / 0.412 | 0.821 |
| 5 | TJEPAOD-noreg[combined] | TJEPAOD[combined] | 0.782 / 0.782 | 7 / 9 | 0.821 | 0.410 / 0.412 | 0.632 |
| 6 | TJEPAOD-repoopt[combined] | TJEPAOD[combined] | 0.752 / 0.782 | 6 / 10 | 0.348 | 0.428 / 0.412 | 0.464 |
| 7 | TJEPAOD[embed] | TJEPAOD-untrained[embed] | 0.763 / 0.770 | 8 / 8 | 0.860 | 0.410 / 0.435 | 0.669 |
| 8 | JEPAOD[embed] | JEPAOD-untrained[embed] | 0.750 / 0.746 | 7 / 9 | 0.940 | 0.432 / 0.414 | 0.159 |
| 9 | TJEPAOD[pred] | TJEPAOD-untrained[pred] | 0.762 / 0.466 | 16 / 0 | <0.001 | 0.390 / 0.190 | 0.001 |
| 10 | JEPAOD[pred] | JEPAOD-untrained[pred] | 0.749 / 0.696 | 10 / 5 | 0.088 | 0.422 / 0.406 | 0.334 |
| 11 | JEPAOD[combined] | JEPAOD-untrained[combined] | 0.760 / 0.750 | 9 / 7 | 0.860 | 0.438 / 0.435 | 0.980 |
| 12 | TJEPAOD[combined] | TJEPAOD-untrained[embed] | 0.782 / 0.770 | 7 / 9 | 1.000 | 0.412 / 0.435 | 0.860 |
| 13 | JEPAOD[combined] | TJEPAOD-untrained[embed] | 0.760 / 0.770 | 6 / 10 | 0.252 | 0.438 / 0.435 | 0.860 |
| 14 | TJEPAOD[emb+KNN] | TJEPAOD[embed] | 0.681 / 0.763 | 6 / 10 | 0.211 | 0.369 / 0.410 | 0.495 |
| 15 | JEPAOD-untrained[emb+KNN] | JEPAOD[emb+KNN] | 0.757 / 0.675 | 13 / 2 | 0.005 | 0.397 / 0.321 | 0.003 |
| 16 | TJEPAOD[combined] | KNN | 0.782 / 0.786 | 7 / 9 | 0.706 | 0.412 / 0.449 | 0.433 |
| 17 | TJEPAOD[combined] | IForest | 0.782 / 0.767 | 5 / 11 | 0.821 | 0.412 / 0.477 | 0.348 |
| 18 | TJEPAOD-untrained[embed] | PCA | 0.790 / 0.731 | 12 / 3 | 0.008 | 0.442 / 0.442 | 0.303 |

#### Two-feature toy problem: mean ROC-AUC over 3 seeds (per-seed values in brackets)

| detector | pred | embed | combined |
|---|---|---|---|
| JEPAOD | 0.917 (0.81 / 0.96 / 0.97) | 0.722 (0.56 / 0.65 / 0.95) | 0.866 (0.72 / 0.89 / 0.99) |
| JEPAOD(encoder_norm=True) | 0.265 (0.30 / 0.32 / 0.17) | 0.443 (0.31 / 0.30 / 0.72) | 0.330 (0.31 / 0.31 / 0.38) |
| JEPAOD-untrained | 0.947 (0.95 / 0.99 / 0.90) | 0.864 (0.77 / 0.82 / 1.00) | 0.966 (0.93 / 0.97 / 1.00) |
| TJEPAOD | 0.900 (0.84 / 0.86 / 1.00) | 0.985 (0.97 / 0.99 / 1.00) | 0.960 (0.93 / 0.95 / 1.00) |
| TJEPAOD-nonorm | 0.940 (0.86 / 0.96 / 1.00) | 0.991 (0.98 / 1.00 / 1.00) | 0.988 (0.97 / 0.99 / 1.00) |
| TJEPAOD-untrained | 0.560 (0.96 / 0.68 / 0.04) | 0.985 (0.97 / 0.99 / 1.00) | 0.767 (0.97 / 0.96 / 0.37) |
| KNN | | | 0.989 (0.97 / 1.00 / 1.00) |
| IForest | | | 0.988 (0.97 / 1.00 / 1.00) |

<!-- TJEPA:END -->

<!-- EXTENDED:BEGIN -->

### 7.6 Extended benchmark: all 47 ADBench datasets with 5 seeds, and the untrained control for time series

*Added 2026-11-21. Code: `benchmarks/bench_extended.py`, the `--epochs 0` option of `benchmarks/bench_ts_jepa_final.py`, tables by `benchmarks/make_extended_tables.py`. Raw results: `results/extended_results.csv`, `results/ts_control_trained.csv`, `results/ts_control_untrained.csv`.*

**Why.** Section 7.5 left two questions open: whether 16 datasets and 3 seeds were too few to see a benefit of training, and whether the untrained control changes the time-series results. This section answers both. On tabular data more data does not reveal a benefit of training, and it overturns the ranking of Section 7.1. On time series training helps in one setting out of three.

**Setup, tabular.** All 47 datasets of the ADBench classical suite: the 16 of Section 7.1 and the other 31, fetched by `download_data.py --all-adbench`. 5 seeds. Otherwise the protocol of Section 7.1: at most 20 000 rows (a seeded subsample), a stratified 60/40 split per seed, detectors fitted without labels on the contaminated training split, ROC-AUC and AP on the test split, default parameters, no tuning. Columns: the 12 PyOD baselines of Section 7.1, `JEPAOD`, `TJEPAOD` and their zero-epoch controls, each fit scored as `pred`, `embed`, `combined` and `emb+KNN`. Every fit ran on one thread, with 13 dataset-seed tasks in parallel, so the times include contention and are comparable within this section only. All 235 dataset-seed pairs produced results. Eight of them (seeds 0 and 1 of `wine`, `Hepatitis`, `smtp` and `cardio`) come from a first test of the script with the same settings and 8 parallel tasks; `results/bench_extended.log` covers the other 227. PyOD's `PCA` raised an error ("Input contains infinity or a value too large") in 33 of them: on every seed of `backdoor`, `campaign`, `census`, `mnist` and `optdigits`, and on some seeds of `Cardiotocography`, `fault` and `cardio`. Its mean is over 42 datasets and is not comparable with the other columns. We did not investigate the cause. No other fit failed.

**Statistics.** The 17 comparisons of the third table were written into `make_extended_tables.py` before the results were looked at. Each is a two-sided Wilcoxon signed-rank test on the per-dataset means, with a Holm correction over the 17 tests and a bootstrap 95 % interval for the mean difference. The size analysis in the fifth table was added after seeing the results and is labelled post hoc.

**Consistency with the earlier runs.** On the 16 datasets and 3 seeds shared with Sections 7.1 and 7.5, every row of the two zero-epoch controls and of `KNN`, `IForest`, `ECOD`, `DeepSVDD` and `DIF` is identical to the stored one. The trained rows differ, because this run uses one thread and the earlier ones three or four: `JEPAOD[combined]` on 12 of 48 rows (largest difference 0.015) and `TJEPAOD[combined]` on 35 of 48 (largest 0.076). The means agree: 0.760 against 0.760 and 0.780 against 0.782.

**Findings, tabular.**

1. **On the full suite the trained JEPA detectors are mid-table.** `JEPAOD[combined]` reaches 0.736 ROC-AUC / 0.353 AP and `TJEPAOD[combined]` 0.732 / 0.318. Of the 16 columns of the first table they are 9th and 11th by mean ROC-AUC and 13th and 10th by average rank. `JEPAOD[combined]` is not the best column on any of the 47 datasets.
2. **`JEPAOD` is significantly behind `IForest` and is not ahead of the other deep detectors.** `IForest` reaches 0.763 and is the better of the two on 35 of 47 datasets (difference -0.027, interval -0.045 to -0.009, corrected p = 0.010). This is the only comparison with a baseline that survives the correction. `AutoEncoder` (0.748 / 0.333) has the higher mean ROC-AUC and `JEPAOD` the higher AP, neither significantly (p = 0.33 and 0.70). `KNN` has the same mean (0.732) and is the better of the two on 31 datasets; its mean is pulled down by a few datasets where it fails (`http` 0.036, `optdigits` 0.432, `musk` 0.504). The statement of Sections 1 and 7.1 that `JEPAOD` has the highest mean of the deep detectors does not hold on the full suite: `AutoEncoder` 0.748, `JEPAOD` 0.736, `DIF` 0.734, `DeepSVDD` 0.729, `LUNAR` 0.696.
3. **The 16 datasets of Section 7.1 flattered the JEPA detectors.** On those 16, now with 5 seeds, `JEPAOD` (0.753) and `TJEPAOD` (0.773) are above `AutoEncoder` (0.736). On the 31 added datasets they are below it (0.728 and 0.711 against 0.754), while `IForest` is the same on both parts (0.764 and 0.763). The 16 were a convenience subset and not a random sample of the 47, and the rankings drawn from them do not generalise.
4. **The zero-epoch controls score at least as high as the trained detectors.** `JEPAOD-untrained[combined]` reaches 0.751 / 0.379 against 0.736 / 0.353 for the trained model. The control is better on 32 of 47 datasets and in each of the five seeds (difference -0.015, interval -0.033 to +0.003, p = 0.055 before and 0.66 after correction). `TJEPAOD-untrained[embed]` reaches 0.768 / 0.371 against 0.732 / 0.318 for `TJEPAOD[combined]` (control better on 29 datasets, p = 0.057 before correction) and against 0.726 for `TJEPAOD[embed]` (34 datasets, difference -0.041, interval -0.073 to -0.012, p = 0.004 before and 0.062 after correction). With three times the datasets of Section 7.5 the sign is against training in all three comparisons, and none is significant after correction. What the data support: at this budget training gives no benefit on the default scores, and probably costs a little.
5. **Training makes the embeddings worse for a nearest-neighbour detector.** `JEPAOD[emb+KNN]` is 0.664 trained and 0.726 untrained; the control is better on 40 of 47 datasets (difference -0.062, interval -0.093 to -0.035, corrected p < 0.001 for ROC-AUC and for AP). This is the clearest effect of training in the table, and it is negative.
6. **Only the T-JEPA prediction error needs training.** `TJEPAOD[pred]` is 0.702 trained and 0.479 untrained (41 of 47 datasets, corrected p < 0.001). For `JEPAOD[pred]` training changes nothing: 0.719 against 0.722 (p = 0.61), with a lower AP after training (0.338 against 0.374, p = 0.031 before and 0.44 after correction). The gain reported for `JEPAOD[pred]` in Section 7.5 (0.696 to 0.749 on 16 datasets, p = 0.09) does not hold on 47.
7. **`TJEPAOD` and `JEPAOD` cannot be separated.** 0.732 against 0.736 ROC-AUC (`TJEPAOD` ahead on 29 of 47 datasets, interval of the difference -0.033 to +0.024, p = 0.32) and 0.318 against 0.353 AP (p = 0.34), at twice the fit time. The ROC-AUC lead of Section 7.5 belonged to the 16-dataset subset.
8. **The untrained per-token Mahalanobis score is level with `IForest`, not better.** `TJEPAOD-untrained[embed]` 0.768 / 0.371 against `IForest` 0.763 / 0.384: better on 20 datasets and worse on 27, p = 0.95. Against `PCA` on its 42 datasets it is 0.770 against 0.738 (p = 0.008 before and 0.10 after correction). It takes 15.5 s per fit here against 0.1 s for `IForest`, so it is an observation about random token transformers and not a detector to recommend. Section 7.5 called it "strong and cheap"; it is as strong as `IForest` and more than a hundred times slower.
9. **Post hoc: for `TJEPAOD` the loss from training grows with the size of the training split** (fifth table). The difference between `TJEPAOD[embed]` and its control correlates with the number of training rows at rho = -0.56 (p < 0.001). In the larger half of the datasets `TJEPAOD[combined]` is 0.074 below the control, in the smaller half level with it. The largest losses are on `cover` (-0.37), `mammography` (-0.28), `shuttle` (-0.25) and `celeba` (-0.24). `JEPAOD` shows no such dependence (rho = -0.11). With a fixed number of epochs a larger split means more gradient steps, so this is consistent with the T-JEPA network losing outlier signal as training goes on, the effect seen for time series in Section 7.2. Size is confounded with everything else that separates large datasets from small ones, and the analysis was not planned; a sweep over epochs on the large datasets would test it.

**Setup, time series.** `TSJEPAOD` at its class defaults (10 epochs, at most 5 000 training windows) against the same class with `epochs=0`, 5 seeds, the three protocols of Section 7.2, six variants (two maskings, three scores). Synthetic: 3 configurations and 5 seeds give 15 different series. NAB: 7 series, 5 initialisations each. SKAB: 16 files, 5 initialisations each. Tests are Wilcoxon signed-rank over series with a Holm correction over the 18 rows of the last table. The seed-0 trained rows agree with `results/ts_results_jepa_final.csv` to within 0.002 ROC-AUC (that run used three threads and this one two).

**Findings, time series.**

10. **Synthetic series: training is what makes the prediction error work.** The default `block[pred]` reaches 0.941 trained and 0.798 untrained, better on all 15 series (difference +0.144, interval +0.088 to +0.199, corrected p < 0.001); `forecast[pred]` 0.946 against 0.786. An untrained `pred` would be below `LSTMAD` (0.866 in Section 7.2). This is the one result in this report that the JEPA training objective demonstrably produces. It comes with a qualification: on the same series the untrained network's `embed` score reaches 0.932, above every baseline mean of Section 7.2, and the trained default is ahead of it by 0.010 (13 of 15 series, p = 0.015; post hoc, uncorrected). The lead over the baselines does not depend on training. The last 0.01 does.
11. **SKAB: training adds nothing to the default.** `block[pred]` 0.825 trained against 0.831 untrained, `forecast[pred]` 0.857 against 0.859. The parity with `LSTMAD` (0.853) reported in Section 7.2 is therefore not a result of training. Only `forecast[combined]` gains (0.819 against 0.795, on all 16 files). The 16 files are scored by the same five fitted models per masking, so they are not independent, and the p-values of the SKAB rows overstate the evidence; the "significant" difference of -0.006 for `block[pred]` has no practical meaning.
12. **NAB: no detectable effect.** `block[pred]` 0.628 against 0.671 and `forecast[pred]` 0.585 against 0.664, with 7 series, wide intervals and every p above 0.29 before correction. The untrained `pred` is numerically higher, which fits the diagnosis of Section 7.2 that transductive training absorbs the anomalous regime.
13. **`embed` needs no training on any group**: 0.928 against 0.932 (synthetic), 0.825 against 0.828 (SKAB), 0.627 against 0.619 (NAB) for `block`.

**What this changes.**

* The rankings of Sections 1, 7.1 and 7.5 were measured on 16 datasets and do not survive the full suite. On 47 datasets `JEPAOD` and `TJEPAOD` are ordinary mid-table detectors. `JEPAOD` is significantly worse than `IForest`, neither is ahead of `AutoEncoder`, and they take about 40 and 80 times as long to fit as `AutoEncoder` and one to two thousand times as long as `IForest`.
* On tabular data there is no evidence that JEPA training helps outlier detection, and consistent evidence, not significant after correction, that it costs a little at this budget. The one score that needs training, the T-JEPA prediction error, is no better than the untrained `embed` score.
* On time series the training objective earns the default score on synthetic anomalies that break temporal structure, and nothing measurable on SKAB and NAB.
* What remains as positive results: the prediction-error score for time series with structure-breaking anomalies; the two failure modes of Section 4.6; and the observation that per-token Mahalanobis distances on random token-transformer features match `IForest`.
* Not tested, so not ruled out: other training budgets (finding 9 suggests fewer steps on large tables), early stopping, tuned hyper-parameters, training on clean data only, and the TSB-AD benchmark. A claim that training helps under any of these needs the same zero-epoch control.

Coverage: 47 datasets, 5 seeds, 235 dataset-seed pairs with results. Fits that raised an error: PCA 33.

#### Extended benchmark: 47 ADBench datasets, mean of 5 seeds, ranked by mean ROC-AUC (16 columns; time is fit plus scoring with one thread)

| detector | mean ROC-AUC | mean AP | avg rank | wins | datasets | mean time (s) |
|---|---|---|---|---|---|---|
| TJEPAOD-untrained[embed] | 0.768 | 0.371 | 6.46 | 1 | 47 | 15.5 |
| IForest | 0.763 | 0.384 | 6.46 | 5 | 47 | 0.1 |
| JEPAOD-untrained[combined] | 0.751 | 0.379 | 7.73 | 2 | 47 | 10.7 |
| AutoEncoder | 0.748 | 0.333 | 8.48 | 0 | 47 | 2.9 |
| COPOD | 0.746 | 0.346 | 7.89 | 4 | 47 | 0.1 |
| ECOD | 0.742 | 0.359 | 8.15 | 3 | 47 | 0.1 |
| PCA | 0.738 | 0.393 | 8.40 | 2 | 42 | 0.2 |
| HBOS | 0.737 | 0.341 | 8.39 | 4 | 47 | 0.1 |
| JEPAOD[combined] | 0.736 | 0.353 | 9.39 | 0 | 47 | 118.6 |
| DIF | 0.734 | 0.317 | 8.64 | 5 | 47 | 7.2 |
| TJEPAOD[combined] | 0.732 | 0.318 | 8.55 | 3 | 47 | 239.7 |
| KNN | 0.732 | 0.360 | 6.98 | 6 | 47 | 0.2 |
| DeepSVDD | 0.729 | 0.317 | 9.19 | 3 | 47 | 1.0 |
| LUNAR | 0.696 | 0.289 | 9.47 | 3 | 47 | 9.7 |
| OCSVM | 0.685 | 0.293 | 10.39 | 1 | 47 | 4.7 |
| LOF | 0.666 | 0.281 | 10.61 | 3 | 47 | 0.2 |

#### JEPA family and untrained controls: mean ROC-AUC / AP per score (47 datasets)

| variant | pred | embed | combined | emb+KNN | combined ROC-AUC by seed | fit time (s) |
|---|---|---|---|---|---|---|
| JEPAOD | 0.719 / 0.338 | 0.737 / 0.360 | 0.736 / 0.353 | 0.664 / 0.283 | 0.739 / 0.744 / 0.743 / 0.735 / 0.721 | 118.6 |
| JEPAOD-untrained | 0.722 / 0.374 | 0.741 / 0.357 | 0.751 / 0.379 | 0.726 / 0.330 | 0.748 / 0.757 / 0.757 / 0.746 / 0.746 | 10.7 |
| TJEPAOD | 0.702 / 0.308 | 0.726 / 0.317 | 0.732 / 0.318 | 0.640 / 0.274 | 0.740 / 0.745 / 0.723 / 0.740 / 0.715 | 239.7 |
| TJEPAOD-untrained | 0.479 / 0.183 | 0.768 / 0.371 | 0.645 / 0.282 | 0.660 / 0.284 | 0.626 / 0.629 / 0.653 / 0.701 / 0.618 | 15.5 |

#### Paired comparisons over the datasets (two-sided Wilcoxon signed-rank on per-dataset means; Holm correction over the 17 comparisons, which were fixed in advance; CI: bootstrap over datasets)

|  | A | B | datasets | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm) | AP A / B | p AP | p AP (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | JEPAOD[combined] | JEPAOD-untrained[combined] | 47 | 0.736 / 0.751 | -0.015 [-0.033, +0.003] | 14 / 32 | 0.055 | 0.662 | 0.353 / 0.379 | 0.050 | 0.603 |
| 2 | JEPAOD[embed] | JEPAOD-untrained[embed] | 47 | 0.737 / 0.741 | -0.004 [-0.018, +0.010] | 17 / 29 | 0.249 | 1.000 | 0.360 / 0.357 | 0.516 | 1.000 |
| 3 | JEPAOD[pred] | JEPAOD-untrained[pred] | 47 | 0.719 / 0.722 | -0.004 [-0.030, +0.024] | 20 / 27 | 0.611 | 1.000 | 0.338 / 0.374 | 0.031 | 0.437 |
| 4 | JEPAOD[emb+KNN] | JEPAOD-untrained[emb+KNN] | 47 | 0.664 / 0.726 | -0.062 [-0.093, -0.035] | 6 / 40 | <0.001 | <0.001 | 0.283 / 0.330 | <0.001 | <0.001 |
| 5 | TJEPAOD[combined] | TJEPAOD-untrained[embed] | 47 | 0.732 / 0.768 | -0.035 [-0.066, -0.006] | 18 / 29 | 0.057 | 0.662 | 0.318 / 0.371 | 0.074 | 0.670 |
| 6 | TJEPAOD[embed] | TJEPAOD-untrained[embed] | 47 | 0.726 / 0.768 | -0.041 [-0.073, -0.012] | 12 / 34 | 0.004 | 0.062 | 0.317 / 0.371 | 0.011 | 0.171 |
| 7 | TJEPAOD[pred] | TJEPAOD-untrained[pred] | 47 | 0.702 / 0.479 | +0.223 [+0.168, +0.282] | 41 / 6 | <0.001 | <0.001 | 0.308 / 0.183 | <0.001 | 0.001 |
| 8 | TJEPAOD[combined] | JEPAOD[combined] | 47 | 0.732 / 0.736 | -0.004 [-0.033, +0.024] | 29 / 18 | 0.320 | 1.000 | 0.318 / 0.353 | 0.341 | 1.000 |
| 9 | JEPAOD[combined] | AutoEncoder | 47 | 0.736 / 0.748 | -0.011 [-0.035, +0.011] | 21 / 26 | 0.326 | 1.000 | 0.353 / 0.333 | 0.702 | 1.000 |
| 10 | JEPAOD[combined] | KNN | 47 | 0.736 / 0.732 | +0.005 [-0.046, +0.064] | 16 / 31 | 0.166 | 1.000 | 0.353 / 0.360 | 0.058 | 0.627 |
| 11 | JEPAOD[combined] | IForest | 47 | 0.736 / 0.763 | -0.027 [-0.045, -0.009] | 12 / 35 | <0.001 | 0.010 | 0.353 / 0.384 | 0.035 | 0.453 |
| 12 | TJEPAOD[combined] | KNN | 47 | 0.732 / 0.732 | +0.001 [-0.052, +0.059] | 17 / 30 | 0.326 | 1.000 | 0.318 / 0.360 | 0.057 | 0.627 |
| 13 | TJEPAOD[combined] | IForest | 47 | 0.732 / 0.763 | -0.031 [-0.062, -0.000] | 15 / 32 | 0.061 | 0.662 | 0.318 / 0.384 | 0.076 | 0.670 |
| 14 | TJEPAOD-untrained[embed] | KNN | 47 | 0.768 / 0.732 | +0.036 [-0.017, +0.096] | 27 / 20 | 0.434 | 1.000 | 0.371 / 0.360 | 0.912 | 1.000 |
| 15 | TJEPAOD-untrained[embed] | IForest | 47 | 0.768 / 0.763 | +0.004 [-0.011, +0.020] | 20 / 27 | 0.946 | 1.000 | 0.371 / 0.384 | 0.197 | 1.000 |
| 16 | TJEPAOD-untrained[embed] | PCA | 42 | 0.770 / 0.738 | +0.032 [+0.011, +0.057] | 27 / 15 | 0.008 | 0.100 | 0.382 / 0.393 | 0.872 | 1.000 |
| 17 | JEPAOD-untrained[combined] | AutoEncoder | 47 | 0.751 / 0.748 | +0.003 [-0.021, +0.026] | 28 / 19 | 0.453 | 1.000 | 0.379 / 0.333 | 0.088 | 0.670 |

#### Mean ROC-AUC on the 16 datasets of Section 7.1 and on the datasets added here

| detector | original 16 (n=16) | added (n=31) | all (n=47) |
|---|---|---|---|
| KNN | 0.783 | 0.705 | 0.732 |
| IForest | 0.764 | 0.763 | 0.763 |
| AutoEncoder | 0.736 | 0.754 | 0.748 |
| JEPAOD[combined] | 0.753 | 0.728 | 0.736 |
| JEPAOD-untrained[combined] | 0.748 | 0.752 | 0.751 |
| TJEPAOD[combined] | 0.773 | 0.711 | 0.732 |
| TJEPAOD-untrained[embed] | 0.764 | 0.769 | 0.768 |

#### Post hoc: trained minus control ROC-AUC against the size of the training split (mean difference, with datasets where the trained model / the control is better in brackets; not corrected, not fixed in advance)

| trained | control | Spearman rho with n_train | smaller half (n_train <= 2524, 24 datasets) | larger half (23 datasets) |
|---|---|---|---|---|
| JEPAOD[combined] | JEPAOD-untrained[combined] | -0.11 (p = 0.476) | -0.010 (4 / 19) | -0.019 (10 / 13) |
| JEPAOD[embed] | JEPAOD-untrained[embed] | +0.01 (p = 0.928) | -0.006 (8 / 15) | -0.002 (9 / 14) |
| JEPAOD[pred] | JEPAOD-untrained[pred] | -0.25 (p = 0.096) | +0.008 (10 / 14) | -0.016 (10 / 13) |
| TJEPAOD[combined] | TJEPAOD-untrained[embed] | -0.36 (p = 0.013) | +0.003 (11 / 13) | -0.074 (7 / 16) |
| TJEPAOD[embed] | TJEPAOD-untrained[embed] | -0.56 (p < 0.001) | +0.004 (7 / 16) | -0.088 (5 / 18) |
| TJEPAOD[pred] | TJEPAOD-untrained[pred] | -0.17 (p = 0.241) | +0.254 (19 / 5) | +0.190 (22 / 1) |

#### Per-dataset ROC-AUC (mean of seeds; best of the row in bold)

| dataset | KNN | IForest | AutoEncoder | JEPAOD[combined] | JEPAOD-untrained[combined] | TJEPAOD[combined] | TJEPAOD-untrained[embed] |
|---|---|---|---|---|---|---|---|
| ALOI | **0.636** | 0.548 | 0.566 | 0.561 | 0.549 | 0.585 | 0.550 |
| annthyroid | 0.732 | 0.816 | 0.734 | 0.637 | **0.827** | 0.681 | 0.812 |
| backdoor | 0.754 | 0.727 | 0.870 | 0.843 | 0.818 | 0.878 | **0.898** |
| breastw | 0.975 | 0.986 | 0.955 | 0.945 | **0.986** | 0.977 | 0.984 |
| campaign | 0.721 | 0.707 | **0.763** | 0.666 | 0.734 | 0.701 | 0.711 |
| cardio | 0.740 | 0.929 | 0.811 | 0.887 | 0.936 | 0.942 | **0.943** |
| Cardiotocography | 0.619 | 0.681 | 0.559 | 0.610 | 0.714 | **0.757** | 0.675 |
| celeba | 0.617 | 0.681 | 0.707 | 0.657 | 0.731 | 0.539 | **0.779** |
| census | 0.647 | 0.626 | **0.673** | 0.606 | 0.671 | 0.641 | 0.654 |
| cover | 0.828 | 0.867 | 0.906 | 0.911 | 0.911 | 0.570 | **0.940** |
| donors | 0.800 | 0.773 | 0.824 | 0.664 | 0.816 | 0.708 | **0.838** |
| fault | **0.730** | 0.570 | 0.668 | 0.601 | 0.467 | 0.465 | 0.477 |
| fraud | 0.935 | 0.933 | 0.928 | 0.933 | **0.935** | 0.795 | 0.931 |
| glass | **0.868** | 0.777 | 0.790 | 0.749 | 0.764 | 0.764 | 0.825 |
| Hepatitis | 0.613 | 0.745 | 0.750 | 0.739 | 0.757 | 0.785 | **0.794** |
| http | 0.036 | **1.000** | 0.996 | 0.997 | 0.995 | 0.966 | 0.995 |
| InternetAds | **0.685** | 0.664 | 0.545 | 0.592 | 0.597 | 0.639 | 0.642 |
| Ionosphere | 0.914 | 0.822 | **0.919** | 0.799 | 0.809 | 0.770 | 0.804 |
| landsat | **0.586** | 0.473 | 0.470 | 0.442 | 0.357 | 0.487 | 0.387 |
| letter | **0.875** | 0.640 | 0.840 | 0.608 | 0.577 | 0.554 | 0.588 |
| Lymphography | 0.998 | **1.000** | 0.988 | 0.997 | 0.998 | 0.995 | 0.988 |
| magic.gamma | **0.811** | 0.721 | 0.736 | 0.682 | 0.704 | 0.671 | 0.718 |
| mammography | 0.845 | 0.864 | 0.870 | 0.823 | **0.880** | 0.570 | 0.851 |
| mnist | 0.813 | 0.790 | **0.856** | 0.763 | 0.809 | 0.732 | 0.854 |
| musk | 0.504 | 0.999 | 0.928 | 1.000 | **1.000** | 0.845 | 0.993 |
| optdigits | 0.432 | **0.737** | 0.499 | 0.630 | 0.506 | 0.597 | 0.599 |
| PageBlocks | 0.578 | 0.904 | 0.900 | 0.911 | 0.871 | **0.937** | 0.914 |
| pendigits | 0.721 | **0.953** | 0.794 | 0.791 | 0.922 | 0.793 | 0.924 |
| Pima | 0.632 | 0.676 | 0.648 | 0.661 | 0.660 | 0.670 | **0.680** |
| satellite | 0.687 | **0.714** | 0.633 | 0.642 | 0.600 | 0.644 | 0.624 |
| satimage-2 | 0.946 | 0.988 | 0.968 | **0.994** | 0.976 | 0.979 | 0.968 |
| shuttle | 0.749 | **0.998** | 0.993 | 0.873 | 0.996 | 0.749 | 0.995 |
| skin | 0.719 | 0.669 | 0.607 | 0.760 | 0.620 | **0.827** | 0.788 |
| smtp | 0.972 | 0.946 | 0.955 | 0.961 | **0.978** | 0.781 | 0.975 |
| SpamBase | **0.702** | 0.624 | 0.551 | 0.544 | 0.564 | 0.610 | 0.589 |
| speech | 0.485 | **0.494** | 0.476 | 0.470 | 0.471 | 0.483 | 0.486 |
| Stamps | 0.847 | 0.889 | 0.788 | 0.845 | 0.846 | **0.924** | 0.912 |
| thyroid | 0.955 | **0.979** | 0.930 | 0.885 | 0.935 | 0.933 | 0.970 |
| vertebral | 0.305 | 0.338 | 0.422 | 0.318 | 0.323 | **0.426** | 0.331 |
| vowels | **0.967** | 0.762 | 0.920 | 0.784 | 0.795 | 0.834 | 0.822 |
| Waveform | 0.758 | 0.725 | 0.638 | 0.614 | 0.687 | **0.885** | 0.701 |
| WBC | 0.994 | **0.994** | 0.965 | 0.992 | 0.992 | 0.981 | 0.973 |
| WDBC | **0.998** | 0.991 | 0.901 | 0.984 | 0.985 | 0.979 | 0.978 |
| Wilt | **0.699** | 0.463 | 0.529 | 0.646 | 0.624 | 0.695 | 0.533 |
| wine | **0.995** | 0.773 | 0.481 | 0.688 | 0.696 | 0.753 | 0.720 |
| WPBC | **0.568** | 0.516 | 0.484 | 0.493 | 0.508 | 0.508 | 0.544 |
| yeast | 0.406 | 0.401 | **0.421** | 0.415 | 0.397 | 0.419 | 0.415 |
| **mean** | 0.732 | 0.763 | 0.748 | 0.736 | 0.751 | 0.732 | 0.768 |

#### Time series: trained `TSJEPAOD` (class defaults) against the zero-epoch control, 5 seeds (Wilcoxon signed-rank over series; Holm correction over the 18 rows; default variant: `block[pred]`)

|  | group | variant | series | ROC-AUC trained / untrained | difference [95 % CI] | trained / untrained better | p | p (Holm) | AP trained / untrained |
|---|---|---|---|---|---|---|---|---|---|
| 1 | synthetic | block[pred] | 15 | 0.941 / 0.798 | +0.144 [+0.088, +0.199] | 15 / 0 | <0.001 | <0.001 | 0.560 / 0.345 |
| 2 | synthetic | block[embed] | 15 | 0.928 / 0.932 | -0.003 [-0.007, -0.001] | 2 / 13 | 0.018 | 0.181 | 0.540 / 0.547 |
| 3 | synthetic | block[combined] | 15 | 0.936 / 0.877 | +0.059 [+0.031, +0.091] | 15 / 0 | <0.001 | <0.001 | 0.551 / 0.474 |
| 4 | synthetic | forecast[pred] | 15 | 0.946 / 0.786 | +0.159 [+0.095, +0.225] | 15 / 0 | <0.001 | <0.001 | 0.572 / 0.339 |
| 5 | synthetic | forecast[embed] | 15 | 0.928 / 0.932 | -0.004 [-0.007, -0.002] | 1 / 14 | <0.001 | 0.007 | 0.538 / 0.547 |
| 6 | synthetic | forecast[combined] | 15 | 0.945 / 0.876 | +0.069 [+0.033, +0.110] | 15 / 0 | <0.001 | <0.001 | 0.564 / 0.472 |
| 7 | SKAB | block[pred] | 16 | 0.825 / 0.831 | -0.006 [-0.008, -0.004] | 0 / 16 | <0.001 | <0.001 | 0.626 / 0.637 |
| 8 | SKAB | block[embed] | 16 | 0.825 / 0.828 | -0.003 [-0.007, +0.001] | 4 / 12 | 0.065 | 0.589 | 0.618 / 0.643 |
| 9 | SKAB | block[combined] | 16 | 0.825 / 0.829 | -0.004 [-0.006, -0.002] | 1 / 15 | 0.004 | 0.046 | 0.621 / 0.642 |
| 10 | SKAB | forecast[pred] | 16 | 0.857 / 0.859 | -0.002 [-0.006, +0.000] | 7 / 9 | 0.298 | 1.000 | 0.732 / 0.730 |
| 11 | SKAB | forecast[embed] | 16 | 0.829 / 0.828 | +0.001 [-0.001, +0.003] | 10 / 6 | 0.495 | 1.000 | 0.650 / 0.643 |
| 12 | SKAB | forecast[combined] | 16 | 0.819 / 0.795 | +0.024 [+0.021, +0.028] | 16 / 0 | <0.001 | <0.001 | 0.634 / 0.570 |
| 13 | NAB | block[pred] | 7 | 0.628 / 0.671 | -0.043 [-0.144, +0.041] | 4 / 3 | 0.938 | 1.000 | 0.283 / 0.322 |
| 14 | NAB | block[embed] | 7 | 0.627 / 0.619 | +0.009 [-0.014, +0.035] | 5 / 2 | 0.375 | 1.000 | 0.281 / 0.250 |
| 15 | NAB | block[combined] | 7 | 0.629 / 0.658 | -0.029 [-0.085, +0.011] | 5 / 2 | 0.938 | 1.000 | 0.284 / 0.309 |
| 16 | NAB | forecast[pred] | 7 | 0.585 / 0.664 | -0.080 [-0.239, +0.071] | 4 / 3 | 0.688 | 1.000 | 0.243 / 0.315 |
| 17 | NAB | forecast[embed] | 7 | 0.625 / 0.619 | +0.006 [-0.009, +0.020] | 5 / 2 | 0.297 | 1.000 | 0.281 / 0.250 |
| 18 | NAB | forecast[combined] | 7 | 0.607 / 0.654 | -0.047 [-0.143, +0.042] | 4 / 3 | 0.688 | 1.000 | 0.273 / 0.306 |

<!-- EXTENDED:END -->

<!-- TSVAR:BEGIN -->

### 7.7 JEPA versions of the time-series detector

*Added 2026-11-21. Code: `jepa_od/ts_jepa.py` (`variant`), `jepa_od/_tsjepa_nets.py`. Benchmark: `benchmarks/bench_ts_jepa_final.py --variant`, tables by `benchmarks/make_ts_variant_tables.py`, diagnostic `benchmarks/diag_ts_variant_norm.py`. Raw results: `results/ts_variants/`, and `results/ts_control_*.csv` for the default version.*

**Setup.** The four versions of Section 4.8 at the detector's defaults, each trained and with zero epochs, on the protocols and the 5 seeds of Section 7.6 (15 synthetic series, 16 SKAB files, 7 NAB series). The `lejepa` rows are the runs of Section 7.6. One more pair of runs gives `tsjepa` the masking of its paper (70 % of the patches, at random). The 18 tests of the second table were fixed before the results were looked at: on the default score `block[pred]`, each new version against its own zero-epoch control and against the trained default, in each group, with a Holm correction over the 18. As in Section 7.6 the 16 SKAB files are scored by the same five fitted models and are not independent. The fit times are indicative only: the `lejepa` runs shared the machine with one other job and the others with seven.

**Findings.**

1. **No version beats the default.** On the synthetic series `lejepa` has the highest `pred` score (0.941). `tsjepa` (0.931) and `tjepa` (0.928) are close and not significantly different from it, `ijepa` is lower (0.885). All four are above `LSTMAD` (0.866 in Section 7.2).
2. **Under a regime shift only `lejepa` holds up.** On SKAB it reaches 0.825, against 0.671 for `tjepa`, 0.442 for `tsjepa` and 0.431 for `ijepa`. All three are below it on all 16 files (corrected p < 0.001), and two of them are below chance. These are the three versions that normalise their targets or their encoder output, which is the failure of Section 4.6. A diagnostic run after the results (not one of the 18 tests, SKAB only) supports that reading: `tjepa` with `encoder_norm=False` reaches 0.836 (`pred`), 0.828 (`embed`) and 0.859 (`combined`), level with `lejepa`, while `tsjepa` with `encoder_norm=False`, whose targets stay layer-normalised, remains at 0.495.
3. **NAB.** `tjepa` has the numerically highest `pred` score (0.684 against 0.628 for `lejepa`), but it is the better of the two on only 3 of the 7 series (p = 0.58). The highest score of any version on NAB is the `embed` score of the `tsjepa` network, 0.711 trained and 0.720 untrained. Every version stays below the windowed `IForest` of Section 7.2 (0.825).
4. **The EMA versions depend on training more than the default does.** Their untrained `pred` score is at chance on the synthetic series (0.49 to 0.52, against 0.798 for `lejepa`), and training lifts it to 0.89 to 0.93 on all 15 series (corrected p < 0.001 for each). For `tjepa` training also helps on SKAB (0.671 against 0.426, all 16 files) and numerically on NAB (+0.15, 6 of 7 series; p = 0.047 before and 0.42 after correction). The `embed` score needs no training on the synthetic series in any version (0.89 to 0.94 untrained).
5. **TS-JEPA's own masking is worse for detection.** With 70 % of the patches hidden at random the `pred` score of `tsjepa` falls from 0.931 to 0.804 on the synthetic series (descriptive, not one of the tests). A patch predicted from a third of its window is a weak reference for what is normal.
6. **The EMA versions are cheaper.** They fit in 3.6 to 7.5 s per synthetic series against 14.9 s for `lejepa`, whose SIGReg statistic dominates the training step.

**What this changes.** The default stays `lejepa`. `variant` makes the JEPA version a choice and the comparison reproducible, and the benchmark gives no accuracy reason to choose another one: `tjepa` is the only alternative that is competitive on two of the three groups, and it needs `encoder_norm=False` when the test data may be in another regime (checked on SKAB only). The conclusion of Section 7.6 holds for every version: training earns the prediction-error score on the synthetic series, where an untrained `embed` score is at most 0.05 below the trained default, and it earns nothing demonstrable on NAB.

Coverage: 5 seeds; series per group: synthetic 15, SKAB 16, NAB 7; every version has every series.

#### JEPA versions of `TSJEPAOD`: mean ROC-AUC, trained / zero-epoch control, 5 seeds (block masking unless stated; the default score is `pred`; in the last row of each group the AP column is that of `random[pred]`)

| group | version | pred | embed | combined | forecast[pred] | AP of block[pred] | fit time (s) |
|---|---|---|---|---|---|---|---|
| synthetic | lejepa | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.946 / 0.786 | 0.560 / 0.345 | 14.9 |
| synthetic | ijepa | 0.885 / 0.519 | 0.904 / 0.891 | 0.901 / 0.879 | 0.878 / 0.509 | 0.431 / 0.050 | 3.6 |
| synthetic | tsjepa | 0.931 / 0.485 | 0.923 / 0.925 | 0.935 / 0.907 | 0.936 / 0.466 | 0.454 / 0.059 | 7.5 |
| synthetic | tjepa | 0.928 / 0.488 | 0.925 / 0.938 | 0.935 / 0.928 | 0.926 / 0.558 | 0.516 / 0.058 | 5.0 |
| synthetic | tsjepa, masking of its paper (random, 70 %) | 0.804 / 0.494 | 0.924 / 0.925 | 0.870 / 0.909 |  | 0.331 / 0.055 | 6.8 |
| SKAB | lejepa | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.857 / 0.859 | 0.626 / 0.637 | 50.8 |
| SKAB | ijepa | 0.431 / 0.422 | 0.530 / 0.749 | 0.472 / 0.710 | 0.588 / 0.444 | 0.339 / 0.323 | 9.9 |
| SKAB | tsjepa | 0.442 / 0.561 | 0.689 / 0.736 | 0.646 / 0.738 | 0.477 / 0.489 | 0.349 / 0.403 | 32.7 |
| SKAB | tjepa | 0.671 / 0.426 | 0.659 / 0.617 | 0.677 / 0.566 | 0.557 / 0.484 | 0.485 / 0.316 | 12.5 |
| SKAB | tsjepa, masking of its paper (random, 70 %) | 0.538 / 0.576 | 0.698 / 0.736 | 0.659 / 0.738 |  | 0.413 / 0.409 | 33.7 |
| NAB | lejepa | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 | 0.585 / 0.664 | 0.283 / 0.322 | 19.5 |
| NAB | ijepa | 0.614 / 0.521 | 0.589 / 0.552 | 0.609 / 0.536 | 0.545 / 0.546 | 0.239 / 0.159 | 5.8 |
| NAB | tsjepa | 0.585 / 0.483 | 0.711 / 0.720 | 0.677 / 0.721 | 0.578 / 0.523 | 0.179 / 0.165 | 11.8 |
| NAB | tjepa | 0.684 / 0.530 | 0.604 / 0.564 | 0.658 / 0.552 | 0.603 / 0.493 | 0.262 / 0.163 | 6.9 |
| NAB | tsjepa, masking of its paper (random, 70 %) | 0.556 / 0.496 | 0.714 / 0.720 | 0.676 / 0.722 |  | 0.170 / 0.171 | 12.0 |

#### Paired tests on the default score `block[pred]` (two-sided Wilcoxon signed-rank over series; Holm correction over the 18 tests, which were fixed in advance; CI: bootstrap over series)

|  | A | B | group | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | ijepa, trained | ijepa, untrained | synthetic | 15 | 0.885 / 0.519 | +0.366 [+0.306, +0.426] | 15 / 0 | <0.001 | <0.001 |
| 2 | ijepa, trained | ijepa, untrained | SKAB | 16 | 0.431 / 0.422 | +0.009 [-0.099, +0.120] | 7 / 9 | 1.000 | 1.000 |
| 3 | ijepa, trained | ijepa, untrained | NAB | 7 | 0.614 / 0.521 | +0.093 [-0.028, +0.192] | 6 / 1 | 0.219 | 1.000 |
| 4 | tsjepa, trained | tsjepa, untrained | synthetic | 15 | 0.931 / 0.485 | +0.447 [+0.381, +0.512] | 15 / 0 | <0.001 | <0.001 |
| 5 | tsjepa, trained | tsjepa, untrained | SKAB | 16 | 0.442 / 0.561 | -0.120 [-0.194, -0.038] | 3 / 13 | 0.018 | 0.201 |
| 6 | tsjepa, trained | tsjepa, untrained | NAB | 7 | 0.585 / 0.483 | +0.102 [+0.004, +0.252] | 6 / 1 | 0.109 | 0.656 |
| 7 | tjepa, trained | tjepa, untrained | synthetic | 15 | 0.928 / 0.488 | +0.440 [+0.360, +0.513] | 15 / 0 | <0.001 | <0.001 |
| 8 | tjepa, trained | tjepa, untrained | SKAB | 16 | 0.671 / 0.426 | +0.245 [+0.180, +0.311] | 16 / 0 | <0.001 | <0.001 |
| 9 | tjepa, trained | tjepa, untrained | NAB | 7 | 0.684 / 0.530 | +0.154 [+0.050, +0.275] | 6 / 1 | 0.047 | 0.422 |
| 10 | ijepa, trained | lejepa, trained | synthetic | 15 | 0.885 / 0.941 | -0.056 [-0.112, -0.006] | 3 / 12 | 0.041 | 0.413 |
| 11 | ijepa, trained | lejepa, trained | SKAB | 16 | 0.431 / 0.825 | -0.394 [-0.473, -0.309] | 0 / 16 | <0.001 | <0.001 |
| 12 | ijepa, trained | lejepa, trained | NAB | 7 | 0.614 / 0.628 | -0.014 [-0.089, +0.068] | 3 / 4 | 0.812 | 1.000 |
| 13 | tsjepa, trained | lejepa, trained | synthetic | 15 | 0.931 / 0.941 | -0.010 [-0.018, -0.001] | 3 / 12 | 0.073 | 0.584 |
| 14 | tsjepa, trained | lejepa, trained | SKAB | 16 | 0.442 / 0.825 | -0.383 [-0.436, -0.331] | 0 / 16 | <0.001 | <0.001 |
| 15 | tsjepa, trained | lejepa, trained | NAB | 7 | 0.585 / 0.628 | -0.043 [-0.074, -0.011] | 2 / 5 | 0.078 | 0.584 |
| 16 | tjepa, trained | lejepa, trained | synthetic | 15 | 0.928 / 0.941 | -0.013 [-0.042, +0.011] | 8 / 7 | 0.599 | 1.000 |
| 17 | tjepa, trained | lejepa, trained | SKAB | 16 | 0.671 / 0.825 | -0.154 [-0.186, -0.123] | 0 / 16 | <0.001 | <0.001 |
| 18 | tjepa, trained | lejepa, trained | NAB | 7 | 0.684 / 0.628 | +0.056 [+0.003, +0.118] | 3 / 4 | 0.578 | 1.000 |

<!-- TSVAR:END -->

<!-- TSVER:BEGIN -->

### 7.8 Twelve further JEPA versions

*Added 2026-11-22. Code: `jepa_od/_recipes.py`, `jepa_od/_variant_nets.py`, `jepa_od/_regs.py`. Benchmark: `benchmarks/run_ts_versions.sh`, tables by `benchmarks/make_ts_versions_tables.py`, timing by `benchmarks/time_ts_versions.py`. Raw results: `results/ts_variants/`.*

**Setup.** The twelve versions of Section 4.9, with the constants listed there, at the detector's defaults, each trained and with zero epochs, on the protocols and the 5 seeds of Section 7.7 (15 synthetic series, 16 SKAB files, 7 NAB series). The rows of the first four versions are the runs of Sections 7.6 and 7.7. The 72 tests of the third table were fixed, and the table script committed (a8855d7), before any new version was run on these series: on the default score `pred`, each new version against its own zero-epoch control and against the trained default, in each group, with a Holm correction over the 72. No constant was changed after a benchmark result was seen. Two limits of the tests: the 16 SKAB files are scored by the same five fitted models and are not independent, and with 7 NAB series the smallest possible p-value is 0.016, so no NAB test can survive the correction and the NAB results are descriptive. `lenepa`, `lewm` and `cfjepa` do not mask patches and have one `pred` score, filed under block masking. The leading timestamps of a test series have no `pred` score for these three and receive the detector's threshold, PyOD's convention for unscored timestamps: 5 of 1 500 synthetic test timestamps for `lenepa` and `lewm`, 25 for `cfjepa`. On the four series where this was checked it lowers the ROC-AUC by at most 0.001 for `lenepa` and 0.009 for `cfjepa` against scoring the covered timestamps only.

**Findings.**

1. **One new version is level with the default in every group: `kerjepa`.** Its `pred` score is 0.950 on the synthetic series, 0.829 on SKAB and 0.633 on NAB, against 0.941, 0.825 and 0.628 for `lejepa`. It is the better of the two on 12 of 15, 16 of 16 and 5 of 7 series, but by 0.005 to 0.008; only the SKAB difference survives the correction, and the SKAB files are not independent. It has the best mean rank of the sixteen versions on the synthetic series (3.5) and on SKAB (2.6).
2. **Under a regime shift the un-normalised target matters, not the regulariser.** `vicreg`, `kerjepa`, `lpjepa` and `lambdajepa` put four different regularisers in the place of SIGReg, and all four score 0.828 to 0.829 on SKAB, level with `lejepa` (0.825) and with their own zero-epoch controls (0.825 to 0.831). Every version whose prediction target is normalised falls below `lejepa` on all 16 files (corrected p = 0.002 for each): layer-normalised EMA targets (`vjepa21` 0.619, `vjepa` 0.459, `sjepa` 0.436, `cjepa` 0.419), the layer-normalised output of the frozen teacher (`salt` 0.605), SIGReg computed within each window, which standardises the patches of a window against each other (`lenepa` 0.496), and unit-normalised embeddings (`cfjepa` 0.206). This is the failure of Section 4.6 in seven more forms; the grouping by normalisation was made after the results were seen. `lewm`, which normalises nothing, is in between: 0.726 trained and 0.810 with zero epochs.
3. **C-JEPA's VICReg term does not repair the EMA version, and three versions behave like `ijepa`.** `cjepa` (0.888 / 0.419 / 0.612 on synthetic / SKAB / NAB), `sjepa` (0.885 / 0.436 / 0.612) and `vjepa` (0.874 / 0.459 / 0.614) are within 0.03 of `ijepa` (0.885 / 0.431 / 0.614) in every group. At this model size a regulariser at weight 0.001, a stochastic latent and an absolute-error loss change nothing that this benchmark can measure.
4. **Synthetic series.** `vicreg` (0.935), `lewm` (0.933), `lambdajepa` (0.932) and `salt` (0.919) are within 0.022 of the default; of these only the 0.010 deficit of `lambdajepa` is significant after correction (lower on 13 of 15 series). `lpjepa` (0.898), `cfjepa` (0.816) and `lenepa` (0.758) are significantly lower. `vjepa`, `cjepa`, `sjepa` and `vjepa21` are 0.05 to 0.08 lower (p = 0.005 to 0.048 before correction, not significant after it). `salt` has the highest `combined` score of the sixteen (0.959 against 0.936 for `lejepa`; not one of the tests).
5. **NAB.** `cfjepa` (0.689) and `salt` (0.676) are numerically ahead of `lejepa` (0.628) on the `pred` score, as `tjepa` was (0.684). `salt` is the better of the two on 5 of 7 series (+0.048, CI +0.013 to +0.083). The highest NAB score of any version in this report is the `embed` score of the `cfjepa` network: 0.797 trained and 0.792 with zero epochs, so it comes from the convolutional encoder with one embedding per time step and not from training. It is still below the windowed `IForest` of Section 7.2 (0.825).
6. **`lenepa` and `cfjepa` give no usable prediction-error score here.** The `pred` score of `lenepa` is below its own zero-epoch control on the synthetic series (0.758 against 0.809) and on NAB (0.434 against 0.589). The paper computes SIGReg over 200 patches per sample; a window here has 10 or 12. The `pred` score of `cfjepa` is inverted on SKAB (0.206, below its control on all 16 files). Both have good `embed` scores (`lenepa` 0.939 / 0.849 / 0.657, `cfjepa` 0.853 / 0.853 / 0.797), with zero epochs too (0.934 / 0.885 / 0.590 and 0.880 / 0.833 / 0.792). CF-JEPA's own anomaly protocol also scores embeddings, not prediction errors.
7. **Training.** As in Sections 7.6 and 7.7, training earns the `pred` score on the synthetic series: the gain is significant for 9 of the 12 new versions, `vicreg` and `lpjepa` gain 0.11 to 0.14 on 10 of 15 series (not significant after correction), and `lenepa` loses. Off the synthetic series training helps only versions that start at chance (`vjepa21` +0.16 and `salt` +0.18 on SKAB, corrected p ≤ 0.004). For the four shared-encoder versions the trained and untrained scores differ by at most 0.003 on SKAB, and on NAB the trained score is numerically lower by 0.04 to 0.10. Training lowers the SKAB score of `lewm` (0.726 against 0.810, p = 0.051 before correction) and of `cfjepa` (0.206 against 0.475, corrected p = 0.002).
8. **Cost.** Timed one after the other on one synthetic series with two threads: `lejepa` 5.0 s, the eleven new Transformer versions 2.1 to 3.5 s (`kerjepa` 2.7 s), `cfjepa` 25.1 s (`results/ts_versions_timing.txt`). The fit-time column below comes from benchmark runs under different loads (six runs in parallel for the new versions) and is indicative only.

**What this changes.** The default stays `lejepa`. `kerjepa` is the only one of the fifteen alternatives that is not behind it in any group, and it fits in about half the time; a margin under 0.01, found for the best of twelve new versions, needs a confirmation run on other series before a default is changed. Across the sixteen versions the split on SKAB follows the normalisation of the prediction target and not the choice of regulariser or the presence of an EMA teacher, which sharpens Section 4.6. Of the twelve, three are interchangeable with the default (`vicreg`, `kerjepa`, `lambdajepa`), `lpjepa` is like them except for a lower synthetic score, three duplicate `ijepa` (`vjepa`, `cjepa`, `sjepa`), `salt` and `cfjepa` are numerically better on NAB without significance, `lewm` is close to the default except after training under the regime shift, and `lenepa` and `cfjepa` have to be used with the `embed` score. These are results for each recipe inside this detector's sizes, masking and budget, with the choices of Section 4.9. They do not evaluate the papers' own models.

Coverage: 5 seeds; series per group: synthetic 15, SKAB 16, NAB 7; every version has every series.

#### All sixteen versions of `TSJEPAOD`: mean ROC-AUC, trained / zero-epoch control, 5 seeds (block masking for the versions that mask; the default score is `pred`; the first four rows of each group repeat Section 7.7)

| group | version | pred | embed | combined | forecast[pred] | AP of pred | fit time (s) |
|---|---|---|---|---|---|---|---|
| synthetic | lejepa | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.946 / 0.786 | 0.560 / 0.345 | 14.9 |
| synthetic | ijepa | 0.885 / 0.519 | 0.904 / 0.891 | 0.901 / 0.879 | 0.878 / 0.509 | 0.431 / 0.050 | 3.6 |
| synthetic | tsjepa | 0.931 / 0.485 | 0.923 / 0.925 | 0.935 / 0.907 | 0.936 / 0.466 | 0.454 / 0.059 | 7.5 |
| synthetic | tjepa | 0.928 / 0.488 | 0.925 / 0.938 | 0.935 / 0.928 | 0.926 / 0.558 | 0.516 / 0.058 | 5.0 |
| synthetic | vjepa | 0.874 / 0.519 | 0.898 / 0.891 | 0.894 / 0.879 | 0.867 / 0.509 | 0.412 / 0.050 | 3.2 |
| synthetic | vjepa21 | 0.860 / 0.455 | 0.891 / 0.891 | 0.885 / 0.878 | 0.858 / 0.486 | 0.382 / 0.057 | 3.7 |
| synthetic | cjepa | 0.888 / 0.519 | 0.906 / 0.891 | 0.903 / 0.879 | 0.878 / 0.509 | 0.436 / 0.050 | 5.0 |
| synthetic | sjepa | 0.885 / 0.493 | 0.905 / 0.891 | 0.902 / 0.880 | 0.878 / 0.496 | 0.433 / 0.048 | 3.5 |
| synthetic | salt | 0.919 / 0.531 | 0.928 / 0.932 | 0.959 / 0.911 | 0.891 / 0.486 | 0.497 / 0.057 | 3.3 |
| synthetic | vicreg | 0.935 / 0.798 | 0.928 / 0.932 | 0.933 / 0.877 | 0.925 / 0.786 | 0.520 / 0.345 | 4.1 |
| synthetic | kerjepa | 0.950 / 0.798 | 0.927 / 0.932 | 0.941 / 0.877 | 0.951 / 0.786 | 0.571 / 0.345 | 4.3 |
| synthetic | lpjepa | 0.898 / 0.792 | 0.904 / 0.892 | 0.901 / 0.856 | 0.899 / 0.778 | 0.498 / 0.340 | 4.7 |
| synthetic | lambdajepa | 0.932 / 0.798 | 0.912 / 0.932 | 0.923 / 0.877 | 0.950 / 0.786 | 0.540 / 0.345 | 3.9 |
| synthetic | lenepa | 0.758 / 0.809 | 0.939 / 0.934 | 0.911 / 0.907 |  | 0.259 / 0.263 | 5.1 |
| synthetic | lewm | 0.933 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 |  | 0.482 / 0.321 | 3.4 |
| synthetic | cfjepa | 0.816 / 0.602 | 0.853 / 0.880 | 0.859 / 0.850 |  | 0.315 / 0.106 | 37.5 |
| SKAB | lejepa | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.857 / 0.859 | 0.626 / 0.637 | 50.8 |
| SKAB | ijepa | 0.431 / 0.422 | 0.530 / 0.749 | 0.472 / 0.710 | 0.588 / 0.444 | 0.339 / 0.323 | 9.9 |
| SKAB | tsjepa | 0.442 / 0.561 | 0.689 / 0.736 | 0.646 / 0.738 | 0.477 / 0.489 | 0.349 / 0.403 | 32.7 |
| SKAB | tjepa | 0.671 / 0.426 | 0.659 / 0.617 | 0.677 / 0.566 | 0.557 / 0.484 | 0.485 / 0.316 | 12.5 |
| SKAB | vjepa | 0.459 / 0.422 | 0.575 / 0.749 | 0.504 / 0.710 | 0.575 / 0.444 | 0.361 / 0.323 | 10.6 |
| SKAB | vjepa21 | 0.619 / 0.458 | 0.581 / 0.749 | 0.653 / 0.667 | 0.736 / 0.533 | 0.474 / 0.348 | 11.0 |
| SKAB | cjepa | 0.419 / 0.422 | 0.533 / 0.749 | 0.469 / 0.710 | 0.593 / 0.444 | 0.330 / 0.323 | 15.3 |
| SKAB | sjepa | 0.436 / 0.396 | 0.545 / 0.749 | 0.483 / 0.686 | 0.595 / 0.450 | 0.336 / 0.309 | 11.4 |
| SKAB | salt | 0.605 / 0.421 | 0.823 / 0.828 | 0.823 / 0.828 | 0.509 / 0.516 | 0.432 / 0.321 | 10.8 |
| SKAB | vicreg | 0.829 / 0.831 | 0.830 / 0.828 | 0.829 / 0.829 | 0.856 / 0.859 | 0.639 / 0.637 | 12.9 |
| SKAB | kerjepa | 0.829 / 0.831 | 0.824 / 0.828 | 0.826 / 0.829 | 0.858 / 0.859 | 0.636 / 0.637 | 13.1 |
| SKAB | lpjepa | 0.828 / 0.825 | 0.825 / 0.819 | 0.827 / 0.821 | 0.859 / 0.857 | 0.633 / 0.625 | 14.5 |
| SKAB | lambdajepa | 0.828 / 0.831 | 0.830 / 0.828 | 0.829 / 0.829 | 0.853 / 0.859 | 0.638 / 0.637 | 12.4 |
| SKAB | lenepa | 0.496 / 0.467 | 0.849 / 0.885 | 0.843 / 0.879 |  | 0.356 / 0.337 | 15.7 |
| SKAB | lewm | 0.726 / 0.810 | 0.879 / 0.873 | 0.846 / 0.868 |  | 0.581 / 0.724 | 10.6 |
| SKAB | cfjepa | 0.206 / 0.475 | 0.853 / 0.833 | 0.827 / 0.824 |  | 0.237 / 0.345 | 85.0 |
| NAB | lejepa | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 | 0.585 / 0.664 | 0.283 / 0.322 | 19.5 |
| NAB | ijepa | 0.614 / 0.521 | 0.589 / 0.552 | 0.609 / 0.536 | 0.545 / 0.546 | 0.239 / 0.159 | 5.8 |
| NAB | tsjepa | 0.585 / 0.483 | 0.711 / 0.720 | 0.677 / 0.721 | 0.578 / 0.523 | 0.179 / 0.165 | 11.8 |
| NAB | tjepa | 0.684 / 0.530 | 0.604 / 0.564 | 0.658 / 0.552 | 0.603 / 0.493 | 0.262 / 0.163 | 6.9 |
| NAB | vjepa | 0.614 / 0.521 | 0.580 / 0.552 | 0.603 / 0.536 | 0.527 / 0.546 | 0.235 / 0.159 | 5.6 |
| NAB | vjepa21 | 0.600 / 0.479 | 0.573 / 0.552 | 0.593 / 0.524 | 0.526 / 0.497 | 0.221 / 0.141 | 6.0 |
| NAB | cjepa | 0.612 / 0.521 | 0.591 / 0.552 | 0.610 / 0.536 | 0.547 / 0.546 | 0.238 / 0.159 | 7.7 |
| NAB | sjepa | 0.612 / 0.547 | 0.589 / 0.552 | 0.608 / 0.541 | 0.543 / 0.561 | 0.238 / 0.170 | 6.0 |
| NAB | salt | 0.676 / 0.488 | 0.633 / 0.619 | 0.669 / 0.621 | 0.546 / 0.528 | 0.259 / 0.129 | 5.8 |
| NAB | vicreg | 0.576 / 0.671 | 0.587 / 0.619 | 0.590 / 0.658 | 0.543 / 0.664 | 0.230 / 0.322 | 6.6 |
| NAB | kerjepa | 0.633 / 0.671 | 0.630 / 0.619 | 0.632 / 0.658 | 0.583 / 0.664 | 0.286 / 0.322 | 6.8 |
| NAB | lpjepa | 0.600 / 0.678 | 0.598 / 0.635 | 0.598 / 0.667 | 0.564 / 0.650 | 0.253 / 0.320 | 7.2 |
| NAB | lambdajepa | 0.592 / 0.671 | 0.620 / 0.619 | 0.603 / 0.658 | 0.584 / 0.664 | 0.275 / 0.322 | 6.6 |
| NAB | lenepa | 0.434 / 0.589 | 0.657 / 0.590 | 0.554 / 0.606 |  | 0.129 / 0.196 | 6.6 |
| NAB | lewm | 0.622 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |  | 0.198 / 0.329 | 4.6 |
| NAB | cfjepa | 0.689 / 0.503 | 0.797 / 0.792 | 0.761 / 0.725 |  | 0.338 / 0.181 | 71.2 |

#### Trained versions on the default score `pred`: mean ROC-AUC, mean rank among the sixteen (1 = best) and number of series on which the version is best

| version | synthetic: ROC-AUC | synthetic: mean rank | synthetic: series won | SKAB: ROC-AUC | SKAB: mean rank | SKAB: series won | NAB: ROC-AUC | NAB: mean rank | NAB: series won |
|---|---|---|---|---|---|---|---|---|---|
| lejepa | 0.941 | 5.0 | 2 | 0.825 | 4.6 | 0 | 0.628 | 7.6 | 0 |
| ijepa | 0.885 | 8.7 | 0 | 0.431 | 12.9 | 0 | 0.614 | 7.9 | 0 |
| tsjepa | 0.931 | 8.3 | 0 | 0.442 | 12.4 | 0 | 0.585 | 10.9 | 0 |
| tjepa | 0.928 | 5.3 | 5 | 0.671 | 7.7 | 0 | 0.684 | 6.9 | 1 |
| vjepa | 0.874 | 10.8 | 0 | 0.459 | 11.2 | 0 | 0.614 | 8.7 | 0 |
| vjepa21 | 0.860 | 12.6 | 0 | 0.619 | 8.6 | 0 | 0.600 | 9.6 | 1 |
| cjepa | 0.888 | 8.0 | 2 | 0.419 | 13.0 | 0 | 0.612 | 7.4 | 1 |
| sjepa | 0.885 | 8.9 | 0 | 0.436 | 12.4 | 0 | 0.612 | 7.9 | 0 |
| salt | 0.919 | 5.3 | 2 | 0.605 | 8.8 | 0 | 0.676 | 5.4 | 0 |
| vicreg | 0.935 | 8.0 | 0 | 0.829 | 2.8 | 2 | 0.576 | 9.1 | 0 |
| kerjepa | 0.950 | 3.5 | 3 | 0.829 | 2.6 | 5 | 0.633 | 6.4 | 1 |
| lpjepa | 0.898 | 10.2 | 0 | 0.828 | 3.1 | 3 | 0.600 | 9.9 | 1 |
| lambdajepa | 0.932 | 7.2 | 0 | 0.828 | 2.8 | 3 | 0.592 | 9.3 | 0 |
| lenepa | 0.758 | 14.8 | 0 | 0.496 | 11.5 | 0 | 0.434 | 12.6 | 0 |
| lewm | 0.933 | 6.1 | 1 | 0.726 | 5.8 | 3 | 0.622 | 10.0 | 0 |
| cfjepa | 0.816 | 13.3 | 0 | 0.206 | 15.7 | 0 | 0.689 | 6.6 | 2 |

#### Paired tests on the default score `pred` (two-sided Wilcoxon signed-rank over series; Holm correction over the 72 tests, which were fixed in advance; CI: bootstrap over series)

|  | A | B | group | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | vjepa, trained | vjepa, untrained | synthetic | 15 | 0.874 / 0.519 | +0.356 [+0.293, +0.417] | 15 / 0 | <0.001 | 0.004 |
| 2 | vjepa, trained | vjepa, untrained | SKAB | 16 | 0.459 / 0.422 | +0.037 [-0.079, +0.154] | 8 / 8 | 0.632 | 1.000 |
| 3 | vjepa, trained | vjepa, untrained | NAB | 7 | 0.614 / 0.521 | +0.093 [-0.029, +0.190] | 6 / 1 | 0.219 | 1.000 |
| 4 | vjepa21, trained | vjepa21, untrained | synthetic | 15 | 0.860 / 0.455 | +0.405 [+0.289, +0.522] | 15 / 0 | <0.001 | 0.004 |
| 5 | vjepa21, trained | vjepa21, untrained | SKAB | 16 | 0.619 / 0.458 | +0.161 [+0.112, +0.218] | 16 / 0 | <0.001 | 0.002 |
| 6 | vjepa21, trained | vjepa21, untrained | NAB | 7 | 0.600 / 0.479 | +0.121 [-0.004, +0.241] | 6 / 1 | 0.156 | 1.000 |
| 7 | cjepa, trained | cjepa, untrained | synthetic | 15 | 0.888 / 0.519 | +0.369 [+0.310, +0.427] | 15 / 0 | <0.001 | 0.004 |
| 8 | cjepa, trained | cjepa, untrained | SKAB | 16 | 0.419 / 0.422 | -0.004 [-0.138, +0.132] | 7 / 9 | 0.940 | 1.000 |
| 9 | cjepa, trained | cjepa, untrained | NAB | 7 | 0.612 / 0.521 | +0.091 [-0.035, +0.194] | 6 / 1 | 0.219 | 1.000 |
| 10 | sjepa, trained | sjepa, untrained | synthetic | 15 | 0.885 / 0.493 | +0.392 [+0.318, +0.477] | 15 / 0 | <0.001 | 0.004 |
| 11 | sjepa, trained | sjepa, untrained | SKAB | 16 | 0.436 / 0.396 | +0.039 [-0.062, +0.144] | 8 / 8 | 0.669 | 1.000 |
| 12 | sjepa, trained | sjepa, untrained | NAB | 7 | 0.612 / 0.547 | +0.065 [-0.057, +0.172] | 6 / 1 | 0.219 | 1.000 |
| 13 | salt, trained | salt, untrained | synthetic | 15 | 0.919 / 0.531 | +0.388 [+0.317, +0.470] | 15 / 0 | <0.001 | 0.004 |
| 14 | salt, trained | salt, untrained | SKAB | 16 | 0.605 / 0.421 | +0.184 [+0.118, +0.255] | 15 / 1 | <0.001 | 0.004 |
| 15 | salt, trained | salt, untrained | NAB | 7 | 0.676 / 0.488 | +0.188 [+0.074, +0.350] | 6 / 1 | 0.031 | 1.000 |
| 16 | vicreg, trained | vicreg, untrained | synthetic | 15 | 0.935 / 0.798 | +0.137 [+0.072, +0.202] | 10 / 5 | 0.008 | 0.368 |
| 17 | vicreg, trained | vicreg, untrained | SKAB | 16 | 0.829 / 0.831 | -0.002 [-0.006, +0.001] | 6 / 10 | 0.298 | 1.000 |
| 18 | vicreg, trained | vicreg, untrained | NAB | 7 | 0.576 / 0.671 | -0.095 [-0.282, +0.067] | 4 / 3 | 0.688 | 1.000 |
| 19 | kerjepa, trained | kerjepa, untrained | synthetic | 15 | 0.950 / 0.798 | +0.152 [+0.093, +0.211] | 15 / 0 | <0.001 | 0.004 |
| 20 | kerjepa, trained | kerjepa, untrained | SKAB | 16 | 0.829 / 0.831 | -0.002 [-0.004, +0.000] | 6 / 10 | 0.130 | 1.000 |
| 21 | kerjepa, trained | kerjepa, untrained | NAB | 7 | 0.633 / 0.671 | -0.038 [-0.146, +0.046] | 5 / 2 | 0.938 | 1.000 |
| 22 | lpjepa, trained | lpjepa, untrained | synthetic | 15 | 0.898 / 0.792 | +0.105 [+0.057, +0.152] | 10 / 5 | 0.008 | 0.368 |
| 23 | lpjepa, trained | lpjepa, untrained | SKAB | 16 | 0.828 / 0.825 | +0.002 [-0.000, +0.005] | 10 / 6 | 0.159 | 1.000 |
| 24 | lpjepa, trained | lpjepa, untrained | NAB | 7 | 0.600 / 0.678 | -0.078 [-0.203, +0.032] | 3 / 4 | 0.578 | 1.000 |
| 25 | lambdajepa, trained | lambdajepa, untrained | synthetic | 15 | 0.932 / 0.798 | +0.134 [+0.081, +0.187] | 14 / 1 | <0.001 | 0.021 |
| 26 | lambdajepa, trained | lambdajepa, untrained | SKAB | 16 | 0.828 / 0.831 | -0.003 [-0.006, -0.000] | 8 / 8 | 0.298 | 1.000 |
| 27 | lambdajepa, trained | lambdajepa, untrained | NAB | 7 | 0.592 / 0.671 | -0.078 [-0.178, +0.013] | 3 / 4 | 0.375 | 1.000 |
| 28 | lenepa, trained | lenepa, untrained | synthetic | 15 | 0.758 / 0.809 | -0.051 [-0.091, -0.009] | 4 / 11 | 0.041 | 1.000 |
| 29 | lenepa, trained | lenepa, untrained | SKAB | 16 | 0.496 / 0.467 | +0.029 [-0.008, +0.063] | 12 / 4 | 0.117 | 1.000 |
| 30 | lenepa, trained | lenepa, untrained | NAB | 7 | 0.434 / 0.589 | -0.155 [-0.298, -0.023] | 2 / 5 | 0.156 | 1.000 |
| 31 | lewm, trained | lewm, untrained | synthetic | 15 | 0.933 / 0.799 | +0.134 [+0.083, +0.189] | 15 / 0 | <0.001 | 0.004 |
| 32 | lewm, trained | lewm, untrained | SKAB | 16 | 0.726 / 0.810 | -0.084 [-0.151, -0.014] | 5 / 11 | 0.051 | 1.000 |
| 33 | lewm, trained | lewm, untrained | NAB | 7 | 0.622 / 0.661 | -0.038 [-0.128, +0.056] | 3 / 4 | 0.578 | 1.000 |
| 34 | cfjepa, trained | cfjepa, untrained | synthetic | 15 | 0.816 / 0.602 | +0.214 [+0.128, +0.301] | 13 / 2 | <0.001 | 0.016 |
| 35 | cfjepa, trained | cfjepa, untrained | SKAB | 16 | 0.206 / 0.475 | -0.269 [-0.301, -0.235] | 0 / 16 | <0.001 | 0.002 |
| 36 | cfjepa, trained | cfjepa, untrained | NAB | 7 | 0.689 / 0.503 | +0.186 [+0.062, +0.313] | 6 / 1 | 0.078 | 1.000 |
| 37 | vjepa, trained | lejepa, trained | synthetic | 15 | 0.874 / 0.941 | -0.067 [-0.124, -0.015] | 3 / 12 | 0.035 | 1.000 |
| 38 | vjepa, trained | lejepa, trained | SKAB | 16 | 0.459 / 0.825 | -0.366 [-0.453, -0.275] | 0 / 16 | <0.001 | 0.002 |
| 39 | vjepa, trained | lejepa, trained | NAB | 7 | 0.614 / 0.628 | -0.015 [-0.089, +0.066] | 3 / 4 | 0.812 | 1.000 |
| 40 | vjepa21, trained | lejepa, trained | synthetic | 15 | 0.860 / 0.941 | -0.081 [-0.138, -0.032] | 2 / 13 | 0.005 | 0.247 |
| 41 | vjepa21, trained | lejepa, trained | SKAB | 16 | 0.619 / 0.825 | -0.206 [-0.244, -0.168] | 0 / 16 | <0.001 | 0.002 |
| 42 | vjepa21, trained | lejepa, trained | NAB | 7 | 0.600 / 0.628 | -0.028 [-0.103, +0.048] | 3 / 4 | 0.688 | 1.000 |
| 43 | cjepa, trained | lejepa, trained | synthetic | 15 | 0.888 / 0.941 | -0.053 [-0.109, -0.003] | 3 / 12 | 0.048 | 1.000 |
| 44 | cjepa, trained | lejepa, trained | SKAB | 16 | 0.419 / 0.825 | -0.406 [-0.511, -0.300] | 0 / 16 | <0.001 | 0.002 |
| 45 | cjepa, trained | lejepa, trained | NAB | 7 | 0.612 / 0.628 | -0.016 [-0.097, +0.070] | 3 / 4 | 0.812 | 1.000 |
| 46 | sjepa, trained | lejepa, trained | synthetic | 15 | 0.885 / 0.941 | -0.057 [-0.111, -0.008] | 3 / 12 | 0.041 | 1.000 |
| 47 | sjepa, trained | lejepa, trained | SKAB | 16 | 0.436 / 0.825 | -0.389 [-0.486, -0.292] | 0 / 16 | <0.001 | 0.002 |
| 48 | sjepa, trained | lejepa, trained | NAB | 7 | 0.612 / 0.628 | -0.016 [-0.090, +0.065] | 3 / 4 | 0.812 | 1.000 |
| 49 | salt, trained | lejepa, trained | synthetic | 15 | 0.919 / 0.941 | -0.022 [-0.056, +0.008] | 8 / 7 | 0.489 | 1.000 |
| 50 | salt, trained | lejepa, trained | SKAB | 16 | 0.605 / 0.825 | -0.220 [-0.262, -0.177] | 0 / 16 | <0.001 | 0.002 |
| 51 | salt, trained | lejepa, trained | NAB | 7 | 0.676 / 0.628 | +0.048 [+0.013, +0.083] | 5 / 2 | 0.078 | 1.000 |
| 52 | vicreg, trained | lejepa, trained | synthetic | 15 | 0.935 / 0.941 | -0.006 [-0.023, +0.010] | 6 / 9 | 0.561 | 1.000 |
| 53 | vicreg, trained | lejepa, trained | SKAB | 16 | 0.829 / 0.825 | +0.004 [+0.002, +0.006] | 13 / 3 | 0.005 | 0.242 |
| 54 | vicreg, trained | lejepa, trained | NAB | 7 | 0.576 / 0.628 | -0.052 [-0.177, +0.046] | 2 / 5 | 0.375 | 1.000 |
| 55 | kerjepa, trained | lejepa, trained | synthetic | 15 | 0.950 / 0.941 | +0.008 [+0.002, +0.016] | 12 / 3 | 0.012 | 0.510 |
| 56 | kerjepa, trained | lejepa, trained | SKAB | 16 | 0.829 / 0.825 | +0.005 [+0.003, +0.006] | 16 / 0 | <0.001 | 0.002 |
| 57 | kerjepa, trained | lejepa, trained | NAB | 7 | 0.633 / 0.628 | +0.005 [-0.011, +0.021] | 5 / 2 | 0.688 | 1.000 |
| 58 | lpjepa, trained | lejepa, trained | synthetic | 15 | 0.898 / 0.941 | -0.044 [-0.071, -0.022] | 1 / 14 | <0.001 | 0.006 |
| 59 | lpjepa, trained | lejepa, trained | SKAB | 16 | 0.828 / 0.825 | +0.003 [+0.001, +0.004] | 12 / 4 | 0.009 | 0.386 |
| 60 | lpjepa, trained | lejepa, trained | NAB | 7 | 0.600 / 0.628 | -0.029 [-0.071, +0.008] | 3 / 4 | 0.469 | 1.000 |
| 61 | lambdajepa, trained | lejepa, trained | synthetic | 15 | 0.932 / 0.941 | -0.010 [-0.015, -0.005] | 2 / 13 | <0.001 | 0.030 |
| 62 | lambdajepa, trained | lejepa, trained | SKAB | 16 | 0.828 / 0.825 | +0.003 [+0.001, +0.005] | 14 / 2 | 0.008 | 0.343 |
| 63 | lambdajepa, trained | lejepa, trained | NAB | 7 | 0.592 / 0.628 | -0.036 [-0.082, +0.005] | 2 / 5 | 0.219 | 1.000 |
| 64 | lenepa, trained | lejepa, trained | synthetic | 15 | 0.758 / 0.941 | -0.184 [-0.232, -0.131] | 1 / 14 | <0.001 | 0.006 |
| 65 | lenepa, trained | lejepa, trained | SKAB | 16 | 0.496 / 0.825 | -0.329 [-0.383, -0.273] | 0 / 16 | <0.001 | 0.002 |
| 66 | lenepa, trained | lejepa, trained | NAB | 7 | 0.434 / 0.628 | -0.194 [-0.366, -0.041] | 1 / 6 | 0.047 | 1.000 |
| 67 | lewm, trained | lejepa, trained | synthetic | 15 | 0.933 / 0.941 | -0.008 [-0.022, +0.005] | 5 / 10 | 0.208 | 1.000 |
| 68 | lewm, trained | lejepa, trained | SKAB | 16 | 0.726 / 0.825 | -0.099 [-0.144, -0.053] | 3 / 13 | 0.001 | 0.063 |
| 69 | lewm, trained | lejepa, trained | NAB | 7 | 0.622 / 0.628 | -0.006 [-0.075, +0.061] | 4 / 3 | 0.938 | 1.000 |
| 70 | cfjepa, trained | lejepa, trained | synthetic | 15 | 0.816 / 0.941 | -0.125 [-0.161, -0.096] | 0 / 15 | <0.001 | 0.004 |
| 71 | cfjepa, trained | lejepa, trained | SKAB | 16 | 0.206 / 0.825 | -0.619 [-0.686, -0.546] | 0 / 16 | <0.001 | 0.002 |
| 72 | cfjepa, trained | lejepa, trained | NAB | 7 | 0.689 / 0.628 | +0.061 [-0.038, +0.154] | 4 / 3 | 0.375 | 1.000 |

<!-- TSVER:END -->

<!-- TSB:BEGIN -->

### 7.9 TSB-AD: 530 longer series, on a GPU

*Added 2026-11-24. Detector: `pyod.models.ts_jepa.TSJEPA` of the PyOD branch `feature/ts-jepa` (commit 0fa3372), the port of `TSJEPAOD`. Benchmark: `benchmarks/bench_tsb.py` and `benchmarks/run_tsb.sh`, measures by `benchmarks/eval_tsb.py`, tables by `benchmarks/make_tsb_tables.py`. Raw results: `results/tsb/` (per-series measures and run logs; the saved score vectors, 16 GB, are not in the repository).*

**Setup.** TSB-AD (Liu & Paparrizos, 2024) is the benchmark that Section 8 listed as not run. Its two evaluation lists were used whole: TSB-AD-M-Eva, 180 multivariate series from 17 datasets (19.6 million timestamps, median length 46 655, longest 650 000), and TSB-AD-U-Eva, 350 univariate series from 23 datasets (18.2 million timestamps, median 18 227, longest 900 000). The protocol is the one of TSB-AD's `benchmark_exp/Run_Detector_M.py` for semi-supervised detectors: fit on the training prefix whose length is in the file name, score the whole series, scale the scores to [0, 1], and compute VUS-PR, the measure TSB-AD ranks by, with TSB-AD's code and its choice of window. The prefix ends before the first labelled anomaly in 160 of the 180 and in 316 of the 350 series. The detector ran at its class defaults (window 100, patch 10, 10 epochs, at most 5 000 training windows, seed 42) for each of the sixteen `variant` values, trained and with zero epochs. Nothing was tuned and TSB-AD's tuning lists were not used. The scores `pred`, `embed` and `combined` come from the same fit. Further runs: the default version with seeds 0 and 1 and with a fit on the whole series in place of the prefix, and the two controls of findings 3 and 8. That is 75 runs of a whole list (64 for the sixteen versions, 11 further ones); every one is complete and no series failed. The 62 tests of the third table were fixed when four of the runs had been evaluated (the untrained default on both lists, trained `ijepa` and `tsjepa` on TSB-AD-M): on VUS-PR of the default score `pred`, each version against its own zero-epoch control and against the trained default, on each list, with a Holm correction over the 62. Everything else below is descriptive.

Three things differ from calling the class directly, and each was checked. (i) `bench_tsb.py` subclasses the detector to score 2 048 windows at a time, to build the windows as a strided view and to compute the Mahalanobis distance with a matrix product. Against the unmodified class, on nine combinations of version and series, the largest difference is 1.2e-6 of the score range. (ii) VUS is computed by a rewrite of TSB-AD's function that is 20 to 100 times faster; on 120 score vectors the two agree to 1.2e-15. (iii) The runs were made on H100 GPUs of a shared server, twelve at a time with four CPU threads each, so the minutes in the tables are indicative.

**The published numbers.** The comparison uses the per-series VUS-PR tables of the TSB-AD repository (commit 303dffb): 23 detectors on TSB-AD-M and 32 on TSB-AD-U, each with the hyper-parameters TSB-AD lists as selected on its tuning series. They were not re-run. A check on a few series could not reproduce them from the repository's current code: its `PCA` and `HBOS` with the listed hyper-parameters gave values that differ from the published ones by up to 0.88 on a single series, while `PCA` with a window of 1 reproduced one published value to four decimals (0.2035). (Section 7.10 later re-ran `PCA` with that window and `Sub-PCA` on the whole lists: they are within 0.01 of the published value on 150 of 180 and on 317 of 350 series.) So the data, the labels and the metric code are the ones TSB-AD used, and the settings behind its published tables are not the ones in the repository today. "Place" below is the place of a mean among the published means, and nothing more.

**GPU check.** Before the benchmark, all sixteen versions were fitted on an H100 and on 8 CPU threads in three sizes (`benchmarks/gpu_check.py`, `results/gpu/gpu_check.json`). CPU and GPU scores agree (Spearman at least 0.996, ROC-AUC within 0.0064) and a second GPU fit repeats the first exactly. At the class defaults the GPU is slower than the CPU (median CPU time / GPU time 0.53); with a larger network (`d_model=256`, 4 layers, batch 256, 20 000 windows, 8 channels) it is 3.2 times faster. Six of the branch's 55 tests assumed the CPU and were corrected in the branch's third commit; the detector was not changed.

**Findings.**

1. **At its defaults the detector is in the top group of both published tables.** TSB-AD-M: the default version's `pred` score has mean VUS-PR 0.351, above all 23 published means (CNN 0.313, OmniAnomaly 0.312, PCA 0.310). Per series the lead over CNN is not established: it is better on 87 series and worse on 93 (p = 0.11), and when the 24 detectors are ranked on each series the two have the same mean rank (7.7). TSB-AD-U: 0.378, seventh of 33 by mean (Sub-PCA 0.423, KShapeAD 0.401, POLY 0.390) and second by mean rank (13.3; POLY 12.4). Against Sub-PCA it is better on 191 series and worse on 159, with a lower mean (-0.045, p = 0.25). *Note of 2026-11-28:* a place among these published numbers is not a place among PyOD's detectors. Section 7.14 runs PyOD's own time-series classes with this protocol: nine of them are above the highest published multivariate mean, and five are ahead of the default detector on the 200 multivariate series and five on the 870 univariate series.
2. **Training helps the default score significantly, and by little.** For `lejepa` the trained `pred` score is +0.004 above the zero-epoch control on TSB-AD-M (better on 116 series, worse on 62) and +0.032 on TSB-AD-U (242 against 106); both survive the correction. The place on TSB-AD-M does not depend on it: the untrained network is at 0.347, also above every published mean. In all, 29 of the 32 training tests are significant after the correction and all 29 favour training, but the sizes fall into two groups, the grouping of Section 7.8. The five versions that predict an un-normalised target from a shared encoder (`lejepa`, `vicreg`, `kerjepa`, `lpjepa`, `lambdajepa`) start at 0.345 to 0.347 with zero epochs and gain 0.003 to 0.013 on TSB-AD-M and 0.022 to 0.071 on TSB-AD-U. The eight versions with an EMA or frozen-teacher target (`ijepa`, `tsjepa`, `tjepa`, `vjepa`, `vjepa21`, `cjepa`, `sjepa`, `salt`) start at 0.09 to 0.23 and gain 0.07 to 0.25, so training is what makes their `pred` score work. They still end below the untrained default: 0.279 to 0.333 on TSB-AD-M against 0.347, and 0.295 to 0.337 against 0.346 on TSB-AD-U for six of them (`tsjepa` 0.354 and `tjepa` 0.369 are above). The three versions that do not mask are in between: `lewm` gains 0.018 and 0.085, `cfjepa` 0.045 and 0.143, and `lenepa` 0.036 on TSB-AD-U and nothing on TSB-AD-M (-0.005, not significant).
3. **The `embed` score needs neither training nor a network.** `embed` of the default version is 0.353 trained and 0.352 untrained on TSB-AD-M, and 0.461 and 0.467 on TSB-AD-U, where it is above every published mean (+0.038 over Sub-PCA, better on 205 and worse on 145 series, p = 0.046 before any correction). The control `rawpatch` removes the network: the patches of the standardised window are scored directly by the same Mahalanobis distance to the training patches, with the same aggregation. It reaches 0.345 and 0.465. On these series the `embed` score is therefore a windowed Mahalanobis distance, a relative of the PCA detectors that lead the published tables, and the network adds nothing measurable to it.
4. **Three versions are ahead of the default, and `kerjepa` is not one of them.** After the correction `vicreg` (+0.009 on TSB-AD-M, +0.039 on TSB-AD-U), `lambdajepa` (+0.004, +0.014) and `lewm` (+0.036, +0.016) have a higher `pred` score than `lejepa` on both lists; for `lewm` on TSB-AD-U the corrected p is 0.049 and the interval of the difference includes zero. `lewm` has the highest `pred` score on TSB-AD-M (0.386; +0.073 over CNN, better on 118 and worse on 62 series, p < 0.001 uncorrected) and `vicreg` the highest on TSB-AD-U (0.417, second of 33, level with Sub-PCA: -0.007, p = 0.58). `kerjepa`, the one alternative that was level with the default everywhere in Section 7.8, is level here too (-0.001 and +0.001). The eight EMA and frozen-teacher versions and `cfjepa` are lower on TSB-AD-M (seven of the nine significantly). On TSB-AD-U their means are 0.01 to 0.08 lower, but only `tsjepa` is significantly lower; `ijepa`, for example, is better than `lejepa` on 193 of the 350 series.
5. **The highest numbers come from the convolutional encoder of `cfjepa` with the `embed` score, and they were picked after the results were seen.** 0.434 trained and 0.436 untrained on TSB-AD-M, 0.530 and 0.499 on TSB-AD-U. Against the best published detector that is +0.121 (better on 120, worse on 60 series) and +0.106 (257 against 93). Trained or not, it is the largest of the 96 cells in each of the first two tables, chosen on the evaluation series themselves; both p-values stay below 1e-5 after multiplying by 96. On TSB-AD-M training makes no difference to it (-0.002, p = 0.25); on TSB-AD-U the trained network is +0.031 better (202 against 145 series). The gain sits where the default version is weak (the numbers in brackets compare with the `embed` score of the default version): the ECG sets (SVDB 0.461 against 0.176 on TSB-AD-M, 0.535 against 0.109 on TSB-AD-U), UCR (0.258 against 0.101), NAB (0.544 against 0.301) and SMAP. It loses on YAHOO (0.216 against 0.624) and it takes 2.4 times as long as the default. This repeats, on a much larger scale, finding 5 of Section 7.8 (the best NAB score came from this encoder's `embed` score with or without training), and it needs a run on series that were not used to pick it. `tsjepa` reaches the same `embed` score on TSB-AD-U (0.530 trained, 0.522 untrained) and not on TSB-AD-M (0.342).
6. **Where the default wins and loses.** On TSB-AD-M the margin over CNN comes from Exathlon (0.911 against 0.681 on 25 series), SMAP (0.297 against 0.191), MSL and SMD; it is behind on TAO (0.816 against 0.998), the ECG sets and GHL, where both are near zero. Weighting every source dataset equally it is 0.287 against 0.264. On TSB-AD-U the `pred` score is ahead of Sub-PCA on SMD, YAHOO, WSD and IOPS and far behind on the ECG sets (SVDB 0.125 against 0.522, MITDB 0.114 against 0.363, LTDB 0.329 against 0.556), on UCR (0.037 against 0.124), NAB (0.294 against 0.436) and OPPORTUNITY; with equal dataset weights it is 0.403 against 0.443. One possible reason, not tested: a window of 100 timestamps with patches of 10 is short for ECG and UCR series with a longer period, and the window was not adapted to the series. No published detector is best on every dataset either: the best one per dataset averages 0.433 and 0.659.
7. **Seeds and the clean prefix matter little.** Seeds 42, 0 and 1 give 0.351, 0.352, 0.351 on TSB-AD-M and 0.378, 0.377, 0.376 on TSB-AD-U. Fitting on the whole series, anomalies included, gives 0.332 on TSB-AD-M (-0.019) and 0.392 on TSB-AD-U (+0.014), so the anomaly-free prefix is not what carries the result.
8. **Part of the margin on TSB-AD-M is an accident.** The detector divides each channel by its standard deviation in the training data plus 1e-8. In 63 of the 180 multivariate series a channel is constant in the prefix and moves later, and it is then multiplied by 1e8. Dividing such channels by 1 instead lowers the mean on those 63 series from 0.328 to 0.298 (better on 24, worse on 32) and the mean of the list from 0.351 to 0.340. The accident acts as an alarm for a channel that never moved during training, which is often a real anomaly in these datasets. Without it the default version is still above the published means, and the margin over CNN falls to +0.027 (better on 82, worse on 98 series, p = 0.35). Three univariate series are affected; there the ablation was run for the untrained control only, and the mean of the list moves by less than 0.001.
9. **Cost.** The default version needs 31 minutes of fitting and 15 of scoring for the 180 multivariate series and 37 and 13 minutes for the 350 univariate ones, on one shared H100 with four CPU threads (median fit 5.3 s and 2.8 s per series, at most 38 s to score a series). `lewm` takes half of that (23 and 24 minutes), `cfjepa` 108 and 119 minutes. GPU memory stays under 0.6 GB for the default version and under 5.2 GB in every run. The `rawpatch` control takes 16 and 5 minutes on four CPU threads without a GPU. The four speed and scaling issues found on long series (scoring in batches of 64, window construction by fancy indexing, a non-BLAS Mahalanobis distance, the 1e-8 of finding 8) are listed in `integration/PYOD_PR_CHECKLIST.md` and are not changed in the branch.

**What this changes.** For the proposal to PyOD it is the first evidence on an established, large benchmark: with class defaults and no tuning the time-series detector lands above the published means on the multivariate list and seventh of 33 on the univariate one, it is insensitive to the seed, and fitting and scoring a series takes about a minute at most (66 s for the longest one, 900 000 timestamps, on a shared GPU). The limits are in findings 1 and 8 and in the paragraph on the published numbers: the lead on TSB-AD-M is a lead in the mean, not per series, part of it is an accident of the scaling, and the published numbers are tuned by their authors and were not re-run here (Section 7.10 re-runs two of them). For the question of this report, whether JEPA training detects anomalies, the answer stays close to that of Sections 7.6 to 7.8. Training adds a significant but small part of the default score (+0.004 and +0.032), the untrained network already places where the trained one does on TSB-AD-M, and a Mahalanobis distance on raw patches matches the `embed` score. Two choices are open and were not changed: the default `variant` (`vicreg` and `lambdajepa` are significantly ahead of `lejepa` on both lists and were level with it in Section 7.8; `lewm` is ahead here and fell under the regime shift of SKAB after training) and the default score (`combined` is level with `pred` on TSB-AD-M, 0.352 against 0.351, and well ahead on TSB-AD-U, 0.455 against 0.378). The `embed` score of `cfjepa` is the strongest result of the benchmark and the least secure, since it was selected on the series it is reported on. Section 7.10 tests all of this on series that were not used here.

Coverage: TSB-AD-M-Eva 180 series, TSB-AD-U-Eva 350 series; every run has every series.

#### TSB-AD-M-Eva (180 series): mean VUS-PR of the three score types, trained / zero-epoch control (the default score is `pred`; minutes: fitting and scoring the whole set once, trained, on a shared H100)

| version | pred | embed | combined | AUC-PR of pred | AUC-ROC of pred | minutes |
|---|---|---|---|---|---|---|
| lejepa | 0.351 / 0.347 | 0.353 / 0.352 | 0.352 / 0.351 | 0.329 / 0.325 | 0.712 / 0.699 | 46 |
| ijepa | 0.288 / 0.135 | 0.288 / 0.287 | 0.301 / 0.286 | 0.250 / 0.090 | 0.719 / 0.519 | 38 |
| tsjepa | 0.333 / 0.174 | 0.342 / 0.342 | 0.347 / 0.344 | 0.303 / 0.134 | 0.724 / 0.474 | 36 |
| tjepa | 0.306 / 0.177 | 0.280 / 0.302 | 0.306 / 0.296 | 0.264 / 0.127 | 0.735 / 0.536 | 43 |
| vjepa | 0.279 / 0.135 | 0.279 / 0.287 | 0.293 / 0.286 | 0.241 / 0.090 | 0.718 / 0.519 | 40 |
| vjepa21 | 0.292 / 0.144 | 0.275 / 0.287 | 0.289 / 0.284 | 0.249 / 0.096 | 0.722 / 0.502 | 42 |
| cjepa | 0.294 / 0.135 | 0.286 / 0.287 | 0.303 / 0.286 | 0.257 / 0.090 | 0.720 / 0.519 | 58 |
| sjepa | 0.293 / 0.135 | 0.286 / 0.287 | 0.300 / 0.285 | 0.255 / 0.091 | 0.722 / 0.525 | 42 |
| salt | 0.308 / 0.137 | 0.353 / 0.352 | 0.359 / 0.353 | 0.267 / 0.090 | 0.722 / 0.542 | 39 |
| vicreg | 0.360 / 0.347 | 0.359 / 0.352 | 0.360 / 0.351 | 0.338 / 0.325 | 0.721 / 0.699 | 47 |
| kerjepa | 0.350 / 0.347 | 0.353 / 0.352 | 0.352 / 0.351 | 0.328 / 0.325 | 0.711 / 0.699 | 47 |
| lpjepa | 0.353 / 0.347 | 0.358 / 0.354 | 0.355 / 0.352 | 0.333 / 0.324 | 0.696 / 0.697 | 44 |
| lambdajepa | 0.355 / 0.347 | 0.352 / 0.352 | 0.354 / 0.351 | 0.333 / 0.325 | 0.718 / 0.699 | 47 |
| lenepa | 0.346 / 0.351 | 0.378 / 0.372 | 0.386 / 0.377 | 0.302 / 0.307 | 0.670 / 0.685 | 29 |
| lewm | 0.386 / 0.369 | 0.367 / 0.366 | 0.385 / 0.373 | 0.360 / 0.341 | 0.730 / 0.699 | 23 |
| cfjepa | 0.255 / 0.211 | 0.434 / 0.436 | 0.431 / 0.435 | 0.207 / 0.163 | 0.671 / 0.573 | 108 |

#### TSB-AD-U-Eva (350 series): mean VUS-PR of the three score types, trained / zero-epoch control (the default score is `pred`; minutes: fitting and scoring the whole set once, trained, on a shared H100)

| version | pred | embed | combined | AUC-PR of pred | AUC-ROC of pred | minutes |
|---|---|---|---|---|---|---|
| lejepa | 0.378 / 0.346 | 0.461 / 0.467 | 0.455 / 0.458 | 0.360 / 0.328 | 0.769 / 0.712 | 49 |
| ijepa | 0.315 / 0.141 | 0.299 / 0.288 | 0.347 / 0.294 | 0.293 / 0.102 | 0.778 / 0.569 | 41 |
| tsjepa | 0.354 / 0.128 | 0.530 / 0.522 | 0.511 / 0.514 | 0.324 / 0.097 | 0.753 / 0.402 | 43 |
| tjepa | 0.369 / 0.191 | 0.375 / 0.369 | 0.427 / 0.374 | 0.338 / 0.150 | 0.771 / 0.564 | 44 |
| vjepa | 0.305 / 0.141 | 0.298 / 0.288 | 0.341 / 0.294 | 0.282 / 0.102 | 0.771 / 0.569 | 40 |
| vjepa21 | 0.295 / 0.226 | 0.293 / 0.288 | 0.328 / 0.309 | 0.268 / 0.190 | 0.768 / 0.643 | 44 |
| cjepa | 0.317 / 0.141 | 0.300 / 0.288 | 0.349 / 0.294 | 0.295 / 0.102 | 0.780 / 0.569 | 63 |
| sjepa | 0.313 / 0.149 | 0.300 / 0.288 | 0.345 / 0.295 | 0.292 / 0.110 | 0.777 / 0.581 | 45 |
| salt | 0.337 / 0.088 | 0.467 / 0.467 | 0.476 / 0.462 | 0.315 / 0.051 | 0.775 / 0.350 | 39 |
| vicreg | 0.417 / 0.346 | 0.462 / 0.467 | 0.463 / 0.458 | 0.399 / 0.328 | 0.786 / 0.712 | 51 |
| kerjepa | 0.379 / 0.346 | 0.458 / 0.467 | 0.453 / 0.458 | 0.361 / 0.328 | 0.767 / 0.712 | 47 |
| lpjepa | 0.367 / 0.345 | 0.432 / 0.455 | 0.415 / 0.437 | 0.351 / 0.326 | 0.740 / 0.708 | 48 |
| lambdajepa | 0.392 / 0.346 | 0.425 / 0.467 | 0.430 / 0.458 | 0.376 / 0.328 | 0.768 / 0.712 | 51 |
| lenepa | 0.356 / 0.320 | 0.496 / 0.499 | 0.490 / 0.482 | 0.301 / 0.275 | 0.714 / 0.695 | 30 |
| lewm | 0.394 / 0.309 | 0.462 / 0.472 | 0.482 / 0.473 | 0.367 / 0.289 | 0.788 / 0.693 | 24 |
| cfjepa | 0.335 / 0.193 | 0.530 / 0.499 | 0.524 / 0.491 | 0.296 / 0.154 | 0.718 / 0.568 | 119 |

#### Next to the detectors TSB-AD published (same files, same VUS-PR code; their numbers are taken from the TSB-AD repository, not re-run). Place: where the mean VUS-PR falls among the published means (23 detectors on TSB-AD-M, 32 on TSB-AD-U). Mean rank: the detector is ranked among the published ones on each series (1 = best) and the ranks are averaged; in brackets its place by that mean rank. Last columns: difference to the best published detector of the set, series better / worse, and the p-value of a two-sided Wilcoxon signed-rank test (not corrected). Published top five by mean VUS-PR: TSB-AD-M: CNN 0.313, OmniAnomaly 0.312, PCA 0.310, LSTMAD 0.307, USAD 0.304; TSB-AD-U: Sub-PCA 0.423, KShapeAD 0.401, POLY 0.390, Series2Graph 0.388, MOMENT (FT) 0.386. Best published mean ranks, without ours: TSB-AD-M: CNN 7.2, KMeansAD 8.2, LSTMAD 8.3; TSB-AD-U: POLY 12.0, Series2Graph 13.0, CNN 13.1

| detector | TSB-AD-M: VUS-PR | TSB-AD-M: place | TSB-AD-M: mean rank | TSB-AD-M: vs best published | TSB-AD-U: VUS-PR | TSB-AD-U: place | TSB-AD-U: mean rank | TSB-AD-U: vs best published |
|---|---|---|---|---|---|---|---|---|
| default detector: lejepa, trained, `pred` | 0.351 | 1 of 24 | 7.7 (2.) | +0.038, 87 / 93 series, p 0.112 | 0.378 | 7 of 33 | 13.3 (2.) | -0.045, 191 / 159 series, p 0.245 |
| lejepa, untrained, `pred` | 0.347 | 1 of 24 | 8.5 (2.) | +0.034, 87 / 93 series, p 0.191 | 0.346 | 11 of 33 | 15.8 (14.) | -0.078, 158 / 192 series, p <0.001 |
| lejepa, trained, `embed` | 0.353 | 1 of 24 | 7.9 (2.) | +0.040, 92 / 88 series, p 0.061 | 0.461 | 1 of 33 | 10.2 (1.) | +0.038, 205 / 145 series, p 0.046 |
| lejepa, untrained, `embed` | 0.352 | 1 of 24 | 7.8 (2.) | +0.039, 91 / 89 series, p 0.059 | 0.467 | 1 of 33 | 10.1 (1.) | +0.043, 202 / 148 series, p 0.030 |
| lejepa, trained, `combined` | 0.352 | 1 of 24 | 7.7 (1.) | +0.039, 90 / 90 series, p 0.059 | 0.455 | 1 of 33 | 10.3 (1.) | +0.031, 207 / 143 series, p 0.035 |
| no network: raw patches, `embed` | 0.345 | 1 of 24 | 8.2 (2.) | +0.032, 84 / 96 series, p 0.307 | 0.465 | 1 of 33 | 10.8 (1.) | +0.042, 182 / 168 series, p 0.179 |
| ijepa, trained, `pred` | 0.288 | 8 of 24 | 9.6 (4.) | -0.025, 74 / 106 series, p 0.018 | 0.315 | 15 of 33 | 13.7 (4.) | -0.109, 179 / 171 series, p <0.001 |
| tsjepa, trained, `pred` | 0.333 | 1 of 24 | 7.7 (1.) | +0.020, 93 / 87 series, p 0.198 | 0.354 | 9 of 33 | 14.2 (7.) | -0.069, 165 / 185 series, p <0.001 |
| tjepa, trained, `pred` | 0.306 | 5 of 24 | 9.4 (4.) | -0.007, 83 / 97 series, p 0.457 | 0.369 | 7 of 33 | 13.2 (2.) | -0.055, 185 / 165 series, p 0.073 |
| vjepa, trained, `pred` | 0.279 | 8 of 24 | 9.7 (4.) | -0.034, 71 / 109 series, p 0.005 | 0.305 | 15 of 33 | 14.1 (7.) | -0.118, 177 / 173 series, p <0.001 |
| vjepa21, trained, `pred` | 0.292 | 8 of 24 | 9.8 (4.) | -0.021, 73 / 107 series, p 0.006 | 0.295 | 17 of 33 | 14.8 (9.) | -0.128, 163 / 187 series, p <0.001 |
| cjepa, trained, `pred` | 0.294 | 8 of 24 | 9.4 (4.) | -0.019, 82 / 98 series, p 0.075 | 0.317 | 15 of 33 | 13.8 (7.) | -0.107, 181 / 169 series, p <0.001 |
| sjepa, trained, `pred` | 0.293 | 8 of 24 | 9.4 (4.) | -0.020, 86 / 94 series, p 0.229 | 0.313 | 15 of 33 | 14.0 (7.) | -0.110, 181 / 169 series, p <0.001 |
| salt, trained, `pred` | 0.308 | 4 of 24 | 9.3 (4.) | -0.005, 77 / 103 series, p 0.065 | 0.337 | 13 of 33 | 13.4 (2.) | -0.086, 183 / 167 series, p 0.003 |
| vicreg, trained, `pred` | 0.360 | 1 of 24 | 7.4 (1.) | +0.047, 103 / 77 series, p 0.002 | 0.417 | 2 of 33 | 11.6 (1.) | -0.007, 207 / 143 series, p 0.578 |
| kerjepa, trained, `pred` | 0.350 | 1 of 24 | 7.8 (2.) | +0.037, 89 / 91 series, p 0.115 | 0.379 | 6 of 33 | 13.2 (2.) | -0.044, 195 / 155 series, p 0.261 |
| lpjepa, trained, `pred` | 0.353 | 1 of 24 | 7.6 (1.) | +0.040, 95 / 85 series, p 0.026 | 0.367 | 7 of 33 | 14.2 (7.) | -0.056, 179 / 171 series, p 0.005 |
| lambdajepa, trained, `pred` | 0.355 | 1 of 24 | 7.6 (1.) | +0.042, 93 / 87 series, p 0.028 | 0.392 | 3 of 33 | 13.0 (2.) | -0.031, 194 / 156 series, p 0.428 |
| lenepa, trained, `pred` | 0.346 | 1 of 24 | 9.1 (4.) | +0.033, 77 / 103 series, p 0.596 | 0.356 | 9 of 33 | 13.8 (7.) | -0.067, 159 / 191 series, p 0.003 |
| lewm, trained, `pred` | 0.386 | 1 of 24 | 6.7 (1.) | +0.073, 118 / 62 series, p <0.001 | 0.394 | 3 of 33 | 12.0 (1.) | -0.029, 180 / 170 series, p 0.117 |
| cfjepa, trained, `pred` | 0.255 | 12 of 24 | 10.9 (7.) | -0.058, 64 / 116 series, p 0.003 | 0.335 | 13 of 33 | 15.1 (12.) | -0.088, 151 / 199 series, p <0.001 |
| lejepa, trained, `pred`, constant channels at unit scale | 0.340 | 1 of 24 | 8.1 (2.) | +0.027, 82 / 98 series, p 0.345 |  |  |  |  |
| picked after the results: cfjepa, trained, `embed` | 0.434 | 1 of 24 | 7.0 (1.) | +0.121, 120 / 60 series, p <0.001 | 0.530 | 1 of 33 | 8.2 (1.) | +0.106, 257 / 93 series, p <0.001 |
| picked after the results: cfjepa, untrained, `embed` | 0.436 | 1 of 24 | 7.0 (1.) | +0.123, 118 / 62 series, p <0.001 | 0.499 | 1 of 33 | 9.2 (1.) | +0.075, 257 / 93 series, p <0.001 |

#### Paired tests on VUS-PR of the default score `pred` (two-sided Wilcoxon signed-rank over series; Holm correction over the 62 tests; CI: bootstrap over series)

|  | A | B | set | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| 1 | lejepa, trained | lejepa, untrained | TSB-AD-M | 0.351 / 0.347 | +0.004 [+0.000, +0.008] | 116 / 62 | <0.001 | 0.003 |
| 2 | lejepa, trained | lejepa, untrained | TSB-AD-U | 0.378 / 0.346 | +0.032 [+0.022, +0.044] | 242 / 106 | <0.001 | <0.001 |
| 3 | ijepa, trained | ijepa, untrained | TSB-AD-M | 0.288 / 0.135 | +0.153 [+0.120, +0.186] | 144 / 36 | <0.001 | <0.001 |
| 4 | ijepa, trained | ijepa, untrained | TSB-AD-U | 0.315 / 0.141 | +0.173 [+0.149, +0.197] | 283 / 67 | <0.001 | <0.001 |
| 5 | tsjepa, trained | tsjepa, untrained | TSB-AD-M | 0.333 / 0.174 | +0.159 [+0.113, +0.205] | 138 / 42 | <0.001 | <0.001 |
| 6 | tsjepa, trained | tsjepa, untrained | TSB-AD-U | 0.354 / 0.128 | +0.227 [+0.193, +0.261] | 281 / 69 | <0.001 | <0.001 |
| 7 | tjepa, trained | tjepa, untrained | TSB-AD-M | 0.306 / 0.177 | +0.129 [+0.085, +0.174] | 136 / 44 | <0.001 | <0.001 |
| 8 | tjepa, trained | tjepa, untrained | TSB-AD-U | 0.369 / 0.191 | +0.178 [+0.151, +0.206] | 281 / 69 | <0.001 | <0.001 |
| 9 | vjepa, trained | vjepa, untrained | TSB-AD-M | 0.279 / 0.135 | +0.144 [+0.112, +0.177] | 144 / 36 | <0.001 | <0.001 |
| 10 | vjepa, trained | vjepa, untrained | TSB-AD-U | 0.305 / 0.141 | +0.164 [+0.140, +0.187] | 281 / 69 | <0.001 | <0.001 |
| 11 | vjepa21, trained | vjepa21, untrained | TSB-AD-M | 0.292 / 0.144 | +0.148 [+0.116, +0.184] | 143 / 37 | <0.001 | <0.001 |
| 12 | vjepa21, trained | vjepa21, untrained | TSB-AD-U | 0.295 / 0.226 | +0.070 [+0.040, +0.099] | 255 / 95 | <0.001 | <0.001 |
| 13 | cjepa, trained | cjepa, untrained | TSB-AD-M | 0.294 / 0.135 | +0.159 [+0.124, +0.195] | 146 / 34 | <0.001 | <0.001 |
| 14 | cjepa, trained | cjepa, untrained | TSB-AD-U | 0.317 / 0.141 | +0.175 [+0.151, +0.199] | 285 / 65 | <0.001 | <0.001 |
| 15 | sjepa, trained | sjepa, untrained | TSB-AD-M | 0.293 / 0.135 | +0.158 [+0.125, +0.194] | 152 / 28 | <0.001 | <0.001 |
| 16 | sjepa, trained | sjepa, untrained | TSB-AD-U | 0.313 / 0.149 | +0.165 [+0.142, +0.188] | 287 / 63 | <0.001 | <0.001 |
| 17 | salt, trained | salt, untrained | TSB-AD-M | 0.308 / 0.137 | +0.171 [+0.135, +0.209] | 148 / 32 | <0.001 | <0.001 |
| 18 | salt, trained | salt, untrained | TSB-AD-U | 0.337 / 0.088 | +0.249 [+0.218, +0.281] | 304 / 46 | <0.001 | <0.001 |
| 19 | vicreg, trained | vicreg, untrained | TSB-AD-M | 0.360 / 0.347 | +0.013 [+0.007, +0.020] | 128 / 46 | <0.001 | <0.001 |
| 20 | vicreg, trained | vicreg, untrained | TSB-AD-U | 0.417 / 0.346 | +0.071 [+0.052, +0.091] | 258 / 85 | <0.001 | <0.001 |
| 21 | kerjepa, trained | kerjepa, untrained | TSB-AD-M | 0.350 / 0.347 | +0.003 [+0.000, +0.007] | 104 / 70 | 0.006 | 0.104 |
| 22 | kerjepa, trained | kerjepa, untrained | TSB-AD-U | 0.379 / 0.346 | +0.034 [+0.022, +0.046] | 230 / 110 | <0.001 | <0.001 |
| 23 | lpjepa, trained | lpjepa, untrained | TSB-AD-M | 0.353 / 0.347 | +0.006 [+0.001, +0.012] | 111 / 66 | 0.009 | 0.150 |
| 24 | lpjepa, trained | lpjepa, untrained | TSB-AD-U | 0.367 / 0.345 | +0.022 [+0.008, +0.036] | 230 / 111 | <0.001 | <0.001 |
| 25 | lambdajepa, trained | lambdajepa, untrained | TSB-AD-M | 0.355 / 0.347 | +0.008 [+0.004, +0.013] | 126 / 47 | <0.001 | <0.001 |
| 26 | lambdajepa, trained | lambdajepa, untrained | TSB-AD-U | 0.392 / 0.346 | +0.047 [+0.032, +0.062] | 235 / 107 | <0.001 | <0.001 |
| 27 | lenepa, trained | lenepa, untrained | TSB-AD-M | 0.346 / 0.351 | -0.005 [-0.021, +0.011] | 106 / 73 | 0.043 | 0.638 |
| 28 | lenepa, trained | lenepa, untrained | TSB-AD-U | 0.356 / 0.320 | +0.036 [+0.013, +0.059] | 229 / 118 | <0.001 | <0.001 |
| 29 | lewm, trained | lewm, untrained | TSB-AD-M | 0.386 / 0.369 | +0.018 [+0.007, +0.030] | 112 / 66 | <0.001 | 0.015 |
| 30 | lewm, trained | lewm, untrained | TSB-AD-U | 0.394 / 0.309 | +0.085 [+0.064, +0.108] | 239 / 104 | <0.001 | <0.001 |
| 31 | cfjepa, trained | cfjepa, untrained | TSB-AD-M | 0.255 / 0.211 | +0.045 [+0.021, +0.068] | 109 / 71 | <0.001 | <0.001 |
| 32 | cfjepa, trained | cfjepa, untrained | TSB-AD-U | 0.335 / 0.193 | +0.143 [+0.117, +0.170] | 258 / 90 | <0.001 | <0.001 |
| 33 | ijepa, trained | lejepa, trained | TSB-AD-M | 0.288 / 0.351 | -0.063 [-0.094, -0.032] | 71 / 109 | <0.001 | 0.003 |
| 34 | ijepa, trained | lejepa, trained | TSB-AD-U | 0.315 / 0.378 | -0.064 [-0.095, -0.032] | 193 / 157 | 0.284 | 1.000 |
| 35 | tsjepa, trained | lejepa, trained | TSB-AD-M | 0.333 / 0.351 | -0.018 [-0.039, +0.002] | 89 / 91 | 0.145 | 1.000 |
| 36 | tsjepa, trained | lejepa, trained | TSB-AD-U | 0.354 / 0.378 | -0.024 [-0.043, -0.005] | 129 / 219 | <0.001 | <0.001 |
| 37 | tjepa, trained | lejepa, trained | TSB-AD-M | 0.306 / 0.351 | -0.045 [-0.085, -0.005] | 92 / 88 | 0.547 | 1.000 |
| 38 | tjepa, trained | lejepa, trained | TSB-AD-U | 0.369 / 0.378 | -0.009 [-0.035, +0.016] | 201 / 147 | 0.121 | 1.000 |
| 39 | vjepa, trained | lejepa, trained | TSB-AD-M | 0.279 / 0.351 | -0.072 [-0.102, -0.043] | 70 / 110 | <0.001 | <0.001 |
| 40 | vjepa, trained | lejepa, trained | TSB-AD-U | 0.305 / 0.378 | -0.073 [-0.104, -0.042] | 179 / 171 | 0.065 | 0.910 |
| 41 | vjepa21, trained | lejepa, trained | TSB-AD-M | 0.292 / 0.351 | -0.059 [-0.088, -0.029] | 69 / 111 | <0.001 | 0.002 |
| 42 | vjepa21, trained | lejepa, trained | TSB-AD-U | 0.295 / 0.378 | -0.083 [-0.114, -0.051] | 166 / 184 | 0.004 | 0.075 |
| 43 | cjepa, trained | lejepa, trained | TSB-AD-M | 0.294 / 0.351 | -0.057 [-0.088, -0.027] | 70 / 110 | <0.001 | 0.011 |
| 44 | cjepa, trained | lejepa, trained | TSB-AD-U | 0.317 / 0.378 | -0.062 [-0.093, -0.030] | 182 / 168 | 0.246 | 1.000 |
| 45 | sjepa, trained | lejepa, trained | TSB-AD-M | 0.293 / 0.351 | -0.057 [-0.088, -0.027] | 68 / 112 | <0.001 | 0.004 |
| 46 | sjepa, trained | lejepa, trained | TSB-AD-U | 0.313 / 0.378 | -0.065 [-0.096, -0.033] | 181 / 169 | 0.149 | 1.000 |
| 47 | salt, trained | lejepa, trained | TSB-AD-M | 0.308 / 0.351 | -0.043 [-0.070, -0.016] | 68 / 112 | <0.001 | 0.012 |
| 48 | salt, trained | lejepa, trained | TSB-AD-U | 0.337 / 0.378 | -0.041 [-0.069, -0.014] | 191 / 158 | 0.702 | 1.000 |
| 49 | vicreg, trained | lejepa, trained | TSB-AD-M | 0.360 / 0.351 | +0.009 [+0.005, +0.014] | 111 / 63 | <0.001 | 0.002 |
| 50 | vicreg, trained | lejepa, trained | TSB-AD-U | 0.417 / 0.378 | +0.039 [+0.024, +0.054] | 241 / 101 | <0.001 | <0.001 |
| 51 | kerjepa, trained | lejepa, trained | TSB-AD-M | 0.350 / 0.351 | -0.001 [-0.002, +0.001] | 80 / 93 | 0.020 | 0.313 |
| 52 | kerjepa, trained | lejepa, trained | TSB-AD-U | 0.379 / 0.378 | +0.001 [-0.001, +0.004] | 154 / 177 | 0.611 | 1.000 |
| 53 | lpjepa, trained | lejepa, trained | TSB-AD-M | 0.353 / 0.351 | +0.003 [-0.001, +0.006] | 106 / 71 | 0.108 | 1.000 |
| 54 | lpjepa, trained | lejepa, trained | TSB-AD-U | 0.367 / 0.378 | -0.011 [-0.021, -0.002] | 153 / 190 | 0.110 | 1.000 |
| 55 | lambdajepa, trained | lejepa, trained | TSB-AD-M | 0.355 / 0.351 | +0.004 [+0.001, +0.008] | 113 / 59 | <0.001 | <0.001 |
| 56 | lambdajepa, trained | lejepa, trained | TSB-AD-U | 0.392 / 0.378 | +0.014 [+0.005, +0.024] | 214 / 125 | <0.001 | <0.001 |
| 57 | lenepa, trained | lejepa, trained | TSB-AD-M | 0.346 / 0.351 | -0.005 [-0.031, +0.020] | 81 / 99 | 0.466 | 1.000 |
| 58 | lenepa, trained | lejepa, trained | TSB-AD-U | 0.356 / 0.378 | -0.022 [-0.056, +0.011] | 174 / 174 | 0.960 | 1.000 |
| 59 | lewm, trained | lejepa, trained | TSB-AD-M | 0.386 / 0.351 | +0.036 [+0.025, +0.047] | 135 / 45 | <0.001 | <0.001 |
| 60 | lewm, trained | lejepa, trained | TSB-AD-U | 0.394 / 0.378 | +0.016 [-0.005, +0.037] | 199 / 145 | 0.002 | 0.049 |
| 61 | cfjepa, trained | lejepa, trained | TSB-AD-M | 0.255 / 0.351 | -0.095 [-0.140, -0.051] | 67 / 113 | <0.001 | 0.013 |
| 62 | cfjepa, trained | lejepa, trained | TSB-AD-U | 0.335 / 0.378 | -0.043 [-0.071, -0.015] | 155 / 194 | 0.125 | 1.000 |

#### TSB-AD-M-Eva by source dataset: mean VUS-PR of the default version `lejepa` (the last column is the best of the published detectors on that dataset, a different detector from row to row)

| dataset | series | trained `pred` | untrained `pred` | trained `embed` | untrained `embed` | raw patches | published CNN | best published of the dataset |
|---|---|---|---|---|---|---|---|---|
| SVDB | 28 | 0.161 | 0.147 | 0.176 | 0.178 | 0.158 | 0.186 | 0.352 |
| Exathlon | 25 | 0.911 | 0.911 | 0.911 | 0.911 | 0.893 | 0.681 | 0.949 |
| SMAP | 25 | 0.297 | 0.294 | 0.301 | 0.300 | 0.267 | 0.191 | 0.380 |
| GHL | 23 | 0.015 | 0.016 | 0.015 | 0.015 | 0.022 | 0.024 | 0.065 |
| SMD | 20 | 0.397 | 0.404 | 0.401 | 0.404 | 0.364 | 0.353 | 0.364 |
| MSL | 14 | 0.407 | 0.404 | 0.404 | 0.403 | 0.388 | 0.352 | 0.435 |
| MITDB | 11 | 0.084 | 0.078 | 0.071 | 0.071 | 0.066 | 0.140 | 0.140 |
| TAO | 11 | 0.816 | 0.817 | 0.812 | 0.812 | 0.842 | 0.998 | 1.000 |
| OPPORTUNITY | 7 | 0.139 | 0.139 | 0.140 | 0.139 | 0.145 | 0.158 | 0.299 |
| CATSv2 | 5 | 0.166 | 0.110 | 0.168 | 0.142 | 0.252 | 0.082 | 0.132 |
| LTDB | 4 | 0.300 | 0.301 | 0.296 | 0.298 | 0.285 | 0.328 | 0.444 |
| SWaT | 2 | 0.357 | 0.376 | 0.368 | 0.360 | 0.383 | 0.405 | 0.575 |
| CreditCard | 1 | 0.123 | 0.123 | 0.122 | 0.122 | 0.132 | 0.022 | 0.103 |
| PSM | 1 | 0.197 | 0.181 | 0.196 | 0.200 | 0.255 | 0.219 | 0.280 |
| Genesis | 1 | 0.030 | 0.014 | 0.032 | 0.024 | 0.023 | 0.101 | 0.891 |
| GECCO | 1 | 0.039 | 0.037 | 0.039 | 0.039 | 0.539 | 0.033 | 0.202 |
| Daphnet | 1 | 0.438 | 0.436 | 0.429 | 0.424 | 0.370 | 0.208 | 0.340 |
| all series | 180 | 0.351 | 0.347 | 0.353 | 0.352 | 0.345 | 0.313 | 0.433 |
| mean of the dataset means | 180 | 0.287 | 0.281 | 0.287 | 0.285 | 0.317 | 0.264 | 0.409 |

#### TSB-AD-U-Eva by source dataset: mean VUS-PR of the default version `lejepa` (the last column is the best of the published detectors on that dataset, a different detector from row to row)

| dataset | series | trained `pred` | untrained `pred` | trained `embed` | untrained `embed` | raw patches | published Sub-PCA | best published of the dataset |
|---|---|---|---|---|---|---|---|---|
| UCR | 70 | 0.037 | 0.031 | 0.101 | 0.114 | 0.168 | 0.124 | 0.381 |
| SMD | 33 | 0.525 | 0.428 | 0.641 | 0.677 | 0.669 | 0.449 | 0.750 |
| YAHOO | 30 | 0.209 | 0.196 | 0.624 | 0.624 | 0.825 | 0.137 | 0.813 |
| Exathlon | 30 | 0.926 | 0.922 | 0.924 | 0.925 | 0.919 | 0.927 | 0.927 |
| OPPORTUNITY | 27 | 0.792 | 0.804 | 0.632 | 0.612 | 0.328 | 0.914 | 0.914 |
| NAB | 23 | 0.294 | 0.291 | 0.301 | 0.302 | 0.276 | 0.436 | 0.484 |
| WSD | 20 | 0.266 | 0.130 | 0.596 | 0.593 | 0.642 | 0.094 | 0.500 |
| SVDB | 18 | 0.125 | 0.111 | 0.109 | 0.109 | 0.088 | 0.522 | 0.821 |
| SMAP | 17 | 0.440 | 0.358 | 0.473 | 0.474 | 0.358 | 0.518 | 0.644 |
| IOPS | 15 | 0.398 | 0.245 | 0.509 | 0.532 | 0.583 | 0.227 | 0.377 |
| TODS | 13 | 0.471 | 0.465 | 0.740 | 0.730 | 0.816 | 0.539 | 0.761 |
| Stock | 8 | 0.745 | 0.743 | 0.754 | 0.754 | 0.765 | 0.840 | 0.998 |
| NEK | 8 | 0.955 | 0.954 | 0.965 | 0.966 | 0.937 | 0.905 | 0.905 |
| MGAB | 8 | 0.009 | 0.004 | 0.005 | 0.005 | 0.005 | 0.005 | 0.440 |
| LTDB | 8 | 0.329 | 0.333 | 0.303 | 0.306 | 0.269 | 0.556 | 0.832 |
| MSL | 7 | 0.392 | 0.334 | 0.480 | 0.479 | 0.295 | 0.507 | 0.554 |
| MITDB | 7 | 0.114 | 0.098 | 0.089 | 0.091 | 0.077 | 0.363 | 0.692 |
| SED | 2 | 0.050 | 0.048 | 0.061 | 0.059 | 0.062 | 0.031 | 0.892 |
| TAO | 2 | 0.971 | 0.971 | 0.971 | 0.971 | 0.971 | 0.930 | 1.000 |
| CATSv2 | 1 | 0.259 | 0.187 | 0.229 | 0.305 | 0.259 | 0.265 | 0.403 |
| SWaT | 1 | 0.428 | 0.405 | 0.595 | 0.626 | 0.378 | 0.393 | 0.682 |
| Daphnet | 1 | 0.462 | 0.328 | 0.486 | 0.489 | 0.472 | 0.422 | 0.520 |
| Power | 1 | 0.074 | 0.104 | 0.071 | 0.073 | 0.080 | 0.076 | 0.392 |
| all series | 350 | 0.378 | 0.346 | 0.461 | 0.467 | 0.465 | 0.423 | 0.659 |
| mean of the dataset means | 350 | 0.403 | 0.369 | 0.463 | 0.470 | 0.445 | 0.443 | 0.682 |

#### Seeds, and fitting on the whole series instead of the training prefix: mean VUS-PR

| run of lejepa, trained | TSB-AD-M: pred | TSB-AD-M: embed | TSB-AD-U: pred | TSB-AD-U: embed |
|---|---|---|---|---|
| seed 42 (the class default) | 0.351 | 0.353 | 0.378 | 0.461 |
| seed 0 | 0.352 | 0.354 | 0.377 | 0.461 |
| seed 1 | 0.351 | 0.353 | 0.376 | 0.459 |
| seed 42, fitted on the whole series | 0.332 | 0.337 | 0.392 | 0.450 |

#### Channels that are constant in the training prefix. The detector divides by the standard deviation of the training prefix plus 1e-8, so such a channel is multiplied by 1e8 when it moves later. "Unit scale" divides these channels by 1 instead; everything else is the same run. "With such a channel": the series where a channel is constant in the prefix and moves later. Mean VUS-PR, and the number of series where unit scale is better / worse.

| set | lejepa | series | n | `pred`: as is / unit scale | `pred`: better / worse | `embed`: as is / unit scale | `embed`: better / worse |
|---|---|---|---|---|---|---|---|
| TSB-AD-M | trained | with such a channel | 63 | 0.328 / 0.298 | 24 / 32 | 0.328 / 0.297 | 24 / 31 |
| TSB-AD-M | trained | without | 117 | 0.363 / 0.363 | 0 / 0 | 0.366 / 0.366 | 0 / 0 |
| TSB-AD-M | trained | all | 180 | 0.351 / 0.340 | 24 / 32 | 0.353 / 0.342 | 24 / 31 |
| TSB-AD-M | untrained | with such a channel | 63 | 0.328 / 0.296 | 28 / 32 | 0.328 / 0.297 | 25 / 31 |
| TSB-AD-M | untrained | without | 117 | 0.357 / 0.357 | 0 / 0 | 0.366 / 0.366 | 0 / 0 |
| TSB-AD-M | untrained | all | 180 | 0.347 / 0.335 | 28 / 32 | 0.352 / 0.342 | 25 / 31 |
| TSB-AD-U | untrained | with such a channel | 3 | 0.377 / 0.349 | 1 / 2 | 0.992 / 0.992 | 0 / 0 |
| TSB-AD-U | untrained | without | 347 | 0.345 / 0.345 | 0 / 0 | 0.462 / 0.462 | 0 / 0 |
| TSB-AD-U | untrained | all | 350 | 0.346 / 0.345 | 1 / 2 | 0.467 / 0.467 | 0 / 0 |

<!-- TSB:END -->

<!-- TSBC:BEGIN -->

### 7.10 TSB-AD confirmation: 540 series that no run had used

*Added 2026-11-24. Plan: `results/tsb_confirm_plan.md`, committed and pushed (1923079) before any detector was run on these series. Same detector and code as Section 7.9: `benchmarks/bench_tsb.py` (`--split Tuning` and `--split Rest`), `benchmarks/run_tsb.sh` with `QUEUE=confirm`, `benchmarks/eval_tsb.py`; reference detectors by `benchmarks/bench_tsb_ref.py`; tables by `benchmarks/make_tsb_confirm_tables.py`. Raw results: `results/tsb/metrics/` and `results/tsb/runs/`, folders `M-Tuning`, `U-Tuning` and `U-Rest`.*

**Why.** Section 7.9 drew several conclusions after looking at the results on TSB-AD's evaluation lists: that `vicreg`, `lambdajepa` and `lewm` are ahead of the default version, and above all that the `embed` score of the `cfjepa` encoder is far ahead of everything, the highest of 96 cells per list. This section tests them on the rest of TSB-AD, with the comparisons, their direction and the test fixed beforehand.

**Setup.** Three lists that are disjoint from the evaluation lists and from each other: M-Tuning (20 multivariate series, 11 source datasets, 2.0 million timestamps), U-Tuning (48 univariate series, 19 datasets, 2.3 million timestamps) and U-Rest (472 univariate series, 13.3 million timestamps). The tuning lists are the ones on which TSB-AD's authors chose the hyper-parameters of their detectors. U-Rest is every univariate series of TSB-AD that is in neither the evaluation nor the tuning list (`TSB-AD-U-Eva-Full.csv` without the evaluation list); it has four source datasets only, YAHOO (224 series), UCR (152), WSD (86) and Stock (10). The training prefix ends before the first labelled anomaly in 18 of 20, 41 of 48 and 337 of 472 series. All sixteen versions, trained and untrained, and the control without a network ran on each list with the class defaults and seed 42: 99 runs, every one complete, no series failed. The plan fixes six comparisons on each list, 18 two-sided Wilcoxon signed-rank tests on VUS-PR with a Holm correction over the 18, and names four more comparisons to report without a test. With 20 series, M-Tuning can only show large and consistent differences.

**Reference detectors.** TSB-AD publishes per-series numbers for its evaluation lists only, so two detectors of its own code were re-run with the hyper-parameters it lists as optimal: Sub-PCA, the best published univariate detector, and PCA with a window of one timestamp, 0.003 below the best published multivariate one. On the evaluation lists the re-runs come close to the published columns: PCA 0.307 against 0.310 (150 of 180 series within 0.01, none more than 0.1 apart), Sub-PCA 0.417 against 0.423 (317 of 350 within 0.01, 17 more than 0.1 apart). That narrows the statement of Section 7.9 that the published numbers could not be reproduced: for these two detectors they largely can, once the window of PCA is set to one. The best published multivariate detectors, CNN and OmniAnomaly, are neural and were not re-run.

**Findings.**

1. **Ten of the 18 tests hold, seven have the expected sign without being significant, one is reversed.** Five of the seven are on M-Tuning with its 20 series. The reversed one is `cfjepa` `embed` against the control without a network on U-Rest (finding 4).
2. **The three versions ahead of the default are ahead again.** `pred` score against `lejepa`: `vicreg` +0.027 on M-Tuning (better on 13 series, worse on 7; uncorrected p = 0.048), +0.073 on U-Tuning (37 against 6) and +0.065 on U-Rest (375 against 83), both univariate ones significant after the correction. `lambdajepa`: +0.009, +0.031 (corrected p = 0.044) and +0.039. `lewm`: +0.078 on M-Tuning, significant even with 20 series (16 against 4, corrected p = 0.005), +0.062 on U-Tuning (corrected p = 0.0503, so just not) and +0.035 on U-Rest. All nine differences are larger than on the evaluation lists. `kerjepa` is level with the default again (differences below 0.001 on all three lists). The order of the sixteen `pred` means carries over: the rank correlation with the evaluation list is 0.90 on U-Tuning, 0.86 on U-Rest and 0.64 on M-Tuning, where the eight EMA and frozen-teacher versions are within 0.03 of the default and two of them above it; on the 180 evaluation series they were 0.02 to 0.07 below. One version stands out that was not named in the plan: `lenepa` has the highest `pred` score on U-Rest, 0.342 against 0.177 for the default.
3. **Training adds to the default score what it added before on univariate series.** Trained against untrained `pred` of `lejepa`: +0.033 on U-Tuning (35 against 10 series) and +0.031 on U-Rest (367 against 92), both significant, against +0.032 on the evaluation list. On M-Tuning it is +0.010 with 11 series better and 9 worse (p = 0.87); on the multivariate evaluation list it was +0.004.
4. **The `embed` score of `cfjepa` is confirmed as strong on some kinds of series and refuted as the best choice in general.** It is ahead of the default detector on all three lists: +0.165 on M-Tuning (14 against 6 series, uncorrected p = 0.053), +0.172 on U-Tuning (35 against 12) and +0.156 on U-Rest (329 against 139), the two univariate ones significant after the correction. Against the control without a network it is +0.154 on M-Tuning (uncorrected p = 0.044) and +0.050 on U-Tuning (p = 0.17), and on U-Rest it is 0.212 *below* it (0.333 against 0.545; worse on 312 of 472 series). There it is also below the `embed` score of the default version (−0.099) and last of the sixteen versions; the rank correlation of the sixteen `embed` means with the evaluation list is 0.95 on U-Tuning, 0.88 on M-Tuning and 0.39 on U-Rest. The reason is the mix of sources, not instability: per source dataset the numbers of U-Rest repeat those of the evaluation list (seventh table below). `cfjepa` `embed` is the best of our configurations in that table on UCR (0.258 on the evaluation list, 0.239 on U-Rest; the default detector 0.037 and 0.036) and far behind on YAHOO (0.216 and 0.301, against 0.825 and 0.812 for the control without a network). YAHOO is 30 of the 350 evaluation series and 224 of the 472 of U-Rest. On M-Tuning its gain sits in the ECG sets, MSL and SMAP, as on the evaluation list. Training adds +0.088 to it on U-Rest (288 series better, 168 worse), +0.044 on U-Tuning (p = 0.13) and +0.015 on M-Tuning (8 series better, 12 worse).
5. **The control without a network is level with the `embed` score again, and on U-Rest it is above everything.** `embed` of the default version, trained and untrained: 0.373 and 0.375 on M-Tuning, 0.449 and 0.459 on U-Tuning, 0.432 and 0.435 on U-Rest. The Mahalanobis distance of raw patches: 0.374, 0.458 and 0.545. On U-Rest that is 0.113 above the trained `embed` score (better on 260 series, worse on 151) and above the highest of the 96 cells of that list (0.511). The difference is YAHOO, where the network loses what the raw patches show (0.598 against 0.812).
6. **On univariate series the default score `pred` is the weakest of the three score types.** This comparison is not in the plan; Section 7.9 had named it as open. `embed` minus `pred` for the default version: +0.083 on the evaluation list, +0.113 on U-Tuning (28 series better, 18 worse) and +0.255 on U-Rest (360 against 103); `combined` minus `pred`: +0.077, +0.106 and +0.224. On the multivariate lists the three score types are level (within 0.002 on the evaluation list, 0.010 on M-Tuning).
7. **Against the re-run reference.** Multivariate: the default detector is +0.040 above PCA on M-Tuning (better on 13 series, worse on 7, p = 0.23) after +0.044 on the evaluation list (129 against 51). Univariate: Sub-PCA, 0.417 on the evaluation list, has 0.326 on the tuning list, where its hyper-parameters were chosen, and 0.146 on U-Rest. The default detector, 0.039 below it on the evaluation list, is 0.011 above it on U-Tuning (30 against 18 series, p = 0.23) and 0.031 above it on U-Rest (307 against 165). `vicreg` is +0.084 and +0.096 above it, the `embed` score of the default version +0.123 and +0.286. The numbers on U-Rest say little about the standing among published detectors, because Sub-PCA is not the strong detector on its sources: on the evaluation list the best published detector reaches 0.813 on YAHOO, 0.381 on UCR, 0.500 on WSD and 0.998 on Stock, against 0.209, 0.037, 0.266 and 0.745 for the default detector. In absolute terms the default detector is weak on U-Rest (0.177).
8. **Per source dataset the results are stable.** For the four sources of U-Rest the mean of the default detector differs between the evaluation list and U-Rest by 0.006 on YAHOO, 0.001 on UCR, 0.001 on WSD and 0.036 on Stock, and the order of the columns within a dataset is nearly the same on both lists. The means of whole lists differ because the lists mix the sources differently, which is also why places in a table of means (Section 7.9, finding 1) depend on the list.
9. **Cost.** 19.1 hours of fitting and scoring for the 99 runs (15.0 of them on U-Rest), about two and a half hours of wall-clock time with twelve runs at a time on four shared H100s. The server's CPUs were oversubscribed by other jobs during these runs, so the minutes are higher than those of Section 7.9 (the default version: 48 minutes for the 472 series of U-Rest; `cfjepa` 148). The reference detectors took 22 minutes of computing on the CPU.

**What this changes.** (i) The comparison of versions for the `pred` score now rests on series that played no part in finding it: `vicreg`, `lambdajepa` and `lewm` are ahead of `lejepa` on all five lists, and `kerjepa` is level with it on all five. That is a reason to reconsider the default `variant`; `vicreg` has the largest and most regular lead on the univariate lists and `lewm` on the multivariate ones. The caution about `lewm` from Section 7.8 (it fell under the regime shift of SKAB after training) stands. (ii) The `embed` score of `cfjepa` should not be read as the best configuration. It is a large and repeatable gain over the default detector on UCR, the ECG sets, SMAP and NAB, and on YAHOO it is far below the `embed` score of the default version and the control without a network, on every list that has YAHOO series; whether a list ranks it first depends on how much YAHOO it holds. (iii) For the question of this report the answer of Section 7.9 stands and is somewhat sharper: training adds 0.03 to the default score on univariate series, the `embed` score is matched by a Mahalanobis distance without a network on every list, and on the 472 series of U-Rest that control is above all sixteen versions with every score type. (iv) The default score is the more consequential open choice: on the three univariate lists `combined` is 0.08 to 0.22 above `pred`, and on the two multivariate ones they are level. No default was changed. (v) Not tested here: the lead over the best published multivariate detectors on other series (they were not re-run, and 20 series would show little), other seeds, and any tuning.

Coverage: M-Tuning 20 series, U-Tuning 48 series, U-Rest 472 series; 33 runs per list; every run has every series, and no run log has an error.

#### M-Tuning (20 series): mean VUS-PR of the three score types, trained / zero-epoch control (minutes: fitting and scoring the whole list once, trained, on a shared H100). Without a network (raw patches, `embed`): 0.374. Reference (PCA (window 1), re-run): 0.323.

| version | pred | embed | combined | minutes |
|---|---|---|---|---|
| lejepa | 0.363 / 0.353 | 0.373 / 0.375 | 0.368 / 0.368 | 6 |
| ijepa | 0.359 / 0.159 | 0.328 / 0.319 | 0.355 / 0.314 | 5 |
| tsjepa | 0.343 / 0.236 | 0.393 / 0.377 | 0.378 / 0.377 | 4 |
| tjepa | 0.357 / 0.171 | 0.330 / 0.339 | 0.348 / 0.329 | 5 |
| vjepa | 0.349 / 0.159 | 0.328 / 0.319 | 0.346 / 0.314 | 4 |
| vjepa21 | 0.345 / 0.182 | 0.320 / 0.319 | 0.336 / 0.319 | 5 |
| cjepa | 0.371 / 0.159 | 0.330 / 0.319 | 0.357 / 0.314 | 7 |
| sjepa | 0.376 / 0.164 | 0.327 / 0.319 | 0.353 / 0.318 | 5 |
| salt | 0.335 / 0.166 | 0.375 / 0.375 | 0.385 / 0.380 | 4 |
| vicreg | 0.390 / 0.353 | 0.387 / 0.375 | 0.389 / 0.368 | 6 |
| kerjepa | 0.363 / 0.353 | 0.372 / 0.375 | 0.368 / 0.368 | 5 |
| lpjepa | 0.378 / 0.353 | 0.379 / 0.375 | 0.378 / 0.368 | 5 |
| lambdajepa | 0.372 / 0.353 | 0.367 / 0.375 | 0.370 / 0.368 | 6 |
| lenepa | 0.365 / 0.368 | 0.417 / 0.403 | 0.418 / 0.399 | 3 |
| lewm | 0.441 / 0.391 | 0.386 / 0.388 | 0.414 / 0.396 | 4 |
| cfjepa | 0.348 / 0.248 | 0.528 / 0.513 | 0.525 / 0.509 | 23 |

#### U-Tuning (48 series): mean VUS-PR of the three score types, trained / zero-epoch control (minutes: fitting and scoring the whole list once, trained, on a shared H100). Without a network (raw patches, `embed`): 0.458. Reference (Sub-PCA, re-run): 0.326.

| version | pred | embed | combined | minutes |
|---|---|---|---|---|
| lejepa | 0.337 / 0.304 | 0.449 / 0.459 | 0.443 / 0.447 | 7 |
| ijepa | 0.305 / 0.127 | 0.287 / 0.282 | 0.381 / 0.282 | 5 |
| tsjepa | 0.329 / 0.134 | 0.497 / 0.489 | 0.493 / 0.482 | 5 |
| tjepa | 0.345 / 0.121 | 0.400 / 0.394 | 0.453 / 0.395 | 5 |
| vjepa | 0.295 / 0.127 | 0.287 / 0.282 | 0.379 / 0.282 | 5 |
| vjepa21 | 0.306 / 0.141 | 0.295 / 0.282 | 0.338 / 0.312 | 5 |
| cjepa | 0.301 / 0.127 | 0.288 / 0.282 | 0.382 / 0.282 | 7 |
| sjepa | 0.302 / 0.134 | 0.288 / 0.282 | 0.385 / 0.283 | 5 |
| salt | 0.332 / 0.078 | 0.458 / 0.459 | 0.468 / 0.458 | 5 |
| vicreg | 0.410 / 0.304 | 0.449 / 0.459 | 0.449 / 0.447 | 5 |
| kerjepa | 0.336 / 0.304 | 0.446 / 0.459 | 0.441 / 0.447 | 6 |
| lpjepa | 0.317 / 0.300 | 0.430 / 0.452 | 0.412 / 0.438 | 6 |
| lambdajepa | 0.367 / 0.304 | 0.402 / 0.459 | 0.405 / 0.447 | 6 |
| lenepa | 0.342 / 0.272 | 0.472 / 0.473 | 0.478 / 0.476 | 4 |
| lewm | 0.398 / 0.304 | 0.435 / 0.437 | 0.454 / 0.439 | 3 |
| cfjepa | 0.328 / 0.204 | 0.508 / 0.464 | 0.504 / 0.448 | 23 |

#### U-Rest (472 series): mean VUS-PR of the three score types, trained / zero-epoch control (minutes: fitting and scoring the whole list once, trained, on a shared H100). Without a network (raw patches, `embed`): 0.545. Reference (Sub-PCA, re-run): 0.146.

| version | pred | embed | combined | minutes |
|---|---|---|---|---|
| lejepa | 0.177 / 0.146 | 0.432 / 0.435 | 0.401 / 0.403 | 48 |
| ijepa | 0.144 / 0.048 | 0.404 / 0.396 | 0.430 / 0.404 | 38 |
| tsjepa | 0.171 / 0.043 | 0.469 / 0.466 | 0.457 / 0.464 | 39 |
| tjepa | 0.160 / 0.055 | 0.490 / 0.491 | 0.511 / 0.483 | 40 |
| vjepa | 0.135 / 0.048 | 0.403 / 0.396 | 0.425 / 0.404 | 37 |
| vjepa21 | 0.133 / 0.063 | 0.398 / 0.396 | 0.424 / 0.425 | 40 |
| cjepa | 0.147 / 0.048 | 0.402 / 0.396 | 0.433 / 0.404 | 59 |
| sjepa | 0.141 / 0.048 | 0.403 / 0.396 | 0.432 / 0.403 | 42 |
| salt | 0.146 / 0.040 | 0.435 / 0.435 | 0.436 / 0.432 | 35 |
| vicreg | 0.242 / 0.146 | 0.428 / 0.435 | 0.397 / 0.403 | 46 |
| kerjepa | 0.177 / 0.146 | 0.429 / 0.435 | 0.399 / 0.403 | 44 |
| lpjepa | 0.179 / 0.143 | 0.376 / 0.392 | 0.341 / 0.359 | 43 |
| lambdajepa | 0.216 / 0.146 | 0.395 / 0.435 | 0.367 / 0.403 | 49 |
| lenepa | 0.342 / 0.213 | 0.446 / 0.447 | 0.454 / 0.436 | 28 |
| lewm | 0.213 / 0.143 | 0.438 / 0.442 | 0.442 / 0.436 | 28 |
| cfjepa | 0.163 / 0.095 | 0.333 / 0.245 | 0.324 / 0.236 | 148 |

#### The 18 tests fixed in the plan (VUS-PR; two-sided Wilcoxon signed-rank over series; Holm correction over the 18; CI: bootstrap over series). Reading: "holds" when A − B is positive, as on the evaluation list, and the corrected p is below 0.05; "same direction" when only the sign agrees; "not confirmed" when A − B is negative.

|  | A | B | list | series | VUS-PR A / B | A − B [95 % CI] | A / B better | A − B on the evaluation list | p | p (Holm) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `cfjepa`, trained, `embed` | `lejepa`, trained, `pred` | M-Tuning | 20 | 0.528 / 0.363 | +0.165 [+0.049, +0.295] | 14 / 6 | +0.083 | 0.053 | 0.264 | same direction |
| 1 | `cfjepa`, trained, `embed` | `lejepa`, trained, `pred` | U-Tuning | 48 | 0.508 / 0.337 | +0.172 [+0.082, +0.265] | 35 / 12 | +0.152 | <0.001 | 0.005 | holds |
| 1 | `cfjepa`, trained, `embed` | `lejepa`, trained, `pred` | U-Rest | 472 | 0.333 / 0.177 | +0.156 [+0.127, +0.185] | 329 / 139 | +0.152 | <0.001 | <0.001 | holds |
| 2 | `cfjepa`, trained, `embed` | raw patches, `embed` | M-Tuning | 20 | 0.528 / 0.374 | +0.154 [+0.040, +0.281] | 14 / 6 | +0.089 | 0.044 | 0.264 | same direction |
| 2 | `cfjepa`, trained, `embed` | raw patches, `embed` | U-Tuning | 48 | 0.508 / 0.458 | +0.050 [-0.051, +0.145] | 29 / 18 | +0.064 | 0.169 | 0.338 | same direction |
| 2 | `cfjepa`, trained, `embed` | raw patches, `embed` | U-Rest | 472 | 0.333 / 0.545 | -0.212 [-0.250, -0.174] | 151 / 312 | +0.064 | <0.001 | <0.001 | not confirmed |
| 3 | `vicreg`, trained, `pred` | `lejepa`, trained, `pred` | M-Tuning | 20 | 0.390 / 0.363 | +0.027 [+0.006, +0.054] | 13 / 7 | +0.009 | 0.048 | 0.264 | same direction |
| 3 | `vicreg`, trained, `pred` | `lejepa`, trained, `pred` | U-Tuning | 48 | 0.410 / 0.337 | +0.073 [+0.028, +0.130] | 37 / 6 | +0.039 | <0.001 | <0.001 | holds |
| 3 | `vicreg`, trained, `pred` | `lejepa`, trained, `pred` | U-Rest | 472 | 0.242 / 0.177 | +0.065 [+0.050, +0.081] | 375 / 83 | +0.039 | <0.001 | <0.001 | holds |
| 4 | `lambdajepa`, trained, `pred` | `lejepa`, trained, `pred` | M-Tuning | 20 | 0.372 / 0.363 | +0.009 [+0.001, +0.019] | 14 / 6 | +0.004 | 0.048 | 0.264 | same direction |
| 4 | `lambdajepa`, trained, `pred` | `lejepa`, trained, `pred` | U-Tuning | 48 | 0.367 / 0.337 | +0.031 [+0.004, +0.076] | 29 / 15 | +0.014 | 0.005 | 0.044 | holds |
| 4 | `lambdajepa`, trained, `pred` | `lejepa`, trained, `pred` | U-Rest | 472 | 0.216 / 0.177 | +0.039 [+0.027, +0.053] | 314 / 135 | +0.014 | <0.001 | <0.001 | holds |
| 5 | `lewm`, trained, `pred` | `lejepa`, trained, `pred` | M-Tuning | 20 | 0.441 / 0.363 | +0.078 [+0.035, +0.126] | 16 / 4 | +0.036 | <0.001 | 0.005 | holds |
| 5 | `lewm`, trained, `pred` | `lejepa`, trained, `pred` | U-Tuning | 48 | 0.398 / 0.337 | +0.062 [+0.019, +0.111] | 32 / 15 | +0.016 | 0.007 | 0.050 | same direction |
| 5 | `lewm`, trained, `pred` | `lejepa`, trained, `pred` | U-Rest | 472 | 0.213 / 0.177 | +0.035 [+0.018, +0.054] | 280 / 188 | +0.016 | <0.001 | <0.001 | holds |
| 6 | `lejepa`, trained, `pred` | `lejepa`, untrained, `pred` | M-Tuning | 20 | 0.363 / 0.353 | +0.010 [-0.003, +0.031] | 11 / 9 | +0.004 | 0.869 | 0.869 | same direction |
| 6 | `lejepa`, trained, `pred` | `lejepa`, untrained, `pred` | U-Tuning | 48 | 0.337 / 0.304 | +0.033 [+0.010, +0.063] | 35 / 10 | +0.032 | <0.001 | <0.001 | holds |
| 6 | `lejepa`, trained, `pred` | `lejepa`, untrained, `pred` | U-Rest | 472 | 0.177 / 0.146 | +0.031 [+0.024, +0.038] | 367 / 92 | +0.032 | <0.001 | <0.001 | holds |

#### Further comparisons named in the plan, outside the 18 tests

| A | B | list | series | VUS-PR A / B | A − B [95 % CI] | A / B better | A − B on the evaluation list | p (not corrected) |
|---|---|---|---|---|---|---|---|---|
| `kerjepa`, trained, `pred` | `lejepa`, trained, `pred` | M-Tuning | 20 | 0.363 / 0.363 | -0.000 [-0.003, +0.003] | 11 / 9 | -0.001 | 1.000 |
| `kerjepa`, trained, `pred` | `lejepa`, trained, `pred` | U-Tuning | 48 | 0.336 / 0.337 | -0.000 [-0.013, +0.010] | 25 / 18 | +0.001 | 0.310 |
| `kerjepa`, trained, `pred` | `lejepa`, trained, `pred` | U-Rest | 472 | 0.177 / 0.177 | +0.000 [-0.003, +0.004] | 171 / 264 | +0.001 | <0.001 |
| `cfjepa`, trained, `embed` | `cfjepa`, untrained, `embed` | M-Tuning | 20 | 0.528 / 0.513 | +0.015 [-0.005, +0.045] | 8 / 12 | -0.002 | 0.784 |
| `cfjepa`, trained, `embed` | `cfjepa`, untrained, `embed` | U-Tuning | 48 | 0.508 / 0.464 | +0.044 [+0.005, +0.090] | 26 / 21 | +0.031 | 0.128 |
| `cfjepa`, trained, `embed` | `cfjepa`, untrained, `embed` | U-Rest | 472 | 0.333 / 0.245 | +0.088 [+0.068, +0.110] | 288 / 168 | +0.031 | <0.001 |
| `cfjepa`, trained, `embed` | `lejepa`, trained, `embed` | M-Tuning | 20 | 0.528 / 0.373 | +0.156 [+0.046, +0.277] | 14 / 6 | +0.081 | 0.053 |
| `cfjepa`, trained, `embed` | `lejepa`, trained, `embed` | U-Tuning | 48 | 0.508 / 0.449 | +0.059 [-0.029, +0.147] | 29 / 18 | +0.068 | 0.122 |
| `cfjepa`, trained, `embed` | `lejepa`, trained, `embed` | U-Rest | 472 | 0.333 / 0.432 | -0.099 [-0.131, -0.068] | 171 / 292 | +0.068 | <0.001 |
| `tsjepa`, trained, `embed` | `lejepa`, trained, `pred` | M-Tuning | 20 | 0.393 / 0.363 | +0.030 [-0.031, +0.099] | 9 / 11 | -0.009 | 0.729 |
| `tsjepa`, trained, `embed` | `lejepa`, trained, `pred` | U-Tuning | 48 | 0.497 / 0.337 | +0.160 [+0.068, +0.254] | 31 / 16 | +0.152 | 0.002 |
| `tsjepa`, trained, `embed` | `lejepa`, trained, `pred` | U-Rest | 472 | 0.469 / 0.177 | +0.291 [+0.260, +0.324] | 374 / 93 | +0.152 | <0.001 |

#### Mean VUS-PR of the sixteen trained versions, score `pred`, on the evaluation lists (section 7.9) and on the three lists of the confirmation. Rank correlation: Spearman, over the sixteen means.

| version | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest |
|---|---|---|---|---|---|
| lejepa | 0.351 | 0.363 | 0.378 | 0.337 | 0.177 |
| ijepa | 0.288 | 0.359 | 0.315 | 0.305 | 0.144 |
| tsjepa | 0.333 | 0.343 | 0.354 | 0.329 | 0.171 |
| tjepa | 0.306 | 0.357 | 0.369 | 0.345 | 0.160 |
| vjepa | 0.279 | 0.349 | 0.305 | 0.295 | 0.135 |
| vjepa21 | 0.292 | 0.345 | 0.295 | 0.306 | 0.133 |
| cjepa | 0.294 | 0.371 | 0.317 | 0.301 | 0.147 |
| sjepa | 0.293 | 0.376 | 0.313 | 0.302 | 0.141 |
| salt | 0.308 | 0.335 | 0.337 | 0.332 | 0.146 |
| vicreg | 0.360 | 0.390 | 0.417 | 0.410 | 0.242 |
| kerjepa | 0.350 | 0.363 | 0.379 | 0.336 | 0.177 |
| lpjepa | 0.353 | 0.378 | 0.367 | 0.317 | 0.179 |
| lambdajepa | 0.355 | 0.372 | 0.392 | 0.367 | 0.216 |
| lenepa | 0.346 | 0.365 | 0.356 | 0.342 | 0.342 |
| lewm | 0.386 | 0.441 | 0.394 | 0.398 | 0.213 |
| cfjepa | 0.255 | 0.348 | 0.335 | 0.328 | 0.163 |
| rank correlation with the evaluation list |  | 0.64 |  | 0.90 | 0.86 |
| three highest | lewm, vicreg, lambdajepa | lewm, vicreg, lpjepa | vicreg, lewm, lambdajepa | vicreg, lewm, lambdajepa | lenepa, vicreg, lambdajepa |

#### Mean VUS-PR of the sixteen trained versions, score `embed`, on the evaluation lists (section 7.9) and on the three lists of the confirmation. Rank correlation: Spearman, over the sixteen means.

| version | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest |
|---|---|---|---|---|---|
| lejepa | 0.353 | 0.373 | 0.461 | 0.449 | 0.432 |
| ijepa | 0.288 | 0.328 | 0.299 | 0.287 | 0.404 |
| tsjepa | 0.342 | 0.393 | 0.530 | 0.497 | 0.469 |
| tjepa | 0.280 | 0.330 | 0.375 | 0.400 | 0.490 |
| vjepa | 0.279 | 0.328 | 0.298 | 0.287 | 0.403 |
| vjepa21 | 0.275 | 0.320 | 0.293 | 0.295 | 0.398 |
| cjepa | 0.286 | 0.330 | 0.300 | 0.288 | 0.402 |
| sjepa | 0.286 | 0.327 | 0.300 | 0.288 | 0.403 |
| salt | 0.353 | 0.375 | 0.467 | 0.458 | 0.435 |
| vicreg | 0.359 | 0.387 | 0.462 | 0.449 | 0.428 |
| kerjepa | 0.353 | 0.372 | 0.458 | 0.446 | 0.429 |
| lpjepa | 0.358 | 0.379 | 0.432 | 0.430 | 0.376 |
| lambdajepa | 0.352 | 0.367 | 0.425 | 0.402 | 0.395 |
| lenepa | 0.378 | 0.417 | 0.496 | 0.472 | 0.446 |
| lewm | 0.367 | 0.386 | 0.462 | 0.435 | 0.438 |
| cfjepa | 0.434 | 0.528 | 0.530 | 0.508 | 0.333 |
| rank correlation with the evaluation list |  | 0.88 |  | 0.95 | 0.39 |
| three highest | cfjepa, lenepa, lewm | cfjepa, lenepa, tsjepa | tsjepa, cfjepa, lenepa | cfjepa, tsjepa, lenepa | tjepa, tsjepa, lenepa |

#### The reference detectors: TSB-AD's code of today against TSB-AD's published per-series VUS-PR, on the evaluation lists

| detector | evaluation list | series | published mean | re-run mean | series within 0.01 | series more than 0.1 apart | largest difference | rank correlation |
|---|---|---|---|---|---|---|---|---|
| PCA (window 1) | M-Eva | 180 | 0.310 | 0.307 | 150 | 0 | 0.073 | 0.996 |
| Sub-PCA | U-Eva | 350 | 0.423 | 0.417 | 317 | 17 | 0.545 | 0.984 |

#### Against the re-run reference detector of the set, on the evaluation lists and on the three lists of the confirmation (the same series, the same VUS-PR code on both sides)

| A | B: reference, re-run | list | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p (not corrected) |
|---|---|---|---|---|---|---|---|
| `lejepa`, trained, `pred` | PCA (window 1) | M-Eva | 180 | 0.351 / 0.307 | +0.044 [+0.014, +0.075] | 129 / 51 | <0.001 |
| `lejepa`, trained, `embed` | PCA (window 1) | M-Eva | 180 | 0.353 / 0.307 | +0.046 [+0.015, +0.078] | 121 / 59 | <0.001 |
| `vicreg`, trained, `pred` | PCA (window 1) | M-Eva | 180 | 0.360 / 0.307 | +0.053 [+0.022, +0.085] | 127 / 53 | <0.001 |
| `cfjepa`, trained, `embed` | PCA (window 1) | M-Eva | 180 | 0.434 / 0.307 | +0.127 [+0.080, +0.175] | 127 / 53 | <0.001 |
| `lejepa`, trained, `pred` | PCA (window 1) | M-Tuning | 20 | 0.363 / 0.323 | +0.040 [-0.046, +0.121] | 13 / 7 | 0.231 |
| `lejepa`, trained, `embed` | PCA (window 1) | M-Tuning | 20 | 0.373 / 0.323 | +0.049 [-0.038, +0.133] | 12 / 8 | 0.231 |
| `vicreg`, trained, `pred` | PCA (window 1) | M-Tuning | 20 | 0.390 / 0.323 | +0.067 [-0.023, +0.155] | 13 / 7 | 0.143 |
| `cfjepa`, trained, `embed` | PCA (window 1) | M-Tuning | 20 | 0.528 / 0.323 | +0.205 [+0.045, +0.377] | 15 / 5 | 0.027 |
| `lejepa`, trained, `pred` | Sub-PCA | U-Eva | 350 | 0.378 / 0.417 | -0.039 [-0.061, -0.016] | 200 / 149 | 0.920 |
| `lejepa`, trained, `embed` | Sub-PCA | U-Eva | 350 | 0.461 / 0.417 | +0.044 [+0.008, +0.081] | 216 / 133 | 0.003 |
| `vicreg`, trained, `pred` | Sub-PCA | U-Eva | 350 | 0.417 / 0.417 | -0.000 [-0.028, +0.028] | 216 / 133 | 0.155 |
| `cfjepa`, trained, `embed` | Sub-PCA | U-Eva | 350 | 0.530 / 0.417 | +0.113 [+0.083, +0.143] | 267 / 83 | <0.001 |
| `lejepa`, trained, `pred` | Sub-PCA | U-Tuning | 48 | 0.337 / 0.326 | +0.011 [-0.047, +0.073] | 30 / 18 | 0.226 |
| `lejepa`, trained, `embed` | Sub-PCA | U-Tuning | 48 | 0.449 / 0.326 | +0.123 [+0.031, +0.223] | 30 / 18 | 0.016 |
| `vicreg`, trained, `pred` | Sub-PCA | U-Tuning | 48 | 0.410 / 0.326 | +0.084 [+0.004, +0.170] | 32 / 16 | 0.028 |
| `cfjepa`, trained, `embed` | Sub-PCA | U-Tuning | 48 | 0.508 / 0.326 | +0.182 [+0.091, +0.280] | 35 / 13 | <0.001 |
| `lejepa`, trained, `pred` | Sub-PCA | U-Rest | 472 | 0.177 / 0.146 | +0.031 [+0.013, +0.050] | 307 / 165 | <0.001 |
| `lejepa`, trained, `embed` | Sub-PCA | U-Rest | 472 | 0.432 / 0.146 | +0.286 [+0.251, +0.321] | 374 / 98 | <0.001 |
| `vicreg`, trained, `pred` | Sub-PCA | U-Rest | 472 | 0.242 / 0.146 | +0.096 [+0.072, +0.121] | 340 / 132 | <0.001 |
| `cfjepa`, trained, `embed` | Sub-PCA | U-Rest | 472 | 0.333 / 0.146 | +0.187 [+0.160, +0.215] | 362 / 110 | <0.001 |

#### M-Tuning by source dataset: mean VUS-PR (all trained)

| dataset | series | default: `lejepa` `pred` | `lejepa` `embed` | `vicreg` `pred` | `cfjepa` `embed` | raw patches | PCA (window 1), re-run |
|---|---|---|---|---|---|---|---|
| SVDB | 3 | 0.231 | 0.253 | 0.334 | 0.707 | 0.244 | 0.108 |
| Exathlon | 2 | 0.742 | 0.742 | 0.742 | 0.743 | 0.739 | 0.954 |
| GHL | 2 | 0.019 | 0.019 | 0.019 | 0.023 | 0.018 | 0.015 |
| MITDB | 2 | 0.018 | 0.032 | 0.040 | 0.157 | 0.017 | 0.066 |
| MSL | 2 | 0.345 | 0.341 | 0.347 | 0.628 | 0.342 | 0.130 |
| SMAP | 2 | 0.153 | 0.151 | 0.152 | 0.548 | 0.168 | 0.048 |
| SMD | 2 | 0.798 | 0.799 | 0.790 | 0.619 | 0.781 | 0.490 |
| TAO | 2 | 0.981 | 0.980 | 0.981 | 0.962 | 0.979 | 1.000 |
| CATSv2 | 1 | 0.140 | 0.135 | 0.164 | 0.119 | 0.294 | 0.352 |
| LTDB | 1 | 0.272 | 0.384 | 0.454 | 0.930 | 0.337 | 0.233 |
| OPPORTUNITY | 1 | 0.044 | 0.047 | 0.045 | 0.032 | 0.032 | 0.153 |
| all series | 20 | 0.363 | 0.373 | 0.390 | 0.528 | 0.374 | 0.323 |
| mean of the dataset means | 20 | 0.340 | 0.353 | 0.370 | 0.497 | 0.359 | 0.323 |

#### U-Tuning by source dataset: mean VUS-PR (all trained)

| dataset | series | default: `lejepa` `pred` | `lejepa` `embed` | `vicreg` `pred` | `cfjepa` `embed` | raw patches | Sub-PCA, re-run |
|---|---|---|---|---|---|---|---|
| UCR | 6 | 0.015 | 0.018 | 0.024 | 0.231 | 0.057 | 0.109 |
| YAHOO | 5 | 0.290 | 0.594 | 0.295 | 0.223 | 0.766 | 0.076 |
| WSD | 5 | 0.221 | 0.515 | 0.505 | 0.445 | 0.520 | 0.209 |
| NAB | 5 | 0.195 | 0.208 | 0.196 | 0.474 | 0.216 | 0.215 |
| SMD | 5 | 0.379 | 0.638 | 0.613 | 0.872 | 0.669 | 0.196 |
| SMAP | 2 | 0.523 | 0.606 | 0.560 | 0.956 | 0.618 | 0.645 |
| TODS | 2 | 0.589 | 0.965 | 0.750 | 0.932 | 0.778 | 0.512 |
| Stock | 2 | 0.663 | 0.676 | 0.666 | 0.556 | 0.697 | 0.721 |
| SVDB | 2 | 0.154 | 0.150 | 0.197 | 0.542 | 0.115 | 0.389 |
| Exathlon | 2 | 0.876 | 0.882 | 0.974 | 0.998 | 0.883 | 0.836 |
| IOPS | 2 | 0.203 | 0.231 | 0.262 | 0.348 | 0.363 | 0.160 |
| OPPORTUNITY | 2 | 0.964 | 0.954 | 0.965 | 0.966 | 0.596 | 0.971 |
| MSL | 2 | 0.374 | 0.387 | 0.386 | 0.388 | 0.358 | 0.572 |
| NEK | 1 | 0.882 | 0.912 | 0.887 | 0.685 | 0.904 | 0.949 |
| TAO | 1 | 0.791 | 0.786 | 0.789 | 0.512 | 0.786 | 0.656 |
| MITDB | 1 | 0.007 | 0.007 | 0.010 | 0.034 | 0.004 | 0.037 |
| MGAB | 1 | 0.005 | 0.003 | 0.006 | 0.006 | 0.004 | 0.003 |
| LTDB | 1 | 0.215 | 0.225 | 0.216 | 0.214 | 0.230 | 0.220 |
| SED | 1 | 0.044 | 0.045 | 0.049 | 0.117 | 0.051 | 0.028 |
| all series | 48 | 0.337 | 0.449 | 0.410 | 0.508 | 0.458 | 0.326 |
| mean of the dataset means | 48 | 0.389 | 0.463 | 0.439 | 0.500 | 0.453 | 0.395 |

#### U-Rest by source dataset: mean VUS-PR (all trained)

| dataset | series | default: `lejepa` `pred` | `lejepa` `embed` | `vicreg` `pred` | `cfjepa` `embed` | raw patches | Sub-PCA, re-run |
|---|---|---|---|---|---|---|---|
| YAHOO | 224 | 0.215 | 0.598 | 0.235 | 0.301 | 0.812 | 0.145 |
| UCR | 152 | 0.036 | 0.085 | 0.068 | 0.239 | 0.107 | 0.110 |
| WSD | 86 | 0.267 | 0.582 | 0.516 | 0.557 | 0.603 | 0.145 |
| Stock | 10 | 0.709 | 0.717 | 0.711 | 0.575 | 0.728 | 0.732 |
| all series | 472 | 0.177 | 0.432 | 0.242 | 0.333 | 0.545 | 0.146 |
| mean of the dataset means | 472 | 0.307 | 0.495 | 0.382 | 0.418 | 0.563 | 0.283 |

#### Not in the plan: the four source datasets of U-Rest, on the evaluation list and on U-Rest (mean VUS-PR, all trained). The last column is the best of the 32 published detectors on the series of that dataset in the evaluation list; nothing is published for U-Rest.

| dataset | list | series | default: `lejepa` `pred` | `lejepa` `embed` | `vicreg` `pred` | `cfjepa` `embed` | raw patches | Sub-PCA, re-run | best published on the dataset |
|---|---|---|---|---|---|---|---|---|---|
| Stock | U-Eva | 8 | 0.745 | 0.754 | 0.746 | 0.642 | 0.765 | 0.763 | 0.998 (SR) |
| Stock | U-Rest | 10 | 0.709 | 0.717 | 0.711 | 0.575 | 0.728 | 0.732 |  |
| UCR | U-Eva | 70 | 0.037 | 0.101 | 0.082 | 0.258 | 0.168 | 0.124 | 0.381 (KMeansAD) |
| UCR | U-Rest | 152 | 0.036 | 0.085 | 0.068 | 0.239 | 0.107 | 0.110 |  |
| WSD | U-Eva | 20 | 0.266 | 0.596 | 0.545 | 0.558 | 0.642 | 0.123 | 0.500 (MOMENT (FT)) |
| WSD | U-Rest | 86 | 0.267 | 0.582 | 0.516 | 0.557 | 0.603 | 0.145 |  |
| YAHOO | U-Eva | 30 | 0.209 | 0.624 | 0.211 | 0.216 | 0.825 | 0.155 | 0.813 (TimesFM) |
| YAHOO | U-Rest | 224 | 0.215 | 0.598 | 0.235 | 0.301 | 0.812 | 0.145 |  |

#### Not in the plan: the three score types of the default version `lejepa` (trained), the control without a network, and the highest of the 96 cells (version, trained or not, score type) of each list. Differences: mean, series better / worse, two-sided Wilcoxon signed-rank p, not corrected.

| list | series | `pred` | `embed` | `combined` | raw patches | `embed` − `pred` | `combined` − `pred` | highest of the 96 cells |
|---|---|---|---|---|---|---|---|---|
| M-Eva | 180 | 0.351 | 0.353 | 0.352 | 0.345 | +0.002, 87 / 89 series, p 0.832 | +0.002, 87 / 89 series, p 0.955 | 0.436 (cfjepa, untrained, embed) |
| M-Tuning | 20 | 0.363 | 0.373 | 0.368 | 0.374 | +0.010, 11 / 9 series, p 0.648 | +0.005, 11 / 9 series, p 0.674 | 0.528 (cfjepa, trained, embed) |
| U-Eva | 350 | 0.378 | 0.461 | 0.455 | 0.465 | +0.083, 208 / 137 series, p <0.001 | +0.077, 211 / 134 series, p <0.001 | 0.530 (tsjepa, trained, embed) |
| U-Tuning | 48 | 0.337 | 0.449 | 0.443 | 0.458 | +0.113, 28 / 18 series, p 0.002 | +0.106, 27 / 18 series, p <0.001 | 0.508 (cfjepa, trained, embed) |
| U-Rest | 472 | 0.177 | 0.432 | 0.401 | 0.545 | +0.255, 360 / 103 series, p <0.001 | +0.224, 359 / 104 series, p <0.001 | 0.511 (tjepa, trained, combined) |

<!-- TSBC:END -->

<!-- TSBM:BEGIN -->

### 7.11 Ten more versions: all of TSB-AD and the small benchmarks

*Added 2026-11-25.* The ten versions of Section 4.10 were benchmarked the way the sixteen earlier ones were: on the three small groups of Section 7.8 and on TSB-AD, here on all five lists of Sections 7.9 and 7.10 at once (1070 series).

**Setup.** `results/tsb_more_plan.md` was committed together with the code (commit 2bea204) before any result of these versions was read. It fixes 100 tests on TSB-AD: each new version, trained, with the default score `pred`, against (A) the default version and (B) its untrained control, on each list, on VUS-PR, with Holm correction over all 100. It fixes 60 tests of the same two kinds for the small benchmarks. Everything else below is reported without a test or marked "not in the plan".

* **Runs.** 85 on TSB-AD (class defaults, seed 42, fit on the training prefix): ten versions trained, seven untrained (`subjepa`, `straight` and `motionjepa` share the untrained network of `lewm`). No series failed and no score was non-finite. They took 25.9 hours of fitting and scoring, 2 h 16 min on four shared H100s with twelve runs at a time.
* **Class.** `jepa_od.TSJEPAOD`, since the PyOD port does not have these versions. For `lejepa` and `vicreg` it reproduced the saved scores of the PyOD port exactly on ten series.
* **No list is held out.** All five lists were used for the sixteen earlier versions. For the ten new ones nothing was chosen on any list, and their constants were fixed before the runs.

**Findings.**

1. **Tally.** Against the default version: 11 tests ahead, 9 behind, 30 not separated. Against the untrained control: training helps in 36 of 50 and hurts in none.
2. **The versions that predict the next patch lead on the multivariate series.** With the default score, the first three of all 26 versions are `straight`, `hepa` and `lewm` on the 180 evaluation series (0.427, 0.414, 0.386; default 0.351) and `hepa`, `straight` and `lewm` on the 20 tuning series. `subjepa` and `motionjepa`, which change the regulariser of `lewm`, stay within 0.015 of it on every list.
3. **`straight` is ahead of the default on all five lists, and one source dataset carries its lead over `lewm`.** Its differences to the default are +0.020 to +0.081, all significant after correction; no other of the 26 versions was significantly ahead on all five lists (the earlier ones in the tests of Sections 7.9 and 7.10). Not in the plan: `straight` has the network of `lewm`, and on the 200 multivariate series it is 0.037 above `lewm` (0.429 against 0.392). All of that is GHL, 25 series on which `straight` has 0.348 and each of the 25 other versions 0.045 or less. Without GHL, `straight` has 0.441 and `lewm` 0.446. On the 870 univariate series the four versions on that network have 0.287 to 0.308. Also not in the plan: two more seeds of `straight` give the same picture. Each is ahead of the default on all five lists; the multivariate evaluation list has 0.422 and 0.423 (seed 42: 0.427) and GHL 0.316 and 0.334 (0.348), with 20 or 21 of its 25 series above 0.1 for every seed. On the univariate lists the seeds differ more (0.211 to 0.253 on the 472 further series), which is more than the four versions on that network differ from each other.
4. **What `straight` does on GHL** (one series looked at, an illustration): its only protection against collapse is a stop-gradient, and after training the patch embeddings have an effective rank of 1.7 of 64 dimensions, against 10.3 for `lewm`. That nearly collapsed embedding reacts less to the drift between the training prefix and the rest of the series: the error on normal patches after the prefix is 8 times the training error for `straight` and 48 times for `lewm`, for which normal patches then score above the anomalous ones. The same property costs on SKAB, where `straight` is the lowest of the four versions on that network (ROC-AUC 0.632; `lewm` 0.726, default 0.825).
5. **`hepa` is strong on some kinds of series and weak on others.** It is ahead of the default on both evaluation lists (+0.064, +0.040) and behind on the 472 further univariate series (0.134 against 0.177). Not in the plan, per source dataset: it gains most on the ECG sets (SVDB 0.347 against 0.168 on the multivariate set, better on all 31 series; MITDB, LTDB) and on SMAP (0.517 against 0.286), and loses on TAO (0 of 13 series better), YAHOO (0.142 against 0.215), WSD, IOPS and Stock. Without GHL its multivariate mean is the highest of all 26 versions (0.475; `lewm` 0.446). Its `embed` score is the highest of the ten on all three univariate lists (0.509 on the evaluation list), and the untrained network has the same (0.513): that part is a property of the network, a causal Transformer whose summaries are scored, not of the training.
6. **The four new versions with an EMA target and normalised targets behave like the earlier ones.** `njepa`, `gmmjepa`, `variational` and `phijepa` need training (untrained `pred` 0.04 to 0.20), and after it their means are 0.05 to 0.08 below the default on the evaluation lists; `njepa` is behind on three lists and `gmmjepa` on one. `variational` is ahead on the 472 further univariate series (+0.009, better on 284 and worse on 186). On SKAB the four fall to 0.46 to 0.73.
7. **It is the normalisation of the targets, not the EMA teacher, that fails under SKAB's regime shift.** `ststjepa` and `harjepa` have an EMA target that is not normalised, and they keep SKAB (0.829 and 0.833; default 0.825). Section 7.8 had shown this only for versions without an EMA target. Of the 19 versions that hide patches, the seven whose targets are not normalised per patch have 0.825 to 0.833 there, and the twelve with normalised targets 0.42 to 0.73.
8. **`ststjepa` and `harjepa` add little on TSB-AD.** `ststjepa` is within 0.01 of the default on every list (behind on one, by 0.005). `harjepa` is behind on three lists, and its training changes the score by 0.004 or less.
9. **Small benchmarks.** No new version is ahead of the default on the synthetic series (`subjepa` 0.946 against 0.941, not significant). On SKAB `ststjepa` is ahead by 0.004 (14 of 16 series, significant after correction). On NAB five versions are numerically ahead (`ststjepa` 0.700, `harjepa` 0.695, `njepa` 0.674, `hepa` 0.668, `gmmjepa` 0.664; default 0.628), none significantly with seven series.
10. **The highest cell did not move.** Over all 156 cells (version, trained or not, score type) the highest mean of every list still belongs to an earlier version: `cfjepa` with `embed` on three lists, `tsjepa` with `embed` and `tjepa` with `combined` on the two others. Pooled over the 870 univariate series, the control without a network (0.508) stays above every cell (the highest is `tsjepa` with `embed`, 0.495).

**What this changes.**

* The family has 26 versions. The default is 10th of 26 by VUS-PR on both pooled sets; it was not changed, as the plan says.
* The best default-score results on multivariate series now come from `straight` and `hepa`. Neither is a general recommendation: the lead of `straight` over `lewm` is one dataset and comes with a collapsed embedding, and `hepa` loses on the largest univariate sources.
* For several of the ten, parts of the recipe are ours (Section 4.10), `variational` most of all. A result here says how this implementation does at this budget, not how the paper's method does.
* One seed, except for `straight` (three). No tuning.

Coverage: 10 versions on 5 lists (1070 series), 85 runs; every run has every series; series with an error: 0; fitting and scoring took 25.9 hours in all; largest GPU memory of a run 0.8 GB.

#### M-Eva (180 series): mean VUS-PR, trained / untrained, for the three score types. The first three rows are from Sections 7.9 and 7.10; `subjepa`, `straight` and `motionjepa` share the untrained control of `lewm`. Minutes: fitting and scoring of the trained run.

| version | `pred` | `embed` | `combined` | minutes |
|---|---|---|---|---|
| lejepa (default) | 0.351 / 0.347 | 0.353 / 0.352 | 0.352 / 0.351 | 46 |
| vicreg | 0.360 / 0.347 | 0.359 / 0.352 | 0.360 / 0.351 | 47 |
| lewm | 0.386 / 0.369 | 0.367 / 0.366 | 0.385 / 0.373 | 23 |
| ststjepa | 0.356 / 0.347 | 0.352 / 0.352 | 0.356 / 0.351 | 39 |
| hepa | 0.414 / 0.396 | 0.377 / 0.378 | 0.407 / 0.401 | 58 |
| subjepa | 0.380 / 0.369 | 0.364 / 0.366 | 0.381 / 0.373 | 26 |
| straight | 0.427 / 0.369 | 0.364 / 0.366 | 0.381 / 0.373 | 24 |
| motionjepa | 0.384 / 0.369 | 0.366 / 0.366 | 0.385 / 0.373 | 31 |
| njepa | 0.272 / 0.135 | 0.295 / 0.287 | 0.293 / 0.286 | 46 |
| gmmjepa | 0.271 / 0.135 | 0.279 / 0.287 | 0.284 / 0.286 | 39 |
| variational | 0.297 / 0.171 | 0.290 / 0.287 | 0.313 / 0.287 | 47 |
| phijepa | 0.299 / 0.120 | 0.284 / 0.287 | 0.303 / 0.282 | 45 |
| harjepa | 0.346 / 0.347 | 0.352 / 0.352 | 0.351 / 0.351 | 39 |
| no network (raw patches) |  | 0.345 |  |  |
| PCA (window 1), re-run | 0.307 |  |  |  |

#### M-Tuning (20 series): mean VUS-PR, trained / untrained, for the three score types. The first three rows are from Sections 7.9 and 7.10; `subjepa`, `straight` and `motionjepa` share the untrained control of `lewm`. Minutes: fitting and scoring of the trained run.

| version | `pred` | `embed` | `combined` | minutes |
|---|---|---|---|---|
| lejepa (default) | 0.363 / 0.353 | 0.373 / 0.375 | 0.368 / 0.368 | 6 |
| vicreg | 0.390 / 0.353 | 0.387 / 0.375 | 0.389 / 0.368 | 6 |
| lewm | 0.441 / 0.391 | 0.386 / 0.388 | 0.414 / 0.396 | 4 |
| ststjepa | 0.370 / 0.353 | 0.376 / 0.375 | 0.374 / 0.368 | 4 |
| hepa | 0.481 / 0.433 | 0.418 / 0.407 | 0.450 / 0.424 | 7 |
| subjepa | 0.426 / 0.391 | 0.385 / 0.388 | 0.403 / 0.396 | 3 |
| straight | 0.444 / 0.391 | 0.389 / 0.388 | 0.404 / 0.396 | 3 |
| motionjepa | 0.434 / 0.391 | 0.386 / 0.388 | 0.410 / 0.396 | 4 |
| njepa | 0.296 / 0.159 | 0.325 / 0.319 | 0.313 / 0.314 | 5 |
| gmmjepa | 0.350 / 0.159 | 0.321 / 0.319 | 0.332 / 0.314 | 5 |
| variational | 0.372 / 0.198 | 0.325 / 0.319 | 0.359 / 0.319 | 5 |
| phijepa | 0.383 / 0.169 | 0.328 / 0.319 | 0.358 / 0.316 | 5 |
| harjepa | 0.349 / 0.353 | 0.376 / 0.375 | 0.368 / 0.368 | 5 |
| no network (raw patches) |  | 0.374 |  |  |
| PCA (window 1), re-run | 0.323 |  |  |  |

#### U-Eva (350 series): mean VUS-PR, trained / untrained, for the three score types. The first three rows are from Sections 7.9 and 7.10; `subjepa`, `straight` and `motionjepa` share the untrained control of `lewm`. Minutes: fitting and scoring of the trained run.

| version | `pred` | `embed` | `combined` | minutes |
|---|---|---|---|---|
| lejepa (default) | 0.378 / 0.346 | 0.461 / 0.467 | 0.455 / 0.458 | 49 |
| vicreg | 0.417 / 0.346 | 0.462 / 0.467 | 0.463 / 0.458 | 51 |
| lewm | 0.394 / 0.309 | 0.462 / 0.472 | 0.482 / 0.473 | 24 |
| ststjepa | 0.386 / 0.346 | 0.467 / 0.467 | 0.465 / 0.458 | 41 |
| hepa | 0.418 / 0.373 | 0.509 / 0.513 | 0.523 / 0.513 | 62 |
| subjepa | 0.397 / 0.309 | 0.466 / 0.472 | 0.482 / 0.473 | 23 |
| straight | 0.398 / 0.309 | 0.468 / 0.472 | 0.484 / 0.473 | 22 |
| motionjepa | 0.388 / 0.309 | 0.462 / 0.472 | 0.480 / 0.473 | 29 |
| njepa | 0.326 / 0.141 | 0.331 / 0.288 | 0.380 / 0.294 | 44 |
| gmmjepa | 0.324 / 0.141 | 0.306 / 0.288 | 0.354 / 0.294 | 40 |
| variational | 0.323 / 0.119 | 0.301 / 0.288 | 0.343 / 0.290 | 46 |
| phijepa | 0.316 / 0.082 | 0.301 / 0.288 | 0.349 / 0.277 | 43 |
| harjepa | 0.348 / 0.346 | 0.466 / 0.467 | 0.458 / 0.458 | 41 |
| no network (raw patches) |  | 0.465 |  |  |
| Sub-PCA, re-run | 0.417 |  |  |  |

#### U-Tuning (48 series): mean VUS-PR, trained / untrained, for the three score types. The first three rows are from Sections 7.9 and 7.10; `subjepa`, `straight` and `motionjepa` share the untrained control of `lewm`. Minutes: fitting and scoring of the trained run.

| version | `pred` | `embed` | `combined` | minutes |
|---|---|---|---|---|
| lejepa (default) | 0.337 / 0.304 | 0.449 / 0.459 | 0.443 / 0.447 | 7 |
| vicreg | 0.410 / 0.304 | 0.449 / 0.459 | 0.449 / 0.447 | 5 |
| lewm | 0.398 / 0.304 | 0.435 / 0.437 | 0.454 / 0.439 | 3 |
| ststjepa | 0.346 / 0.306 | 0.457 / 0.459 | 0.450 / 0.446 | 5 |
| hepa | 0.338 / 0.293 | 0.487 / 0.498 | 0.507 / 0.497 | 7 |
| subjepa | 0.401 / 0.304 | 0.433 / 0.437 | 0.450 / 0.439 | 3 |
| straight | 0.396 / 0.304 | 0.435 / 0.437 | 0.452 / 0.439 | 3 |
| motionjepa | 0.393 / 0.304 | 0.434 / 0.437 | 0.454 / 0.439 | 3 |
| njepa | 0.302 / 0.127 | 0.315 / 0.282 | 0.369 / 0.282 | 5 |
| gmmjepa | 0.318 / 0.127 | 0.302 / 0.282 | 0.383 / 0.282 | 5 |
| variational | 0.317 / 0.122 | 0.295 / 0.282 | 0.372 / 0.286 | 6 |
| phijepa | 0.315 / 0.084 | 0.286 / 0.282 | 0.372 / 0.274 | 5 |
| harjepa | 0.306 / 0.304 | 0.458 / 0.459 | 0.446 / 0.447 | 5 |
| no network (raw patches) |  | 0.458 |  |  |
| Sub-PCA, re-run | 0.326 |  |  |  |

#### U-Rest (472 series): mean VUS-PR, trained / untrained, for the three score types. The first three rows are from Sections 7.9 and 7.10; `subjepa`, `straight` and `motionjepa` share the untrained control of `lewm`. Minutes: fitting and scoring of the trained run.

| version | `pred` | `embed` | `combined` | minutes |
|---|---|---|---|---|
| lejepa (default) | 0.177 / 0.146 | 0.432 / 0.435 | 0.401 / 0.403 | 48 |
| vicreg | 0.242 / 0.146 | 0.428 / 0.435 | 0.397 / 0.403 | 46 |
| lewm | 0.213 / 0.143 | 0.438 / 0.442 | 0.442 / 0.436 | 28 |
| ststjepa | 0.172 / 0.148 | 0.434 / 0.435 | 0.406 / 0.403 | 36 |
| hepa | 0.134 / 0.097 | 0.451 / 0.439 | 0.431 / 0.416 | 57 |
| subjepa | 0.203 / 0.143 | 0.438 / 0.442 | 0.440 / 0.436 | 24 |
| straight | 0.232 / 0.143 | 0.442 / 0.442 | 0.443 / 0.436 | 22 |
| motionjepa | 0.201 / 0.143 | 0.438 / 0.442 | 0.440 / 0.436 | 28 |
| njepa | 0.108 / 0.048 | 0.417 / 0.396 | 0.436 / 0.404 | 41 |
| gmmjepa | 0.133 / 0.048 | 0.406 / 0.396 | 0.436 / 0.404 | 38 |
| variational | 0.186 / 0.047 | 0.406 / 0.396 | 0.422 / 0.397 | 44 |
| phijepa | 0.154 / 0.036 | 0.401 / 0.396 | 0.430 / 0.371 | 44 |
| harjepa | 0.149 / 0.146 | 0.434 / 0.435 | 0.402 / 0.403 | 38 |
| no network (raw patches) |  | 0.545 |  |  |
| Sub-PCA, re-run | 0.146 |  |  |  |

#### Tests A of the plan: each new version, trained, `pred`, against the default version `lejepa` (trained). Cell: mean difference in VUS-PR, series better / worse, Holm-corrected p over all 100 tests (two-sided Wilcoxon signed-rank); a reading is given where p < 0.05. All numbers: `results/tsb_more_tests.csv`.

| version | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest |
|---|---|---|---|---|---|
| ststjepa | +0.005, 106 / 67, p 0.138 | +0.007, 15 / 5, p 0.539 | +0.008, 184 / 157, p 0.475 | +0.009, 25 / 19, p 1.000 | -0.005, 195 / 259, p 0.045 **behind** |
| hepa | +0.064, 121 / 59, p <0.001 **ahead** | +0.118, 14 / 6, p 1.000 | +0.040, 212 / 134, p <0.001 **ahead** | +0.002, 26 / 21, p 1.000 | -0.043, 186 / 285, p <0.001 **behind** |
| subjepa | +0.029, 142 / 38, p <0.001 **ahead** | +0.063, 18 / 2, p 0.053 | +0.019, 205 / 139, p 0.012 **ahead** | +0.065, 30 / 17, p 0.475 | +0.025, 263 / 206, p 0.088 |
| straight | +0.077, 142 / 38, p <0.001 **ahead** | +0.081, 18 / 2, p 0.014 **ahead** | +0.020, 216 / 129, p <0.001 **ahead** | +0.060, 35 / 12, p 0.045 **ahead** | +0.055, 294 / 175, p <0.001 **ahead** |
| motionjepa | +0.033, 140 / 40, p <0.001 **ahead** | +0.071, 15 / 5, p 0.093 | +0.010, 197 / 148, p 0.311 | +0.057, 31 / 17, p 0.581 | +0.024, 264 / 205, p 0.278 |
| njepa | -0.079, 54 / 126, p <0.001 **behind** | -0.067, 5 / 15, p 1.000 | -0.052, 150 / 199, p 0.045 **behind** | -0.035, 21 / 27, p 1.000 | -0.070, 157 / 315, p <0.001 **behind** |
| gmmjepa | -0.080, 65 / 115, p <0.001 **behind** | -0.013, 5 / 15, p 1.000 | -0.054, 182 / 167, p 1.000 | -0.018, 25 / 23, p 1.000 | -0.044, 225 / 245, p 0.279 |
| variational | -0.053, 79 / 101, p 0.298 | +0.009, 11 / 9, p 1.000 | -0.055, 193 / 157, p 1.000 | -0.019, 24 / 24, p 1.000 | +0.009, 284 / 186, p 0.024 **ahead** |
| phijepa | -0.051, 82 / 98, p 0.613 | +0.020, 9 / 11, p 1.000 | -0.062, 190 / 159, p 1.000 | -0.021, 24 / 24, p 1.000 | -0.023, 261 / 210, p 1.000 |
| harjepa | -0.004, 65 / 108, p 0.029 **behind** | -0.014, 10 / 10, p 1.000 | -0.030, 104 / 235, p <0.001 **behind** | -0.030, 14 / 32, p 0.085 | -0.028, 106 / 351, p <0.001 **behind** |

#### Tests B of the plan: each new version, trained, `pred`, against its untrained control. Cell: mean difference in VUS-PR, series better / worse, Holm-corrected p over all 100 tests (two-sided Wilcoxon signed-rank); a reading is given where p < 0.05. All numbers: `results/tsb_more_tests.csv`.

| version | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest |
|---|---|---|---|---|---|
| ststjepa | +0.009, 110 / 62, p <0.001 **training helps** | +0.017, 9 / 10, p 1.000 | +0.040, 246 / 83, p <0.001 **training helps** | +0.040, 34 / 9, p 0.004 **training helps** | +0.024, 330 / 102, p <0.001 **training helps** |
| hepa | +0.019, 90 / 86, p 1.000 | +0.048, 9 / 10, p 1.000 | +0.045, 216 / 126, p <0.001 **training helps** | +0.045, 24 / 23, p 1.000 | +0.037, 291 / 176, p <0.001 **training helps** |
| subjepa | +0.011, 122 / 56, p 0.025 **training helps** | +0.036, 15 / 5, p 1.000 | +0.088, 245 / 99, p <0.001 **training helps** | +0.098, 28 / 20, p 0.155 | +0.059, 277 / 188, p <0.001 **training helps** |
| straight | +0.059, 132 / 47, p <0.001 **training helps** | +0.053, 15 / 5, p 1.000 | +0.089, 254 / 92, p <0.001 **training helps** | +0.092, 35 / 10, p 0.003 **training helps** | +0.089, 357 / 101, p <0.001 **training helps** |
| motionjepa | +0.015, 120 / 58, p 0.016 **training helps** | +0.043, 14 / 6, p 1.000 | +0.079, 238 / 106, p <0.001 **training helps** | +0.090, 28 / 19, p 0.344 | +0.058, 288 / 176, p <0.001 **training helps** |
| njepa | +0.137, 130 / 50, p <0.001 **training helps** | +0.137, 14 / 6, p 0.422 | +0.185, 262 / 88, p <0.001 **training helps** | +0.175, 37 / 11, p <0.001 **training helps** | +0.060, 285 / 187, p <0.001 **training helps** |
| gmmjepa | +0.136, 135 / 45, p <0.001 **training helps** | +0.191, 15 / 5, p 0.085 | +0.183, 290 / 60, p <0.001 **training helps** | +0.191, 38 / 10, p <0.001 **training helps** | +0.085, 364 / 108, p <0.001 **training helps** |
| variational | +0.127, 133 / 47, p <0.001 **training helps** | +0.173, 16 / 4, p 0.034 **training helps** | +0.204, 301 / 49, p <0.001 **training helps** | +0.195, 39 / 9, p <0.001 **training helps** | +0.139, 405 / 67, p <0.001 **training helps** |
| phijepa | +0.180, 155 / 25, p <0.001 **training helps** | +0.214, 18 / 2, p 0.029 **training helps** | +0.234, 311 / 39, p <0.001 **training helps** | +0.232, 41 / 7, p <0.001 **training helps** | +0.118, 394 / 78, p <0.001 **training helps** |
| harjepa | -0.000, 88 / 86, p 1.000 | -0.004, 11 / 9, p 1.000 | +0.003, 224 / 105, p <0.001 **training helps** | +0.002, 31 / 14, p 0.095 | +0.002, 306 / 130, p <0.001 **training helps** |

#### Tally of the 100 tests

| tests | ahead | behind | not separated | training helps |
|---|---|---|---|---|
| A: against the default | 11 | 9 | 30 | 0 |
| B: against the untrained control | 0 | 0 | 14 | 36 |

#### All twenty-six versions: the three highest means of trained `pred`, the place of each new version among the twenty-six, and the highest of the 156 cells (version, trained or not, score type). The cell is picked after the results.

| list | versions | highest `pred`, trained | places of the ten | highest cell |
|---|---|---|---|---|
| M-Eva | 26 | straight 0.427, hepa 0.414, lewm 0.386 | ststjepa 7, hepa 2, subjepa 5, straight 1, motionjepa 4, njepa 24, gmmjepa 25, variational 18, phijepa 17, harjepa 12 | 0.436 (cfjepa, untrained, embed) |
| M-Tuning | 26 | hepa 0.481, straight 0.444, lewm 0.441 | ststjepa 13, hepa 1, subjepa 5, straight 2, motionjepa 4, njepa 26, gmmjepa 19, variational 11, phijepa 7, harjepa 20 | 0.528 (cfjepa, trained, embed) |
| U-Eva | 26 | hepa 0.418, vicreg 0.417, straight 0.398 | ststjepa 8, hepa 1, subjepa 4, straight 3, motionjepa 7, njepa 18, gmmjepa 19, variational 20, phijepa 22, harjepa 15 | 0.530 (tsjepa, trained, embed) |
| U-Tuning | 26 | vicreg 0.410, subjepa 0.401, lewm 0.398 | ststjepa 7, hepa 10, subjepa 2, straight 4, motionjepa 5, njepa 24, gmmjepa 16, variational 18, phijepa 19, harjepa 21 | 0.508 (cfjepa, trained, embed) |
| U-Rest | 26 | lenepa 0.342, vicreg 0.242, straight 0.232 | ststjepa 12, hepa 23, subjepa 6, straight 3, motionjepa 7, njepa 26, gmmjepa 24, variational 8, phijepa 16, harjepa 17 | 0.511 (tjepa, trained, combined) |

#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all 200 multivariate series (the lists pooled); `lewm`, `subjepa`, `motionjepa` and `straight` share one network

| dataset | series | lejepa | lewm | subjepa | motionjepa | straight | hepa | straight better / worse than lejepa | hepa better / worse than lejepa |
|---|---|---|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.270 | 0.240 | 0.260 | 0.244 | 0.347 | 30 / 1 | 31 / 0 |
| Exathlon | 27 | 0.898 | 0.901 | 0.903 | 0.902 | 0.899 | 0.903 | 23 / 4 | 27 / 0 |
| SMAP | 27 | 0.286 | 0.376 | 0.370 | 0.373 | 0.373 | 0.517 | 23 / 4 | 20 / 7 |
| GHL | 25 | 0.015 | 0.014 | 0.014 | 0.024 | 0.348 | 0.045 | 24 / 1 | 12 / 13 |
| SMD | 22 | 0.434 | 0.436 | 0.428 | 0.435 | 0.450 | 0.398 | 13 / 9 | 8 / 14 |
| MSL | 16 | 0.399 | 0.438 | 0.441 | 0.439 | 0.439 | 0.444 | 13 / 3 | 11 / 5 |
| MITDB | 13 | 0.074 | 0.121 | 0.108 | 0.111 | 0.113 | 0.169 | 11 / 2 | 13 / 0 |
| TAO | 13 | 0.841 | 0.870 | 0.871 | 0.872 | 0.858 | 0.771 | 12 / 1 | 0 / 13 |
| OPPORTUNITY | 8 | 0.128 | 0.134 | 0.132 | 0.127 | 0.132 | 0.130 | 3 / 5 | 3 / 5 |
| CATSv2 | 6 | 0.161 | 0.171 | 0.158 | 0.141 | 0.136 | 0.139 | 1 / 5 | 2 / 4 |
| LTDB | 5 | 0.295 | 0.409 | 0.405 | 0.399 | 0.360 | 0.478 | 3 / 2 | 4 / 1 |
| SWaT | 2 | 0.357 | 0.338 | 0.358 | 0.348 | 0.403 | 0.370 | 2 / 0 | 1 / 1 |
| CreditCard | 1 | 0.123 | 0.092 | 0.093 | 0.093 | 0.095 | 0.098 | 0 / 1 | 0 / 1 |
| PSM | 1 | 0.197 | 0.207 | 0.330 | 0.265 | 0.274 | 0.200 | 1 / 0 | 1 / 0 |
| Genesis | 1 | 0.030 | 0.211 | 0.027 | 0.036 | 0.020 | 0.014 | 0 / 1 | 0 / 1 |
| GECCO | 1 | 0.039 | 0.035 | 0.039 | 0.037 | 0.329 | 0.048 | 1 / 0 | 1 / 0 |
| Daphnet | 1 | 0.438 | 0.334 | 0.351 | 0.297 | 0.415 | 0.508 | 0 / 1 | 1 / 0 |

#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all 870 univariate series (the lists pooled); `lewm`, `subjepa`, `motionjepa` and `straight` share one network

| dataset | series | lejepa | lewm | subjepa | motionjepa | straight | hepa | straight better / worse than lejepa | hepa better / worse than lejepa |
|---|---|---|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.208 | 0.193 | 0.201 | 0.240 | 0.142 | 139 / 117 | 79 / 179 |
| UCR | 228 | 0.036 | 0.089 | 0.073 | 0.070 | 0.076 | 0.065 | 162 / 66 | 133 / 95 |
| WSD | 111 | 0.265 | 0.383 | 0.416 | 0.378 | 0.412 | 0.184 | 77 / 31 | 33 / 76 |
| SMD | 38 | 0.506 | 0.689 | 0.662 | 0.688 | 0.681 | 0.679 | 33 / 5 | 32 / 6 |
| Exathlon | 32 | 0.923 | 0.787 | 0.844 | 0.796 | 0.878 | 0.948 | 16 / 16 | 26 / 6 |
| OPPORTUNITY | 29 | 0.804 | 0.568 | 0.556 | 0.546 | 0.571 | 0.806 | 7 / 22 | 22 / 7 |
| NAB | 28 | 0.276 | 0.289 | 0.289 | 0.286 | 0.307 | 0.325 | 23 / 5 | 23 / 5 |
| Stock | 20 | 0.719 | 0.694 | 0.693 | 0.696 | 0.690 | 0.668 | 0 / 20 | 0 / 20 |
| SVDB | 20 | 0.128 | 0.299 | 0.256 | 0.288 | 0.233 | 0.410 | 19 / 1 | 20 / 0 |
| SMAP | 19 | 0.448 | 0.488 | 0.495 | 0.480 | 0.485 | 0.560 | 12 / 6 | 10 / 8 |
| IOPS | 17 | 0.375 | 0.328 | 0.379 | 0.312 | 0.371 | 0.257 | 8 / 8 | 0 / 16 |
| TODS | 15 | 0.487 | 0.488 | 0.486 | 0.481 | 0.500 | 0.492 | 10 / 5 | 10 / 5 |
| NEK | 9 | 0.947 | 0.932 | 0.932 | 0.932 | 0.938 | 0.885 | 6 / 3 | 3 / 6 |
| MSL | 9 | 0.388 | 0.410 | 0.400 | 0.406 | 0.415 | 0.360 | 5 / 3 | 3 / 5 |
| MGAB | 9 | 0.008 | 0.182 | 0.164 | 0.174 | 0.072 | 0.035 | 9 / 0 | 9 / 0 |
| LTDB | 9 | 0.316 | 0.413 | 0.412 | 0.420 | 0.377 | 0.443 | 6 / 3 | 8 / 1 |
| MITDB | 8 | 0.101 | 0.168 | 0.168 | 0.169 | 0.155 | 0.196 | 7 / 1 | 8 / 0 |
| SED | 3 | 0.048 | 0.067 | 0.056 | 0.064 | 0.118 | 0.048 | 3 / 0 | 2 / 1 |
| TAO | 3 | 0.911 | 0.889 | 0.888 | 0.889 | 0.886 | 0.876 | 0 / 3 | 0 / 3 |
| CATSv2 | 1 | 0.259 | 0.339 | 0.339 | 0.329 | 0.389 | 0.392 | 1 / 0 | 1 / 0 |
| SWaT | 1 | 0.428 | 0.413 | 0.521 | 0.392 | 0.430 | 0.367 | 1 / 0 | 0 / 1 |
| Daphnet | 1 | 0.462 | 0.424 | 0.447 | 0.423 | 0.450 | 0.488 | 0 / 1 | 1 / 0 |
| Power | 1 | 0.074 | 0.077 | 0.082 | 0.078 | 0.088 | 0.125 | 1 / 0 | 1 / 0 |

#### Not in the plan: `straight` with two more seeds (trained, `pred`, mean VUS-PR; difference to the default version with seed 42, series better / worse, uncorrected p)

| list | lejepa, seed 42 | straight, seed 42 | straight, seed 0 | seed 0 against lejepa | straight, seed 1 | seed 1 against lejepa |
|---|---|---|---|---|---|---|
| M-Eva | 0.351 | 0.427 | 0.422 | +0.071, 135 / 45, p <0.001 | 0.423 | +0.072, 133 / 47, p <0.001 |
| M-Tuning | 0.363 | 0.444 | 0.439 | +0.076, 16 / 4, p 0.003 | 0.443 | +0.080, 16 / 4, p 0.002 |
| U-Eva | 0.378 | 0.398 | 0.422 | +0.044, 225 / 120, p <0.001 | 0.417 | +0.039, 240 / 105, p <0.001 |
| U-Tuning | 0.337 | 0.396 | 0.397 | +0.061, 31 / 16, p 0.006 | 0.382 | +0.045, 33 / 13, p 0.006 |
| U-Rest | 0.177 | 0.232 | 0.253 | +0.076, 349 / 116, p <0.001 | 0.211 | +0.033, 313 / 154, p <0.001 |

#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch control

| version | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| vicreg | 0.935 / 0.798 | 0.928 / 0.932 | 0.933 / 0.877 | 0.829 / 0.831 | 0.830 / 0.828 | 0.829 / 0.829 | 0.576 / 0.671 | 0.587 / 0.619 | 0.590 / 0.658 |
| lewm | 0.933 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.726 / 0.810 | 0.879 / 0.873 | 0.846 / 0.868 | 0.622 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| ststjepa | 0.907 / 0.795 | 0.921 / 0.932 | 0.916 / 0.874 | 0.829 / 0.831 | 0.822 / 0.828 | 0.825 / 0.829 | 0.700 / 0.683 | 0.633 / 0.619 | 0.661 / 0.660 |
| hepa | 0.838 / 0.658 | 0.940 / 0.940 | 0.922 / 0.863 | 0.780 / 0.874 | 0.864 / 0.876 | 0.858 / 0.871 | 0.668 / 0.689 | 0.640 / 0.658 | 0.671 / 0.709 |
| subjepa | 0.946 / 0.799 | 0.942 / 0.943 | 0.951 / 0.888 | 0.762 / 0.810 | 0.852 / 0.873 | 0.835 / 0.868 | 0.640 / 0.661 | 0.643 / 0.642 | 0.658 / 0.662 |
| straight | 0.894 / 0.799 | 0.938 / 0.943 | 0.936 / 0.888 | 0.632 / 0.810 | 0.756 / 0.873 | 0.701 / 0.868 | 0.622 / 0.661 | 0.646 / 0.642 | 0.665 / 0.662 |
| motionjepa | 0.936 / 0.799 | 0.940 / 0.943 | 0.949 / 0.888 | 0.795 / 0.810 | 0.881 / 0.873 | 0.853 / 0.868 | 0.627 / 0.661 | 0.642 / 0.642 | 0.656 / 0.662 |
| njepa | 0.879 / 0.519 | 0.932 / 0.891 | 0.951 / 0.879 | 0.464 / 0.422 | 0.738 / 0.749 | 0.609 / 0.710 | 0.674 / 0.521 | 0.628 / 0.552 | 0.667 / 0.536 |
| gmmjepa | 0.896 / 0.519 | 0.900 / 0.891 | 0.905 / 0.879 | 0.673 / 0.422 | 0.771 / 0.749 | 0.798 / 0.710 | 0.664 / 0.521 | 0.582 / 0.552 | 0.630 / 0.536 |
| variational | 0.885 / 0.483 | 0.895 / 0.891 | 0.895 / 0.885 | 0.728 / 0.449 | 0.718 / 0.749 | 0.740 / 0.698 | 0.616 / 0.513 | 0.581 / 0.552 | 0.606 / 0.541 |
| phijepa | 0.885 / 0.527 | 0.904 / 0.891 | 0.899 / 0.877 | 0.603 / 0.570 | 0.560 / 0.749 | 0.589 / 0.750 | 0.589 / 0.473 | 0.592 / 0.552 | 0.604 / 0.531 |
| harjepa | 0.814 / 0.798 | 0.931 / 0.932 | 0.882 / 0.877 | 0.833 / 0.831 | 0.830 / 0.828 | 0.830 / 0.829 | 0.695 / 0.671 | 0.621 / 0.619 | 0.660 / 0.658 |

#### Small benchmarks: the 60 tests of the plan on `block[pred]` (two-sided Wilcoxon signed-rank over series, Holm over all of them)

|  | A | B | group | series | ROC-AUC A / B | A − B | A / B better | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | ststjepa, trained | its untrained control | synthetic | 15 | 0.907 / 0.795 | +0.112 | 15 / 0 | <0.001 | 0.003 |
| 2 | ststjepa, trained | its untrained control | SKAB | 16 | 0.829 / 0.831 | -0.002 | 0 / 16 | <0.001 | 0.002 |
| 3 | ststjepa, trained | its untrained control | NAB | 7 | 0.700 / 0.683 | +0.016 | 5 / 2 | 0.375 | 1.000 |
| 4 | hepa, trained | its untrained control | synthetic | 15 | 0.838 / 0.658 | +0.180 | 11 / 4 | 0.007 | 0.255 |
| 5 | hepa, trained | its untrained control | SKAB | 16 | 0.780 / 0.874 | -0.095 | 0 / 16 | <0.001 | 0.002 |
| 6 | hepa, trained | its untrained control | NAB | 7 | 0.668 / 0.689 | -0.021 | 2 / 5 | 0.469 | 1.000 |
| 7 | subjepa, trained | its untrained control | synthetic | 15 | 0.946 / 0.799 | +0.147 | 15 / 0 | <0.001 | 0.003 |
| 8 | subjepa, trained | its untrained control | SKAB | 16 | 0.762 / 0.810 | -0.048 | 5 / 11 | 0.011 | 0.396 |
| 9 | subjepa, trained | its untrained control | NAB | 7 | 0.640 / 0.661 | -0.021 | 3 / 4 | 0.812 | 1.000 |
| 10 | straight, trained | its untrained control | synthetic | 15 | 0.894 / 0.799 | +0.095 | 12 / 3 | 0.007 | 0.255 |
| 11 | straight, trained | its untrained control | SKAB | 16 | 0.632 / 0.810 | -0.178 | 4 / 12 | 0.011 | 0.396 |
| 12 | straight, trained | its untrained control | NAB | 7 | 0.622 / 0.661 | -0.039 | 3 / 4 | 0.578 | 1.000 |
| 13 | motionjepa, trained | its untrained control | synthetic | 15 | 0.936 / 0.799 | +0.137 | 15 / 0 | <0.001 | 0.003 |
| 14 | motionjepa, trained | its untrained control | SKAB | 16 | 0.795 / 0.810 | -0.014 | 7 / 9 | 0.562 | 1.000 |
| 15 | motionjepa, trained | its untrained control | NAB | 7 | 0.627 / 0.661 | -0.033 | 3 / 4 | 0.578 | 1.000 |
| 16 | njepa, trained | its untrained control | synthetic | 15 | 0.879 / 0.519 | +0.360 | 15 / 0 | <0.001 | 0.003 |
| 17 | njepa, trained | its untrained control | SKAB | 16 | 0.464 / 0.422 | +0.041 | 9 / 7 | 0.528 | 1.000 |
| 18 | njepa, trained | its untrained control | NAB | 7 | 0.674 / 0.521 | +0.153 | 7 / 0 | 0.016 | 0.531 |
| 19 | gmmjepa, trained | its untrained control | synthetic | 15 | 0.896 / 0.519 | +0.378 | 15 / 0 | <0.001 | 0.003 |
| 20 | gmmjepa, trained | its untrained control | SKAB | 16 | 0.673 / 0.422 | +0.251 | 16 / 0 | <0.001 | 0.002 |
| 21 | gmmjepa, trained | its untrained control | NAB | 7 | 0.664 / 0.521 | +0.143 | 6 / 1 | 0.078 | 1.000 |
| 22 | variational, trained | its untrained control | synthetic | 15 | 0.885 / 0.483 | +0.402 | 15 / 0 | <0.001 | 0.003 |
| 23 | variational, trained | its untrained control | SKAB | 16 | 0.728 / 0.449 | +0.279 | 14 / 2 | <0.001 | 0.018 |
| 24 | variational, trained | its untrained control | NAB | 7 | 0.616 / 0.513 | +0.103 | 6 / 1 | 0.156 | 1.000 |
| 25 | phijepa, trained | its untrained control | synthetic | 15 | 0.885 / 0.527 | +0.358 | 15 / 0 | <0.001 | 0.003 |
| 26 | phijepa, trained | its untrained control | SKAB | 16 | 0.603 / 0.570 | +0.033 | 9 / 7 | 0.231 | 1.000 |
| 27 | phijepa, trained | its untrained control | NAB | 7 | 0.589 / 0.473 | +0.116 | 6 / 1 | 0.156 | 1.000 |
| 28 | harjepa, trained | its untrained control | synthetic | 15 | 0.814 / 0.798 | +0.016 | 14 / 1 | <0.001 | 0.035 |
| 29 | harjepa, trained | its untrained control | SKAB | 16 | 0.833 / 0.831 | +0.002 | 8 / 8 | 0.562 | 1.000 |
| 30 | harjepa, trained | its untrained control | NAB | 7 | 0.695 / 0.671 | +0.024 | 5 / 2 | 0.109 | 1.000 |
| 31 | ststjepa, trained | lejepa, trained | synthetic | 15 | 0.907 / 0.941 | -0.034 | 6 / 9 | 0.035 | 1.000 |
| 32 | ststjepa, trained | lejepa, trained | SKAB | 16 | 0.829 / 0.825 | +0.004 | 14 / 2 | <0.001 | 0.013 |
| 33 | ststjepa, trained | lejepa, trained | NAB | 7 | 0.700 / 0.628 | +0.071 | 5 / 2 | 0.156 | 1.000 |
| 34 | hepa, trained | lejepa, trained | synthetic | 15 | 0.838 / 0.941 | -0.104 | 1 / 14 | <0.001 | 0.006 |
| 35 | hepa, trained | lejepa, trained | SKAB | 16 | 0.780 / 0.825 | -0.045 | 5 / 11 | 0.039 | 1.000 |
| 36 | hepa, trained | lejepa, trained | NAB | 7 | 0.668 / 0.628 | +0.040 | 4 / 3 | 0.578 | 1.000 |
| 37 | subjepa, trained | lejepa, trained | synthetic | 15 | 0.946 / 0.941 | +0.004 | 11 / 4 | 0.169 | 1.000 |
| 38 | subjepa, trained | lejepa, trained | SKAB | 16 | 0.762 / 0.825 | -0.063 | 2 / 14 | <0.001 | 0.007 |
| 39 | subjepa, trained | lejepa, trained | NAB | 7 | 0.640 / 0.628 | +0.011 | 4 / 3 | 0.812 | 1.000 |
| 40 | straight, trained | lejepa, trained | synthetic | 15 | 0.894 / 0.941 | -0.047 | 1 / 14 | 0.003 | 0.131 |
| 41 | straight, trained | lejepa, trained | SKAB | 16 | 0.632 / 0.825 | -0.193 | 3 / 13 | <0.001 | 0.024 |
| 42 | straight, trained | lejepa, trained | NAB | 7 | 0.622 / 0.628 | -0.006 | 3 / 4 | 0.812 | 1.000 |
| 43 | motionjepa, trained | lejepa, trained | synthetic | 15 | 0.936 / 0.941 | -0.005 | 7 / 8 | 0.639 | 1.000 |
| 44 | motionjepa, trained | lejepa, trained | SKAB | 16 | 0.795 / 0.825 | -0.029 | 7 / 9 | 0.065 | 1.000 |
| 45 | motionjepa, trained | lejepa, trained | NAB | 7 | 0.627 / 0.628 | -0.001 | 4 / 3 | 0.938 | 1.000 |
| 46 | njepa, trained | lejepa, trained | synthetic | 15 | 0.879 / 0.941 | -0.063 | 5 / 10 | 0.095 | 1.000 |
| 47 | njepa, trained | lejepa, trained | SKAB | 16 | 0.464 / 0.825 | -0.361 | 0 / 16 | <0.001 | 0.002 |
| 48 | njepa, trained | lejepa, trained | NAB | 7 | 0.674 / 0.628 | +0.046 | 3 / 4 | 0.688 | 1.000 |
| 49 | gmmjepa, trained | lejepa, trained | synthetic | 15 | 0.896 / 0.941 | -0.045 | 4 / 11 | 0.026 | 0.844 |
| 50 | gmmjepa, trained | lejepa, trained | SKAB | 16 | 0.673 / 0.825 | -0.152 | 0 / 16 | <0.001 | 0.002 |
| 51 | gmmjepa, trained | lejepa, trained | NAB | 7 | 0.664 / 0.628 | +0.036 | 4 / 3 | 0.297 | 1.000 |
| 52 | variational, trained | lejepa, trained | synthetic | 15 | 0.885 / 0.941 | -0.057 | 3 / 12 | 0.048 | 1.000 |
| 53 | variational, trained | lejepa, trained | SKAB | 16 | 0.728 / 0.825 | -0.097 | 7 / 9 | 0.159 | 1.000 |
| 54 | variational, trained | lejepa, trained | NAB | 7 | 0.616 / 0.628 | -0.012 | 3 / 4 | 0.578 | 1.000 |
| 55 | phijepa, trained | lejepa, trained | synthetic | 15 | 0.885 / 0.941 | -0.057 | 4 / 11 | 0.055 | 1.000 |
| 56 | phijepa, trained | lejepa, trained | SKAB | 16 | 0.603 / 0.825 | -0.222 | 0 / 16 | <0.001 | 0.002 |
| 57 | phijepa, trained | lejepa, trained | NAB | 7 | 0.589 / 0.628 | -0.039 | 3 / 4 | 0.688 | 1.000 |
| 58 | harjepa, trained | lejepa, trained | synthetic | 15 | 0.814 / 0.941 | -0.127 | 0 / 15 | <0.001 | 0.003 |
| 59 | harjepa, trained | lejepa, trained | SKAB | 16 | 0.833 / 0.825 | +0.008 | 14 / 2 | 0.002 | 0.067 |
| 60 | harjepa, trained | lejepa, trained | NAB | 7 | 0.695 / 0.628 | +0.066 | 3 / 4 | 0.578 | 1.000 |

<!-- TSBM:END -->

<!-- LB:BEGIN -->

### 7.12 All nine TSB-AD measures, and a leaderboard

*Added 2026-11-25; updated 2026-11-28 with `scjepa` of Section 7.13, so that the tables and numbers were for 27 versions; updated 2026-12-10 with the seven versions of Section 7.18 and the three of Section 7.19; updated 2026-12-15 with the four of Section 7.21; updated 2026-12-19 with the two of Sections 7.23 and 7.24; updated 2026-12-25 with the four of Section 7.25; updated 2026-12-31 with the four of Section 7.28, so that the tables and the numbers of the findings below are for all 51 versions.* Sections 7.9 to 7.11 use one measure, VUS-PR, because TSB-AD ranks by it. TSB-AD's evaluation code computes eight more for a score vector. This section adds them for every run of the three sections, to see which conclusions depend on the measure.

**What was computed.** `jepa_od/metrics.py` (new in version 0.5.0) has the nine measures: VUS-PR, VUS-ROC, AUC-PR, AUC-ROC, and the best F over 100 thresholds in five forms: point-wise (Standard-F1), after point adjustment (PA-F1), event recall with point precision (Event-based-F1), range-based (R-based-F1) and affiliation (Affiliation-F). The definitions follow `TSB_AD.evaluation` (commit 303dffb), including its edge cases, which the module's docstrings name. They are computed with numpy where TSB-AD loops in Python.

* **Check against TSB-AD's code** (`benchmarks/check_metrics_tsb.py`): on 1000 random cases built to hit the edge cases, and on 120 saved score vectors of up to 40,000 timestamps, the largest difference is below 3e-15 for every measure. TSB-AD's code took 923 s and 310 s for the two sets, the module 33 s and 5.6 s. The window estimate (`acf_window`) equals TSB-AD's `find_length_rank` on 300 of 300 data files. Forty of the random cases, with TSB-AD's values, are a unit test (`tests/fixtures/tsb_metrics.npz`). Longer series were not compared.
* **Check against the stored values:** the four measures stored for Sections 7.9 and 7.10 (113,900 score vectors) were recomputed with the module: VUS-PR and VUS-ROC agree to 3e-15, AUC-PR and AUC-ROC exactly.
* **Scope:** 289 runs of a list (version, trained or not, seed; the runs of Section 7.13 included), 184,520 score vectors, on all 200 multivariate and all 870 univariate series of TSB-AD: about a quarter of an hour on 72 processes. Per-series values: `results/tsb/metrics/`; means: `results/leaderboard/tsb_nine_measures.csv`; tables for all three score types: `LEADERBOARD.md`. Since Section 7.14 the leaderboard and the CSV also hold the PyOD detectors of that section (70 further runs of a list, 14,928 score vectors). The 95 runs of a list of Sections 7.18 and 7.19 got the same nine measures when they were made, and since 2026-12-10 the tables of the leaderboard have their rows. The runs of Sections 7.21, 7.23 to 7.25 and 7.28 got them in the same way. Since 2026-12-20 `LEADERBOARD.md` has a further section, "Three seeds": the mean VUS-PR of the default score of every version with the seeds 42, 0 and 1, trained and with zero epochs, from the runs of Sections 7.20, 7.22 to 7.25 and 7.28 (means: `results/leaderboard/tsb_three_seeds.csv`). It has no new runs and no tests.

**How to read the F measures.** They are the best value over thresholds chosen with the labels, as TSB-AD reports them: what a detector could reach, not what it reaches with its own threshold. PA-F1 counts an anomaly as found in full after one flagged timestamp. TSB-AD publishes per-series numbers of its detectors for VUS-PR only, so the eight other columns have no published detectors next to them; the two re-run reference detectors of Section 7.10 are the only outside rows.

**Findings.** All for the two pooled sets (200 and 870 series); no tests.

1. **Four measures rank the versions like VUS-PR, four do not.** Over the 51 trained versions with the default score, the rank correlation with VUS-PR is 0.88 to 0.99 for AUC-PR and Standard-F1 and 0.69 to 0.86 for the event-based and range-based F1. For VUS-ROC and AUC-ROC it is 0.46 to 0.72. For Affiliation-F it is 0.45 (multivariate) and 0.86 (univariate), with all versions but `scjepa` within 0.05 (multivariate) and 0.10 (univariate) of each other. For PA-F1 it is 0.80 on the univariate set and **−0.28 on the multivariate set**. (For the 27 versions of November the figures were 0.95 to 1.00, 0.86 to 0.89, 0.26 to 0.55, 0.39 and 0.80, 0.70 and −0.43.)
2. **PA-F1 turns the multivariate table around.** TSB-AD's PCA, re-run, has the highest PA-F1 of all rows (0.791) and is 37th of 53 rows by VUS-PR. `scjepa` is last by VUS-PR (0.128) and has the fifth-highest PA-F1 of the 51 versions (0.711). Fifteen of the seventeen versions that hide patches and normalise their targets (`ijepa`, `tjepa`, `tsjepa`, `salt` and others) have a PA-F1 of 0.65 to 0.69, above the default's 0.616, while their VUS-PR is 0.02 to 0.09 below it; `glimpse` has 0.714 at the default's VUS-PR, and `madjepa` 0.615 and a VUS-PR 0.013 above the default. The highest PA-F1 of the versions is that of `adajepa` (0.738), ahead of `straight` (0.728), whose fitted weights it has; these two are fourth and first by VUS-PR. Of the four versions of Section 7.25 `apjepa` has the highest (0.671, at a VUS-PR 0.019 above the default), and of the four of Section 7.28 `ananke` (0.641, at a VUS-PR 0.036 below it).
3. **The comparisons Sections 7.9 to 7.11 rest on do not depend on the measure.** `vicreg`, `lewm`, `subjepa`, `straight` and `intact-4od-jepa` are above the default on all nine measures on both sets; `adajepa` is above it on all nine on the univariate set and on eight on the multivariate set, where its R-based-F1 is lower (0.305 against 0.341). Of the four versions of Section 7.25, `migreg` is above the default on all nine on both sets, as `lewm` is; `rewm` on all nine on the multivariate set and on eight on the univariate set; `apjepa` on all nine on the univariate set and on six on the multivariate set; `phasejepa` on four on the multivariate set and on none on the univariate set. Of the four of Section 7.28, `atlas` is above the default on all nine on both sets, as `lewm` is; `ananke` on eight on the univariate set and on three on the multivariate set; `l2wm` on five on the multivariate set and on four on the univariate set; `pireg` on three on the multivariate set and on none on the univariate set. Training the default version helps on all nine on both sets (by 0.004 to 0.013 on the multivariate, 0.017 to 0.064 on the univariate set). On the univariate set the default version's `embed` score is above its `pred` score on all nine (by 0.05 to 0.18).
4. **"The EMA versions are worse" is a statement about precision-recall measures.** `ijepa` is below the default on VUS-PR (−0.057, −0.045), AUC-PR, Standard-F1 and the event-based and range-based F1, and level or above on VUS-ROC, AUC-ROC, PA-F1 and Affiliation-F on both sets.
5. **`hepa` depends on the measure too.** On the multivariate set it is above the default on seven measures (VUS-PR +0.069), level on Event-based-F1 and below on PA-F1 (−0.014); on the univariate set it is below or level on eight.
6. **Univariate series: the control without a network leads on two of nine measures, VUS-PR among them.** With the `embed` score, raw patches are first of 53 rows on VUS-PR (0.508) and Standard-F1; `glimpse` is first on AUC-PR, AUC-ROC and R-based-F1, `strokejepa` on VUS-ROC, `lenepa` on Event-based-F1, `dpc` on Affiliation-F (0.909; it was the control's among the 27 versions of November) and `scjepa` on PA-F1 (0.713; raw patches 0.703). Against the default version's `embed` score the control is ahead in the mean on eight measures, but the default is the better one on 44 to 54 % of the series on which the two differ: the mean difference comes from a part of the series (YAHOO, Section 7.10).
7. **The first row changes with the measure less than the order below it.** With the default score on the multivariate set, `straight` is first on six measures (Section 7.11 shows that one source dataset carries its lead), `hepa` on R-based-F1 and `tsjepa` on Affiliation-F. On the univariate set `apjepa` is first on three (VUS-PR 0.373, AUC-PR and Standard-F1; Section 7.25 finds that its lead comes from two source datasets and is mostly there without training), `adajepa` on two (VUS-ROC and AUC-ROC; Section 7.24 finds that its gain over `straight`, whose fitted weights it has, comes from one source dataset), and `dpc` (PA-F1), `sadl` (Event-based-F1), `vicreg` (R-based-F1) and `lenepa` (Affiliation-F) on one each. None of the four versions of Section 7.28 is first on a measure with the default score; `ananke` is third by VUS-PR on the univariate set (0.353). Among the 43 versions before the four of Section 7.25, `adajepa` was first on five (VUS-PR 0.357). Among the 41 versions before it, `vicreg` was first on three, `lenepa` on two (VUS-PR 0.348 and Affiliation-F) and `strokejepa` on two. The default version is 26th of 51 by VUS-PR on the multivariate set and 29th on the univariate set (24th and 26th of the 47 before the four of Section 7.28; 20th and 23rd of the 43 before those; 18th and 21st of the 41 before those; 10th of 27 on both among the versions of November).

**Limits.** One seed for the nine measures; three seeds exist for VUS-PR of the default score only. The F measures use the labels for the threshold. The versions are not tuned, and for those of Sections 7.11, 7.18, 7.19, 7.21, 7.23 to 7.25 and 7.28 some constants are ours. Places among published detectors exist for VUS-PR on the evaluation lists only (`LEADERBOARD.md`); there the caveats of Section 7.9 apply: the multivariate lead is in the mean, not per series, and the published numbers are as published.

#### TSB-AD-M, all 200 series, the default score `pred` (latent prediction error): mean of the nine measures, trained versions unless a row says otherwise, sorted by VUS-PR; the highest value of a column is bold

| version | place | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|---|
| `straight` | 1 | **0.429** | **0.798** | **0.395** | **0.767** | **0.459** | 0.728 | **0.629** | 0.377 | 0.854 |
| `hepa` | 2 | 0.421 | 0.771 | 0.392 | 0.750 | 0.436 | 0.603 | 0.520 | **0.411** | 0.832 |
| `lindjepa` | 3 | 0.401 | 0.777 | 0.360 | 0.742 | 0.417 | 0.672 | 0.566 | 0.328 | 0.840 |
| `adajepa` | 4 | 0.394 | 0.788 | 0.353 | 0.760 | 0.396 | 0.738 | 0.566 | 0.305 | 0.842 |
| `intact-4od-jepa` | 5 | 0.393 | 0.755 | 0.360 | 0.725 | 0.409 | 0.634 | 0.557 | 0.354 | 0.837 |
| `atlas` | 6 | 0.393 | 0.767 | 0.363 | 0.739 | 0.416 | 0.632 | 0.552 | 0.362 | 0.837 |
| `sadl` | 7 | 0.393 | 0.760 | 0.361 | 0.728 | 0.412 | 0.614 | 0.551 | 0.340 | 0.831 |
| `lewm` | 8 | 0.392 | 0.761 | 0.362 | 0.734 | 0.414 | 0.632 | 0.554 | 0.359 | 0.838 |
| `migreg` | 9 | 0.392 | 0.761 | 0.362 | 0.734 | 0.415 | 0.630 | 0.555 | 0.359 | 0.837 |
| `midjepa` | 10 | 0.391 | 0.772 | 0.348 | 0.745 | 0.399 | 0.678 | 0.544 | 0.309 | 0.829 |
| `tdcare` | 11 | 0.390 | 0.773 | 0.359 | 0.744 | 0.411 | 0.677 | 0.559 | 0.355 | 0.835 |
| `motionjepa` | 12 | 0.389 | 0.762 | 0.358 | 0.733 | 0.411 | 0.637 | 0.554 | 0.356 | 0.837 |
| `l2wm` | 13 | 0.388 | 0.784 | 0.340 | 0.758 | 0.417 | 0.586 | 0.473 | 0.331 | 0.809 |
| `logcosh` | 14 | 0.388 | 0.762 | 0.356 | 0.733 | 0.411 | 0.634 | 0.546 | 0.351 | 0.837 |
| `rewm` | 15 | 0.385 | 0.755 | 0.355 | 0.727 | 0.409 | 0.627 | 0.552 | 0.356 | 0.836 |
| `svreg` | 16 | 0.385 | 0.756 | 0.339 | 0.717 | 0.393 | 0.642 | 0.544 | 0.293 | 0.832 |
| `subjepa` | 17 | 0.385 | 0.758 | 0.357 | 0.729 | 0.411 | 0.634 | 0.552 | 0.356 | 0.836 |
| `phasejepa` | 18 | 0.382 | 0.727 | 0.346 | 0.695 | 0.398 | 0.638 | 0.518 | 0.328 | 0.819 |
| `apjepa` | 19 | 0.371 | 0.741 | 0.339 | 0.710 | 0.393 | 0.671 | 0.546 | 0.332 | 0.827 |
| `madjepa` | 20 | 0.365 | 0.756 | 0.339 | 0.731 | 0.389 | 0.615 | 0.530 | 0.351 | 0.830 |
| `vicreg` | 21 | 0.363 | 0.748 | 0.338 | 0.721 | 0.388 | 0.619 | 0.534 | 0.350 | 0.831 |
| `scorejepa` | 22 | 0.363 | 0.744 | 0.335 | 0.713 | 0.387 | 0.617 | 0.539 | 0.344 | 0.827 |
| `ststjepa` | 23 | 0.358 | 0.747 | 0.332 | 0.720 | 0.383 | 0.620 | 0.527 | 0.346 | 0.831 |
| `lambdajepa` | 24 | 0.357 | 0.745 | 0.331 | 0.718 | 0.382 | 0.620 | 0.533 | 0.353 | 0.832 |
| `lpjepa` | 25 | 0.356 | 0.725 | 0.332 | 0.695 | 0.383 | 0.615 | 0.537 | 0.366 | 0.835 |
| `lejepa` (default) | 26 | 0.352 | 0.740 | 0.326 | 0.713 | 0.378 | 0.616 | 0.520 | 0.341 | 0.828 |
| `kerjepa` | 27 | 0.351 | 0.741 | 0.325 | 0.713 | 0.377 | 0.615 | 0.518 | 0.342 | 0.827 |
| `pireg` | 28 | 0.351 | 0.742 | 0.324 | 0.715 | 0.376 | 0.607 | 0.515 | 0.344 | 0.824 |
| `glimpse` | 29 | 0.350 | 0.774 | 0.311 | 0.741 | 0.368 | 0.715 | 0.574 | 0.372 | 0.850 |
| `lenepa` | 30 | 0.348 | 0.713 | 0.300 | 0.669 | 0.359 | 0.654 | 0.507 | 0.270 | 0.824 |
| `lejepa`, untrained | 31 | 0.347 | 0.728 | 0.322 | 0.700 | 0.371 | 0.603 | 0.507 | 0.337 | 0.821 |
| `harjepa` | 32 | 0.347 | 0.727 | 0.321 | 0.699 | 0.370 | 0.600 | 0.506 | 0.338 | 0.819 |
| `tsjepa` | 33 | 0.334 | 0.754 | 0.299 | 0.724 | 0.352 | 0.691 | 0.570 | 0.368 | **0.855** |
| `ananke` | 34 | 0.316 | 0.745 | 0.277 | 0.709 | 0.347 | 0.641 | 0.521 | 0.315 | 0.822 |
| `tjepa` | 35 | 0.311 | 0.762 | 0.265 | 0.735 | 0.335 | 0.690 | 0.500 | 0.318 | 0.840 |
| `salt` | 36 | 0.310 | 0.751 | 0.264 | 0.719 | 0.333 | 0.669 | 0.490 | 0.307 | 0.830 |
| TSB-AD's PCA (window 1), re-run | 37 | 0.309 | 0.731 | 0.308 | 0.694 | 0.369 | **0.791** | 0.614 | 0.300 | 0.854 |
| `phijepa` | 38 | 0.308 | 0.759 | 0.264 | 0.734 | 0.329 | 0.676 | 0.512 | 0.319 | 0.844 |
| `variational` | 39 | 0.305 | 0.759 | 0.262 | 0.725 | 0.332 | 0.671 | 0.515 | 0.329 | 0.844 |
| `sjepa` | 40 | 0.302 | 0.754 | 0.258 | 0.722 | 0.320 | 0.665 | 0.503 | 0.314 | 0.837 |
| `cjepa` | 41 | 0.301 | 0.752 | 0.259 | 0.720 | 0.322 | 0.670 | 0.500 | 0.310 | 0.838 |
| `vjepa21` | 42 | 0.297 | 0.756 | 0.249 | 0.719 | 0.318 | 0.657 | 0.481 | 0.286 | 0.830 |
| `ijepa` | 43 | 0.295 | 0.749 | 0.252 | 0.717 | 0.316 | 0.673 | 0.499 | 0.302 | 0.835 |
| `hitsjepa` | 44 | 0.289 | 0.737 | 0.249 | 0.702 | 0.313 | 0.690 | 0.518 | 0.306 | 0.831 |
| `rejepa` | 45 | 0.286 | 0.738 | 0.238 | 0.701 | 0.311 | 0.658 | 0.460 | 0.295 | 0.823 |
| `vjepa` | 46 | 0.286 | 0.747 | 0.243 | 0.714 | 0.310 | 0.674 | 0.482 | 0.298 | 0.826 |
| `gmmjepa` | 47 | 0.279 | 0.739 | 0.231 | 0.701 | 0.301 | 0.647 | 0.446 | 0.284 | 0.815 |
| `njepa` | 48 | 0.274 | 0.729 | 0.231 | 0.692 | 0.297 | 0.660 | 0.452 | 0.300 | 0.820 |
| `decjepa` | 49 | 0.267 | 0.733 | 0.220 | 0.697 | 0.295 | 0.657 | 0.437 | 0.287 | 0.819 |
| `strokejepa` | 50 | 0.265 | 0.755 | 0.212 | 0.709 | 0.305 | 0.716 | 0.488 | 0.275 | 0.824 |
| `cfjepa` | 51 | 0.265 | 0.708 | 0.210 | 0.672 | 0.285 | 0.622 | 0.462 | 0.290 | 0.827 |
| `dpc` | 52 | 0.218 | 0.708 | 0.169 | 0.664 | 0.253 | 0.668 | 0.433 | 0.247 | 0.810 |
| `scjepa` | 53 | 0.128 | 0.602 | 0.079 | 0.543 | 0.138 | 0.711 | 0.273 | 0.204 | 0.752 |

#### TSB-AD-U, all 870 series, the default score `pred` (latent prediction error): mean of the nine measures, trained versions unless a row says otherwise, sorted by VUS-PR; the highest value of a column is bold

| version | place | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|---|
| `apjepa` | 1 | **0.373** | 0.801 | **0.320** | 0.756 | **0.361** | 0.580 | 0.483 | 0.371 | 0.856 |
| `adajepa` | 2 | 0.357 | **0.838** | 0.315 | **0.799** | 0.353 | 0.602 | 0.477 | 0.381 | 0.858 |
| `ananke` | 3 | 0.353 | 0.818 | 0.268 | 0.769 | 0.329 | 0.568 | 0.456 | 0.339 | 0.853 |
| `lenepa` | 4 | 0.348 | 0.808 | 0.248 | 0.739 | 0.309 | 0.577 | 0.458 | 0.322 | **0.864** |
| `lindjepa` | 5 | 0.338 | 0.829 | 0.241 | 0.772 | 0.311 | 0.567 | 0.461 | 0.319 | 0.863 |
| `midjepa` | 6 | 0.335 | 0.800 | 0.309 | 0.748 | 0.341 | 0.560 | 0.449 | 0.358 | 0.837 |
| `svreg` | 7 | 0.330 | 0.827 | 0.235 | 0.767 | 0.299 | 0.563 | 0.441 | 0.295 | 0.860 |
| `vicreg` | 8 | 0.322 | 0.817 | 0.311 | 0.777 | 0.349 | 0.551 | 0.461 | **0.387** | 0.846 |
| `intact-4od-jepa` | 9 | 0.314 | 0.825 | 0.287 | 0.782 | 0.333 | 0.569 | 0.477 | 0.362 | 0.851 |
| `l2wm` | 10 | 0.310 | 0.796 | 0.277 | 0.733 | 0.325 | 0.456 | 0.386 | 0.299 | 0.821 |
| `scorejepa` | 11 | 0.309 | 0.792 | 0.302 | 0.741 | 0.339 | 0.551 | 0.459 | 0.367 | 0.836 |
| `straight` | 12 | 0.308 | 0.821 | 0.281 | 0.779 | 0.328 | 0.552 | 0.456 | 0.352 | 0.844 |
| `dpc` | 13 | 0.304 | 0.818 | 0.273 | 0.772 | 0.330 | **0.606** | 0.471 | 0.353 | 0.843 |
| `sadl` | 14 | 0.303 | 0.814 | 0.289 | 0.753 | 0.339 | 0.582 | **0.491** | 0.360 | 0.846 |
| `lewm` | 15 | 0.296 | 0.818 | 0.272 | 0.772 | 0.320 | 0.557 | 0.464 | 0.347 | 0.844 |
| `madjepa` | 16 | 0.296 | 0.805 | 0.290 | 0.761 | 0.328 | 0.532 | 0.436 | 0.362 | 0.834 |
| `lambdajepa` | 17 | 0.295 | 0.792 | 0.286 | 0.745 | 0.323 | 0.520 | 0.429 | 0.366 | 0.833 |
| `migreg` | 18 | 0.295 | 0.817 | 0.272 | 0.770 | 0.321 | 0.560 | 0.467 | 0.347 | 0.845 |
| `atlas` | 19 | 0.294 | 0.818 | 0.274 | 0.772 | 0.321 | 0.556 | 0.464 | 0.349 | 0.846 |
| `subjepa` | 20 | 0.292 | 0.812 | 0.271 | 0.765 | 0.316 | 0.554 | 0.458 | 0.345 | 0.843 |
| `logcosh` | 21 | 0.288 | 0.815 | 0.264 | 0.768 | 0.311 | 0.549 | 0.454 | 0.338 | 0.841 |
| `rewm` | 22 | 0.287 | 0.807 | 0.263 | 0.759 | 0.310 | 0.546 | 0.451 | 0.340 | 0.839 |
| `glimpse` | 23 | 0.287 | 0.803 | 0.271 | 0.754 | 0.317 | 0.540 | 0.435 | 0.350 | 0.834 |
| `strokejepa` | 24 | 0.287 | 0.831 | 0.239 | 0.792 | 0.310 | 0.597 | 0.451 | 0.338 | 0.842 |
| `motionjepa` | 25 | 0.287 | 0.815 | 0.265 | 0.768 | 0.313 | 0.550 | 0.454 | 0.340 | 0.841 |
| `tdcare` | 26 | 0.274 | 0.809 | 0.257 | 0.759 | 0.303 | 0.539 | 0.444 | 0.332 | 0.837 |
| `ststjepa` | 27 | 0.268 | 0.795 | 0.256 | 0.744 | 0.299 | 0.510 | 0.409 | 0.345 | 0.826 |
| `kerjepa` | 28 | 0.267 | 0.791 | 0.259 | 0.745 | 0.299 | 0.495 | 0.396 | 0.341 | 0.822 |
| `lejepa` (default) | 29 | 0.267 | 0.791 | 0.255 | 0.746 | 0.295 | 0.493 | 0.395 | 0.341 | 0.821 |
| TSB-AD's Sub-PCA, re-run | 30 | 0.265 | 0.684 | 0.225 | 0.642 | 0.265 | 0.377 | 0.322 | 0.297 | 0.807 |
| `lpjepa` | 31 | 0.262 | 0.771 | 0.251 | 0.724 | 0.293 | 0.497 | 0.405 | 0.346 | 0.825 |
| `hepa` | 32 | 0.260 | 0.767 | 0.241 | 0.726 | 0.279 | 0.446 | 0.360 | 0.345 | 0.819 |
| `tjepa` | 33 | 0.254 | 0.795 | 0.245 | 0.744 | 0.300 | 0.525 | 0.419 | 0.338 | 0.824 |
| `tsjepa` | 34 | 0.254 | 0.785 | 0.239 | 0.731 | 0.284 | 0.500 | 0.398 | 0.316 | 0.813 |
| `pireg` | 35 | 0.249 | 0.785 | 0.232 | 0.736 | 0.271 | 0.472 | 0.370 | 0.316 | 0.814 |
| `variational` | 36 | 0.249 | 0.826 | 0.224 | 0.791 | 0.292 | 0.539 | 0.418 | 0.340 | 0.837 |
| `cfjepa` | 37 | 0.241 | 0.755 | 0.208 | 0.700 | 0.251 | 0.435 | 0.342 | 0.287 | 0.808 |
| `hitsjepa` | 38 | 0.240 | 0.795 | 0.222 | 0.741 | 0.271 | 0.500 | 0.389 | 0.291 | 0.822 |
| `harjepa` | 39 | 0.238 | 0.749 | 0.220 | 0.695 | 0.257 | 0.434 | 0.341 | 0.297 | 0.804 |
| `lejepa`, untrained | 40 | 0.235 | 0.740 | 0.217 | 0.683 | 0.255 | 0.429 | 0.339 | 0.294 | 0.803 |
| `salt` | 41 | 0.233 | 0.797 | 0.218 | 0.741 | 0.274 | 0.507 | 0.380 | 0.293 | 0.815 |
| `phasejepa` | 42 | 0.231 | 0.736 | 0.217 | 0.675 | 0.253 | 0.454 | 0.353 | 0.302 | 0.810 |
| `phijepa` | 43 | 0.228 | 0.817 | 0.203 | 0.777 | 0.261 | 0.497 | 0.373 | 0.299 | 0.822 |
| `cjepa` | 44 | 0.224 | 0.800 | 0.201 | 0.760 | 0.257 | 0.500 | 0.377 | 0.295 | 0.824 |
| `ijepa` | 45 | 0.222 | 0.797 | 0.199 | 0.756 | 0.254 | 0.496 | 0.373 | 0.291 | 0.823 |
| `gmmjepa` | 46 | 0.220 | 0.797 | 0.203 | 0.749 | 0.259 | 0.498 | 0.370 | 0.278 | 0.812 |
| `sjepa` | 47 | 0.219 | 0.794 | 0.198 | 0.752 | 0.253 | 0.493 | 0.369 | 0.290 | 0.821 |
| `vjepa` | 48 | 0.212 | 0.797 | 0.189 | 0.754 | 0.244 | 0.481 | 0.357 | 0.283 | 0.818 |
| `decjepa` | 49 | 0.212 | 0.799 | 0.191 | 0.753 | 0.245 | 0.486 | 0.365 | 0.278 | 0.817 |
| `vjepa21` | 50 | 0.208 | 0.806 | 0.183 | 0.762 | 0.243 | 0.488 | 0.360 | 0.273 | 0.815 |
| `njepa` | 51 | 0.206 | 0.732 | 0.196 | 0.672 | 0.241 | 0.452 | 0.347 | 0.278 | 0.790 |
| `rejepa` | 52 | 0.168 | 0.756 | 0.145 | 0.690 | 0.202 | 0.428 | 0.289 | 0.228 | 0.767 |
| `scjepa` | 53 | 0.140 | 0.748 | 0.114 | 0.664 | 0.169 | 0.494 | 0.284 | 0.222 | 0.778 |

#### TSB-AD-U, all 870 series, the score `embed` (Mahalanobis distance of patch embeddings): mean of the nine measures, trained versions unless a row says otherwise, sorted by VUS-PR; the highest value of a column is bold

| version | place | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|---|
| no network (raw patches) | 1 | **0.508** | 0.841 | 0.446 | 0.802 | **0.486** | 0.703 | 0.611 | 0.504 | 0.908 |
| `tsjepa` | 2 | 0.495 | 0.859 | 0.435 | 0.832 | 0.473 | 0.657 | 0.578 | 0.486 | 0.904 |
| `hepa` | 3 | 0.476 | 0.864 | 0.445 | 0.837 | 0.480 | 0.694 | 0.613 | 0.509 | 0.902 |
| `glimpse` | 4 | 0.472 | 0.872 | **0.448** | **0.853** | 0.473 | 0.671 | 0.583 | **0.511** | 0.895 |
| `dpc` | 5 | 0.471 | 0.845 | 0.414 | 0.810 | 0.462 | 0.701 | 0.608 | 0.485 | **0.909** |
| `lenepa` | 6 | 0.467 | 0.861 | 0.435 | 0.833 | 0.473 | 0.700 | **0.622** | 0.504 | 0.905 |
| `strokejepa` | 7 | 0.466 | **0.874** | 0.412 | 0.850 | 0.457 | 0.692 | 0.604 | 0.492 | 0.905 |
| `apjepa` | 8 | 0.455 | 0.834 | 0.427 | 0.800 | 0.465 | 0.690 | 0.611 | 0.493 | 0.902 |
| `ananke` | 9 | 0.452 | 0.833 | 0.424 | 0.800 | 0.461 | 0.682 | 0.607 | 0.492 | 0.902 |
| `straight` | 10 | 0.452 | 0.833 | 0.423 | 0.799 | 0.461 | 0.683 | 0.604 | 0.490 | 0.901 |
| `intact-4od-jepa` | 11 | 0.451 | 0.832 | 0.422 | 0.798 | 0.460 | 0.679 | 0.603 | 0.489 | 0.900 |
| `l2wm` | 12 | 0.451 | 0.832 | 0.422 | 0.798 | 0.459 | 0.680 | 0.602 | 0.488 | 0.899 |
| `salt` | 13 | 0.449 | 0.844 | 0.421 | 0.816 | 0.454 | 0.661 | 0.574 | 0.484 | 0.888 |
| `lejepa`, untrained | 14 | 0.449 | 0.839 | 0.421 | 0.809 | 0.454 | 0.662 | 0.575 | 0.487 | 0.888 |
| `pireg` | 15 | 0.449 | 0.844 | 0.421 | 0.815 | 0.454 | 0.661 | 0.575 | 0.484 | 0.888 |
| `subjepa` | 16 | 0.449 | 0.831 | 0.420 | 0.797 | 0.457 | 0.677 | 0.600 | 0.488 | 0.900 |
| `lindjepa` | 17 | 0.449 | 0.832 | 0.421 | 0.798 | 0.458 | 0.677 | 0.601 | 0.488 | 0.901 |
| `ststjepa` | 18 | 0.449 | 0.843 | 0.421 | 0.814 | 0.454 | 0.661 | 0.576 | 0.485 | 0.888 |
| `atlas` | 19 | 0.449 | 0.832 | 0.421 | 0.798 | 0.458 | 0.678 | 0.601 | 0.489 | 0.899 |
| `harjepa` | 20 | 0.448 | 0.839 | 0.420 | 0.809 | 0.453 | 0.661 | 0.575 | 0.487 | 0.888 |
| `migreg` | 21 | 0.448 | 0.831 | 0.421 | 0.797 | 0.457 | 0.677 | 0.601 | 0.488 | 0.900 |
| `rewm` | 22 | 0.448 | 0.832 | 0.420 | 0.798 | 0.457 | 0.676 | 0.599 | 0.488 | 0.900 |
| `tdcare` | 23 | 0.448 | 0.832 | 0.420 | 0.797 | 0.457 | 0.676 | 0.600 | 0.488 | 0.899 |
| `lewm` | 24 | 0.447 | 0.832 | 0.419 | 0.797 | 0.456 | 0.675 | 0.599 | 0.488 | 0.900 |
| `motionjepa` | 25 | 0.447 | 0.831 | 0.419 | 0.797 | 0.455 | 0.675 | 0.600 | 0.487 | 0.900 |
| `midjepa` | 26 | 0.447 | 0.832 | 0.419 | 0.797 | 0.455 | 0.675 | 0.600 | 0.488 | 0.900 |
| `logcosh` | 27 | 0.447 | 0.831 | 0.419 | 0.797 | 0.455 | 0.675 | 0.600 | 0.487 | 0.900 |
| `scorejepa` | 28 | 0.446 | 0.831 | 0.418 | 0.797 | 0.455 | 0.674 | 0.600 | 0.487 | 0.900 |
| `svreg` | 29 | 0.446 | 0.831 | 0.416 | 0.797 | 0.452 | 0.673 | 0.594 | 0.484 | 0.898 |
| `lejepa` (default) | 30 | 0.445 | 0.838 | 0.417 | 0.808 | 0.449 | 0.653 | 0.566 | 0.481 | 0.886 |
| `adajepa` | 31 | 0.443 | 0.838 | 0.414 | 0.805 | 0.450 | 0.662 | 0.576 | 0.478 | 0.898 |
| `vicreg` | 32 | 0.443 | 0.848 | 0.417 | 0.820 | 0.449 | 0.651 | 0.567 | 0.478 | 0.886 |
| `kerjepa` | 33 | 0.442 | 0.837 | 0.414 | 0.808 | 0.446 | 0.648 | 0.560 | 0.477 | 0.884 |
| `tjepa` | 34 | 0.439 | 0.835 | 0.350 | 0.794 | 0.398 | 0.639 | 0.520 | 0.437 | 0.891 |
| `scjepa` | 35 | 0.435 | 0.831 | 0.353 | 0.790 | 0.399 | **0.713** | 0.558 | 0.460 | 0.892 |
| `sadl` | 36 | 0.423 | 0.833 | 0.398 | 0.800 | 0.437 | 0.663 | 0.579 | 0.473 | 0.891 |
| `cfjepa` | 37 | 0.422 | 0.840 | 0.371 | 0.820 | 0.410 | 0.548 | 0.479 | 0.444 | 0.871 |
| `lambdajepa` | 38 | 0.407 | 0.802 | 0.383 | 0.768 | 0.414 | 0.604 | 0.522 | 0.451 | 0.868 |
| `lpjepa` | 39 | 0.401 | 0.815 | 0.382 | 0.784 | 0.415 | 0.622 | 0.544 | 0.451 | 0.872 |
| `phasejepa` | 40 | 0.388 | 0.823 | 0.364 | 0.789 | 0.402 | 0.637 | 0.548 | 0.437 | 0.878 |
| `hitsjepa` | 41 | 0.382 | 0.831 | 0.323 | 0.796 | 0.377 | 0.615 | 0.494 | 0.408 | 0.863 |
| `njepa` | 42 | 0.377 | 0.831 | 0.318 | 0.795 | 0.372 | 0.620 | 0.499 | 0.408 | 0.870 |
| `gmmjepa` | 43 | 0.360 | 0.824 | 0.299 | 0.787 | 0.354 | 0.610 | 0.477 | 0.393 | 0.862 |
| `decjepa` | 44 | 0.359 | 0.822 | 0.300 | 0.785 | 0.354 | 0.607 | 0.482 | 0.394 | 0.865 |
| `variational` | 45 | 0.357 | 0.826 | 0.298 | 0.789 | 0.353 | 0.618 | 0.485 | 0.396 | 0.866 |
| `ijepa` | 46 | 0.355 | 0.826 | 0.295 | 0.789 | 0.350 | 0.612 | 0.480 | 0.391 | 0.864 |
| `sjepa` | 47 | 0.355 | 0.826 | 0.296 | 0.790 | 0.351 | 0.613 | 0.479 | 0.392 | 0.865 |
| `cjepa` | 48 | 0.355 | 0.827 | 0.295 | 0.790 | 0.350 | 0.612 | 0.480 | 0.391 | 0.864 |
| `rejepa` | 49 | 0.355 | 0.819 | 0.294 | 0.782 | 0.349 | 0.602 | 0.470 | 0.389 | 0.861 |
| `phijepa` | 50 | 0.355 | 0.828 | 0.295 | 0.791 | 0.351 | 0.613 | 0.476 | 0.391 | 0.863 |
| `vjepa` | 51 | 0.354 | 0.822 | 0.295 | 0.785 | 0.350 | 0.609 | 0.477 | 0.390 | 0.863 |
| `madjepa` | 52 | 0.351 | 0.819 | 0.293 | 0.782 | 0.347 | 0.603 | 0.470 | 0.388 | 0.861 |
| `vjepa21` | 53 | 0.350 | 0.819 | 0.291 | 0.782 | 0.346 | 0.601 | 0.467 | 0.387 | 0.860 |

#### Spearman rank correlation, over the trained versions, between the mean VUS-PR and the mean of each other measure (score `pred`)

| set | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|
| TSB-AD-M (51 versions) | +0.67 | +0.99 | +0.72 | +0.98 | -0.28 | +0.82 | +0.69 | +0.45 |
| TSB-AD-U (51 versions) | +0.60 | +0.88 | +0.46 | +0.93 | +0.80 | +0.86 | +0.77 | +0.86 |

#### Does a comparison depend on the measure? Mean difference A − B over the series of a set; in brackets the share of series on which A is better among those where the two differ. No tests.

| set | A | B | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TSB-AD-M | `vicreg`, `pred` | `lejepa`, `pred` | +0.011 (64 %) | +0.008 (63 %) | +0.012 (70 %) | +0.009 (60 %) | +0.010 (58 %) | +0.003 (63 %) | +0.014 (58 %) | +0.009 (75 %) | +0.003 (66 %) |
| TSB-AD-M | `lewm`, `pred` | `lejepa`, `pred` | +0.040 (76 %) | +0.021 (66 %) | +0.036 (72 %) | +0.021 (65 %) | +0.036 (74 %) | +0.016 (60 %) | +0.034 (62 %) | +0.018 (73 %) | +0.010 (57 %) |
| TSB-AD-M | `straight`, `pred` | `lejepa`, `pred` | +0.077 (80 %) | +0.057 (78 %) | +0.069 (77 %) | +0.054 (70 %) | +0.081 (75 %) | +0.112 (72 %) | +0.109 (72 %) | +0.036 (69 %) | +0.026 (53 %) |
| TSB-AD-M | `hepa`, `pred` | `lejepa`, `pred` | +0.069 (68 %) | +0.030 (68 %) | +0.066 (67 %) | +0.037 (72 %) | +0.058 (65 %) | -0.014 (40 %) | -0.000 (36 %) | +0.070 (76 %) | +0.004 (61 %) |
| TSB-AD-M | `ijepa`, `pred` | `lejepa`, `pred` | -0.057 (39 %) | +0.009 (49 %) | -0.074 (38 %) | +0.004 (48 %) | -0.062 (40 %) | +0.056 (49 %) | -0.021 (41 %) | -0.039 (56 %) | +0.007 (44 %) |
| TSB-AD-M | `lejepa`, `pred` | `lejepa`, untrained, `pred` | +0.005 (65 %) | +0.012 (60 %) | +0.004 (64 %) | +0.013 (59 %) | +0.007 (63 %) | +0.013 (75 %) | +0.013 (73 %) | +0.004 (50 %) | +0.007 (62 %) |
| TSB-AD-M | `lejepa`, `embed` | `lejepa`, `pred` | +0.003 (50 %) | -0.007 (44 %) | +0.003 (48 %) | -0.009 (40 %) | +0.002 (48 %) | +0.003 (51 %) | +0.006 (51 %) | +0.007 (70 %) | +0.002 (61 %) |
| TSB-AD-M | `lejepa`, `embed` | no network (raw patches) | +0.007 (61 %) | +0.001 (66 %) | +0.017 (67 %) | +0.007 (66 %) | +0.013 (58 %) | -0.007 (55 %) | +0.019 (65 %) | +0.044 (72 %) | +0.012 (63 %) |
| TSB-AD-U | `vicreg`, `pred` | `lejepa`, `pred` | +0.055 (77 %) | +0.026 (79 %) | +0.056 (81 %) | +0.031 (77 %) | +0.054 (77 %) | +0.058 (71 %) | +0.066 (76 %) | +0.047 (72 %) | +0.025 (69 %) |
| TSB-AD-U | `lewm`, `pred` | `lejepa`, `pred` | +0.029 (59 %) | +0.027 (56 %) | +0.017 (57 %) | +0.026 (55 %) | +0.025 (55 %) | +0.064 (54 %) | +0.069 (52 %) | +0.006 (52 %) | +0.023 (50 %) |
| TSB-AD-U | `straight`, `pred` | `lejepa`, `pred` | +0.041 (63 %) | +0.030 (63 %) | +0.026 (61 %) | +0.032 (63 %) | +0.033 (59 %) | +0.059 (56 %) | +0.061 (55 %) | +0.011 (56 %) | +0.023 (53 %) |
| TSB-AD-U | `hepa`, `pred` | `lejepa`, `pred` | -0.007 (49 %) | -0.024 (41 %) | -0.014 (46 %) | -0.020 (46 %) | -0.016 (45 %) | -0.047 (31 %) | -0.035 (37 %) | +0.004 (53 %) | -0.001 (52 %) |
| TSB-AD-U | `ijepa`, `pred` | `lejepa`, `pred` | -0.045 (53 %) | +0.006 (57 %) | -0.056 (49 %) | +0.009 (57 %) | -0.041 (49 %) | +0.003 (43 %) | -0.022 (44 %) | -0.050 (50 %) | +0.002 (52 %) |
| TSB-AD-U | `lejepa`, `pred` | `lejepa`, untrained, `pred` | +0.032 (76 %) | +0.052 (80 %) | +0.038 (81 %) | +0.063 (83 %) | +0.041 (79 %) | +0.064 (79 %) | +0.056 (79 %) | +0.046 (74 %) | +0.017 (63 %) |
| TSB-AD-U | `lejepa`, `embed` | `lejepa`, `pred` | +0.178 (70 %) | +0.047 (69 %) | +0.162 (70 %) | +0.062 (68 %) | +0.154 (70 %) | +0.160 (72 %) | +0.171 (72 %) | +0.140 (73 %) | +0.065 (71 %) |
| TSB-AD-U | `lejepa`, `embed` | no network (raw patches) | -0.063 (45 %) | -0.003 (49 %) | -0.029 (54 %) | +0.007 (54 %) | -0.037 (51 %) | -0.050 (46 %) | -0.045 (49 %) | -0.023 (51 %) | -0.022 (44 %) |

<!-- LB:END -->

<!-- SCJ:BEGIN -->

### 7.13 SC-JEPA (`scjepa`): the small benchmarks and all of TSB-AD

*Added 2026-11-28.* `scjepa` (Section 4.11) is the SC-JEPA recipe, first published as MTS-JEPA, with the constants of the paper. It was benchmarked like the ten versions of Section 7.11.

**Setup.** The tests are in the addendum of `results/tsb_more_plan.md`, committed with the code (commit b41a7f9) before the benchmark runs: `scjepa`, trained, with the default score `pred`, against the default version and against its untrained control, on the five TSB-AD lists (10 tests, Holm over the ten) and in the three small groups (6 tests, Holm over the six). Before the addendum was written, three synthetic series of the small benchmark had been run to see that the code works, and their ROC-AUC was seen; nothing was changed afterwards. The ten TSB-AD runs had no failed series and took 3.3 hours of fitting and scoring (56 minutes on four H100s). Five more runs, an ablation that is not in the plan, are described in finding 4.

**Findings.**

1. **With the default score `scjepa` is the weakest of the 27 versions.** It is behind the default version on all five lists, in all five tests after correction (VUS-PR 0.122, 0.184, 0.150, 0.150 and 0.132, against 0.351, 0.363, 0.378, 0.337 and 0.177). It is last of the 27 on four lists and 26th on the fifth.
2. **Training helps a little.** On four of the five lists the trained model is ahead of the untrained one, by 0.015 to 0.075; the 20 multivariate tuning series do not separate them.
3. **Small benchmarks.** On the synthetic series it needs training (ROC-AUC 0.916 trained, 0.556 untrained) and stays behind the default (0.941; better on 1 of 15 series). On SKAB it is at chance (0.482; default 0.825, better on 0 of 16). On NAB it has 0.576 against 0.628, not separated with seven series.
4. **The reason is the paper's normalisation** (not in the plan). Each half of a window is normalised by its own mean and standard deviation, per variable. A level or scale that differs from the training data, or between the two halves, never reaches the network, so only a change of shape can be scored. Per source dataset the losses are largest where the default detector finds changes of level: Exathlon (0.120 against 0.898 multivariate, 0.132 against 0.923 univariate, better on none of 59 series), OPPORTUNITY, NEK, SMD, SMAP and MSL. `scjepa` is level with or ahead of the default where the anomalies are changes of shape: MGAB (better on all 9 series), SVDB in the univariate set (0.200 against 0.128), UCR (better on 124, worse on 104), WSD (0.272 against 0.265). An ablation agrees: with the normalisation switched off (`instance_norm=False`, which is not the paper's method), SKAB goes from 0.482 to 0.782 and NAB from 0.576 to 0.646, and the synthetic series stay where they were (0.923). On TSB-AD the same switch raises the VUS-PR of `pred` by 0.12 to 0.20 on four lists (to 0.259, 0.306, 0.352 and 0.301). That is still below the default version on each of them, by 0.03 to 0.09, and clearly so only on the multivariate evaluation list. On the 472 further univariate series it lowers it a little (0.121 against 0.132).
5. **The `embed` score, computed on the code distributions, is strong on one list only.** On the 472 further univariate series it has 0.529, the highest value of any version and score type there, trained or not, and still below the control without a network (0.545). On the other four lists it has 0.19 to 0.33, below the default version's `embed` score (0.35 to 0.46). The normalisation works in both directions here: without it the `embed` score falls to 0.307 on the 472 series and rises to 0.35 to 0.48 on the other four lists, about the default version's.
6. **PA-F1 says the opposite again** (Section 7.12): on the 200 multivariate series `scjepa` has the lowest VUS-PR of the 27 versions (0.128) and the second-highest PA-F1 (0.711).
7. **Cost.** One variable at a time makes the model's size independent of the number of variables and its cost proportional to it: the series with 248 variables needed 1.7 GB of GPU memory, the largest of the runs.

**What this means.**

* The result is about this recipe as an unsupervised detector with our scores, at this detector's budget (a tenth of the paper's epochs, a quarter of its width, a third of its depth). The paper does something else with the model: it trains a classifier on labels to predict whether the next window holds an anomaly, on MSL, SMAP, SWaT, PSM and SMD. Nothing here tests that.
* Invariance to level and scale is built into this version. That is a property a user may want, for series whose normal level drifts, and it rules the version out where anomalies are level changes.
* Version 0.5.0 of this report said the paper's text gives no loss weights. They are in its Appendix B.1 and are used here unchanged.

Coverage: `scjepa`, trained and untrained, on 5 lists (1070 series); every run has every series; series with an error: 0; fitting and scoring took 3.3 hours in all; largest GPU memory of a run 1.7 GB.

#### Mean VUS-PR, trained / untrained (`straight` shares the untrained control of `lewm`; the ablation was run trained only); the other rows are from Sections 7.9 to 7.11

| version | score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest |
|---|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 |
| lejepa (default) | `embed` | 0.353 / 0.352 | 0.373 / 0.375 | 0.461 / 0.467 | 0.449 / 0.459 | 0.432 / 0.435 |
| lejepa (default) | `combined` | 0.352 / 0.351 | 0.368 / 0.368 | 0.455 / 0.458 | 0.443 / 0.447 | 0.401 / 0.403 |
| lewm | `pred` | 0.386 / 0.369 | 0.441 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.213 / 0.143 |
| lewm | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.462 / 0.472 | 0.435 / 0.437 | 0.438 / 0.442 |
| lewm | `combined` | 0.385 / 0.373 | 0.414 / 0.396 | 0.482 / 0.473 | 0.454 / 0.439 | 0.442 / 0.436 |
| straight | `pred` | 0.427 / 0.369 | 0.444 / 0.391 | 0.398 / 0.309 | 0.396 / 0.304 | 0.232 / 0.143 |
| straight | `embed` | 0.364 / 0.366 | 0.389 / 0.388 | 0.468 / 0.472 | 0.435 / 0.437 | 0.442 / 0.442 |
| straight | `combined` | 0.381 / 0.373 | 0.404 / 0.396 | 0.484 / 0.473 | 0.452 / 0.439 | 0.443 / 0.436 |
| hepa | `pred` | 0.414 / 0.396 | 0.481 / 0.433 | 0.418 / 0.373 | 0.338 / 0.293 | 0.134 / 0.097 |
| hepa | `embed` | 0.377 / 0.378 | 0.418 / 0.407 | 0.509 / 0.513 | 0.487 / 0.498 | 0.451 / 0.439 |
| hepa | `combined` | 0.407 / 0.401 | 0.450 / 0.424 | 0.523 / 0.513 | 0.507 / 0.497 | 0.431 / 0.416 |
| scjepa | `pred` | 0.122 / 0.107 | 0.184 / 0.164 | 0.150 / 0.116 | 0.150 / 0.118 | 0.132 / 0.056 |
| scjepa | `embed` | 0.190 / 0.167 | 0.244 / 0.237 | 0.325 / 0.318 | 0.316 / 0.307 | 0.529 / 0.529 |
| scjepa | `combined` | 0.166 / 0.152 | 0.221 / 0.209 | 0.305 / 0.298 | 0.303 / 0.301 | 0.517 / 0.517 |
| scjepa without normalisation (ablation) | `pred` | 0.259 | 0.306 | 0.352 | 0.301 | 0.121 |
| scjepa without normalisation (ablation) | `embed` | 0.346 | 0.388 | 0.475 | 0.437 | 0.307 |
| scjepa without normalisation (ablation) | `combined` | 0.351 | 0.394 | 0.475 | 0.430 | 0.297 |
| no network (raw patches) | `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 |
| PCA / Sub-PCA, re-run |  | 0.307 | 0.323 | 0.417 | 0.326 | 0.146 |

#### The ten tests of the addendum: A = `scjepa`, trained, `pred` (two-sided Wilcoxon signed-rank over series, Holm over the ten; CI: bootstrap over series)

|  | against | list | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm) | reading |
|---|---|---|---|---|---|---|---|---|---|
| 1 | the default version `lejepa`, trained | M-Eva | 180 | 0.122 / 0.351 | -0.229 [-0.277, -0.183] | 33 / 147 | <0.001 | <0.001 | behind |
| 2 | the default version `lejepa`, trained | M-Tuning | 20 | 0.184 / 0.363 | -0.179 [-0.307, -0.070] | 4 / 16 | 0.002 | 0.010 | behind |
| 3 | the default version `lejepa`, trained | U-Eva | 350 | 0.150 / 0.378 | -0.229 [-0.267, -0.191] | 114 / 235 | <0.001 | <0.001 | behind |
| 4 | the default version `lejepa`, trained | U-Tuning | 48 | 0.150 / 0.337 | -0.187 [-0.290, -0.091] | 17 / 31 | 0.002 | 0.012 | behind |
| 5 | the default version `lejepa`, trained | U-Rest | 472 | 0.132 / 0.177 | -0.046 [-0.071, -0.021] | 230 / 242 | 0.016 | 0.033 | behind |
| 6 | its untrained control | M-Eva | 180 | 0.122 / 0.107 | +0.015 [+0.004, +0.027] | 110 / 70 | 0.009 | 0.028 | training helps |
| 7 | its untrained control | M-Tuning | 20 | 0.184 / 0.164 | +0.019 [-0.005, +0.049] | 12 / 8 | 0.261 | 0.261 | not separated |
| 8 | its untrained control | U-Eva | 350 | 0.150 / 0.116 | +0.033 [+0.019, +0.048] | 252 / 98 | <0.001 | <0.001 | training helps |
| 9 | its untrained control | U-Tuning | 48 | 0.150 / 0.118 | +0.032 [+0.002, +0.067] | 32 / 16 | 0.005 | 0.019 | training helps |
| 10 | its untrained control | U-Rest | 472 | 0.132 / 0.056 | +0.075 [+0.062, +0.090] | 380 / 92 | <0.001 | <0.001 | training helps |

#### Place of `scjepa` among the 27 trained versions, per score type

| list | `pred` | `embed` | `combined` |
|---|---|---|---|
| M-Eva | 0.122, place 27 of 27 (first: straight 0.427) | 0.190, place 27 of 27 (first: cfjepa 0.434) | 0.166, place 27 of 27 (first: cfjepa 0.431) |
| M-Tuning | 0.184, place 27 of 27 (first: hepa 0.481) | 0.244, place 27 of 27 (first: cfjepa 0.528) | 0.221, place 27 of 27 (first: cfjepa 0.525) |
| U-Eva | 0.150, place 27 of 27 (first: hepa 0.418) | 0.325, place 19 of 27 (first: tsjepa 0.530) | 0.305, place 27 of 27 (first: cfjepa 0.524) |
| U-Tuning | 0.150, place 27 of 27 (first: vicreg 0.410) | 0.316, place 18 of 27 (first: cfjepa 0.508) | 0.303, place 27 of 27 (first: hepa 0.507) |
| U-Rest | 0.132, place 26 of 27 (first: lenepa 0.342) | 0.529, place 1 of 27 (first: scjepa 0.529) | 0.517, place 1 of 27 (first: scjepa 0.517) |

#### Not in the plan: `scjepa` without the normalisation of the two halves (`variant_params={'instance_norm': False}`), trained, `pred`. Differences: mean, series better / worse, two-sided Wilcoxon signed-rank p, not corrected.

| list | without / with normalisation | difference | without normalisation / default version | difference to the default |
|---|---|---|---|---|
| M-Eva | 0.259 / 0.122 | +0.137, 141 / 39, p <0.001 | 0.259 / 0.351 | -0.092, 83 / 97, p 0.001 |
| M-Tuning | 0.306 / 0.184 | +0.122, 15 / 5, p 0.008 | 0.306 / 0.363 | -0.057, 10 / 10, p 0.571 |
| U-Eva | 0.352 / 0.150 | +0.203, 251 / 98, p <0.001 | 0.352 / 0.378 | -0.026, 183 / 164, p 0.433 |
| U-Tuning | 0.301 / 0.150 | +0.151, 32 / 16, p 0.001 | 0.301 / 0.337 | -0.036, 22 / 26, p 0.373 |
| U-Rest | 0.121 / 0.132 | -0.011, 191 / 281, p <0.001 | 0.121 / 0.177 | -0.057, 166 / 302, p <0.001 |

#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all 200 multivariate series (the lists pooled)

| dataset | series | lejepa | lewm | straight | hepa | scjepa | scjepa better / worse than lejepa |
|---|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.270 | 0.244 | 0.347 | 0.137 | 10 / 21 |
| Exathlon | 27 | 0.898 | 0.901 | 0.899 | 0.903 | 0.120 | 0 / 27 |
| SMAP | 27 | 0.286 | 0.376 | 0.373 | 0.517 | 0.045 | 1 / 26 |
| GHL | 25 | 0.015 | 0.014 | 0.348 | 0.045 | 0.010 | 9 / 16 |
| SMD | 22 | 0.434 | 0.436 | 0.450 | 0.398 | 0.063 | 1 / 21 |
| MSL | 16 | 0.399 | 0.438 | 0.439 | 0.444 | 0.086 | 0 / 16 |
| MITDB | 13 | 0.074 | 0.121 | 0.113 | 0.169 | 0.076 | 6 / 7 |
| TAO | 13 | 0.841 | 0.870 | 0.858 | 0.771 | 0.806 | 3 / 10 |
| OPPORTUNITY | 8 | 0.128 | 0.134 | 0.132 | 0.130 | 0.038 | 3 / 5 |
| CATSv2 | 6 | 0.161 | 0.171 | 0.136 | 0.139 | 0.045 | 1 / 5 |
| LTDB | 5 | 0.295 | 0.409 | 0.360 | 0.478 | 0.210 | 1 / 4 |
| SWaT | 2 | 0.357 | 0.338 | 0.403 | 0.370 | 0.144 | 0 / 2 |
| CreditCard | 1 | 0.123 | 0.092 | 0.095 | 0.098 | 0.078 | 0 / 1 |
| PSM | 1 | 0.197 | 0.207 | 0.274 | 0.200 | 0.142 | 0 / 1 |
| Genesis | 1 | 0.030 | 0.211 | 0.020 | 0.014 | 0.085 | 1 / 0 |
| GECCO | 1 | 0.039 | 0.035 | 0.329 | 0.048 | 0.052 | 1 / 0 |
| Daphnet | 1 | 0.438 | 0.334 | 0.415 | 0.508 | 0.091 | 0 / 1 |
| all | 200 | 0.352 | 0.392 | 0.429 | 0.421 | 0.128 | 37 / 163 |

#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all 870 univariate series (the lists pooled)

| dataset | series | lejepa | lewm | straight | hepa | scjepa | scjepa better / worse than lejepa |
|---|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.208 | 0.240 | 0.142 | 0.120 | 121 / 137 |
| UCR | 228 | 0.036 | 0.089 | 0.076 | 0.065 | 0.023 | 124 / 104 |
| WSD | 111 | 0.265 | 0.383 | 0.412 | 0.184 | 0.272 | 50 / 61 |
| SMD | 38 | 0.506 | 0.689 | 0.681 | 0.679 | 0.051 | 6 / 32 |
| Exathlon | 32 | 0.923 | 0.787 | 0.878 | 0.948 | 0.132 | 0 / 32 |
| OPPORTUNITY | 29 | 0.804 | 0.568 | 0.571 | 0.806 | 0.052 | 1 / 28 |
| NAB | 28 | 0.276 | 0.289 | 0.307 | 0.325 | 0.154 | 3 / 25 |
| Stock | 20 | 0.719 | 0.694 | 0.690 | 0.668 | 0.694 | 2 / 18 |
| SVDB | 20 | 0.128 | 0.299 | 0.233 | 0.410 | 0.200 | 14 / 6 |
| SMAP | 19 | 0.448 | 0.488 | 0.485 | 0.560 | 0.239 | 7 / 12 |
| IOPS | 17 | 0.375 | 0.328 | 0.371 | 0.257 | 0.107 | 4 / 13 |
| TODS | 15 | 0.487 | 0.488 | 0.500 | 0.492 | 0.451 | 7 / 8 |
| NEK | 9 | 0.947 | 0.932 | 0.938 | 0.885 | 0.275 | 0 / 9 |
| MSL | 9 | 0.388 | 0.410 | 0.415 | 0.360 | 0.197 | 2 / 7 |
| MGAB | 9 | 0.008 | 0.182 | 0.072 | 0.035 | 0.094 | 9 / 0 |
| LTDB | 9 | 0.316 | 0.413 | 0.377 | 0.443 | 0.266 | 3 / 6 |
| MITDB | 8 | 0.101 | 0.168 | 0.155 | 0.196 | 0.104 | 4 / 4 |
| SED | 3 | 0.048 | 0.067 | 0.118 | 0.048 | 0.186 | 3 / 0 |
| TAO | 3 | 0.911 | 0.889 | 0.886 | 0.876 | 0.864 | 0 / 3 |
| CATSv2 | 1 | 0.259 | 0.339 | 0.389 | 0.392 | 0.131 | 0 / 1 |
| SWaT | 1 | 0.428 | 0.413 | 0.430 | 0.367 | 0.098 | 0 / 1 |
| Daphnet | 1 | 0.462 | 0.424 | 0.450 | 0.488 | 0.095 | 0 / 1 |
| Power | 1 | 0.074 | 0.077 | 0.088 | 0.125 | 0.120 | 1 / 0 |
| all | 870 | 0.267 | 0.296 | 0.308 | 0.260 | 0.140 | 361 / 508 |

#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch control

| version | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| scjepa | 0.916 / 0.556 | 0.942 / 0.945 | 0.945 / 0.899 | 0.482 / 0.472 | 0.475 / 0.501 | 0.482 / 0.497 | 0.576 / 0.489 | 0.530 / 0.527 | 0.545 / 0.523 |
| scjepa without normalisation (ablation, trained) | 0.923 | 0.950 | 0.943 | 0.782 | 0.663 | 0.630 | 0.646 | 0.659 | 0.663 |

#### Small benchmarks: the six tests of the addendum, A = `scjepa`, trained, `block[pred]` (Holm over the six)

|  | B | group | series | ROC-AUC A / B | A − B | A / B better | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| 1 | its untrained control | synthetic | 15 | 0.916 / 0.556 | +0.360 | 15 / 0 | <0.001 | <0.001 |
| 2 | its untrained control | SKAB | 16 | 0.482 / 0.472 | +0.010 | 9 / 7 | 0.464 | 0.469 |
| 3 | its untrained control | NAB | 7 | 0.576 / 0.489 | +0.087 | 5 / 2 | 0.219 | 0.469 |
| 4 | lejepa, trained | synthetic | 15 | 0.916 / 0.941 | -0.025 | 1 / 14 | <0.001 | <0.001 |
| 5 | lejepa, trained | SKAB | 16 | 0.482 / 0.825 | -0.343 | 0 / 16 | <0.001 | <0.001 |
| 6 | lejepa, trained | NAB | 7 | 0.576 / 0.628 | -0.052 | 2 / 5 | 0.156 | 0.469 |

<!-- SCJ:END -->

<!-- PYOD:BEGIN -->

### 7.14 PyOD's own time-series detectors on all of TSB-AD

*Added 2026-11-28.* Sections 7.9 to 7.12 place the JEPA detector among the numbers TSB-AD published for its own implementations. This section runs the time-series classes that PyOD ships on the same 1070 series with the protocol of the JEPA runs, so that the two can be compared directly.

**Setup.** The plan is `results/tsb_pyod_plan.md`, committed (commit 1068acb) before the runs. Fourteen detectors of PyOD 3.6.9 at their class defaults: the wrapper `TimeSeriesOD` (windows of 50 timestamps, a timestamp gets the largest score of the windows that contain it) around `IForest`, `KNN`, `PCA`, `AutoEncoder`, `LOF`, `HBOS`, `ECOD` and `COPOD`, and the classes `LSTMAD`, `AnomalyTransformer`, `MatrixProfile`, `SpectralResidual`, `KShape` and `SAND`. `OCSVM`, `MCD` and `CBLOF` inside the wrapper were left out for their cost. Protocol of Section 7.9: fit on the training prefix, score the whole series, seed 42, no tuning. Every channel is standardised with the mean and standard deviation of the prefix. `MatrixProfile` has no separate fit and ran on the whole series. A run was stopped after four hours for one series. The tests: the default JEPA detector (`lejepa`, trained, score `pred`, the scores stored for Sections 7.9 to 7.11) against each PyOD detector, paired by series, on the 200 multivariate and on the 870 univariate series, which is 28 tests with Holm's correction over the 28. Before the plan was written, 30 series had been run with a limit of 30 minutes to learn the running times; no accuracy was computed from them. Runner: `benchmarks/bench_tsb_pyod.py`; tables: `benchmarks/make_tsb_pyod_tables.py`.

**What ran.** 14,928 of the 14,980 runs gave a score. The other 52 were stopped at the limit: 50 of `MatrixProfile` (39 multivariate and 11 univariate series) and 2 of `KShape` (multivariate). No run failed for another reason. Every detector scored more than half of each set, so all 28 tests are read. `MatrixProfile` returned non-finite values on 105 of the 161 multivariate series it finished, and on 75 of them its score ranks nothing once those are replaced; a channel that is constant makes its distance infinite. Its multivariate row therefore says little about the algorithm.

**Findings.**

1. **The default JEPA detector is in the middle of PyOD's own detectors.** On each set it is ahead of five of them, behind five and not separated from four.
   * *Multivariate, 200 series (default: VUS-PR 0.352).* Behind `TimeSeriesOD` with `KNN` (0.452), `AutoEncoder` (0.440), `LOF` (0.423), `COPOD` (0.413) and `PCA` (0.408). Ahead of `AnomalyTransformer` (0.254), `KShape` (0.241), `SpectralResidual` (0.237), `SAND` (0.226) and `MatrixProfile` (0.197 on the 161 series it scored). Not separated from the wrapper with `ECOD` (0.406), `HBOS` (0.361) and `IForest` (0.353), nor from `LSTMAD` (0.329).
   * *Univariate, 870 series (default: 0.267).* Behind the wrapper with `AutoEncoder` (0.408), `KNN` (0.404) and `LOF` (0.372), and behind `LSTMAD` (0.389) and `SpectralResidual` (0.366). Ahead of the wrapper with `COPOD` (0.222), `ECOD` (0.208) and `HBOS` (0.199), and of `SAND` (0.189) and `AnomalyTransformer` (0.168). Not separated from the wrapper with `PCA` (0.245) and `IForest` (0.217), nor from `MatrixProfile` (0.240) and `KShape` (0.224).
   * By mean VUS-PR, among the PyOD detectors that scored every series, the default is number 9 of 13 on the multivariate series and number 6 of 14 on the univariate ones.
2. **The plainest detectors are the strongest.** The wrapper with `KNN` or with `AutoEncoder` has the highest mean on four of the five lists (0.445, 0.532, 0.541 and 0.489; default 0.351, 0.363, 0.378 and 0.337). On the 472 further univariate series `SpectralResidual` leads (0.428; default 0.177). The JEPA versions that Sections 7.9 to 7.11 found ahead of the default do not close the gap: `lewm` has 0.392 on the multivariate series and `vicreg` 0.322 on the univariate ones (no test).
3. **The loss is concentrated on particular kinds of series** (not in the plan). On the multivariate series it is the 49 ECG recordings (SVDB, MITDB, LTDB): against the windowed `KNN` the default is 0.341 lower there and better on none of the 49, and 0.022 lower on the other 151 series (better on 57, worse on 94). Against the windowed `LOF` it is 0.331 lower on the ECG recordings and 0.013 higher on the rest. On the univariate series the loss to the three windowed detectors is largest on the 228 UCR series (0.25 to 0.38 lower) and the 37 ECG recordings. `LSTMAD` and `SpectralResidual` are ahead mostly through the 259 YAHOO series (the default is 0.41 and 0.51 lower there); on the 346 univariate series that are neither YAHOO, UCR nor ECG the default is 0.046 and 0.155 above them. The default is ahead of every PyOD detector on CATSv2 and CreditCard (7 multivariate series) and on IOPS and NEK (26 univariate series).
4. **On univariate series the `embed` score is above every PyOD detector; on multivariate series it is not** (no test). On the 870 univariate series the default version's `embed` score has 0.445 and the control without a network 0.508, against 0.408 for the best PyOD detector. On the 200 multivariate series they have 0.355 and 0.348, and seven PyOD detectors are above both. This repeats Sections 7.9 and 7.10: on univariate series nothing beats a distance on raw patches, trained or not.
5. **PyOD's classes are far above TSB-AD's published numbers for the same algorithms, which changes how Section 7.9 reads.** On the multivariate evaluation list the wrapper with `KNN` has 0.445 where TSB-AD publishes 0.184 for KNN, with `LOF` 0.414 against 0.139, with `AutoEncoder` 0.430 against 0.295. Nine of the PyOD detectors are above the highest published multivariate mean (0.313), and three are above the highest published univariate mean (0.423). The two settings differ in several ways that this run does not separate. TSB-AD fits IForest, LOF, PCA, HBOS, KNN and COPOD on the whole series without a training prefix, and its multivariate KNN, LOF and HBOS on single timestamps (its `model_wrapper.py`); PyOD's wrapper was fitted on the prefix, on windows of 50 timestamps, on standardised input. The place of the JEPA detector at the top of the published multivariate table (Section 7.9) therefore does not mean it is ahead of these algorithms as PyOD runs them: under one protocol five of them are ahead of it. In the other direction, `MatrixProfile`, `SpectralResidual`, `KShape` and `SAND` are 0.03 to 0.15 below their published columns on the univariate evaluation list; PyOD's defaults use a fixed window where TSB-AD takes the window from the period of the series.
6. **Scoring the training prefix does not explain the order** (not in the plan). The whole series is scored, as in TSB-AD, and a detector that memorises the prefix could gain from low scores there. With the measure computed on the timestamps after the prefix only, all 28 differences keep their sign and change by at most 0.021. The prefix is not free of anomalies: 22 of the 200 multivariate and 177 of the 870 univariate series have labelled anomalies inside it, and six univariate series have none after it.
7. **The other measures.** On the multivariate series AUC-PR and Standard-F1 give nearly the order of VUS-PR. The three JEPA versions listed have a higher Event-based-F1 there (0.520 for the default, 0.554 for `lewm`) than the eight wrapped detectors (0.453 to 0.515), and `LSTMAD` has the highest (0.582). On the univariate series the order depends on the measure: `LSTMAD` and `SpectralResidual` are behind the wrapper with `AutoEncoder` or `KNN` on VUS-PR and far ahead of them on AUC-PR and the five F measures (Event-based-F1 0.737 and 0.703, against 0.386 and 0.415; default 0.395). By mean AUC-PR the default is below the same five detectors as by VUS-PR. PA-F1 is highest for `SpectralResidual` on both sets (0.906 and 0.871), which is 16th of 17 rows by VUS-PR on the multivariate series.
8. **Cost.** The default JEPA detector needs 0.9 hours for the 200 multivariate and 1.7 hours for the 870 univariate series on one shared H100. The wrapper with `KNN` needs 1.1 and 0.6 hours on eight CPU threads and with `AutoEncoder` 1.7 and 2.7 hours on two. `LSTMAD` needs 17 and 30 hours, `AnomalyTransformer` 12 and 22. `MatrixProfile`, `KShape` and `SAND` need 106, 48 and 37 hours for the multivariate series they finished. The numbers are from a shared machine and are orders of magnitude. The whole run took about seven hours of wall time.

**What this means for the library question.** At its defaults the time-series JEPA detector would not be the strongest time-series detector in PyOD on this benchmark. PyOD's wrapper around `KNN`, `AutoEncoder` or `LOF` is ahead of it on both sets, by 0.07 to 0.14 VUS-PR, at a similar cost and without a GPU. It is ahead of `AnomalyTransformer` and `SAND` on both sets, and of PyOD's other subsequence detectors on the multivariate series. The limits are those of the plan: one seed, class defaults on both sides with no tuning, one benchmark, VUS-PR as the tested measure, and 52 runs stopped at four hours.

#### What ran. Scored: series with a score vector. Time limit: runs stopped at the limit of the plan. Non-finite: series whose score vector has NaN or infinite values; constant: series whose score is the same at every timestamp after those are replaced (it then ranks nothing). Seconds: fitting plus scoring one series, completed runs.

| detector | M: scored | M: time limit / other error | M: non-finite / constant score | M: seconds, median / max | M: memory, max (GB) | U: scored | U: time limit / other error | U: non-finite / constant score | U: seconds, median / max | U: memory, max (GB) |
|---|---|---|---|---|---|---|---|---|---|---|
| `TimeSeriesOD` + `IForest` | 200 of 200 | 0 / 0 | 0 / 0 | 4 / 43 | 13 | 870 of 870 | 0 / 0 | 0 / 3 | 1 / 47 | 1 |
| `TimeSeriesOD` + `KNN` | 200 of 200 | 0 / 0 | 0 / 0 | 6 / 155 | 9 | 870 of 870 | 0 / 0 | 0 / 0 | 1 / 74 | 1 |
| `TimeSeriesOD` + `PCA` | 200 of 200 | 0 / 0 | 0 / 0 | 13 / 2522 | 27 | 870 of 870 | 0 / 0 | 0 / 3 | 1 / 46 | 2 |
| `TimeSeriesOD` + `AutoEncoder` | 200 of 200 | 0 / 0 | 0 / 0 | 22 / 99 | 9 | 870 of 870 | 0 / 0 | 0 / 0 | 7 / 109 | 1 |
| `TimeSeriesOD` + `LOF` | 200 of 200 | 0 / 0 | 0 / 0 | 7 / 151 | 9 | 870 of 870 | 0 / 0 | 0 / 0 | 1 / 72 | 2 |
| `TimeSeriesOD` + `HBOS` | 200 of 200 | 0 / 0 | 0 / 0 | 12 / 90 | 16 | 870 of 870 | 0 / 0 | 0 / 3 | 3 / 50 | 1 |
| `TimeSeriesOD` + `ECOD` | 200 of 200 | 0 / 0 | 0 / 0 | 26 / 402 | 67 | 870 of 870 | 0 / 0 | 0 / 0 | 1 / 63 | 4 |
| `TimeSeriesOD` + `COPOD` | 200 of 200 | 0 / 0 | 0 / 0 | 26 / 399 | 67 | 870 of 870 | 0 / 0 | 0 / 0 | 1 / 64 | 4 |
| `LSTMAD` | 200 of 200 | 0 / 0 | 0 / 0 | 119 / 1562 | 32 | 870 of 870 | 0 / 0 | 0 / 0 | 37 / 1561 | 36 |
| `AnomalyTransformer` | 200 of 200 | 0 / 0 | 0 / 0 | 84 / 842 | 25 | 870 of 870 | 0 / 0 | 0 / 0 | 24 / 900 | 3 |
| `MatrixProfile` | 161 of 200 | 39 / 0 | 105 / 75 | 509 / 14194 | 1 | 859 of 870 | 11 / 0 | 43 / 3 | 2 / 12672 | 1 |
| `SpectralResidual` | 200 of 200 | 0 / 0 | 0 / 0 | 0 / 8 | 2 | 870 of 870 | 0 / 0 | 0 / 0 | 0 / 1 | 1 |
| `KShape` | 198 of 200 | 2 / 0 | 0 / 0 | 519 / 9254 | 2 | 870 of 870 | 0 / 0 | 0 / 0 | 8 / 898 | 2 |
| `SAND` | 200 of 200 | 0 / 0 | 0 / 0 | 265 / 5989 | 2 | 870 of 870 | 0 / 0 | 0 / 0 | 7 / 270 | 2 |

#### The 28 tests of the plan: A = the default JEPA detector (`lejepa`, trained, `pred`), B = a PyOD detector at its class defaults; VUS-PR on the series B scored (two-sided Wilcoxon signed-rank over series, Holm over the 28; CI: bootstrap over series)

|  | set | PyOD detector (B) | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm) | reading |
|---|---|---|---|---|---|---|---|---|---|
| 1 | multivariate (200) | `TimeSeriesOD` + `IForest` | 200 | 0.352 / 0.353 | -0.001 [-0.033, +0.032] | 102 / 98 | 0.814 | 1.000 | not separated |
| 2 | multivariate (200) | `TimeSeriesOD` + `KNN` | 200 | 0.352 / 0.452 | -0.100 [-0.136, -0.065] | 57 / 143 | <0.001 | <0.001 | JEPA behind |
| 3 | multivariate (200) | `TimeSeriesOD` + `PCA` | 200 | 0.352 / 0.408 | -0.056 [-0.086, -0.027] | 87 / 113 | 0.003 | 0.031 | JEPA behind |
| 4 | multivariate (200) | `TimeSeriesOD` + `AutoEncoder` | 200 | 0.352 / 0.440 | -0.088 [-0.119, -0.059] | 84 / 116 | <0.001 | 0.001 | JEPA behind |
| 5 | multivariate (200) | `TimeSeriesOD` + `LOF` | 200 | 0.352 / 0.423 | -0.071 [-0.109, -0.033] | 79 / 121 | <0.001 | 0.007 | JEPA behind |
| 6 | multivariate (200) | `TimeSeriesOD` + `HBOS` | 200 | 0.352 / 0.361 | -0.009 [-0.046, +0.028] | 93 / 107 | 0.239 | 0.956 | not separated |
| 7 | multivariate (200) | `TimeSeriesOD` + `ECOD` | 200 | 0.352 / 0.406 | -0.054 [-0.088, -0.022] | 100 / 100 | 0.020 | 0.158 | not separated |
| 8 | multivariate (200) | `TimeSeriesOD` + `COPOD` | 200 | 0.352 / 0.413 | -0.061 [-0.095, -0.028] | 83 / 117 | 0.003 | 0.031 | JEPA behind |
| 9 | multivariate (200) | `LSTMAD` | 200 | 0.352 / 0.329 | +0.023 [+0.002, +0.044] | 99 / 101 | 0.084 | 0.507 | not separated |
| 10 | multivariate (200) | `AnomalyTransformer` | 200 | 0.352 / 0.254 | +0.098 [+0.073, +0.124] | 127 / 73 | <0.001 | <0.001 | JEPA ahead |
| 11 | multivariate (200) | `MatrixProfile` | 161 | 0.423 / 0.197 | +0.227 [+0.184, +0.269] | 131 / 30 | <0.001 | <0.001 | JEPA ahead |
| 12 | multivariate (200) | `SpectralResidual` | 200 | 0.352 / 0.237 | +0.115 [+0.085, +0.145] | 148 / 52 | <0.001 | <0.001 | JEPA ahead |
| 13 | multivariate (200) | `KShape` | 198 | 0.354 / 0.241 | +0.113 [+0.078, +0.148] | 134 / 64 | <0.001 | <0.001 | JEPA ahead |
| 14 | multivariate (200) | `SAND` | 200 | 0.352 / 0.226 | +0.126 [+0.091, +0.162] | 144 / 56 | <0.001 | <0.001 | JEPA ahead |
| 15 | univariate (870) | `TimeSeriesOD` + `IForest` | 870 | 0.267 / 0.217 | +0.050 [+0.033, +0.066] | 416 / 454 | 0.091 | 0.507 | not separated |
| 16 | univariate (870) | `TimeSeriesOD` + `KNN` | 870 | 0.267 / 0.404 | -0.138 [-0.160, -0.115] | 228 / 640 | <0.001 | <0.001 | JEPA behind |
| 17 | univariate (870) | `TimeSeriesOD` + `PCA` | 870 | 0.267 / 0.245 | +0.022 [+0.007, +0.037] | 414 / 454 | 0.600 | 1.000 | not separated |
| 18 | univariate (870) | `TimeSeriesOD` + `AutoEncoder` | 870 | 0.267 / 0.408 | -0.141 [-0.163, -0.119] | 235 / 635 | <0.001 | <0.001 | JEPA behind |
| 19 | univariate (870) | `TimeSeriesOD` + `LOF` | 870 | 0.267 / 0.372 | -0.106 [-0.130, -0.081] | 260 / 608 | <0.001 | <0.001 | JEPA behind |
| 20 | univariate (870) | `TimeSeriesOD` + `HBOS` | 870 | 0.267 / 0.199 | +0.067 [+0.051, +0.084] | 465 / 405 | <0.001 | <0.001 | JEPA ahead |
| 21 | univariate (870) | `TimeSeriesOD` + `ECOD` | 870 | 0.267 / 0.208 | +0.059 [+0.043, +0.075] | 488 / 382 | <0.001 | <0.001 | JEPA ahead |
| 22 | univariate (870) | `TimeSeriesOD` + `COPOD` | 870 | 0.267 / 0.222 | +0.045 [+0.029, +0.061] | 471 / 399 | <0.001 | 0.007 | JEPA ahead |
| 23 | univariate (870) | `LSTMAD` | 870 | 0.267 / 0.389 | -0.123 [-0.146, -0.099] | 312 / 555 | <0.001 | <0.001 | JEPA behind |
| 24 | univariate (870) | `AnomalyTransformer` | 870 | 0.267 / 0.168 | +0.099 [+0.081, +0.116] | 573 / 297 | <0.001 | <0.001 | JEPA ahead |
| 25 | univariate (870) | `MatrixProfile` | 859 | 0.269 / 0.240 | +0.030 [+0.004, +0.056] | 401 / 458 | 0.478 | 1.000 | not separated |
| 26 | univariate (870) | `SpectralResidual` | 870 | 0.267 / 0.366 | -0.099 [-0.126, -0.072] | 370 / 499 | <0.001 | <0.001 | JEPA behind |
| 27 | univariate (870) | `KShape` | 870 | 0.267 / 0.224 | +0.043 [+0.019, +0.067] | 436 / 434 | 0.024 | 0.168 | not separated |
| 28 | univariate (870) | `SAND` | 870 | 0.267 / 0.189 | +0.078 [+0.054, +0.102] | 466 / 404 | <0.001 | <0.001 | JEPA ahead |

#### Tally of the tests that are read (detectors that scored at least half of the series of a set)

| set | JEPA ahead | JEPA behind | not separated |
|---|---|---|---|
| multivariate | 5 | 5 | 4 |
| univariate | 5 | 5 | 4 |

#### Mean VUS-PR per list (in brackets: the number of series scored, when not all). The rows below the PyOD detectors are from Sections 7.9 and 7.10.

| detector | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest |
|---|---|---|---|---|---|
| `TimeSeriesOD` + `IForest` | 0.346 | 0.412 | 0.353 | 0.249 | 0.113 |
| `TimeSeriesOD` + `KNN` | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 |
| `TimeSeriesOD` + `PCA` | 0.404 | 0.444 | 0.402 | 0.339 | 0.119 |
| `TimeSeriesOD` + `AutoEncoder` | 0.430 | 0.532 | 0.512 | 0.478 | 0.324 |
| `TimeSeriesOD` + `LOF` | 0.414 | 0.505 | 0.474 | 0.434 | 0.291 |
| `TimeSeriesOD` + `HBOS` | 0.355 | 0.418 | 0.333 | 0.225 | 0.098 |
| `TimeSeriesOD` + `ECOD` | 0.404 | 0.431 | 0.357 | 0.260 | 0.093 |
| `TimeSeriesOD` + `COPOD` | 0.411 | 0.432 | 0.382 | 0.276 | 0.098 |
| `LSTMAD` | 0.324 | 0.380 | 0.399 | 0.358 | 0.385 |
| `AnomalyTransformer` | 0.253 | 0.268 | 0.227 | 0.207 | 0.120 |
| `MatrixProfile` | 0.192 (144) | 0.238 (17) | 0.288 (342) | 0.228 (47) | 0.205 (470) |
| `SpectralResidual` | 0.236 | 0.247 | 0.290 | 0.306 | 0.428 |
| `KShape` | 0.240 (179) | 0.254 (19) | 0.249 | 0.225 | 0.205 |
| `SAND` | 0.221 | 0.271 | 0.220 | 0.204 | 0.165 |
| JEPA default (`lejepa`, `pred`) | 0.351 | 0.363 | 0.378 | 0.337 | 0.177 |
| JEPA `lewm`, `pred` | 0.386 | 0.441 | 0.394 | 0.398 | 0.213 |
| JEPA `vicreg`, `pred` | 0.360 | 0.390 | 0.417 | 0.410 | 0.242 |
| JEPA default, `embed` | 0.353 | 0.373 | 0.461 | 0.449 | 0.432 |
| no network: raw patches, `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 |
| JEPA default, constant training channels at unit scale (Section 7.9) | 0.340 |  |  |  |  |
| TSB-AD's PCA / Sub-PCA, re-run with its tuned settings | 0.307 | 0.323 | 0.417 | 0.326 | 0.146 |

#### All nine measures, multivariate series (200), sorted by VUS-PR: the PyOD detectors that scored every series, and five rows of Sections 7.9 to 7.12. Among those 12 PyOD detectors and itself, the default JEPA detector is number 9 of 13. Not listed, because they did not score every series: `MatrixProfile` (161), `KShape` (198).

| detector | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|
| `TimeSeriesOD` + `KNN` | 0.452 | 0.769 | 0.418 | 0.747 | 0.470 | 0.577 | 0.515 | 0.470 | 0.848 |
| `TimeSeriesOD` + `AutoEncoder` | 0.440 | 0.764 | 0.400 | 0.745 | 0.460 | 0.553 | 0.494 | 0.409 | 0.833 |
| `TimeSeriesOD` + `LOF` | 0.423 | 0.774 | 0.384 | 0.755 | 0.440 | 0.569 | 0.498 | 0.409 | 0.839 |
| `TimeSeriesOD` + `COPOD` | 0.413 | 0.762 | 0.381 | 0.741 | 0.436 | 0.596 | 0.497 | 0.420 | 0.825 |
| `TimeSeriesOD` + `PCA` | 0.408 | 0.725 | 0.376 | 0.703 | 0.430 | 0.537 | 0.475 | 0.424 | 0.825 |
| `TimeSeriesOD` + `ECOD` | 0.406 | 0.766 | 0.376 | 0.744 | 0.430 | 0.616 | 0.503 | 0.403 | 0.830 |
| JEPA `lewm`, `pred` | 0.392 | 0.761 | 0.362 | 0.734 | 0.414 | 0.632 | 0.554 | 0.359 | 0.838 |
| JEPA `vicreg`, `pred` | 0.363 | 0.748 | 0.338 | 0.721 | 0.388 | 0.619 | 0.534 | 0.350 | 0.831 |
| `TimeSeriesOD` + `HBOS` | 0.361 | 0.734 | 0.328 | 0.711 | 0.381 | 0.555 | 0.460 | 0.381 | 0.812 |
| JEPA default, `embed` | 0.355 | 0.733 | 0.329 | 0.704 | 0.381 | 0.619 | 0.526 | 0.348 | 0.829 |
| `TimeSeriesOD` + `IForest` | 0.353 | 0.715 | 0.323 | 0.687 | 0.373 | 0.550 | 0.453 | 0.376 | 0.805 |
| **JEPA default (`lejepa`, `pred`)** | 0.352 | 0.740 | 0.326 | 0.713 | 0.378 | 0.616 | 0.520 | 0.341 | 0.828 |
| no network: raw patches, `embed` | 0.348 | 0.732 | 0.312 | 0.697 | 0.368 | 0.626 | 0.507 | 0.304 | 0.818 |
| `LSTMAD` | 0.329 | 0.740 | 0.295 | 0.685 | 0.359 | 0.673 | 0.582 | 0.341 | 0.858 |
| `AnomalyTransformer` | 0.254 | 0.704 | 0.210 | 0.630 | 0.270 | 0.643 | 0.452 | 0.176 | 0.810 |
| `SpectralResidual` | 0.237 | 0.709 | 0.229 | 0.667 | 0.285 | 0.906 | 0.508 | 0.264 | 0.813 |
| `SAND` | 0.226 | 0.655 | 0.174 | 0.605 | 0.244 | 0.448 | 0.304 | 0.196 | 0.775 |

Highest per measure: VUS-PR `TimeSeriesOD` + `KNN`; VUS-ROC `TimeSeriesOD` + `LOF`; AUC-PR `TimeSeriesOD` + `KNN`; AUC-ROC `TimeSeriesOD` + `LOF`; Standard-F1 `TimeSeriesOD` + `KNN`; PA-F1 `SpectralResidual`; Event-based-F1 `LSTMAD`; R-based-F1 `TimeSeriesOD` + `KNN`; Affiliation-F `LSTMAD`.

#### All nine measures, univariate series (870), sorted by VUS-PR: the PyOD detectors that scored every series, and five rows of Sections 7.9 to 7.12. Among those 13 PyOD detectors and itself, the default JEPA detector is number 6 of 14. Not listed, because they did not score every series: `MatrixProfile` (859).

| detector | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|
| no network: raw patches, `embed` | 0.508 | 0.841 | 0.446 | 0.802 | 0.486 | 0.703 | 0.611 | 0.504 | 0.908 |
| JEPA default, `embed` | 0.445 | 0.838 | 0.417 | 0.808 | 0.449 | 0.653 | 0.566 | 0.481 | 0.886 |
| `TimeSeriesOD` + `AutoEncoder` | 0.408 | 0.839 | 0.278 | 0.818 | 0.343 | 0.435 | 0.386 | 0.328 | 0.876 |
| `TimeSeriesOD` + `KNN` | 0.404 | 0.846 | 0.315 | 0.828 | 0.374 | 0.456 | 0.415 | 0.356 | 0.882 |
| `LSTMAD` | 0.389 | 0.847 | 0.426 | 0.795 | 0.476 | 0.847 | 0.737 | 0.483 | 0.927 |
| `TimeSeriesOD` + `LOF` | 0.372 | 0.834 | 0.280 | 0.818 | 0.345 | 0.443 | 0.388 | 0.324 | 0.867 |
| `SpectralResidual` | 0.366 | 0.836 | 0.398 | 0.784 | 0.452 | 0.871 | 0.703 | 0.480 | 0.898 |
| JEPA `vicreg`, `pred` | 0.322 | 0.817 | 0.311 | 0.777 | 0.349 | 0.551 | 0.461 | 0.387 | 0.846 |
| JEPA `lewm`, `pred` | 0.296 | 0.818 | 0.272 | 0.772 | 0.320 | 0.557 | 0.464 | 0.347 | 0.844 |
| **JEPA default (`lejepa`, `pred`)** | 0.267 | 0.791 | 0.255 | 0.746 | 0.295 | 0.493 | 0.395 | 0.341 | 0.821 |
| `TimeSeriesOD` + `PCA` | 0.245 | 0.694 | 0.205 | 0.662 | 0.244 | 0.303 | 0.266 | 0.234 | 0.801 |
| `KShape` | 0.224 | 0.741 | 0.115 | 0.688 | 0.167 | 0.271 | 0.204 | 0.153 | 0.804 |
| `TimeSeriesOD` + `COPOD` | 0.222 | 0.679 | 0.182 | 0.648 | 0.216 | 0.287 | 0.249 | 0.221 | 0.782 |
| `TimeSeriesOD` + `IForest` | 0.217 | 0.715 | 0.174 | 0.687 | 0.212 | 0.283 | 0.239 | 0.205 | 0.791 |
| `TimeSeriesOD` + `ECOD` | 0.208 | 0.664 | 0.174 | 0.633 | 0.211 | 0.288 | 0.240 | 0.206 | 0.776 |
| `TimeSeriesOD` + `HBOS` | 0.199 | 0.676 | 0.159 | 0.644 | 0.196 | 0.256 | 0.215 | 0.185 | 0.776 |
| `SAND` | 0.189 | 0.691 | 0.097 | 0.631 | 0.146 | 0.257 | 0.182 | 0.139 | 0.785 |
| `AnomalyTransformer` | 0.168 | 0.739 | 0.141 | 0.639 | 0.198 | 0.561 | 0.377 | 0.191 | 0.806 |

Highest per measure: VUS-PR no network: raw patches, `embed`; VUS-ROC `LSTMAD`; AUC-PR no network: raw patches, `embed`; AUC-ROC `TimeSeriesOD` + `KNN`; Standard-F1 no network: raw patches, `embed`; PA-F1 `SpectralResidual`; Event-based-F1 `LSTMAD`; R-based-F1 no network: raw patches, `embed`; Affiliation-F `LSTMAD`.

#### Not a test: the PyOD class at its defaults next to the column of the same algorithm in TSB-AD's published table (TSB-AD's own implementation, with the settings it tuned on its tuning lists; evaluation lists only, the series the PyOD class scored)

| list | PyOD class, defaults | published column | series | PyOD / published | difference | PyOD better / worse | JEPA default on the same series |
|---|---|---|---|---|---|---|---|
| M-Eva | `TimeSeriesOD` + `IForest` | IForest | 180 | 0.346 / 0.203 | +0.144 | 120 / 60 | 0.351 |
| M-Eva | `TimeSeriesOD` + `KNN` | KNN | 180 | 0.445 / 0.184 | +0.262 | 149 / 31 | 0.351 |
| M-Eva | `TimeSeriesOD` + `PCA` | PCA | 180 | 0.404 / 0.310 | +0.095 | 120 / 60 | 0.351 |
| M-Eva | `TimeSeriesOD` + `AutoEncoder` | AutoEncoder | 180 | 0.430 / 0.295 | +0.135 | 105 / 75 | 0.351 |
| M-Eva | `TimeSeriesOD` + `LOF` | LOF | 180 | 0.414 / 0.139 | +0.275 | 149 / 31 | 0.351 |
| M-Eva | `TimeSeriesOD` + `HBOS` | HBOS | 180 | 0.355 / 0.190 | +0.165 | 125 / 55 | 0.351 |
| M-Eva | `TimeSeriesOD` + `COPOD` | COPOD | 180 | 0.411 / 0.203 | +0.208 | 131 / 49 | 0.351 |
| M-Eva | `LSTMAD` | LSTMAD | 180 | 0.324 / 0.307 | +0.017 | 109 / 71 | 0.351 |
| M-Eva | `AnomalyTransformer` | AnomalyTransformer | 180 | 0.253 / 0.118 | +0.134 | 125 / 55 | 0.351 |
| U-Eva | `TimeSeriesOD` + `IForest` | Sub-IForest | 350 | 0.353 / 0.223 | +0.130 | 238 / 112 | 0.378 |
| U-Eva | `TimeSeriesOD` + `KNN` | Sub-KNN | 350 | 0.541 / 0.350 | +0.191 | 249 / 101 | 0.378 |
| U-Eva | `TimeSeriesOD` + `PCA` | Sub-PCA | 350 | 0.402 / 0.423 | -0.021 | 198 / 152 | 0.378 |
| U-Eva | `TimeSeriesOD` + `AutoEncoder` | AutoEncoder | 350 | 0.512 / 0.261 | +0.251 | 291 / 59 | 0.378 |
| U-Eva | `TimeSeriesOD` + `LOF` | Sub-LOF | 350 | 0.474 / 0.253 | +0.221 | 246 / 104 | 0.378 |
| U-Eva | `TimeSeriesOD` + `HBOS` | Sub-HBOS | 350 | 0.333 / 0.228 | +0.104 | 224 / 126 | 0.378 |
| U-Eva | `LSTMAD` | LSTMAD | 350 | 0.399 / 0.325 | +0.074 | 232 / 109 | 0.378 |
| U-Eva | `AnomalyTransformer` | AnomalyTransformer | 350 | 0.227 / 0.120 | +0.108 | 265 / 85 | 0.378 |
| U-Eva | `MatrixProfile` | MatrixProfile | 342 | 0.288 / 0.350 | -0.061 | 169 / 173 | 0.385 |
| U-Eva | `SpectralResidual` | SR | 350 | 0.290 / 0.324 | -0.034 | 147 / 191 | 0.378 |
| U-Eva | `KShape` | KShapeAD | 350 | 0.249 / 0.401 | -0.152 | 149 / 201 | 0.378 |
| U-Eva | `SAND` | SAND | 350 | 0.220 / 0.344 | -0.124 | 156 / 194 | 0.378 |

#### Mean VUS-PR per source dataset, multivariate series (the lists pooled; a PyOD mean is over the series of the dataset the detector scored; of 14 PyOD detectors)

| dataset | series | JEPA default | best PyOD detector of the dataset | PyOD detectors above the JEPA default | IForest | KNN | PCA | AutoEncoder | LOF | HBOS | ECOD | COPOD | LSTMAD | AnomalyTransformer | MatrixProfile | SpectralResidual | KShape | SAND |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.586 (KNN) | 9 | 0.341 | 0.586 | 0.381 | 0.509 | 0.554 | 0.311 | 0.349 | 0.332 | 0.225 | 0.126 | 0.147 | 0.096 | 0.149 | 0.119 |
| Exathlon | 27 | 0.898 | 0.998 (HBOS) | 6 | 0.992 | 0.902 | 0.902 | 0.843 | 0.870 | 0.998 | 0.978 | 0.994 | 0.826 | 0.815 | 0.439 | 0.637 | 0.658 | 0.621 |
| SMAP | 27 | 0.286 | 0.510 (AutoEncoder) | 5 | 0.173 | 0.410 | 0.397 | 0.510 | 0.278 | 0.204 | 0.309 | 0.309 | 0.212 | 0.100 | 0.035 | 0.118 | 0.168 | 0.179 |
| GHL | 25 | 0.015 | 0.038 (COPOD) | 10 | 0.024 | 0.028 | 0.015 | 0.016 | 0.019 | 0.036 | 0.026 | 0.038 | 0.025 | 0.020 |  | 0.010 | 0.013 | 0.012 |
| SMD | 22 | 0.434 | 0.458 (PCA) | 3 | 0.267 | 0.457 | 0.458 | 0.405 | 0.437 | 0.181 | 0.221 | 0.235 | 0.400 | 0.170 | 0.048 | 0.263 | 0.158 | 0.130 |
| MSL | 16 | 0.399 | 0.559 (COPOD) | 4 | 0.231 | 0.390 | 0.390 | 0.429 | 0.421 | 0.378 | 0.536 | 0.559 | 0.325 | 0.204 | 0.072 | 0.101 | 0.225 | 0.140 |
| MITDB | 13 | 0.074 | 0.282 (LOF) | 10 | 0.127 | 0.241 | 0.140 | 0.224 | 0.282 | 0.158 | 0.158 | 0.144 | 0.104 | 0.080 | 0.073 | 0.038 | 0.038 | 0.043 |
| TAO | 13 | 0.841 | 0.999 (SpectralResidual) | 1 | 0.772 | 0.774 | 0.775 | 0.779 | 0.767 | 0.777 | 0.758 | 0.766 | 0.739 | 0.719 | 0.715 | 0.999 | 0.686 | 0.689 |
| OPPORTUNITY | 8 | 0.128 | 0.755 (COPOD) | 10 | 0.272 | 0.155 | 0.163 | 0.130 | 0.141 | 0.342 | 0.632 | 0.755 | 0.122 | 0.125 | 0.042 | 0.045 | 0.200 | 0.209 |
| CATSv2 | 6 | 0.161 | 0.148 (AutoEncoder) | 0 | 0.063 | 0.139 | 0.127 | 0.148 | 0.103 | 0.052 | 0.084 | 0.081 | 0.136 | 0.098 | 0.022 | 0.079 | 0.063 | 0.065 |
| LTDB | 5 | 0.295 | 0.617 (AutoEncoder) | 11 | 0.512 | 0.608 | 0.496 | 0.617 | 0.605 | 0.514 | 0.545 | 0.489 | 0.371 | 0.269 | 0.341 | 0.224 | 0.277 | 0.361 |
| SWaT | 2 | 0.357 | 0.454 (AnomalyTransformer) | 12 | 0.401 | 0.403 | 0.393 | 0.358 | 0.399 | 0.400 | 0.418 | 0.365 | 0.430 | 0.454 | 0.154 | 0.135 | 0.400 | 0.392 |
| CreditCard | 1 | 0.123 | 0.108 (SpectralResidual) | 0 | 0.048 | 0.056 | 0.057 | 0.057 | 0.057 | 0.042 | 0.055 | 0.056 | 0.074 | 0.022 |  | 0.108 | 0.020 | 0.020 |
| PSM | 1 | 0.197 | 0.262 (LOF) | 4 | 0.183 | 0.217 | 0.183 | 0.210 | 0.262 | 0.170 | 0.155 | 0.166 | 0.245 | 0.189 |  | 0.151 |  | 0.131 |
| Genesis | 1 | 0.030 | 0.084 (KNN) | 6 | 0.013 | 0.084 | 0.011 | 0.042 | 0.022 | 0.010 | 0.033 | 0.012 | 0.056 | 0.074 | 0.010 | 0.047 | 0.008 | 0.023 |
| GECCO | 1 | 0.039 | 0.219 (SpectralResidual) | 11 | 0.081 | 0.047 | 0.046 | 0.065 | 0.049 | 0.051 | 0.088 | 0.086 | 0.050 | 0.071 | 0.026 | 0.219 | 0.024 | 0.023 |
| Daphnet | 1 | 0.438 | 0.525 (PCA) | 2 | 0.466 | 0.390 | 0.525 | 0.365 | 0.059 | 0.404 | 0.250 | 0.281 | 0.356 | 0.175 | 0.038 | 0.249 | 0.036 | 0.085 |

#### Mean VUS-PR per source dataset, univariate series (the lists pooled; a PyOD mean is over the series of the dataset the detector scored; of 14 PyOD detectors)

| dataset | series | JEPA default | best PyOD detector of the dataset | PyOD detectors above the JEPA default | IForest | KNN | PCA | AutoEncoder | LOF | HBOS | ECOD | COPOD | LSTMAD | AnomalyTransformer | MatrixProfile | SpectralResidual | KShape | SAND |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.720 (SpectralResidual) | 6 | 0.113 | 0.158 | 0.112 | 0.298 | 0.162 | 0.102 | 0.095 | 0.094 | 0.621 | 0.184 | 0.245 | 0.720 | 0.285 | 0.232 |
| UCR | 228 | 0.036 | 0.414 (KNN) | 13 | 0.095 | 0.414 | 0.104 | 0.283 | 0.399 | 0.095 | 0.083 | 0.106 | 0.105 | 0.025 | 0.242 | 0.084 | 0.155 | 0.122 |
| WSD | 111 | 0.265 | 0.435 (AutoEncoder) | 3 | 0.067 | 0.380 | 0.109 | 0.435 | 0.368 | 0.035 | 0.052 | 0.042 | 0.257 | 0.088 | 0.020 | 0.210 | 0.046 | 0.029 |
| SMD | 38 | 0.506 | 0.791 (AutoEncoder) | 4 | 0.416 | 0.741 | 0.552 | 0.791 | 0.605 | 0.297 | 0.385 | 0.431 | 0.475 | 0.179 | 0.069 | 0.380 | 0.080 | 0.083 |
| Exathlon | 32 | 0.923 | 0.965 (COPOD) | 7 | 0.954 | 0.955 | 0.953 | 0.948 | 0.840 | 0.937 | 0.940 | 0.965 | 0.799 | 0.554 | 0.548 | 0.469 | 0.493 | 0.405 |
| OPPORTUNITY | 29 | 0.804 | 0.876 (COPOD) | 2 | 0.632 | 0.676 | 0.816 | 0.454 | 0.333 | 0.658 | 0.654 | 0.876 | 0.474 | 0.492 | 0.343 | 0.058 | 0.338 | 0.288 |
| NAB | 28 | 0.276 | 0.537 (KNN) | 8 | 0.394 | 0.537 | 0.484 | 0.496 | 0.472 | 0.363 | 0.355 | 0.370 | 0.196 | 0.192 | 0.246 | 0.170 | 0.244 | 0.234 |
| Stock | 20 | 0.719 | 0.973 (LSTMAD) | 2 | 0.597 | 0.599 | 0.598 | 0.599 | 0.597 | 0.558 | 0.563 | 0.561 | 0.973 | 0.636 | 0.503 | 0.971 | 0.494 | 0.506 |
| SVDB | 20 | 0.128 | 0.667 (LOF) | 9 | 0.326 | 0.641 | 0.348 | 0.559 | 0.667 | 0.293 | 0.320 | 0.280 | 0.201 | 0.104 | 0.124 | 0.074 | 0.114 | 0.080 |
| SMAP | 19 | 0.448 | 0.774 (AutoEncoder) | 6 | 0.283 | 0.666 | 0.458 | 0.774 | 0.558 | 0.281 | 0.522 | 0.529 | 0.270 | 0.176 | 0.338 | 0.340 | 0.354 | 0.345 |
| IOPS | 17 | 0.375 | 0.348 (AutoEncoder) | 0 | 0.133 | 0.306 | 0.176 | 0.348 | 0.334 | 0.111 | 0.141 | 0.117 | 0.281 | 0.118 | 0.099 | 0.210 | 0.105 | 0.075 |
| TODS | 15 | 0.487 | 0.764 (MatrixProfile) | 13 | 0.671 | 0.663 | 0.610 | 0.685 | 0.665 | 0.564 | 0.599 | 0.558 | 0.754 | 0.486 | 0.764 | 0.693 | 0.704 | 0.637 |
| NEK | 9 | 0.947 | 0.704 (PCA) | 0 | 0.692 | 0.692 | 0.704 | 0.619 | 0.603 | 0.659 | 0.587 | 0.635 | 0.606 | 0.329 | 0.314 | 0.313 | 0.343 | 0.279 |
| MSL | 9 | 0.388 | 0.557 (AutoEncoder) | 6 | 0.294 | 0.542 | 0.478 | 0.557 | 0.533 | 0.338 | 0.478 | 0.520 | 0.291 | 0.151 | 0.247 | 0.278 | 0.193 | 0.131 |
| MGAB | 9 | 0.008 | 0.425 (LOF) | 5 | 0.005 | 0.366 | 0.006 | 0.130 | 0.425 | 0.004 | 0.004 | 0.004 | 0.068 | 0.006 | 0.308 | 0.006 | 0.005 | 0.008 |
| LTDB | 9 | 0.316 | 0.614 (KNN) | 11 | 0.535 | 0.614 | 0.485 | 0.579 | 0.588 | 0.551 | 0.541 | 0.506 | 0.370 | 0.295 | 0.385 | 0.264 | 0.299 | 0.402 |
| MITDB | 8 | 0.101 | 0.269 (LOF) | 9 | 0.166 | 0.269 | 0.185 | 0.230 | 0.269 | 0.163 | 0.169 | 0.163 | 0.103 | 0.092 |  | 0.058 | 0.065 | 0.065 |
| SED | 3 | 0.048 | 0.932 (KShape) | 12 | 0.053 | 0.870 | 0.043 | 0.382 | 0.467 | 0.042 | 0.055 | 0.074 | 0.240 | 0.086 | 0.859 | 0.081 | 0.932 | 0.869 |
| TAO | 3 | 0.911 | 0.996 (SpectralResidual) | 3 | 0.776 | 0.776 | 0.775 | 0.776 | 0.740 | 0.745 | 0.715 | 0.717 | 0.995 | 0.914 | 0.700 | 0.996 | 0.692 | 0.707 |
| CATSv2 | 1 | 0.259 | 0.390 (KNN) | 7 | 0.100 | 0.390 | 0.262 | 0.297 | 0.386 | 0.108 | 0.103 | 0.110 | 0.312 | 0.100 | 0.306 | 0.235 | 0.248 | 0.263 |
| SWaT | 1 | 0.428 | 0.693 (LSTMAD) | 2 | 0.268 | 0.303 | 0.369 | 0.282 | 0.253 | 0.287 | 0.285 | 0.307 | 0.693 | 0.521 | 0.201 | 0.100 | 0.205 | 0.203 |
| Daphnet | 1 | 0.462 | 0.545 (KNN) | 4 | 0.532 | 0.545 | 0.479 | 0.544 | 0.280 | 0.270 | 0.416 | 0.373 | 0.403 | 0.105 | 0.036 | 0.247 | 0.044 | 0.123 |
| Power | 1 | 0.074 | 0.225 (KShape) | 14 | 0.114 | 0.078 | 0.083 | 0.088 | 0.121 | 0.076 | 0.129 | 0.078 | 0.092 | 0.140 | 0.148 | 0.091 | 0.225 | 0.142 |

#### Seconds to fit and score one series (completed runs only, so a detector that was stopped on long series looks faster than it is). The PyOD detectors ran on CPU threads (`AnomalyTransformer` on a shared H100), several at a time on a shared machine; the numbers are orders of magnitude, not a benchmark of speed.

| detector | M: median | M: mean | M: max | M: hours in all | U: median | U: mean | U: max | U: hours in all |
|---|---|---|---|---|---|---|---|---|
| JEPA default (one shared H100) | 9.8 | 15.5 | 58 | 0.9 | 2.5 | 7.2 | 79 | 1.7 |
| `TimeSeriesOD` + `IForest` | 4.2 | 7.7 | 43 | 0.4 | 0.8 | 2.4 | 47 | 0.6 |
| `TimeSeriesOD` + `KNN` | 6.3 | 20.0 | 155 | 1.1 | 0.6 | 2.7 | 74 | 0.6 |
| `TimeSeriesOD` + `PCA` | 13.4 | 73.0 | 2522 | 4.1 | 0.6 | 2.0 | 46 | 0.5 |
| `TimeSeriesOD` + `AutoEncoder` | 21.9 | 29.9 | 99 | 1.7 | 6.6 | 11.2 | 109 | 2.7 |
| `TimeSeriesOD` + `LOF` | 7.0 | 20.5 | 151 | 1.1 | 0.7 | 2.7 | 72 | 0.7 |
| `TimeSeriesOD` + `HBOS` | 11.7 | 15.7 | 90 | 0.9 | 3.4 | 5.1 | 50 | 1.2 |
| `TimeSeriesOD` + `ECOD` | 26.5 | 43.5 | 402 | 2.4 | 1.4 | 3.8 | 63 | 0.9 |
| `TimeSeriesOD` + `COPOD` | 26.2 | 43.5 | 399 | 2.4 | 1.4 | 3.8 | 64 | 0.9 |
| `LSTMAD` | 119.2 | 301.1 | 1562 | 16.7 | 36.7 | 123.4 | 1561 | 29.8 |
| `AnomalyTransformer` | 84.0 | 218.9 | 842 | 12.2 | 23.6 | 92.4 | 900 | 22.3 |
| `MatrixProfile` | 509.2 | 2358.4 | 14194 | 105.5 | 2.1 | 188.1 | 12672 | 44.9 |
| `SpectralResidual` | 0.2 | 0.6 | 8 | 0.0 | 0.0 | 0.0 | 1 | 0.0 |
| `KShape` | 519.3 | 865.8 | 9254 | 47.6 | 7.9 | 48.7 | 898 | 11.8 |
| `SAND` | 265.1 | 657.1 | 5989 | 36.5 | 6.7 | 21.4 | 270 | 5.2 |

#### Not in the plan: the same comparison on the timestamps after the training prefix only. 22 of the 200 multivariate series have labelled anomalies inside the training prefix and 0 have none after it; 177 of the 870 univariate series have labelled anomalies inside the training prefix and 6 have none after it (those are left out here). VUS-PR, A = the default JEPA detector; the scores are the stored ones, cut at the end of the prefix; p: two-sided Wilcoxon signed-rank, not corrected for the 28 comparisons.

| set | PyOD detector (B) | series | whole series: A / B | whole series: A − B | after the prefix: A / B | after the prefix: A − B | after the prefix: A / B better | p (not corrected) | same sign |
|---|---|---|---|---|---|---|---|---|---|
| multivariate | `TimeSeriesOD` + `IForest` | 200 | 0.352 / 0.353 | -0.001 | 0.364 / 0.365 | -0.001 | 95 / 105 | 0.435 | yes |
| multivariate | `TimeSeriesOD` + `KNN` | 200 | 0.352 / 0.452 | -0.100 | 0.364 / 0.464 | -0.100 | 55 / 145 | <0.001 | yes |
| multivariate | `TimeSeriesOD` + `PCA` | 200 | 0.352 / 0.408 | -0.056 | 0.364 / 0.419 | -0.055 | 82 / 118 | 0.001 | yes |
| multivariate | `TimeSeriesOD` + `AutoEncoder` | 200 | 0.352 / 0.440 | -0.088 | 0.364 / 0.445 | -0.082 | 83 / 117 | <0.001 | yes |
| multivariate | `TimeSeriesOD` + `LOF` | 200 | 0.352 / 0.423 | -0.071 | 0.364 / 0.434 | -0.070 | 78 / 122 | <0.001 | yes |
| multivariate | `TimeSeriesOD` + `HBOS` | 200 | 0.352 / 0.361 | -0.009 | 0.364 / 0.371 | -0.007 | 89 / 111 | 0.194 | yes |
| multivariate | `TimeSeriesOD` + `ECOD` | 200 | 0.352 / 0.406 | -0.054 | 0.364 / 0.427 | -0.064 | 74 / 126 | <0.001 | yes |
| multivariate | `TimeSeriesOD` + `COPOD` | 200 | 0.352 / 0.413 | -0.061 | 0.364 / 0.436 | -0.072 | 68 / 132 | <0.001 | yes |
| multivariate | `LSTMAD` | 200 | 0.352 / 0.329 | +0.023 | 0.364 / 0.336 | +0.028 | 101 / 99 | 0.049 | yes |
| multivariate | `AnomalyTransformer` | 200 | 0.352 / 0.254 | +0.098 | 0.364 / 0.262 | +0.101 | 127 / 73 | <0.001 | yes |
| multivariate | `MatrixProfile` | 161 | 0.423 / 0.197 | +0.227 | 0.437 / 0.203 | +0.234 | 130 / 31 | <0.001 | yes |
| multivariate | `SpectralResidual` | 200 | 0.352 / 0.237 | +0.115 | 0.364 / 0.259 | +0.104 | 138 / 62 | <0.001 | yes |
| multivariate | `KShape` | 198 | 0.354 / 0.241 | +0.113 | 0.366 / 0.259 | +0.107 | 132 / 66 | <0.001 | yes |
| multivariate | `SAND` | 200 | 0.352 / 0.226 | +0.126 | 0.364 / 0.246 | +0.118 | 138 / 62 | <0.001 | yes |
| univariate | `TimeSeriesOD` + `IForest` | 864 | 0.267 / 0.217 | +0.050 | 0.282 / 0.229 | +0.053 | 418 / 446 | 0.044 | yes |
| univariate | `TimeSeriesOD` + `KNN` | 864 | 0.267 / 0.404 | -0.138 | 0.282 / 0.413 | -0.132 | 241 / 621 | <0.001 | yes |
| univariate | `TimeSeriesOD` + `PCA` | 864 | 0.267 / 0.245 | +0.022 | 0.282 / 0.254 | +0.028 | 422 / 440 | 0.250 | yes |
| univariate | `TimeSeriesOD` + `AutoEncoder` | 864 | 0.267 / 0.408 | -0.141 | 0.282 / 0.420 | -0.138 | 238 / 626 | <0.001 | yes |
| univariate | `TimeSeriesOD` + `LOF` | 864 | 0.267 / 0.372 | -0.106 | 0.282 / 0.381 | -0.100 | 272 / 590 | <0.001 | yes |
| univariate | `TimeSeriesOD` + `HBOS` | 864 | 0.267 / 0.199 | +0.067 | 0.282 / 0.210 | +0.072 | 465 / 399 | <0.001 | yes |
| univariate | `TimeSeriesOD` + `ECOD` | 864 | 0.267 / 0.208 | +0.059 | 0.282 / 0.221 | +0.060 | 434 / 429 | <0.001 | yes |
| univariate | `TimeSeriesOD` + `COPOD` | 864 | 0.267 / 0.222 | +0.045 | 0.282 / 0.235 | +0.047 | 447 / 416 | 0.002 | yes |
| univariate | `LSTMAD` | 864 | 0.267 / 0.389 | -0.123 | 0.282 / 0.417 | -0.135 | 307 / 555 | <0.001 | yes |
| univariate | `AnomalyTransformer` | 864 | 0.267 / 0.168 | +0.099 | 0.282 / 0.188 | +0.094 | 560 / 304 | <0.001 | yes |
| univariate | `MatrixProfile` | 853 | 0.269 / 0.240 | +0.030 | 0.284 / 0.256 | +0.029 | 400 / 453 | 0.471 | yes |
| univariate | `SpectralResidual` | 864 | 0.267 / 0.366 | -0.099 | 0.282 / 0.402 | -0.120 | 359 / 504 | <0.001 | yes |
| univariate | `KShape` | 864 | 0.267 / 0.224 | +0.043 | 0.282 / 0.235 | +0.046 | 436 / 428 | 0.011 | yes |
| univariate | `SAND` | 864 | 0.267 / 0.189 | +0.078 | 0.282 / 0.202 | +0.080 | 457 / 407 | <0.001 | yes |

#### Not in the plan: the ten tests in which the default JEPA detector is behind, by group of source datasets. Mean of A − B (VUS-PR), in brackets the number of series and on how many A / B is better.

| set | PyOD detector (B) | all series | ECG recordings (SVDB, MITDB, LTDB) | UCR | YAHOO | all other datasets |
|---|---|---|---|---|---|---|
| multivariate | `TimeSeriesOD` + `KNN` | -0.100 (200) | -0.341 (49; 0 / 49) |  |  | -0.022 (151; 57 / 94) |
| multivariate | `TimeSeriesOD` + `PCA` | -0.056 (200) | -0.173 (49; 10 / 39) |  |  | -0.018 (151; 77 / 74) |
| multivariate | `TimeSeriesOD` + `AutoEncoder` | -0.088 (200) | -0.288 (49; 3 / 46) |  |  | -0.023 (151; 81 / 70) |
| multivariate | `TimeSeriesOD` + `LOF` | -0.071 (200) | -0.331 (49; 0 / 49) |  |  | +0.013 (151; 79 / 72) |
| multivariate | `TimeSeriesOD` + `COPOD` | -0.061 (200) | -0.142 (49; 8 / 41) |  |  | -0.035 (151; 75 / 76) |
| univariate | `TimeSeriesOD` + `KNN` | -0.138 (870) | -0.386 (37; 1 / 36) | -0.378 (228; 11 / 217) | +0.057 (259; 97 / 162) | -0.098 (346; 119 / 225) |
| univariate | `TimeSeriesOD` + `AutoEncoder` | -0.141 (870) | -0.325 (37; 4 / 33) | -0.246 (228; 32 / 196) | -0.082 (259; 80 / 179) | -0.096 (346; 119 / 227) |
| univariate | `TimeSeriesOD` + `LOF` | -0.106 (870) | -0.394 (37; 1 / 36) | -0.363 (228; 14 / 214) | +0.054 (259; 96 / 163) | -0.025 (346; 149 / 195) |
| univariate | `LSTMAD` | -0.123 (870) | -0.053 (37; 8 / 29) | -0.068 (228; 65 / 163) | -0.406 (259; 40 / 217) | +0.046 (346; 199 / 146) |
| univariate | `SpectralResidual` | -0.099 (870) | +0.051 (37; 33 / 4) | -0.048 (228; 89 / 139) | -0.505 (259; 26 / 232) | +0.155 (346; 222 / 124) |

<!-- PYOD:END -->

<!-- UNIT:BEGIN -->

### 7.15 Why the default loses on ECG and UCR series: it scores one patch at a time

*Added 2026-11-29. Exploratory: no plan was fixed in advance and nothing in this section is a test.* Section 7.14 found the loss to PyOD's windowed detectors concentrated on the ECG recordings (SVDB, MITDB, LTDB) and the UCR series. This section looks for the cause.

**What the stored results already say.** On the 49 multivariate ECG recordings the default version has 0.156 with `pred` and 0.165 with `embed`, the untrained network 0.142 and 0.167, and the control without a network 0.151. The score type, the training and the network all leave the number where it is, so the cause is not in the network.

**Setup.** Two diagnostics.

* *Without a network, all 1070 series* (`benchmarks/diag_tsb_nonet.py`). The control "raw patches" of Section 7.9 and PyOD's `TimeSeriesOD` + `KNN` differ in three ways, which are varied one at a time: the length of the scored unit (10, 50 or 100 timestamps), the model of the training units (one Gaussian, or the distance to the 5th nearest training unit), and the aggregation over the units that cover a timestamp (mean or max). The input is standardised as in Section 7.14. Two cells are known results computed again: 50 timestamps with nearest neighbours and max is PyOD's `KNN` (mean difference per series 0.0004 and 0.0001), and 10 timestamps with the Gaussian and mean is the control (0.507 against 0.508 on the univariate series; 0.368 against 0.348 on the multivariate ones, where the control has the scaling of constant channels described in Section 7.9).
* *Inside the detector, a sample of 326 series* (`benchmarks/diag_tsb_window.py`): every ECG series (49 multivariate, 37 univariate) and 60 drawn at random of each other kind (UCR, YAHOO, other univariate, other multivariate). The detector is fitted as in Section 7.9. From the same network a whole window is then scored at once: the embeddings of its tokens, concatenated (640 numbers), against those of the windows of the training prefix, with a Gaussian or with nearest neighbours. Three runs: the defaults trained, the defaults untrained, and `window_size=100, patch_len=50` trained, which is two tokens of 50 timestamps. The `pred` score of the first run is the stored one of Section 7.9.

**Findings.**

1. **The cause is the unit that is scored.** The detector scores one token, a patch of 10 timestamps, at a time. Without a network, on the 49 multivariate ECG recordings, a Gaussian on units of 10 timestamps has 0.154, on units of 50 it has 0.324 and on units of 100 it has 0.444. Nearest neighbours in place of the Gaussian add 0.08 to 0.11 at every length (0.230, 0.410, 0.556), and max in place of mean a little more (0.588 at 100). The univariate ECG recordings go from 0.129 to 0.295 with the Gaussian and to 0.639 with nearest neighbours, and the 228 UCR series from 0.125 to 0.300 and 0.389. A heartbeat or a cycle of a UCR series is a hundred timestamps or more; ten timestamps of an abnormal beat look like a piece of a normal one.
2. **Inside the detector it is the same.** From the same trained network, on the multivariate ECG recordings, `embed` on single tokens has 0.165 and the Gaussian on whole windows 0.508; on the univariate ECG recordings 0.150 and 0.579; on the 60 UCR series 0.101 and 0.489. Nearest neighbours on whole windows have 0.553 to 0.592, 0.613 to 0.629 and 0.470 to 0.505. PyOD's `KNN` has 0.497, 0.554 and 0.498 on the same series. Nearest neighbours on single tokens stay low (0.257, 0.366, 0.263), so the unit matters more than the model.
3. **A setting the class already has recovers much of it.** With `window_size=100, patch_len=50` the `embed` score has 0.398, 0.421 and 0.373 on the three groups, and `pred` 0.358, 0.366 and 0.109.
4. **The price is paid on point anomalies.** On the 259 YAHOO series the short unit is the one that works: without a network the Gaussian has 0.806 on units of 10 timestamps and 0.502 on units of 100, and nearest neighbours with max on units of 50 have 0.158. Inside the detector, on the 60 sampled YAHOO series, `embed` has 0.651 on single tokens, 0.315 on whole windows and 0.430 with `patch_len=50`. No single unit serves both kinds of series.
5. **The period of a series says which unit fits it.** On the univariate series whose estimated period is at most 60 timestamps the unit of 10 is best (0.570 and 0.563, against 0.502 and 0.355 for the unit of 100); above 60 the unit of 100 is best (0.584 and 0.494 against 0.467 and 0.403). On the multivariate series the unit of 100 is better above a period of 60 (0.374 and 0.640 against 0.261 and 0.420), and below 60 there is no clear order (0.569 and 0.575 against 0.504 and 0.597). TSB-AD's own subsequence detectors take their window from that period; this detector and PyOD's wrapper use a fixed one.
6. **What the network adds once whole windows are scored.** With the Gaussian the embeddings are better than the raw windows on the ECG and UCR series (0.508 against 0.444, 0.579 against 0.295, 0.489 against 0.322), and most of that is there without training (0.471, 0.486, 0.436). Training adds 0.04 to 0.09 on the ECG, UCR and other univariate series and nothing on YAHOO and the other multivariate series. With nearest neighbours neither the network nor its training changes anything (0.553 trained, 0.558 untrained, 0.556 on the raw windows; 0.629, 0.640, 0.639; 0.505, 0.505, 0.505).
7. **Estimated effect on the whole sets.** With the kinds weighted by their number of series, the Gaussian on whole windows of the trained default network has 0.486 on the multivariate and 0.448 on the univariate series, and `embed` with `patch_len=50` has 0.460 and 0.456. The same estimate gives the default `pred` score 0.347 and 0.274 (0.352 and 0.267 on all series) and PyOD's `KNN` and `AutoEncoder` 0.447 and 0.458 on the multivariate and 0.405 and 0.411 on the univariate series. For the rows whose value on all series is known, the estimate is within 0.02 of it. These are estimates from a sample for cells that were picked after the results were seen.

**What this means.** The loss of Section 7.14 comes from how the classes turn embeddings into a score, one patch of 10 timestamps at a time, and not from the JEPA network or its training. Two remedies are in sight: a score of whole windows, or a longer `patch_len`. Both lose on point anomalies, so a default would need a combination with the token score or a rule tied to the period of the series. None of this is established: the cells were compared after the fact, the part inside the detector is a sample with one seed, and no series of TSB-AD are left that these choices have not seen. A claim would need a run on all 1070 series with the comparisons fixed first. The classes and their defaults were not changed.

#### Without a network, multivariate series (200): mean VUS-PR by kind of series. Unit: all sub-sequences of that many timestamps of the standardised series; Gaussian: Mahalanobis distance to the units of the training prefix; nearest neighbour: distance to the 5th nearest of them; mean or max over the units that cover a timestamp. ECG: SVDB, MITDB and LTDB. The row "50 timestamps, nearest neighbour, max" is PyOD's `TimeSeriesOD` + `KNN` computed again (mean absolute difference per series 0.0004, largest 0.029).

| score without a network | ECG (49) | other (151) | all (200) |
|---|---|---|---|
| 10 timestamps, Gaussian, mean | 0.154 | 0.438 | 0.368 |
| 10 timestamps, Gaussian, max | 0.165 | 0.446 | 0.377 |
| 10 timestamps, nearest neighbour, mean | 0.230 | 0.403 | 0.361 |
| 10 timestamps, nearest neighbour, max | 0.247 | 0.409 | 0.369 |
| 50 timestamps, Gaussian, mean | 0.324 | 0.478 | 0.440 |
| 50 timestamps, Gaussian, max | 0.377 | 0.476 | 0.452 |
| 50 timestamps, nearest neighbour, mean | 0.410 | 0.433 | 0.428 |
| 50 timestamps, nearest neighbour, max | 0.497 | 0.438 | 0.452 |
| 100 timestamps, Gaussian, mean | 0.444 | 0.472 | 0.465 |
| 100 timestamps, Gaussian, max | 0.486 | 0.448 | 0.458 |
| 100 timestamps, nearest neighbour, mean | 0.556 | 0.426 | 0.457 |
| 100 timestamps, nearest neighbour, max | 0.588 | 0.420 | 0.461 |
| JEPA default, `pred` (Section 7.9) | 0.156 | 0.416 | 0.352 |
| JEPA default, `embed` | 0.165 | 0.416 | 0.355 |
| control "raw patches" of Section 7.9 | 0.151 | 0.412 | 0.348 |
| PyOD `TimeSeriesOD` + `KNN` (Section 7.14) | 0.497 | 0.438 | 0.452 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.444 | 0.439 | 0.440 |

#### Without a network, univariate series (870): mean VUS-PR by kind of series. Unit: all sub-sequences of that many timestamps of the standardised series; Gaussian: Mahalanobis distance to the units of the training prefix; nearest neighbour: distance to the 5th nearest of them; mean or max over the units that cover a timestamp. ECG: SVDB, MITDB and LTDB. The row "50 timestamps, nearest neighbour, max" is PyOD's `TimeSeriesOD` + `KNN` computed again (mean absolute difference per series 0.0001, largest 0.030).

| score without a network | ECG (37) | UCR (228) | YAHOO (259) | other (346) | all (870) |
|---|---|---|---|---|---|
| 10 timestamps, Gaussian, mean | 0.129 | 0.125 | 0.806 | 0.575 | 0.507 |
| 10 timestamps, Gaussian, max | 0.133 | 0.163 | 0.678 | 0.593 | 0.486 |
| 10 timestamps, nearest neighbour, mean | 0.274 | 0.133 | 0.397 | 0.569 | 0.391 |
| 10 timestamps, nearest neighbour, max | 0.288 | 0.185 | 0.351 | 0.606 | 0.406 |
| 50 timestamps, Gaussian, mean | 0.187 | 0.246 | 0.594 | 0.605 | 0.490 |
| 50 timestamps, Gaussian, max | 0.224 | 0.286 | 0.365 | 0.558 | 0.415 |
| 50 timestamps, nearest neighbour, mean | 0.491 | 0.337 | 0.212 | 0.604 | 0.412 |
| 50 timestamps, nearest neighbour, max | 0.554 | 0.414 | 0.158 | 0.566 | 0.405 |
| 100 timestamps, Gaussian, mean | 0.295 | 0.300 | 0.502 | 0.580 | 0.471 |
| 100 timestamps, Gaussian, max | 0.354 | 0.315 | 0.242 | 0.497 | 0.367 |
| 100 timestamps, nearest neighbour, mean | 0.639 | 0.389 | 0.172 | 0.574 | 0.409 |
| 100 timestamps, nearest neighbour, max | 0.635 | 0.402 | 0.115 | 0.511 | 0.370 |
| JEPA default, `pred` (Section 7.9) | 0.168 | 0.036 | 0.215 | 0.468 | 0.267 |
| JEPA default, `embed` | 0.150 | 0.088 | 0.601 | 0.595 | 0.445 |
| control "raw patches" of Section 7.9 | 0.128 | 0.125 | 0.812 | 0.574 | 0.508 |
| PyOD `TimeSeriesOD` + `KNN` (Section 7.14) | 0.554 | 0.414 | 0.158 | 0.566 | 0.404 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.493 | 0.283 | 0.298 | 0.564 | 0.408 |

#### Without a network, multivariate series, by the period TSB-AD estimates for a series (the window of its VUS measures; 125 is also its value when it finds no period): mean VUS-PR for three unit lengths

| estimated period | series | 10, Gaussian, mean | 10, nearest neighbour, max | 50, Gaussian, mean | 50, nearest neighbour, max | 100, Gaussian, mean | 100, nearest neighbour, max | kinds |
|---|---|---|---|---|---|---|---|---|
| up to 15 | 37 | 0.504 | 0.546 | 0.558 | 0.587 | 0.569 | 0.553 | ECG 4, other 33 |
| 16 to 60 | 27 | 0.597 | 0.586 | 0.585 | 0.570 | 0.575 | 0.562 | ECG 1, other 26 |
| 61 to 130 | 115 | 0.261 | 0.253 | 0.349 | 0.363 | 0.374 | 0.377 | ECG 35, other 80 |
| over 130 | 21 | 0.420 | 0.413 | 0.544 | 0.552 | 0.640 | 0.629 | ECG 9, other 12 |

#### Without a network, univariate series, by the period TSB-AD estimates for a series (the window of its VUS measures; 125 is also its value when it finds no period): mean VUS-PR for three unit lengths

| estimated period | series | 10, Gaussian, mean | 10, nearest neighbour, max | 50, Gaussian, mean | 50, nearest neighbour, max | 100, Gaussian, mean | 100, nearest neighbour, max | kinds |
|---|---|---|---|---|---|---|---|---|
| up to 15 | 146 | 0.570 | 0.549 | 0.524 | 0.452 | 0.502 | 0.408 | UCR 5, YAHOO 16, other 125 |
| 16 to 60 | 312 | 0.563 | 0.363 | 0.429 | 0.297 | 0.355 | 0.232 | UCR 61, YAHOO 164, other 87 |
| 61 to 130 | 246 | 0.467 | 0.420 | 0.561 | 0.470 | 0.584 | 0.444 | ECG 28, UCR 69, YAHOO 39, other 110 |
| over 130 | 166 | 0.403 | 0.343 | 0.468 | 0.468 | 0.494 | 0.486 | ECG 9, UCR 93, YAHOO 40, other 24 |

#### Inside the detector, a sample of 109 multivariate series (every ECG series, 60 drawn of each other kind): mean VUS-PR. One token: the scores of the class, one patch at a time. Whole window: the embeddings of the tokens of a window, concatenated, against those of the windows of the training prefix. Last column: the kinds weighted by their number of series in the whole set, an estimate from the sample. The `pred` score of this run differs from the stored one of Section 7.9 by at most 0.0000.

| score | ECG (49) | other (60) | weighted to all 200 |
|---|---|---|---|
| default network, trained: `pred` (one token) | 0.156 | 0.409 | 0.347 |
| default network, trained: `embed` (one token, Gaussian) | 0.165 | 0.409 | 0.349 |
| default network, trained: one token, nearest neighbour, mean | 0.257 | 0.407 | 0.370 |
| default network, trained: whole window, Gaussian, mean | 0.508 | 0.479 | 0.486 |
| default network, trained: whole window, Gaussian, max | 0.537 | 0.460 | 0.479 |
| default network, trained: whole window, nearest neighbour, mean | 0.553 | 0.475 | 0.494 |
| default network, trained: whole window, nearest neighbour, max | 0.592 | 0.451 | 0.485 |
| default network, untrained: `pred` (one token) | 0.142 | 0.406 | 0.341 |
| default network, untrained: `embed` (one token, Gaussian) | 0.167 | 0.407 | 0.349 |
| default network, untrained: one token, nearest neighbour, mean | 0.209 | 0.405 | 0.357 |
| default network, untrained: whole window, Gaussian, mean | 0.471 | 0.480 | 0.478 |
| default network, untrained: whole window, Gaussian, max | 0.495 | 0.464 | 0.472 |
| default network, untrained: whole window, nearest neighbour, mean | 0.558 | 0.473 | 0.494 |
| default network, untrained: whole window, nearest neighbour, max | 0.600 | 0.448 | 0.485 |
| `window_size=100, patch_len=50`, trained: `pred` (one token) | 0.358 | 0.479 | 0.449 |
| `window_size=100, patch_len=50`, trained: `embed` (one token, Gaussian) | 0.398 | 0.481 | 0.460 |
| `window_size=100, patch_len=50`, trained: one token, nearest neighbour, mean | 0.372 | 0.476 | 0.450 |
| `window_size=100, patch_len=50`, trained: whole window, Gaussian, mean | 0.524 | 0.480 | 0.491 |
| `window_size=100, patch_len=50`, trained: whole window, Gaussian, max | 0.545 | 0.454 | 0.476 |
| `window_size=100, patch_len=50`, trained: whole window, nearest neighbour, mean | 0.570 | 0.475 | 0.498 |
| `window_size=100, patch_len=50`, trained: whole window, nearest neighbour, max | 0.600 | 0.444 | 0.482 |
| raw series, 100 timestamps, Gaussian, mean (same series) | 0.444 | 0.473 | 0.466 |
| raw series, 100 timestamps, nearest neighbour, mean (same series) | 0.556 | 0.424 | 0.456 |
| raw series, 100 timestamps, nearest neighbour, max (same series) | 0.588 | 0.429 | 0.468 |
| PyOD `TimeSeriesOD` + `KNN` (Section 7.14) (same series) | 0.497 | 0.430 | 0.447 |
| PyOD `TimeSeriesOD` + `AutoEncoder` (same series) | 0.444 | 0.462 | 0.458 |

#### Inside the detector, a sample of 217 univariate series (every ECG series, 60 drawn of each other kind): mean VUS-PR. One token: the scores of the class, one patch at a time. Whole window: the embeddings of the tokens of a window, concatenated, against those of the windows of the training prefix. Last column: the kinds weighted by their number of series in the whole set, an estimate from the sample. The `pred` score of this run differs from the stored one of Section 7.9 by at most 0.0000.

| score | ECG (37) | UCR (60) | YAHOO (60) | other (60) | weighted to all 870 |
|---|---|---|---|---|---|
| default network, trained: `pred` (one token) | 0.168 | 0.035 | 0.288 | 0.431 | 0.274 |
| default network, trained: `embed` (one token, Gaussian) | 0.150 | 0.101 | 0.651 | 0.544 | 0.443 |
| default network, trained: one token, nearest neighbour, mean | 0.366 | 0.263 | 0.401 | 0.498 | 0.402 |
| default network, trained: whole window, Gaussian, mean | 0.579 | 0.489 | 0.315 | 0.506 | 0.448 |
| default network, trained: whole window, Gaussian, max | 0.558 | 0.455 | 0.224 | 0.429 | 0.380 |
| default network, trained: whole window, nearest neighbour, mean | 0.629 | 0.505 | 0.198 | 0.473 | 0.406 |
| default network, trained: whole window, nearest neighbour, max | 0.613 | 0.470 | 0.140 | 0.412 | 0.355 |
| default network, untrained: `pred` (one token) | 0.158 | 0.025 | 0.272 | 0.352 | 0.234 |
| default network, untrained: `embed` (one token, Gaussian) | 0.151 | 0.101 | 0.651 | 0.548 | 0.445 |
| default network, untrained: one token, nearest neighbour, mean | 0.276 | 0.157 | 0.400 | 0.488 | 0.366 |
| default network, untrained: whole window, Gaussian, mean | 0.486 | 0.436 | 0.318 | 0.466 | 0.415 |
| default network, untrained: whole window, Gaussian, max | 0.478 | 0.427 | 0.218 | 0.411 | 0.361 |
| default network, untrained: whole window, nearest neighbour, mean | 0.640 | 0.505 | 0.196 | 0.488 | 0.412 |
| default network, untrained: whole window, nearest neighbour, max | 0.635 | 0.535 | 0.139 | 0.428 | 0.379 |
| `window_size=100, patch_len=50`, trained: `pred` (one token) | 0.366 | 0.109 | 0.173 | 0.434 | 0.268 |
| `window_size=100, patch_len=50`, trained: `embed` (one token, Gaussian) | 0.421 | 0.373 | 0.430 | 0.533 | 0.456 |
| `window_size=100, patch_len=50`, trained: one token, nearest neighbour, mean | 0.422 | 0.204 | 0.169 | 0.510 | 0.324 |
| `window_size=100, patch_len=50`, trained: whole window, Gaussian, mean | 0.590 | 0.504 | 0.318 | 0.521 | 0.459 |
| `window_size=100, patch_len=50`, trained: whole window, Gaussian, max | 0.573 | 0.481 | 0.207 | 0.443 | 0.388 |
| `window_size=100, patch_len=50`, trained: whole window, nearest neighbour, mean | 0.639 | 0.535 | 0.212 | 0.497 | 0.428 |
| `window_size=100, patch_len=50`, trained: whole window, nearest neighbour, max | 0.625 | 0.520 | 0.143 | 0.432 | 0.377 |
| raw series, 100 timestamps, Gaussian, mean (same series) | 0.295 | 0.322 | 0.536 | 0.511 | 0.460 |
| raw series, 100 timestamps, nearest neighbour, mean (same series) | 0.639 | 0.505 | 0.212 | 0.498 | 0.421 |
| raw series, 100 timestamps, nearest neighbour, max (same series) | 0.635 | 0.514 | 0.135 | 0.424 | 0.370 |
| PyOD `TimeSeriesOD` + `KNN` (Section 7.14) (same series) | 0.554 | 0.498 | 0.176 | 0.499 | 0.405 |
| PyOD `TimeSeriesOD` + `AutoEncoder` (same series) | 0.493 | 0.355 | 0.311 | 0.514 | 0.411 |

<!-- UNIT:END -->

<!-- WIN:BEGIN -->

### 7.16 Scores of whole windows on all of TSB-AD (version 0.6.0)

*Added 2026-11-29.* Section 7.15, which is exploratory, traced the loss on ECG and UCR series to the unit that is scored. This section adds a score of whole windows to `TSJEPAOD` and tests it on all 1070 series with the comparisons fixed first.

**Setup.** The plan is `results/tsb_window_plan.md` (commit 14c7fef); the script that computes the tests was committed (75a6dc1) before any result was read. Version 0.6.0 adds two values of `score`. `'window'` is the Mahalanobis distance of the embeddings of all tokens of a window, concatenated, to those of the windows of the training series; a timestamp gets the mean over the windows that cover it. `'multiscale'` is the mean of `embed` and `window` after standardising each. The fit of the network and the default `score='pred'` are unchanged. Four runs of every list: the defaults trained (A) and untrained (A0), and `patch_len=50`, which is two tokens of 50 timestamps, trained (B) and untrained (B0). Three candidates: **W** = `window` of run A, **MS** = `multiscale` of run A, **P50** = `embed` of run B, which needs no new code. The 26 tests: each candidate against the default detector, against PyOD's `TimeSeriesOD` with `KNN` and with `AutoEncoder` (the two leading detectors of Section 7.14) and against its untrained run, and W against a Gaussian on raw windows of 100 timestamps without a network; on the 200 multivariate and the 870 univariate series, Holm over the 26. The candidates were chosen after Section 7.15, which had computed W and P50 on a sample of 326 of these series; `multiscale` had not been computed on any of them. The plan therefore also reports every comparison on the 744 series outside that sample. The first start of the runs was stopped after about twenty minutes because every run used all processors of the shared machine, and was started again with four threads per run; the 183 series scored by then were kept.

**What ran.** All 20 runs of a list are complete: 4,280 fits, no failed series, no non-finite score. `pred` and `embed` of run A are the stored scores of Sections 7.9 and 7.10 (no series differs in VUS-PR), and W is the exploratory score of Section 7.15 on its sample (largest difference 0.003).

**Findings.**

1. **All three candidates are ahead of the default score on both sets** (6 tests of 6). On the multivariate series W has VUS-PR 0.472, MS 0.461 and P50 0.446 against 0.352; on the univariate series 0.459, 0.478 and 0.452 against 0.267. On the univariate series the gain is as large on the 653 series outside the sample (+0.18 to +0.20). On the multivariate series most of it comes from the ECG recordings, which were all in the sample: W gains 0.352 on the 49 ECG recordings and 0.044 on the 151 other series, and on the 91 multivariate series outside the sample the gain of the three candidates is +0.02 to +0.03 and not significant on its own.
2. **Against PyOD's two leading detectors: ahead on the univariate series, level on the multivariate ones.** On the univariate series all three are ahead of `TimeSeriesOD` with `KNN` (+0.047 to +0.073) and with `AutoEncoder` (+0.044 to +0.070), 6 tests of 6, and the 653 series outside the sample give the same. On the multivariate series W is ahead of `AutoEncoder` (+0.032) and not separated from `KNN` (+0.020); MS is separated from neither (+0.008 and +0.021); P50 is not separated from `AutoEncoder` and is behind `KNN`, with the same mean and fewer series won (67 against 133). By mean VUS-PR, W and MS are above all 12 PyOD detectors that scored every multivariate series, and all three are above all 13 on the univariate series.
3. **The network is not what does it.** W is not separated from the same Gaussian on raw windows of 100 timestamps, which has no network: 0.472 against 0.465 on the multivariate and 0.459 against 0.471 on the univariate series. On the 653 univariate series outside the sample the raw windows are ahead (0.027, p < 0.001 uncorrected). On the univariate series the Gaussian on raw patches of 10 timestamps of Section 7.9 still has the highest mean of all rows (0.508), through the YAHOO series.
4. **Training adds a little.** For W it adds 0.028 on the univariate series (ahead) and 0.008 on the multivariate ones (not separated). For MS it adds 0.011 and 0.006 (both ahead). For P50 it adds nothing (-0.002 and +0.002). On the 91 multivariate series outside the sample training adds nothing to any of the three.
5. **`multiscale` does not keep the point anomalies.** On the 259 YAHOO series `embed` has 0.601, `window` 0.279 and `multiscale` 0.332: the mean of the two standardised scores loses most of what `embed` has there. Its higher univariate mean than W comes from the 346 other series (0.642 against 0.586) and that small gain on YAHOO; on the ECG and UCR series it is below W (0.542 against 0.579, 0.383 against 0.450). The idea behind it, to have the strengths of both units, is not supported.
6. **A longer patch gets most of the gain with no new code.** `TSJEPAOD(patch_len=50, score='embed')` has 0.446 and 0.452. With that patch the `window` score is the same as with the default patch (0.470 and 0.460; no test).
7. **Other measures.** On the multivariate series W has the highest value of six of the nine measures among the rows compared (R-based-F1 shared with PyOD's `KNN`). On the univariate series MS has the highest VUS-ROC, AUC-PR, AUC-ROC, Standard-F1 and R-based-F1. PyOD's `LSTMAD` keeps the highest Event-based-F1 and Affiliation-F on both sets, and `SpectralResidual` the highest PA-F1.
8. **Expectations.** Of the 18 the plan wrote down from Section 7.15, 16 held. Not held: P50 was expected ahead of `KNN` in the mean on the multivariate series and is behind, and W was expected ahead of the raw windows on the multivariate series and is not separated from them.
9. **Cost.** Run A, with the Gaussian of the windows and a third scoring pass, took 0.61 hours to fit and 0.34 to score the multivariate series, against 0.58 and 0.28 for the stored default run, and 1.31 and 0.49 against 1.29 and 0.46 on the univariate series, with a peak of 0.6 GB of GPU memory.

**What this means.** For a user of the class: with `score='window'` the detector is far stronger on this benchmark than with the default `pred`, ahead of PyOD's leading windowed detectors on univariate series and level with them on multivariate ones, at about the cost of the default. It is blunt on point anomalies (YAHOO: 0.28 against 0.60 for `embed`), and `multiscale` does not repair that. For the question of this report: the gain comes from scoring a longer unit, and a Gaussian on raw windows without any network is not separated from it; training adds 0.01 to 0.03. The default was not changed, as the plan says. The limits: one seed, the default version only, the candidates were chosen after exploration on these series (326 of them with the same scores), the small benchmarks of Section 7.2 were not run with the new scores, and the rule that combines the two scores in `multiscale` was fixed without trying another.

#### What ran. Hours: the sum over the series of a set; ten runs shared four GPUs, and the first 183 series ran while the processors were oversubscribed, so the times are an upper bound.

| run | M: scored | M: failed | M: non-finite scores | M: hours to fit / to score | M: peak GPU memory (GB) | U: scored | U: failed | U: non-finite scores | U: hours to fit / to score | U: peak GPU memory (GB) |
|---|---|---|---|---|---|---|---|---|---|---|
| A: defaults, trained | 200 of 200 | 0 | 0 | 0.61 / 0.34 | 0.6 | 870 of 870 | 0 | 0 | 1.31 / 0.49 | 0.4 |
| A0: defaults, untrained | 200 of 200 | 0 | 0 | 0.04 / 0.30 | 0.5 | 870 of 870 | 0 | 0 | 0.07 / 0.40 | 0.3 |
| B: `patch_len=50`, trained | 200 of 200 | 0 | 0 | 0.19 / 0.18 | 0.5 | 870 of 870 | 0 | 0 | 0.40 / 0.19 | 0.1 |
| B0: `patch_len=50`, untrained | 200 of 200 | 0 | 0 | 0.02 / 0.12 | 0.4 | 870 of 870 | 0 | 0 | 0.02 / 0.13 | 0.0 |
| stored default run (Sections 7.9 and 7.10), two scores |  |  |  | 0.58 / 0.28 |  |  |  |  | 1.29 / 0.46 |  |

#### Checks: scores that should be equal to stored ones

| check | set | series | largest difference in VUS-PR | series that differ by more than 0.001 |
|---|---|---|---|---|
| `pred` of run A against the stored run | multivariate | 200 | 0.0000 | 0 |
| `embed` of run A against the stored run | multivariate | 200 | 0.0000 | 0 |
| `window` of run A against the exploratory score of Section 7.15 | multivariate | 109 | 0.0032 | 4 |
| `pred` of run A against the stored run | univariate | 870 | 0.0000 | 0 |
| `embed` of run A against the stored run | univariate | 870 | 0.0000 | 0 |
| `window` of run A against the exploratory score of Section 7.15 | univariate | 217 | 0.0000 | 0 |

#### The 26 tests of the plan: VUS-PR, paired by series, two-sided Wilcoxon signed-rank, Holm over the 26; CI: bootstrap over series. Expected: what Section 7.15 led to expect, as written in the plan. Last column: the same difference on the series that were not in the sample of Section 7.15 (number of series; won / lost; p not corrected), marked where its sign is not that of the test.

|  | family | A | B | set | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm) | reading | expected | on the 744 series outside the sample |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | a | W: `window` | the default detector (`pred`) | multivariate | 200 | 0.472 / 0.352 | +0.120 [+0.087, +0.154] | 142 / 58 | <0.001 | <0.001 | A ahead | ahead | +0.028 (91; 55 / 36; p 0.326) |
| 2 | a | W: `window` | the default detector (`pred`) | univariate | 870 | 0.459 / 0.267 | +0.192 [+0.166, +0.217] | 622 / 241 | <0.001 | <0.001 | A ahead | ahead | +0.181 (653; 472 / 177; p <0.001) |
| 3 | a | MS: `multiscale` | the default detector (`pred`) | multivariate | 200 | 0.461 / 0.352 | +0.109 [+0.077, +0.141] | 141 / 59 | <0.001 | <0.001 | A ahead | ahead | +0.020 (91; 54 / 37; p 0.369) |
| 4 | a | MS: `multiscale` | the default detector (`pred`) | univariate | 870 | 0.478 / 0.267 | +0.211 [+0.186, +0.235] | 652 / 210 | <0.001 | <0.001 | A ahead | ahead | +0.201 (653; 495 / 153; p <0.001) |
| 5 | a | P50: `embed`, `patch_len=50` | the default detector (`pred`) | multivariate | 200 | 0.446 / 0.352 | +0.094 [+0.068, +0.120] | 143 / 57 | <0.001 | <0.001 | A ahead | ahead | +0.028 (91; 57 / 34; p 0.064) |
| 6 | a | P50: `embed`, `patch_len=50` | the default detector (`pred`) | univariate | 870 | 0.452 / 0.267 | +0.185 [+0.163, +0.207] | 641 / 223 | <0.001 | <0.001 | A ahead | ahead | +0.179 (653; 493 / 157; p <0.001) |
| 7 | b | W: `window` | PyOD `TimeSeriesOD` + `KNN` | multivariate | 200 | 0.472 / 0.452 | +0.020 [-0.015, +0.055] | 94 / 106 | 0.558 | 1.000 | not separated | ahead in the mean | +0.005 (91; 38 / 53; p 0.707) |
| 8 | b | W: `window` | PyOD `TimeSeriesOD` + `KNN` | univariate | 870 | 0.459 / 0.404 | +0.054 [+0.038, +0.071] | 441 / 427 | <0.001 | <0.001 | A ahead | ahead in the mean | +0.058 (653; 339 / 313; p <0.001) |
| 9 | b | MS: `multiscale` | PyOD `TimeSeriesOD` + `KNN` | multivariate | 200 | 0.461 / 0.452 | +0.008 [-0.025, +0.042] | 84 / 116 | 0.512 | 1.000 | not separated |  | -0.003 (91; 36 / 55; p 0.610) **other sign** |
| 10 | b | MS: `multiscale` | PyOD `TimeSeriesOD` + `KNN` | univariate | 870 | 0.478 / 0.404 | +0.073 [+0.056, +0.092] | 468 / 400 | <0.001 | <0.001 | A ahead |  | +0.078 (653; 359 / 293; p <0.001) |
| 11 | b | P50: `embed`, `patch_len=50` | PyOD `TimeSeriesOD` + `KNN` | multivariate | 200 | 0.446 / 0.452 | -0.007 [-0.038, +0.025] | 67 / 133 | <0.001 | 0.002 | A behind | ahead in the mean | +0.005 (91; 37 / 54; p 0.692) **other sign** |
| 12 | b | P50: `embed`, `patch_len=50` | PyOD `TimeSeriesOD` + `KNN` | univariate | 870 | 0.452 / 0.404 | +0.047 [+0.029, +0.067] | 457 / 411 | <0.001 | <0.001 | A ahead | ahead in the mean | +0.056 (653; 357 / 295; p <0.001) |
| 13 | c | W: `window` | PyOD `TimeSeriesOD` + `AutoEncoder` | multivariate | 200 | 0.472 / 0.440 | +0.032 [+0.013, +0.052] | 118 / 82 | <0.001 | 0.006 | A ahead | ahead in the mean | +0.025 (91; 51 / 40; p 0.146) |
| 14 | c | W: `window` | PyOD `TimeSeriesOD` + `AutoEncoder` | univariate | 870 | 0.459 / 0.408 | +0.051 [+0.033, +0.068] | 475 / 394 | <0.001 | <0.001 | A ahead | ahead in the mean | +0.051 (653; 355 / 298; p <0.001) |
| 15 | c | MS: `multiscale` | PyOD `TimeSeriesOD` + `AutoEncoder` | multivariate | 200 | 0.461 / 0.440 | +0.021 [+0.003, +0.037] | 115 / 85 | 0.009 | 0.083 | not separated |  | +0.017 (91; 51 / 40; p 0.159) |
| 16 | c | MS: `multiscale` | PyOD `TimeSeriesOD` + `AutoEncoder` | univariate | 870 | 0.478 / 0.408 | +0.070 [+0.053, +0.086] | 528 / 341 | <0.001 | <0.001 | A ahead |  | +0.071 (653; 399 / 254; p <0.001) |
| 17 | c | P50: `embed`, `patch_len=50` | PyOD `TimeSeriesOD` + `AutoEncoder` | multivariate | 200 | 0.446 / 0.440 | +0.006 [-0.006, +0.018] | 97 / 103 | 0.720 | 1.000 | not separated | level | +0.025 (91; 54 / 37; p 0.014) |
| 18 | c | P50: `embed`, `patch_len=50` | PyOD `TimeSeriesOD` + `AutoEncoder` | univariate | 870 | 0.452 / 0.408 | +0.044 [+0.029, +0.059] | 493 / 376 | <0.001 | <0.001 | A ahead | ahead in the mean | +0.048 (653; 379 / 274; p <0.001) |
| 19 | d | W: `window` | the same score, untrained | multivariate | 200 | 0.472 / 0.464 | +0.008 [+0.003, +0.013] | 107 / 84 | 0.013 | 0.105 | not separated | level | -0.003 (91; 37 / 51; p 0.184) **other sign** |
| 20 | d | W: `window` | the same score, untrained | univariate | 870 | 0.459 / 0.431 | +0.028 [+0.021, +0.035] | 467 / 331 | <0.001 | <0.001 | A ahead | ahead | +0.024 (653; 338 / 262; p <0.001) |
| 21 | d | MS: `multiscale` | the same score, untrained | multivariate | 200 | 0.461 / 0.455 | +0.006 [+0.002, +0.009] | 112 / 78 | 0.002 | 0.017 | A ahead |  | -0.003 (91; 40 / 48; p 0.454) **other sign** |
| 22 | d | MS: `multiscale` | the same score, untrained | univariate | 870 | 0.478 / 0.466 | +0.011 [+0.005, +0.018] | 413 / 372 | <0.001 | <0.001 | A ahead |  | +0.006 (653; 301 / 287; p 0.015) |
| 23 | d | P50: `embed`, `patch_len=50` | the same score, untrained | multivariate | 200 | 0.446 / 0.443 | +0.002 [-0.001, +0.005] | 108 / 88 | 0.172 | 0.858 | not separated |  | +0.000 (91; 49 / 41; p 0.095) |
| 24 | d | P50: `embed`, `patch_len=50` | the same score, untrained | univariate | 870 | 0.452 / 0.454 | -0.002 [-0.007, +0.002] | 393 / 383 | 0.922 | 1.000 | not separated |  | -0.003 (653; 290 / 292; p 0.417) |
| 25 | e | W: `window` | Gaussian on raw windows of 100 timestamps | multivariate | 200 | 0.472 / 0.465 | +0.007 [-0.030, +0.043] | 115 / 83 | 0.107 | 0.645 | not separated | ahead | -0.023 (91; 48 / 41; p 0.852) **other sign** |
| 26 | e | W: `window` | Gaussian on raw windows of 100 timestamps | univariate | 870 | 0.459 / 0.471 | -0.012 [-0.035, +0.010] | 379 / 439 | 0.031 | 0.219 | not separated | not ahead | -0.027 (653; 266 / 349; p <0.001) |

#### Tally of the readings per family

| family | A ahead | A behind | not separated |
|---|---|---|---|
| a: against the default detector (`pred`) | 6 | 0 | 0 |
| b: against PyOD `TimeSeriesOD` + `KNN` | 3 | 1 | 2 |
| c: against PyOD `TimeSeriesOD` + `AutoEncoder` | 4 | 0 | 2 |
| d: against the same score, untrained | 3 | 0 | 3 |
| e: against Gaussian on raw windows of 100 timestamps | 0 | 0 | 2 |

#### Mean VUS-PR per list and on the two pooled sets

| score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | all multivariate (200) | all univariate (870) |
|---|---|---|---|---|---|---|---|
| A: defaults, trained, `pred` | 0.351 | 0.363 | 0.378 | 0.337 | 0.177 | 0.352 | 0.267 |
| A: defaults, trained, `embed` | 0.353 | 0.373 | 0.461 | 0.449 | 0.432 | 0.355 | 0.445 |
| A: defaults, trained, `combined` | 0.352 | 0.368 | 0.455 | 0.443 | 0.401 | 0.354 | 0.425 |
| A: defaults, trained, `window` | 0.465 | 0.537 | 0.585 | 0.535 | 0.357 | 0.472 | 0.459 |
| A: defaults, trained, `multiscale` | 0.453 | 0.529 | 0.597 | 0.558 | 0.381 | 0.461 | 0.478 |
| A0: defaults, untrained, `pred` | 0.347 | 0.353 | 0.346 | 0.304 | 0.146 | 0.347 | 0.235 |
| A0: defaults, untrained, `embed` | 0.352 | 0.375 | 0.467 | 0.459 | 0.435 | 0.355 | 0.449 |
| A0: defaults, untrained, `combined` | 0.351 | 0.368 | 0.458 | 0.447 | 0.403 | 0.353 | 0.427 |
| A0: defaults, untrained, `window` | 0.458 | 0.523 | 0.553 | 0.503 | 0.333 | 0.464 | 0.431 |
| A0: defaults, untrained, `multiscale` | 0.448 | 0.520 | 0.582 | 0.542 | 0.373 | 0.455 | 0.466 |
| B: `patch_len=50`, trained, `pred` | 0.429 | 0.477 | 0.443 | 0.385 | 0.146 | 0.434 | 0.278 |
| B: `patch_len=50`, trained, `embed` | 0.438 | 0.516 | 0.560 | 0.516 | 0.365 | 0.446 | 0.452 |
| B: `patch_len=50`, trained, `combined` | 0.436 | 0.508 | 0.548 | 0.506 | 0.361 | 0.444 | 0.444 |
| B: `patch_len=50`, trained, `window` | 0.462 | 0.541 | 0.595 | 0.546 | 0.352 | 0.470 | 0.460 |
| B: `patch_len=50`, trained, `multiscale` | 0.458 | 0.534 | 0.594 | 0.547 | 0.384 | 0.466 | 0.478 |
| B0: `patch_len=50`, untrained, `pred` | 0.409 | 0.453 | 0.392 | 0.309 | 0.112 | 0.413 | 0.235 |
| B0: `patch_len=50`, untrained, `embed` | 0.435 | 0.517 | 0.559 | 0.515 | 0.370 | 0.443 | 0.454 |
| B0: `patch_len=50`, untrained, `combined` | 0.428 | 0.510 | 0.545 | 0.499 | 0.365 | 0.437 | 0.445 |
| B0: `patch_len=50`, untrained, `window` | 0.459 | 0.549 | 0.590 | 0.551 | 0.350 | 0.468 | 0.457 |
| B0: `patch_len=50`, untrained, `multiscale` | 0.455 | 0.537 | 0.589 | 0.544 | 0.389 | 0.463 | 0.478 |
| default detector, `pred` (stored) | 0.351 | 0.363 | 0.378 | 0.337 | 0.177 | 0.352 | 0.267 |
| default detector, `embed` (stored) | 0.353 | 0.373 | 0.461 | 0.449 | 0.432 | 0.355 | 0.445 |
| PyOD `TimeSeriesOD` + `KNN` | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 | 0.452 | 0.404 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.430 | 0.532 | 0.512 | 0.478 | 0.324 | 0.440 | 0.408 |
| no network: raw patches of 10, Gaussian (Section 7.9) | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |
| no network: raw windows of 100, Gaussian (Section 7.15) | 0.458 | 0.532 | 0.545 | 0.512 | 0.412 | 0.465 | 0.471 |

#### Mean VUS-PR by kind of series, multivariate series (ECG: SVDB, MITDB, LTDB)

| score | ECG (49) | other (151) | all (200) |
|---|---|---|---|
| A: defaults, trained, `pred` | 0.156 | 0.416 | 0.352 |
| A: defaults, trained, `embed` | 0.165 | 0.416 | 0.355 |
| A: defaults, trained, `combined` | 0.162 | 0.416 | 0.354 |
| A: defaults, trained, `window` | 0.508 | 0.460 | 0.472 |
| A: defaults, trained, `multiscale` | 0.479 | 0.455 | 0.461 |
| A0: defaults, untrained, `pred` | 0.142 | 0.414 | 0.347 |
| A0: defaults, untrained, `embed` | 0.167 | 0.416 | 0.355 |
| A0: defaults, untrained, `combined` | 0.159 | 0.416 | 0.353 |
| A0: defaults, untrained, `window` | 0.471 | 0.462 | 0.464 |
| A0: defaults, untrained, `multiscale` | 0.450 | 0.457 | 0.455 |
| B: `patch_len=50`, trained, `pred` | 0.358 | 0.459 | 0.434 |
| B: `patch_len=50`, trained, `embed` | 0.398 | 0.461 | 0.446 |
| B: `patch_len=50`, trained, `combined` | 0.391 | 0.461 | 0.444 |
| B: `patch_len=50`, trained, `window` | 0.524 | 0.452 | 0.470 |
| B: `patch_len=50`, trained, `multiscale` | 0.488 | 0.459 | 0.466 |
| B0: `patch_len=50`, untrained, `pred` | 0.282 | 0.456 | 0.413 |
| B0: `patch_len=50`, untrained, `embed` | 0.391 | 0.460 | 0.443 |
| B0: `patch_len=50`, untrained, `combined` | 0.367 | 0.459 | 0.437 |
| B0: `patch_len=50`, untrained, `window` | 0.516 | 0.452 | 0.468 |
| B0: `patch_len=50`, untrained, `multiscale` | 0.478 | 0.458 | 0.463 |
| default detector, `pred` (stored) | 0.156 | 0.416 | 0.352 |
| default detector, `embed` (stored) | 0.165 | 0.416 | 0.355 |
| PyOD `TimeSeriesOD` + `KNN` | 0.497 | 0.438 | 0.452 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.444 | 0.439 | 0.440 |
| no network: raw patches of 10, Gaussian (Section 7.9) | 0.151 | 0.412 | 0.348 |
| no network: raw windows of 100, Gaussian (Section 7.15) | 0.444 | 0.472 | 0.465 |

#### Mean VUS-PR by kind of series, univariate series (ECG: SVDB, MITDB, LTDB)

| score | ECG (37) | UCR (228) | YAHOO (259) | other (346) | all (870) |
|---|---|---|---|---|---|
| A: defaults, trained, `pred` | 0.168 | 0.036 | 0.215 | 0.468 | 0.267 |
| A: defaults, trained, `embed` | 0.150 | 0.088 | 0.601 | 0.595 | 0.445 |
| A: defaults, trained, `combined` | 0.159 | 0.068 | 0.552 | 0.594 | 0.425 |
| A: defaults, trained, `window` | 0.579 | 0.450 | 0.279 | 0.586 | 0.459 |
| A: defaults, trained, `multiscale` | 0.542 | 0.383 | 0.332 | 0.642 | 0.478 |
| A0: defaults, untrained, `pred` | 0.158 | 0.028 | 0.203 | 0.404 | 0.235 |
| A0: defaults, untrained, `embed` | 0.151 | 0.097 | 0.601 | 0.599 | 0.449 |
| A0: defaults, untrained, `combined` | 0.155 | 0.071 | 0.554 | 0.597 | 0.427 |
| A0: defaults, untrained, `window` | 0.486 | 0.414 | 0.287 | 0.543 | 0.431 |
| A0: defaults, untrained, `multiscale` | 0.457 | 0.351 | 0.350 | 0.630 | 0.466 |
| B: `patch_len=50`, trained, `pred` | 0.366 | 0.086 | 0.145 | 0.495 | 0.278 |
| B: `patch_len=50`, trained, `embed` | 0.421 | 0.304 | 0.364 | 0.618 | 0.452 |
| B: `patch_len=50`, trained, `combined` | 0.401 | 0.284 | 0.364 | 0.614 | 0.444 |
| B: `patch_len=50`, trained, `window` | 0.590 | 0.426 | 0.271 | 0.610 | 0.460 |
| B: `patch_len=50`, trained, `multiscale` | 0.575 | 0.371 | 0.364 | 0.622 | 0.478 |
| B0: `patch_len=50`, untrained, `pred` | 0.306 | 0.063 | 0.130 | 0.420 | 0.235 |
| B0: `patch_len=50`, untrained, `embed` | 0.407 | 0.303 | 0.377 | 0.616 | 0.454 |
| B0: `patch_len=50`, untrained, `combined` | 0.373 | 0.281 | 0.377 | 0.611 | 0.445 |
| B0: `patch_len=50`, untrained, `window` | 0.577 | 0.418 | 0.279 | 0.604 | 0.457 |
| B0: `patch_len=50`, untrained, `multiscale` | 0.563 | 0.366 | 0.377 | 0.619 | 0.478 |
| default detector, `pred` (stored) | 0.168 | 0.036 | 0.215 | 0.468 | 0.267 |
| default detector, `embed` (stored) | 0.150 | 0.088 | 0.601 | 0.595 | 0.445 |
| PyOD `TimeSeriesOD` + `KNN` | 0.554 | 0.414 | 0.158 | 0.566 | 0.404 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.493 | 0.283 | 0.298 | 0.564 | 0.408 |
| no network: raw patches of 10, Gaussian (Section 7.9) | 0.128 | 0.125 | 0.812 | 0.574 | 0.508 |
| no network: raw windows of 100, Gaussian (Section 7.15) | 0.295 | 0.300 | 0.502 | 0.580 | 0.471 |

#### Not a test: `multiscale` against its two parts, run A. Mean difference in VUS-PR, in brackets the series won / lost.

| set | `multiscale` minus | all | ECG | UCR | YAHOO | other |
|---|---|---|---|---|---|---|
| multivariate | `window` | -0.011 (87 / 94) | -0.029 (18 / 31) |  |  | -0.006 (69 / 63) |
| multivariate | `embed` | +0.106 (140 / 60) | +0.314 (48 / 1) |  |  | +0.038 (92 / 59) |
| univariate | `window` | +0.019 (451 / 342) | -0.037 (10 / 27) | -0.067 (47 / 167) | +0.053 (174 / 61) | +0.056 (220 / 87) |
| univariate | `embed` | +0.033 (458 / 377) | +0.392 (34 / 3) | +0.295 (215 / 13) | -0.269 (17 / 220) | +0.047 (192 / 141) |

#### All nine measures, multivariate series (200), sorted by VUS-PR: the three candidates, four rows of earlier sections and the PyOD detectors of Section 7.14 that scored every series. Among those 12 PyOD detectors and itself: W number 1, MS number 1, P50 number 2 of 13.

| detector | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|
| **W: `window`** | 0.472 | 0.792 | 0.445 | 0.778 | 0.492 | 0.574 | 0.518 | 0.470 | 0.838 |
| no network: raw windows of 100, Gaussian (Section 7.15) | 0.465 | 0.778 | 0.429 | 0.756 | 0.475 | 0.598 | 0.518 | 0.450 | 0.841 |
| **MS: `multiscale`** | 0.461 | 0.791 | 0.431 | 0.774 | 0.479 | 0.585 | 0.518 | 0.453 | 0.837 |
| PyOD `TimeSeriesOD` + `KNN` | 0.452 | 0.769 | 0.418 | 0.747 | 0.470 | 0.577 | 0.515 | 0.470 | 0.848 |
| **P50: `embed`, `patch_len=50`** | 0.446 | 0.771 | 0.416 | 0.748 | 0.463 | 0.592 | 0.531 | 0.431 | 0.834 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.440 | 0.764 | 0.400 | 0.745 | 0.460 | 0.553 | 0.494 | 0.409 | 0.833 |
| PyOD `TimeSeriesOD` + `LOF` | 0.423 | 0.774 | 0.384 | 0.755 | 0.440 | 0.569 | 0.498 | 0.409 | 0.839 |
| PyOD `TimeSeriesOD` + `COPOD` | 0.413 | 0.762 | 0.381 | 0.741 | 0.436 | 0.596 | 0.497 | 0.420 | 0.825 |
| PyOD `TimeSeriesOD` + `PCA` | 0.408 | 0.725 | 0.376 | 0.703 | 0.430 | 0.537 | 0.475 | 0.424 | 0.825 |
| PyOD `TimeSeriesOD` + `ECOD` | 0.406 | 0.766 | 0.376 | 0.744 | 0.430 | 0.616 | 0.503 | 0.403 | 0.830 |
| PyOD `TimeSeriesOD` + `HBOS` | 0.361 | 0.734 | 0.328 | 0.711 | 0.381 | 0.555 | 0.460 | 0.381 | 0.812 |
| default detector, `embed` (stored) | 0.355 | 0.733 | 0.329 | 0.704 | 0.381 | 0.619 | 0.526 | 0.348 | 0.829 |
| PyOD `TimeSeriesOD` + `IForest` | 0.353 | 0.715 | 0.323 | 0.687 | 0.373 | 0.550 | 0.453 | 0.376 | 0.805 |
| default detector, `pred` (stored) | 0.352 | 0.740 | 0.326 | 0.713 | 0.378 | 0.616 | 0.520 | 0.341 | 0.828 |
| no network: raw patches of 10, Gaussian (Section 7.9) | 0.348 | 0.732 | 0.312 | 0.697 | 0.368 | 0.626 | 0.507 | 0.304 | 0.818 |
| PyOD `LSTMAD` | 0.329 | 0.740 | 0.295 | 0.685 | 0.359 | 0.673 | 0.582 | 0.341 | 0.858 |
| PyOD `AnomalyTransformer` | 0.254 | 0.704 | 0.210 | 0.630 | 0.270 | 0.643 | 0.452 | 0.176 | 0.810 |
| PyOD `SpectralResidual` | 0.237 | 0.709 | 0.229 | 0.667 | 0.285 | 0.906 | 0.508 | 0.264 | 0.813 |
| PyOD `SAND` | 0.226 | 0.655 | 0.174 | 0.605 | 0.244 | 0.448 | 0.304 | 0.196 | 0.775 |

Highest per measure: VUS-PR W: `window`; VUS-ROC W: `window`; AUC-PR W: `window`; AUC-ROC W: `window`; Standard-F1 W: `window`; PA-F1 PyOD `SpectralResidual`; Event-based-F1 PyOD `LSTMAD`; R-based-F1 W: `window`; Affiliation-F PyOD `LSTMAD`.

#### All nine measures, univariate series (870), sorted by VUS-PR: the three candidates, four rows of earlier sections and the PyOD detectors of Section 7.14 that scored every series. Among those 13 PyOD detectors and itself: W number 1, MS number 1, P50 number 1 of 14.

| detector | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|
| no network: raw patches of 10, Gaussian (Section 7.9) | 0.508 | 0.841 | 0.446 | 0.802 | 0.486 | 0.703 | 0.611 | 0.504 | 0.908 |
| **MS: `multiscale`** | 0.478 | 0.866 | 0.453 | 0.853 | 0.487 | 0.615 | 0.555 | 0.515 | 0.879 |
| no network: raw windows of 100, Gaussian (Section 7.15) | 0.471 | 0.844 | 0.417 | 0.824 | 0.463 | 0.523 | 0.471 | 0.483 | 0.886 |
| **W: `window`** | 0.459 | 0.856 | 0.429 | 0.845 | 0.467 | 0.554 | 0.504 | 0.490 | 0.876 |
| **P50: `embed`, `patch_len=50`** | 0.452 | 0.853 | 0.404 | 0.835 | 0.444 | 0.570 | 0.511 | 0.489 | 0.879 |
| default detector, `embed` (stored) | 0.445 | 0.838 | 0.417 | 0.808 | 0.449 | 0.653 | 0.566 | 0.481 | 0.886 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.408 | 0.839 | 0.278 | 0.818 | 0.343 | 0.435 | 0.386 | 0.328 | 0.876 |
| PyOD `TimeSeriesOD` + `KNN` | 0.404 | 0.846 | 0.315 | 0.828 | 0.374 | 0.456 | 0.415 | 0.356 | 0.882 |
| PyOD `LSTMAD` | 0.389 | 0.847 | 0.426 | 0.795 | 0.476 | 0.847 | 0.737 | 0.483 | 0.927 |
| PyOD `TimeSeriesOD` + `LOF` | 0.372 | 0.834 | 0.280 | 0.818 | 0.345 | 0.443 | 0.388 | 0.324 | 0.867 |
| PyOD `SpectralResidual` | 0.366 | 0.836 | 0.398 | 0.784 | 0.452 | 0.871 | 0.703 | 0.480 | 0.898 |
| default detector, `pred` (stored) | 0.267 | 0.791 | 0.255 | 0.746 | 0.295 | 0.493 | 0.395 | 0.341 | 0.821 |
| PyOD `TimeSeriesOD` + `PCA` | 0.245 | 0.694 | 0.205 | 0.662 | 0.244 | 0.303 | 0.266 | 0.234 | 0.801 |
| PyOD `KShape` | 0.224 | 0.741 | 0.115 | 0.688 | 0.167 | 0.271 | 0.204 | 0.153 | 0.804 |
| PyOD `TimeSeriesOD` + `COPOD` | 0.222 | 0.679 | 0.182 | 0.648 | 0.216 | 0.287 | 0.249 | 0.221 | 0.782 |
| PyOD `TimeSeriesOD` + `IForest` | 0.217 | 0.715 | 0.174 | 0.687 | 0.212 | 0.283 | 0.239 | 0.205 | 0.791 |
| PyOD `TimeSeriesOD` + `ECOD` | 0.208 | 0.664 | 0.174 | 0.633 | 0.211 | 0.288 | 0.240 | 0.206 | 0.776 |
| PyOD `TimeSeriesOD` + `HBOS` | 0.199 | 0.676 | 0.159 | 0.644 | 0.196 | 0.256 | 0.215 | 0.185 | 0.776 |
| PyOD `SAND` | 0.189 | 0.691 | 0.097 | 0.631 | 0.146 | 0.257 | 0.182 | 0.139 | 0.785 |
| PyOD `AnomalyTransformer` | 0.168 | 0.739 | 0.141 | 0.639 | 0.198 | 0.561 | 0.377 | 0.191 | 0.806 |

Highest per measure: VUS-PR no network: raw patches of 10, Gaussian (Section 7.9); VUS-ROC MS: `multiscale`; AUC-PR MS: `multiscale`; AUC-ROC MS: `multiscale`; Standard-F1 MS: `multiscale`; PA-F1 PyOD `SpectralResidual`; Event-based-F1 PyOD `LSTMAD`; R-based-F1 MS: `multiscale`; Affiliation-F PyOD `LSTMAD`.

<!-- WIN:END -->

<!-- TSWIN:BEGIN -->

### 7.17 Scores of whole windows on the small benchmarks (synthetic, SKAB, NAB)

*Added 2026-11-29.* Section 7.16 tested the two scores of version 0.6.0 on TSB-AD only. The default score `pred` was chosen on the three small benchmarks of Section 7.2, so the question of a new default needs the new scores there as well.

**Setup.** The plan is `results/ts_window_plan.md` (commit a23846d), pushed with the runner and the table script before any run. The 26 series and the protocols are those of Sections 7.2 and 7.6: 15 synthetic series (three kinds of anomaly, five seeds; window 60, patch 5), the 16 SKAB files (fit on the anomaly-free recording; window 60, patch 5) and the 7 NAB series (fit on the whole series and score it; window 100, patch 10); default version, block masking, five seeds, on the CPU. Run A is the detector with the patch of the benchmark, run B has two tokens a window (`patch_len` 30 or 50), A0 and B0 are the same without training; every run records `pred`, `embed`, `combined`, `window` and `multiscale`. The candidates are **W** (`window` of run A), **MS** (`multiscale` of run A) and **P2** (`embed` of run B). References on the same series: a Gaussian on raw sub-sequences without a network (the length of a patch, of half a window, of a window) and PyOD's `TimeSeriesOD` with `KNN` and with `AutoEncoder`. The 26 tests are on the point-wise ROC-AUC of the synthetic series and of SKAB, paired by series, with Holm's correction over the 26. NAB has seven series, with which a signed-rank test cannot give a p below 0.016; the plan therefore reports the same 13 comparisons there without a test. The plan also fixed how the outcome is read for the default score: against a candidate if it is behind `pred` in the test on the synthetic series or on SKAB; for it if it is ahead in at least one of the two, behind in none, and not below `pred` in the mean on NAB.

**What ran.** All five runs are complete, 220 fits of the detector, every series in every run, 13 minutes on a laptop. `pred`, `embed` and `combined` of runs A and A0 are the stored results of Section 7.6 to the last digit (780 pairs of a series and a seed, largest difference 0), and PyOD's `KNN` is the stored result of Section 7.2 on the 29 pairs both have. The plan quotes the stored SKAB means as 0.83 and 0.82; both are 0.825.

**Findings.**

1. **On the synthetic series all three candidates are behind `pred`** (3 tests of 3). W has ROC-AUC 0.823 against 0.941 and is lower on all 15 series; MS has 0.913 (lower on 12); P2 has 0.872 (lower on 13). The loss is largest on point anomalies (W 0.742 against 0.954) and is there on the two other kinds as well (sub-sequences 0.900 against 0.977, three channels with both kinds 0.828 against 0.892). Average precision, which was not tested, falls further: 0.254, 0.446 and 0.333 against 0.560.
2. **On SKAB W and MS are ahead of `pred`.** W has 0.874 against 0.825 and is higher on all 16 files; MS has 0.850 (higher on 14). P2 has 0.809 and is not separated. Average precision: 0.781 and 0.701 against 0.626.
3. **NAB gives no direction.** The means are 0.614 (W), 0.685 (MS) and 0.666 (P2) against 0.628, and each candidate is better on two or three of the seven series. W is at 0.99 and 0.94 on two series where `pred` has 0.56 and 0.57 (`ec2_request_latency`, `nyc_taxi`) and below 0.5 on three (`ambient_temperature` 0.200, `machine_temperature` 0.401, `rogue_agent_key_hold` 0.336). The same Gaussian on raw windows has 0.620, 0.707 and 0.369 on those three, so on two of them the inversion comes with the embeddings. Why was not looked into.
4. **By the rule of the plan the run speaks against both new scores as the default.** Each is behind `pred` in the planned test on the synthetic series. MS loses least there (−0.028) and gains on SKAB (+0.026) and in the mean on NAB (+0.056); the rule does not weigh sizes.
5. **Against PyOD the new scores change nothing about who leads where.** On the synthetic series all three candidates are ahead of `KNN` (0.767) and `AutoEncoder` (0.771), 6 tests of 6, as `pred` is in the mean. On SKAB all three are behind `KNN` (0.994) and ahead of `AutoEncoder` (0.652). On NAB all three are below both (0.741 and 0.776).
6. **Training adds 0.01 to 0.02 to W and nothing to the others.** W gains 0.011 on the synthetic series and 0.016 on SKAB, both after correction; MS and P2 are not separated from their untrained runs in either group, and on NAB the differences are within 0.006.
7. **The network against raw windows: level on the synthetic series, ahead on SKAB.** W is not separated from the Gaussian on raw windows on the synthetic series (0.823 against 0.827). On SKAB it is ahead (0.874 against 0.738, 15 of 16 files), which the plan did not expect. On NAB it is lower in the mean (0.614 against 0.687).
8. **A Gaussian on raw patches, with no network, is the best row on the synthetic series and is above the default detector on SKAB** (not in the plan, no correction). It has ROC-AUC 0.956 on the synthetic series, against 0.941 for `pred` (higher on 11 of 15, p = 0.048) and 0.928 for `embed` (higher on 14). On SKAB it has 0.862 against 0.825 for both scores, higher on all 16 files, and an average precision of 0.773 against 0.626; it is level with W there (0.862 against 0.874, higher on 5 of 16). On NAB it has 0.617 against 0.628. Section 7.6 compared the trained network with an untrained one; this control, without any network, had not been run on these series before.
9. **Cost.** Fitted one after the other on the same machine, calibrating the windows adds 12 % to the fit for `window` and 18 % for `multiscale` (3.3 s against 3.6 s and 3.8 s on a synthetic series, 10.8 s against 12.0 s and 12.8 s on SKAB). Scoring with `window` takes as long as with `pred`; `multiscale` takes 1.6 times as long.

**What this means.**

* No score is the best on every kind of data. Next to Section 7.16: on TSB-AD, with long series and a measure of ranges, `window` and `multiscale` are far ahead of `pred` (VUS-PR 0.47 and 0.46 against 0.35 on the multivariate series, 0.46 and 0.48 against 0.27 on the univariate ones). Here they are behind on the synthetic series, ahead on SKAB and undecided on NAB. This follows the length of the anomaly against the length of what is scored, as Section 7.15 found: short anomalies (the synthetic points, YAHOO) go to the scores of one patch, long ones (ECG, UCR, the regime changes of SKAB) to the score of a window.
* `score='pred'` stays the default. That was fixed before the run, and the outcome gives no reason to ask for a change: by the rule it speaks against `window` and against `multiscale`. A user who knows that the anomalies last longer than a patch should pass `score='window'`; `multiscale` is the middle choice: second of `pred`, `window` and `multiscale` on the synthetic series and on SKAB, and first in the mean on NAB.
* Outside the rule, the sizes for `multiscale` are uneven: it costs 0.03 ROC-AUC on the synthetic series (0.11 in average precision) and gains 0.11 and 0.21 VUS-PR on the two TSB-AD sets. Whether that trade is worth a different default is a decision about which data the default is for, and this report does not take it.
* Finding 8 widens what Sections 7.6 and 7.16 said about the network. Training is still what makes `pred` work on the synthetic series (0.941 trained, 0.798 untrained). But the best score of the trained default network is matched or passed by a Gaussian on raw sub-sequences on the synthetic series (raw patches), on SKAB (raw patches level with W) and on NAB (raw windows 0.687 against 0.685 for MS), as on TSB-AD.
* Of the 22 expectations written in the plan 20 held. The two that did not: W was expected level with raw windows on SKAB and is ahead, and W was expected above `pred` in the mean on NAB and is below.

Limits of this section: one JEPA version, block masking only; the small benchmarks are read by point-wise ROC-AUC, TSB-AD by VUS-PR, so the two sections do not use the same measure; NAB has seven series and decides nothing by itself; the inversions of `window` on three NAB series are not explained; Finding 8 and the average-precision columns are outside the plan.

Coverage: 5 seeds; series per group: synthetic 15, SKAB 16, NAB 7; every run has every series.

#### Mean point-wise ROC-AUC, trained / untrained, 5 seeds (the default detector is the first row; the references have no untrained run)

| detector | score | synthetic (15) | SKAB (16) | NAB (7) |
|---|---|---|---|---|
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `pred` | 0.941 / 0.798 | 0.825 / 0.831 | 0.628 / 0.671 |
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `embed` | 0.928 / 0.932 | 0.825 / 0.828 | 0.627 / 0.619 |
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `combined` | 0.936 / 0.877 | 0.825 / 0.829 | 0.629 / 0.658 |
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `window` | 0.823 / 0.812 | 0.874 / 0.858 | 0.614 / 0.618 |
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `multiscale` | 0.913 / 0.910 | 0.850 / 0.847 | 0.685 / 0.678 |
| `TSJEPAOD`, two tokens a window | `pred` | 0.860 / 0.755 | 0.819 / 0.841 | 0.682 / 0.728 |
| `TSJEPAOD`, two tokens a window | `embed` | 0.872 / 0.873 | 0.809 / 0.811 | 0.666 / 0.660 |
| `TSJEPAOD`, two tokens a window | `combined` | 0.870 / 0.864 | 0.810 / 0.816 | 0.681 / 0.712 |
| `TSJEPAOD`, two tokens a window | `window` | 0.825 / 0.827 | 0.854 / 0.841 | 0.663 / 0.667 |
| `TSJEPAOD`, two tokens a window | `multiscale` | 0.857 / 0.859 | 0.824 / 0.821 | 0.675 / 0.672 |
| no network: Gaussian on raw patches (5 or 10 timestamps) |  | 0.956 | 0.862 | 0.617 |
| no network: Gaussian on raw half windows (30 or 50) |  | 0.875 | 0.820 | 0.647 |
| no network: Gaussian on raw windows (60 or 100) |  | 0.827 | 0.738 | 0.687 |
| PyOD `TimeSeriesOD` + `KNN` |  | 0.767 | 0.994 | 0.741 |
| PyOD `TimeSeriesOD` + `AutoEncoder` |  | 0.771 | 0.652 | 0.776 |

#### Mean point-wise average precision, trained / untrained, 5 seeds (the default detector is the first row; the references have no untrained run)

| detector | score | synthetic (15) | SKAB (16) | NAB (7) |
|---|---|---|---|---|
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `pred` | 0.560 / 0.345 | 0.626 / 0.637 | 0.283 / 0.322 |
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `embed` | 0.540 / 0.547 | 0.618 / 0.643 | 0.281 / 0.250 |
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `combined` | 0.551 / 0.474 | 0.621 / 0.642 | 0.284 / 0.309 |
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `window` | 0.254 / 0.242 | 0.781 / 0.754 | 0.355 / 0.328 |
| `TSJEPAOD`, default patch (12 or 10 tokens a window) | `multiscale` | 0.446 / 0.437 | 0.701 / 0.712 | 0.373 / 0.336 |
| `TSJEPAOD`, two tokens a window | `pred` | 0.328 / 0.274 | 0.621 / 0.680 | 0.380 / 0.438 |
| `TSJEPAOD`, two tokens a window | `embed` | 0.333 / 0.334 | 0.610 / 0.609 | 0.332 / 0.323 |
| `TSJEPAOD`, two tokens a window | `combined` | 0.333 / 0.335 | 0.603 / 0.617 | 0.365 / 0.401 |
| `TSJEPAOD`, two tokens a window | `window` | 0.266 / 0.273 | 0.752 / 0.729 | 0.400 / 0.394 |
| `TSJEPAOD`, two tokens a window | `multiscale` | 0.311 / 0.312 | 0.656 / 0.659 | 0.368 / 0.360 |
| no network: Gaussian on raw patches (5 or 10 timestamps) |  | 0.580 | 0.773 | 0.222 |
| no network: Gaussian on raw half windows (30 or 50) |  | 0.342 | 0.686 | 0.316 |
| no network: Gaussian on raw windows (60 or 100) |  | 0.271 | 0.579 | 0.373 |
| PyOD `TimeSeriesOD` + `KNN` |  | 0.134 | 0.991 | 0.442 |
| PyOD `TimeSeriesOD` + `AutoEncoder` |  | 0.135 | 0.526 | 0.492 |

#### Synthetic series by kind of anomaly: mean ROC-AUC of the trained detector, five series of each kind (not in the tests)

| score | 1ch-point | 1ch-subsequence | 3ch-both |
|---|---|---|---|
| `pred` | 0.954 | 0.977 | 0.892 |
| `embed` | 0.952 | 0.968 | 0.864 |
| `combined` | 0.953 | 0.974 | 0.881 |
| `window` | 0.742 | 0.900 | 0.828 |
| `multiscale` | 0.909 | 0.965 | 0.866 |
| `embed`, two tokens a window | 0.795 | 0.962 | 0.859 |
| no network: Gaussian on raw patches (5 or 10 timestamps) | 0.955 | 0.971 | 0.942 |
| no network: Gaussian on raw half windows (30 or 50) | 0.801 | 0.966 | 0.858 |
| no network: Gaussian on raw windows (60 or 100) | 0.743 | 0.925 | 0.812 |
| PyOD `TimeSeriesOD` + `KNN` | 0.712 | 0.840 | 0.747 |
| PyOD `TimeSeriesOD` + `AutoEncoder` | 0.714 | 0.838 | 0.761 |

#### The 26 tests of the plan: ROC-AUC, paired by series (two-sided Wilcoxon signed-rank, Holm over the 26; CI: bootstrap over series)

|  | family | A | B | group | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm) | reading | expected | held |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | a | `window` | the default score `pred` | synthetic | 15 | 0.823 / 0.941 | -0.118 [-0.155, -0.085] | 0 / 15 | <0.001 | 0.001 | behind | A lower | yes |
| 2 | a | `multiscale` | the default score `pred` | synthetic | 15 | 0.913 / 0.941 | -0.028 [-0.039, -0.017] | 3 / 12 | 0.001 | 0.010 | behind | A lower | yes |
| 3 | a | `embed`, two tokens a window | the default score `pred` | synthetic | 15 | 0.872 / 0.941 | -0.069 [-0.105, -0.037] | 2 / 13 | <0.001 | 0.009 | behind | A lower | yes |
| 4 | b | `window` | PyOD `TimeSeriesOD` + `KNN` | synthetic | 15 | 0.823 / 0.767 | +0.057 [+0.037, +0.082] | 15 / 0 | <0.001 | 0.001 | ahead | A higher | yes |
| 5 | b | `multiscale` | PyOD `TimeSeriesOD` + `KNN` | synthetic | 15 | 0.913 / 0.767 | +0.147 [+0.121, +0.173] | 15 / 0 | <0.001 | 0.001 | ahead | A higher | yes |
| 6 | b | `embed`, two tokens a window | PyOD `TimeSeriesOD` + `KNN` | synthetic | 15 | 0.872 / 0.767 | +0.105 [+0.084, +0.128] | 15 / 0 | <0.001 | 0.001 | ahead | not known |  |
| 7 | c | `window` | PyOD `TimeSeriesOD` + `AutoEncoder` | synthetic | 15 | 0.823 / 0.771 | +0.052 [+0.035, +0.074] | 15 / 0 | <0.001 | 0.001 | ahead | A higher | yes |
| 8 | c | `multiscale` | PyOD `TimeSeriesOD` + `AutoEncoder` | synthetic | 15 | 0.913 / 0.771 | +0.143 [+0.115, +0.169] | 15 / 0 | <0.001 | 0.001 | ahead | A higher | yes |
| 9 | c | `embed`, two tokens a window | PyOD `TimeSeriesOD` + `AutoEncoder` | synthetic | 15 | 0.872 / 0.771 | +0.101 [+0.083, +0.121] | 15 / 0 | <0.001 | 0.001 | ahead | not known |  |
| 10 | d | `window` | the same score, untrained | synthetic | 15 | 0.823 / 0.812 | +0.011 [+0.005, +0.017] | 13 / 2 | 0.005 | 0.038 | training helps | not known |  |
| 11 | d | `multiscale` | the same score, untrained | synthetic | 15 | 0.913 / 0.910 | +0.004 [-0.000, +0.008] | 11 / 4 | 0.083 | 0.416 | not separated | not known |  |
| 12 | d | `embed`, two tokens a window | the same score, untrained | synthetic | 15 | 0.872 / 0.873 | -0.001 [-0.002, +0.000] | 5 / 10 | 0.277 | 0.846 | not separated | not known |  |
| 13 | e | `window` | the Gaussian on raw windows, no network | synthetic | 15 | 0.823 / 0.827 | -0.004 [-0.013, +0.006] | 7 / 8 | 0.561 | 0.846 | not separated | not separated | yes |
| 14 | a | `window` | the default score `pred` | SKAB | 16 | 0.874 / 0.825 | +0.049 [+0.037, +0.060] | 16 / 0 | <0.001 | <0.001 | ahead | A higher | yes |
| 15 | a | `multiscale` | the default score `pred` | SKAB | 16 | 0.850 / 0.825 | +0.026 [+0.014, +0.037] | 14 / 2 | 0.002 | 0.017 | ahead | not known |  |
| 16 | a | `embed`, two tokens a window | the default score `pred` | SKAB | 16 | 0.809 / 0.825 | -0.016 [-0.028, -0.006] | 5 / 11 | 0.016 | 0.093 | not separated | not known |  |
| 17 | b | `window` | PyOD `TimeSeriesOD` + `KNN` | SKAB | 16 | 0.874 / 0.994 | -0.120 [-0.170, -0.074] | 1 / 15 | <0.001 | 0.001 | behind | A lower | yes |
| 18 | b | `multiscale` | PyOD `TimeSeriesOD` + `KNN` | SKAB | 16 | 0.850 / 0.994 | -0.144 [-0.195, -0.096] | 0 / 16 | <0.001 | <0.001 | behind | A lower | yes |
| 19 | b | `embed`, two tokens a window | PyOD `TimeSeriesOD` + `KNN` | SKAB | 16 | 0.809 / 0.994 | -0.185 [-0.237, -0.136] | 0 / 16 | <0.001 | <0.001 | behind | A lower | yes |
| 20 | c | `window` | PyOD `TimeSeriesOD` + `AutoEncoder` | SKAB | 16 | 0.874 / 0.652 | +0.222 [+0.136, +0.318] | 15 / 1 | <0.001 | 0.001 | ahead | A higher | yes |
| 21 | c | `multiscale` | PyOD `TimeSeriesOD` + `AutoEncoder` | SKAB | 16 | 0.850 / 0.652 | +0.199 [+0.112, +0.295] | 14 / 2 | <0.001 | 0.003 | ahead | A higher | yes |
| 22 | c | `embed`, two tokens a window | PyOD `TimeSeriesOD` + `AutoEncoder` | SKAB | 16 | 0.809 / 0.652 | +0.157 [+0.075, +0.251] | 13 / 3 | 0.001 | 0.010 | ahead | A higher | yes |
| 23 | d | `window` | the same score, untrained | SKAB | 16 | 0.874 / 0.858 | +0.016 [+0.010, +0.022] | 15 / 1 | <0.001 | 0.003 | training helps | not known |  |
| 24 | d | `multiscale` | the same score, untrained | SKAB | 16 | 0.850 / 0.847 | +0.004 [-0.002, +0.009] | 10 / 6 | 0.211 | 0.846 | not separated | not known |  |
| 25 | d | `embed`, two tokens a window | the same score, untrained | SKAB | 16 | 0.809 / 0.811 | -0.002 [-0.004, +0.000] | 6 / 10 | 0.252 | 0.846 | not separated | not known |  |
| 26 | e | `window` | the Gaussian on raw windows, no network | SKAB | 16 | 0.874 / 0.738 | +0.136 [+0.079, +0.197] | 15 / 1 | <0.001 | 0.001 | ahead | not separated | no |

#### The same comparisons on the seven NAB series (no test: with seven series the smallest possible two-sided p is 0.016, which no correction over several comparisons lets through)

|  | family | A | B | group | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p (uncorrected) | expected | held |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | a | `window` | the default score `pred` | NAB | 7 | 0.614 / 0.628 | -0.015 [-0.208, +0.207] | 2 / 5 | 0.938 | A higher | no |
| 2 | a | `multiscale` | the default score `pred` | NAB | 7 | 0.685 / 0.628 | +0.056 [-0.083, +0.220] | 2 / 5 | 0.938 | A higher | yes |
| 3 | a | `embed`, two tokens a window | the default score `pred` | NAB | 7 | 0.666 / 0.628 | +0.038 [-0.068, +0.155] | 3 / 4 | 0.812 | A higher | yes |
| 4 | b | `window` | PyOD `TimeSeriesOD` + `KNN` | NAB | 7 | 0.614 / 0.741 | -0.128 [-0.258, -0.025] | 1 / 6 | 0.047 | not known |  |
| 5 | b | `multiscale` | PyOD `TimeSeriesOD` + `KNN` | NAB | 7 | 0.685 / 0.741 | -0.057 [-0.141, +0.008] | 1 / 6 | 0.156 | not known |  |
| 6 | b | `embed`, two tokens a window | PyOD `TimeSeriesOD` + `KNN` | NAB | 7 | 0.666 / 0.741 | -0.075 [-0.150, -0.002] | 2 / 5 | 0.156 | not known |  |
| 7 | c | `window` | PyOD `TimeSeriesOD` + `AutoEncoder` | NAB | 7 | 0.614 / 0.776 | -0.162 [-0.358, -0.002] | 2 / 5 | 0.156 | A lower | yes |
| 8 | c | `multiscale` | PyOD `TimeSeriesOD` + `AutoEncoder` | NAB | 7 | 0.685 / 0.776 | -0.091 [-0.226, +0.012] | 2 / 5 | 0.469 | A lower | yes |
| 9 | c | `embed`, two tokens a window | PyOD `TimeSeriesOD` + `AutoEncoder` | NAB | 7 | 0.666 / 0.776 | -0.110 [-0.221, -0.007] | 3 / 4 | 0.219 | A lower | yes |
| 10 | d | `window` | the same score, untrained | NAB | 7 | 0.614 / 0.618 | -0.004 [-0.021, +0.011] | 4 / 3 | 0.938 | not known |  |
| 11 | d | `multiscale` | the same score, untrained | NAB | 7 | 0.685 / 0.678 | +0.006 [-0.005, +0.017] | 4 / 3 | 0.469 | not known |  |
| 12 | d | `embed`, two tokens a window | the same score, untrained | NAB | 7 | 0.666 / 0.660 | +0.006 [-0.007, +0.025] | 5 / 2 | 0.375 | not known |  |
| 13 | e | `window` | the Gaussian on raw windows, no network | NAB | 7 | 0.614 / 0.687 | -0.074 [-0.233, +0.085] | 1 / 6 | 0.219 | not known |  |

Expectations written in the plan: 22; held: 20; not held: `window` against the Gaussian on raw windows, no network on SKAB (expected: not separated); `window` against the default score `pred` on NAB (expected: A higher).

#### The reading fixed in the plan: does this run speak for making a candidate the default score?

| candidate | synthetic: against `pred` | SKAB: against `pred` | NAB: mean difference | for the default |
|---|---|---|---|---|
| `window` | -0.118, behind | +0.049, ahead | -0.015 | speaks against |
| `multiscale` | -0.028, behind | +0.026, ahead | +0.056 | speaks against |

#### `multiscale` against its two parts, trained (not in the tests)

| group | against | series | ROC-AUC `multiscale` / other | difference [95 % CI] | better / worse |
|---|---|---|---|---|---|
| synthetic | `window` | 15 | 0.913 / 0.823 | +0.090 [+0.063, +0.120] | 15 / 0 |
| synthetic | `embed` | 15 | 0.913 / 0.928 | -0.015 [-0.030, +0.001] | 6 / 9 |
| SKAB | `window` | 16 | 0.850 / 0.874 | -0.023 [-0.030, -0.016] | 0 / 16 |
| SKAB | `embed` | 16 | 0.850 / 0.825 | +0.025 [+0.013, +0.038] | 13 / 3 |
| NAB | `window` | 7 | 0.685 / 0.614 | +0.071 [+0.006, +0.141] | 5 / 2 |
| NAB | `embed` | 7 | 0.685 / 0.627 | +0.057 [-0.107, +0.244] | 3 / 4 |

#### Checks (a pair is one series and one seed)

| check | pairs | largest difference in ROC-AUC | in AP |
|---|---|---|---|
| `pred` of run A against the stored run of Section 7.6 | 130 | 0 | 0 |
| `embed` of run A against the stored run of Section 7.6 | 130 | 0 | 0 |
| `combined` of run A against the stored run of Section 7.6 | 130 | 0 | 0 |
| `pred` of run A0 against the stored run of Section 7.6 | 130 | 0 | 0 |
| `embed` of run A0 against the stored run of Section 7.6 | 130 | 0 | 0 |
| `combined` of run A0 against the stored run of Section 7.6 | 130 | 0 | 0 |
| PyOD `KNN` against the stored run of Section 7.2 | 29 | 0 | 0 |

#### Time per fit and per scored series, trained runs, two threads (the stored fits ran on another day, with other jobs beside them)

| group | fit, default detector, stored (s) | fit with the windows calibrated (s) | fit, two tokens (s) | scoring `pred` (s) | scoring `embed` (s) | scoring `window` (s) | scoring `multiscale` (s) |
|---|---|---|---|---|---|---|---|
| synthetic | 14.9 | 4.9 | 0.4 | 0.22 | 0.34 | 0.21 | 0.34 |
| SKAB | 50.8 | 12.6 | 1.0 | 0.13 | 0.21 | 0.13 | 0.21 |
| NAB | 19.5 | 7.4 | 0.9 | 1.36 | 1.96 | 1.33 | 1.98 |

#### Not in the plan: the candidates against `pred` in both measures (the ROC-AUC rows repeat the comparisons above; average precision was not tested)

| group | measure | A | A / `pred` | difference | better / worse | p (uncorrected) |
|---|---|---|---|---|---|---|
| synthetic | ROC-AUC | `window` | 0.823 / 0.941 | -0.118 | 0 / 15 | <0.001 |
| synthetic | ROC-AUC | `multiscale` | 0.913 / 0.941 | -0.028 | 3 / 12 | 0.001 |
| synthetic | ROC-AUC | `embed`, two tokens a window | 0.872 / 0.941 | -0.069 | 2 / 13 | <0.001 |
| synthetic | AP | `window` | 0.254 / 0.560 | -0.306 | 0 / 15 | <0.001 |
| synthetic | AP | `multiscale` | 0.446 / 0.560 | -0.115 | 1 / 14 | <0.001 |
| synthetic | AP | `embed`, two tokens a window | 0.333 / 0.560 | -0.228 | 1 / 14 | <0.001 |
| SKAB | ROC-AUC | `window` | 0.874 / 0.825 | +0.049 | 16 / 0 | <0.001 |
| SKAB | ROC-AUC | `multiscale` | 0.850 / 0.825 | +0.026 | 14 / 2 | 0.002 |
| SKAB | ROC-AUC | `embed`, two tokens a window | 0.809 / 0.825 | -0.016 | 5 / 11 | 0.016 |
| SKAB | AP | `window` | 0.781 / 0.626 | +0.155 | 16 / 0 | <0.001 |
| SKAB | AP | `multiscale` | 0.701 / 0.626 | +0.075 | 14 / 2 | <0.001 |
| SKAB | AP | `embed`, two tokens a window | 0.610 / 0.626 | -0.016 | 5 / 11 | 0.093 |
| NAB | ROC-AUC | `window` | 0.614 / 0.628 | -0.015 | 2 / 5 | 0.938 |
| NAB | ROC-AUC | `multiscale` | 0.685 / 0.628 | +0.056 | 2 / 5 | 0.938 |
| NAB | ROC-AUC | `embed`, two tokens a window | 0.666 / 0.628 | +0.038 | 3 / 4 | 0.812 |
| NAB | AP | `window` | 0.355 / 0.283 | +0.072 | 2 / 5 | 0.938 |
| NAB | AP | `multiscale` | 0.373 / 0.283 | +0.090 | 2 / 5 | 0.938 |
| NAB | AP | `embed`, two tokens a window | 0.332 / 0.283 | +0.049 | 3 / 4 | 1.000 |

#### Not in the plan: the Gaussian on raw patches (5 or 10 timestamps, no network) against the scores of the trained default network

| group | score of the trained network | measure | raw patches / network | difference | better / worse | p (uncorrected) |
|---|---|---|---|---|---|---|
| synthetic | `pred` | ROC-AUC | 0.956 / 0.941 | +0.015 | 11 / 4 | 0.048 |
| synthetic | `pred` | AP | 0.580 / 0.560 | +0.019 | 9 / 6 | 0.169 |
| synthetic | `embed` | ROC-AUC | 0.956 / 0.928 | +0.028 | 14 / 1 | <0.001 |
| synthetic | `embed` | AP | 0.580 / 0.540 | +0.040 | 12 / 3 | 0.003 |
| synthetic | `window` | ROC-AUC | 0.956 / 0.823 | +0.133 | 15 / 0 | <0.001 |
| synthetic | `window` | AP | 0.580 / 0.254 | +0.326 | 15 / 0 | <0.001 |
| synthetic | `multiscale` | ROC-AUC | 0.956 / 0.913 | +0.043 | 12 / 3 | <0.001 |
| synthetic | `multiscale` | AP | 0.580 / 0.446 | +0.134 | 15 / 0 | <0.001 |
| SKAB | `pred` | ROC-AUC | 0.862 / 0.825 | +0.037 | 16 / 0 | <0.001 |
| SKAB | `pred` | AP | 0.773 / 0.626 | +0.147 | 16 / 0 | <0.001 |
| SKAB | `embed` | ROC-AUC | 0.862 / 0.825 | +0.037 | 16 / 0 | <0.001 |
| SKAB | `embed` | AP | 0.773 / 0.618 | +0.155 | 16 / 0 | <0.001 |
| SKAB | `window` | ROC-AUC | 0.862 / 0.874 | -0.011 | 5 / 11 | 0.144 |
| SKAB | `window` | AP | 0.773 / 0.781 | -0.009 | 4 / 12 | 0.083 |
| SKAB | `multiscale` | ROC-AUC | 0.862 / 0.850 | +0.012 | 10 / 6 | 0.117 |
| SKAB | `multiscale` | AP | 0.773 / 0.701 | +0.071 | 14 / 2 | <0.001 |
| NAB | `pred` | ROC-AUC | 0.617 / 0.628 | -0.011 | 4 / 3 | 0.938 |
| NAB | `pred` | AP | 0.222 / 0.283 | -0.061 | 3 / 4 | 0.469 |
| NAB | `embed` | ROC-AUC | 0.617 / 0.627 | -0.010 | 4 / 3 | 0.938 |
| NAB | `embed` | AP | 0.222 / 0.281 | -0.059 | 3 / 4 | 0.219 |
| NAB | `window` | ROC-AUC | 0.617 / 0.614 | +0.004 | 4 / 3 | 0.938 |
| NAB | `window` | AP | 0.222 / 0.355 | -0.133 | 4 / 3 | 0.688 |
| NAB | `multiscale` | ROC-AUC | 0.617 / 0.685 | -0.067 | 4 / 3 | 0.812 |
| NAB | `multiscale` | AP | 0.222 / 0.373 | -0.151 | 4 / 3 | 0.578 |

#### NAB per series: ROC-AUC, mean of 5 seeds (trained)

| series | `pred` | `embed` | `window` | `multiscale` | `embed`, two tokens | raw patches | raw windows | PyOD `KNN` | PyOD `AutoEncoder` |
|---|---|---|---|---|---|---|---|---|---|
| ambient_temperature_system_failure | 0.507 | 0.559 | 0.200 | 0.391 | 0.506 | 0.669 | 0.620 | 0.672 | 0.849 |
| cpu_utilization_asg_misconfiguration | 0.941 | 0.903 | 0.849 | 0.930 | 0.934 | 0.817 | 0.890 | 0.854 | 0.885 |
| ec2_request_latency_system_failure | 0.560 | 0.563 | 0.988 | 0.974 | 0.875 | 0.568 | 0.989 | 0.982 | 0.983 |
| machine_temperature_system_failure | 0.684 | 0.795 | 0.401 | 0.619 | 0.541 | 0.785 | 0.707 | 0.653 | 0.833 |
| nyc_taxi | 0.566 | 0.478 | 0.943 | 0.906 | 0.750 | 0.358 | 0.615 | 0.982 | 0.879 |
| rogue_agent_key_hold | 0.539 | 0.484 | 0.336 | 0.393 | 0.415 | 0.490 | 0.369 | 0.437 | 0.402 |
| rogue_agent_key_updown | 0.602 | 0.610 | 0.577 | 0.579 | 0.642 | 0.632 | 0.620 | 0.609 | 0.600 |
| mean | 0.628 | 0.627 | 0.614 | 0.685 | 0.666 | 0.617 | 0.687 | 0.741 | 0.776 |

<!-- TSWIN:END -->

### 7.18 Seven versions from papers of November 2026: all of TSB-AD and the small benchmarks

<!-- SEVEN:BEGIN -->

*Added 2026-12-06 (version 0.7.0).* The seven versions of Section 4.12 were benchmarked like the ten versions of Section 7.11 and `scjepa` in Section 7.13.

**Setup.** The tests are in the addendum of 2026-12-06 of `results/tsb_more_plan.md`, committed with the code (commit 8961b2a) before any benchmark run. On the five TSB-AD lists, trained, default score `pred`, VUS-PR: each of the seven against the default version `lejepa` (35 tests), each against its own zero-epoch control (35), and the four versions that change `lewm` (`logcosh`, `lindjepa`, `svreg`, `sadl`) against `lewm` (20); Holm over the 90. In the three small groups, ROC-AUC, five seeds: the same comparisons, 54 tests, Holm over the 54. Before the plan was written the code had run on a toy sine series only. After the commit and before the queue, every version was run on one series of each tuning list to see that it runs on a GPU; the scores were written and no measure was computed. Every constant is as committed with the plan; nothing was tuned afterwards. All 65 TSB-AD runs have every series, none failed, and fitting and scoring took 19.3 hours in all (a little over an hour on five shared H100s, 32 runs at a time).

**Findings.**

1. **Five of the seven are ahead of the default version somewhere on TSB-AD, and four of those five are changes of `lewm`.** Against `lejepa`, after correction: `sadl` is ahead on four lists (by 0.029 to 0.085), `madjepa` on three (0.011 to 0.033), `lindjepa` and `svreg` on two each (the multivariate evaluation list, and the 472 further univariate series by 0.120 and 0.121), `logcosh` on one. None of the five is behind on any list. Pooled, `lindjepa` has the highest means of the nine versions shown (0.401 on the 200 multivariate and 0.338 on the 870 univariate series; default 0.352 and 0.267).
2. **Against `lewm` itself the changes add something on univariate series only, and not everywhere.** `lewm` was already ahead of the default (Sections 7.9 and 7.10), so the question for its four variations is what they add to it. `logcosh` adds nothing: it is behind `lewm` on three lists, by 0.003 to 0.010, and loses on 330 of the 472 further univariate series. `lindjepa` and `svreg` are ahead of `lewm` on those 472 series (+0.085 and +0.086) and nowhere else; `svreg` is behind it on the multivariate evaluation list. `sadl` is ahead on the two larger univariate lists, by 0.013 and 0.007. On the multivariate lists none of the four is ahead of `lewm`.
3. **The gain of `lindjepa` and `svreg` is YAHOO, and it is there before training** (not in the plan). On the 259 YAHOO series they have 0.370 and 0.387 against 0.208 for `lewm` (+0.163 and +0.179); on the other 611 univariate series they are 0.009 and 0.027 below it. Their zero-epoch controls already have 0.362 and 0.390 on YAHOO, where the untrained `lewm` has 0.226. Both predictors start near "the next embedding is the current one" (a linear map initialised to the identity; a residual with a gate of 0.1). A likely reading, which was not tested, is that their error is then mostly the change between neighbouring patches, which is what a point anomaly produces. Training `svreg` does not move its score on the 472 series (0.298 trained, 0.306 untrained, not separated). The two versions lose as much on OPPORTUNITY: 0.214 and 0.083 on its 29 univariate series against 0.804 for the default, better on 1 and on none.
4. **`sadl` gains where the default is weakest, on ECG and UCR** (not in the plan). On the 49 multivariate ECG recordings it has 0.281 against 0.156 for the default and 0.244 for `lewm`; on the 228 UCR series 0.146 against 0.036 and 0.089, better than `lewm` on 186. Here training is what does it (0.173 and 0.027 untrained). It stays far below the scores of whole windows on the same series (Sections 7.15 and 7.16: 0.508 on the ECG recordings).
5. **`madjepa` is the only one of the seven that is never behind the default, on either benchmark.** It is ahead on three TSB-AD lists and on SKAB, and not separated in the other four comparisons. The margins are small (+0.013 and +0.029 pooled; +0.015 ROC-AUC on SKAB) and broad: it is better on 132 of 200 multivariate and 547 of 870 univariate series, most on WSD (+0.111) and the univariate SMD series (+0.100). Its `embed` score is that of an EMA encoder and is weak (0.290 and 0.351).
6. **`hitsjepa` and `rejepa` are behind.** `rejepa` is behind the default on three lists and last or next to last of the 34 versions on the three univariate lists; `hitsjepa` is behind on the multivariate evaluation list and not separated elsewhere. Both learn the most from training (all ten tests against the zero-epoch control), from a low start (0.126 and 0.148 untrained on the multivariate series).
7. **Training helps the default score of all seven.** 26 of the 35 tests against the zero-epoch control are significant, all with the trained model ahead; none is reversed. Eight of the nine others are on the two tuning lists; the ninth is `svreg` on the 472 further univariate series.
8. **The small benchmarks say something else.** On SKAB six of the seven are behind the default (ROC-AUC 0.295 to 0.714 against 0.825) and only `madjepa` is ahead (0.840). On the synthetic series and on NAB no version is separated from the default (0.816 to 0.934 against 0.941; 0.590 to 0.650 against 0.628), though all seven have a lower mean on the synthetic series. `lewm` itself has 0.726 on SKAB (Section 7.8), and `lindjepa`, `svreg` and `sadl` are behind it there. `sadl` is below chance on SKAB after training (0.295; 0.734 untrained; worse on all 16 files), and its `embed` score falls too (0.575 against 0.813). SKAB's test files are in another operating regime than the training file; why this version fails there this badly was not looked for. On SKAB the `embed` score of `svreg` (0.915) is the highest of the nine versions shown (no test).
9. **None of the seven changes the larger picture** (no tests). None is first of the 34 versions on any list (`straight`, `hepa`, `vicreg` and `lenepa` keep the first places). The highest pooled means, 0.401 and 0.338 for `lindjepa`, are below PyOD's `TimeSeriesOD` with `KNN` (0.452 and 0.404) and with `AutoEncoder` (0.440 and 0.408), below the default version with `score='window'` (0.472 and 0.459), and on the univariate series below the Gaussian on raw patches without a network (0.508).
10. **Cost.** Six of the seven fit in 0.7 to 1.1 times the time of the default; `rejepa`, with its decoders, needs 1.4 times. No run used more than 0.6 GB of GPU memory.

**What this means.**

* For a user who wants a higher mean on TSB-AD with the default score, `lindjepa` and `sadl` join `lewm`, `vicreg` and `lambdajepa` as versions that are ahead of the default, and `madjepa` is a small and even improvement. None of this holds on SKAB except for `madjepa`: where the test data may be in another regime the default stays the safer choice.
* A robust loss in place of the squared error (`logcosh`) does not help this detector; a predictor that starts from "no change" (`lindjepa`, `svreg`) helps on point anomalies and hurts where the normal series itself moves; reconstructing spectra next to the latent loss (`rejepa`) and a spectral term on the embeddings (`hitsjepa`) do not help at this budget.
* The default version and the default score are unchanged, as the plan says.
* The limits: one seed on TSB-AD and five on the small benchmarks; one training budget; every recipe is the paper's objective inside this detector, with the constants the papers leave open set here once (Section 4.12), so the results say nothing about the papers' own tasks. `madjepa` in particular uses weights that its paper sets per dataset with labels, and a generator of pseudo-anomalies of our own. All five TSB-AD lists had been used by earlier sections, although nothing about the seven was chosen on them. Findings 3, 4 and 9 are not planned tests.

Coverage: the seven versions, trained and with zero epochs (`logcosh` shares the zero-epoch control of `lewm`), on 5 lists (1070 series); every run has every series; series with an error: 0; fitting and scoring took 19.3 hours in all; largest GPU memory of a run 0.6 GB.

#### Mean VUS-PR, trained / zero epochs, per list and for the two sets pooled (`logcosh` shares the zero-epoch control of `lewm`); the rows of `lejepa` and `lewm` are from Sections 7.9 to 7.11

| version | score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 | 0.352 / 0.347 | 0.267 / 0.235 |
| lejepa (default) | `embed` | 0.353 / 0.352 | 0.373 / 0.375 | 0.461 / 0.467 | 0.449 / 0.459 | 0.432 / 0.435 | 0.355 / 0.355 | 0.445 / 0.449 |
| lejepa (default) | `combined` | 0.352 / 0.351 | 0.368 / 0.368 | 0.455 / 0.458 | 0.443 / 0.447 | 0.401 / 0.403 | 0.354 / 0.353 | 0.425 / 0.427 |
| lewm | `pred` | 0.386 / 0.369 | 0.441 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.213 / 0.143 | 0.392 / 0.371 | 0.296 / 0.219 |
| lewm | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.462 / 0.472 | 0.435 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.447 / 0.454 |
| lewm | `combined` | 0.385 / 0.373 | 0.414 / 0.396 | 0.482 / 0.473 | 0.454 / 0.439 | 0.442 / 0.436 | 0.388 / 0.376 | 0.459 / 0.451 |
| logcosh | `pred` | 0.383 / 0.369 | 0.426 / 0.391 | 0.387 / 0.309 | 0.400 / 0.304 | 0.203 / 0.143 | 0.388 / 0.371 | 0.288 / 0.219 |
| logcosh | `embed` | 0.367 / 0.366 | 0.384 / 0.388 | 0.461 / 0.472 | 0.434 / 0.437 | 0.438 / 0.442 | 0.368 / 0.368 | 0.447 / 0.454 |
| logcosh | `combined` | 0.383 / 0.373 | 0.405 / 0.396 | 0.479 / 0.473 | 0.452 / 0.439 | 0.440 / 0.436 | 0.385 / 0.376 | 0.456 / 0.451 |
| lindjepa | `pred` | 0.395 / 0.366 | 0.453 / 0.385 | 0.390 / 0.357 | 0.362 / 0.331 | 0.297 / 0.279 | 0.401 / 0.368 | 0.338 / 0.313 |
| lindjepa | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.465 / 0.472 | 0.434 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.449 / 0.454 |
| lindjepa | `combined` | 0.391 / 0.374 | 0.420 / 0.391 | 0.486 / 0.475 | 0.456 / 0.440 | 0.444 / 0.442 | 0.394 / 0.376 | 0.462 / 0.455 |
| svreg | `pred` | 0.379 / 0.352 | 0.437 / 0.380 | 0.372 / 0.345 | 0.340 / 0.339 | 0.298 / 0.306 | 0.385 / 0.355 | 0.330 / 0.323 |
| svreg | `embed` | 0.363 / 0.366 | 0.387 / 0.388 | 0.459 / 0.472 | 0.433 / 0.437 | 0.437 / 0.442 | 0.365 / 0.368 | 0.446 / 0.454 |
| svreg | `combined` | 0.385 / 0.374 | 0.415 / 0.391 | 0.479 / 0.477 | 0.447 / 0.444 | 0.442 / 0.443 | 0.388 / 0.376 | 0.457 / 0.457 |
| sadl | `pred` | 0.386 / 0.348 | 0.448 / 0.384 | 0.408 / 0.230 | 0.367 / 0.201 | 0.219 / 0.114 | 0.393 / 0.352 | 0.303 / 0.166 |
| sadl | `embed` | 0.365 / 0.366 | 0.400 / 0.393 | 0.459 / 0.464 | 0.437 / 0.436 | 0.394 / 0.391 | 0.369 / 0.369 | 0.423 / 0.423 |
| sadl | `combined` | 0.387 / 0.373 | 0.431 / 0.398 | 0.486 / 0.463 | 0.457 / 0.437 | 0.413 / 0.391 | 0.391 / 0.375 | 0.445 / 0.423 |
| hitsjepa | `pred` | 0.285 / 0.123 | 0.325 / 0.155 | 0.360 / 0.226 | 0.329 / 0.172 | 0.143 / 0.053 | 0.289 / 0.126 | 0.240 / 0.129 |
| hitsjepa | `embed` | 0.290 / 0.287 | 0.283 / 0.319 | 0.343 / 0.288 | 0.320 / 0.282 | 0.418 / 0.396 | 0.290 / 0.290 | 0.382 / 0.346 |
| hitsjepa | `combined` | 0.304 / 0.287 | 0.296 / 0.314 | 0.388 / 0.302 | 0.384 / 0.286 | 0.454 / 0.411 | 0.304 / 0.290 | 0.424 / 0.360 |
| rejepa | `pred` | 0.283 / 0.144 | 0.312 / 0.182 | 0.269 / 0.226 | 0.217 / 0.141 | 0.089 / 0.063 | 0.286 / 0.148 | 0.168 / 0.133 |
| rejepa | `embed` | 0.288 / 0.287 | 0.322 / 0.319 | 0.300 / 0.288 | 0.298 / 0.282 | 0.400 / 0.396 | 0.291 / 0.290 | 0.355 / 0.346 |
| rejepa | `combined` | 0.295 / 0.284 | 0.319 / 0.319 | 0.322 / 0.309 | 0.320 / 0.312 | 0.416 / 0.425 | 0.297 / 0.287 | 0.373 / 0.372 |
| madjepa | `pred` | 0.362 / 0.348 | 0.396 / 0.352 | 0.401 / 0.348 | 0.373 / 0.305 | 0.210 / 0.152 | 0.365 / 0.349 | 0.296 / 0.239 |
| madjepa | `embed` | 0.286 / 0.287 | 0.325 / 0.319 | 0.295 / 0.288 | 0.288 / 0.282 | 0.398 / 0.396 | 0.290 / 0.290 | 0.351 / 0.346 |
| madjepa | `combined` | 0.356 / 0.350 | 0.391 / 0.371 | 0.441 / 0.431 | 0.441 / 0.422 | 0.340 / 0.329 | 0.360 / 0.352 | 0.386 / 0.375 |
| no network (raw patches) | `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |

#### The readings of the 90 tests of the addendum, per version and list (trained, `pred`, VUS-PR; two-sided Wilcoxon signed-rank over series, Holm over the 90)

| version | against | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | in all |
|---|---|---|---|---|---|---|---|
| `logcosh` | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | not separated | 4 not separated, 1 ahead |
| `lindjepa` | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | ahead | 3 not separated, 2 ahead |
| `svreg` | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | ahead | 3 not separated, 2 ahead |
| `sadl` | the default version `lejepa`, trained | ahead | ahead | ahead | not separated | ahead | 4 ahead, 1 not separated |
| `hitsjepa` | the default version `lejepa`, trained | behind | not separated | not separated | not separated | not separated | 4 not separated, 1 behind |
| `rejepa` | the default version `lejepa`, trained | behind | not separated | behind | not separated | behind | 3 behind, 2 not separated |
| `madjepa` | the default version `lejepa`, trained | ahead | not separated | ahead | not separated | ahead | 3 ahead, 2 not separated |
| `logcosh` | its zero-epoch control | training helps | not separated | training helps | not separated | training helps | 3 training helps, 2 not separated |
| `lindjepa` | its zero-epoch control | training helps | not separated | training helps | not separated | training helps | 3 training helps, 2 not separated |
| `svreg` | its zero-epoch control | training helps | not separated | training helps | not separated | not separated | 3 not separated, 2 training helps |
| `sadl` | its zero-epoch control | training helps | not separated | training helps | training helps | training helps | 4 training helps, 1 not separated |
| `hitsjepa` | its zero-epoch control | training helps | training helps | training helps | training helps | training helps | 5 training helps |
| `rejepa` | its zero-epoch control | training helps | training helps | training helps | training helps | training helps | 5 training helps |
| `madjepa` | its zero-epoch control | training helps | not separated | training helps | training helps | training helps | 4 training helps, 1 not separated |
| `logcosh` | `lewm`, trained | behind | not separated | behind | not separated | behind | 3 behind, 2 not separated |
| `lindjepa` | `lewm`, trained | not separated | not separated | not separated | not separated | ahead | 4 not separated, 1 ahead |
| `svreg` | `lewm`, trained | behind | not separated | not separated | not separated | ahead | 3 not separated, 1 behind, 1 ahead |
| `sadl` | `lewm`, trained | not separated | not separated | ahead | not separated | ahead | 3 not separated, 2 ahead |

#### The 90 tests in full (CI: bootstrap over series)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 90) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `logcosh` | the default version `lejepa`, trained | M-Eva | 180 | 0.383 / 0.351 | +0.033 [+0.021, +0.045] | 140 / 40 | <0.001 | <0.001 | ahead |
| 2 | A | `logcosh` | the default version `lejepa`, trained | M-Tuning | 20 | 0.426 / 0.363 | +0.063 [+0.027, +0.103] | 17 / 3 | 0.001 | 0.057 | not separated |
| 3 | A | `logcosh` | the default version `lejepa`, trained | U-Eva | 350 | 0.387 / 0.378 | +0.009 [-0.012, +0.030] | 193 / 152 | 0.015 | 0.374 | not separated |
| 4 | A | `logcosh` | the default version `lejepa`, trained | U-Tuning | 48 | 0.400 / 0.337 | +0.063 [+0.020, +0.111] | 31 / 16 | 0.006 | 0.215 | not separated |
| 5 | A | `logcosh` | the default version `lejepa`, trained | U-Rest | 472 | 0.203 / 0.177 | +0.026 [+0.009, +0.044] | 268 / 200 | 0.005 | 0.178 | not separated |
| 6 | A | `lindjepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.395 / 0.351 | +0.044 [+0.029, +0.061] | 120 / 60 | <0.001 | <0.001 | ahead |
| 7 | A | `lindjepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.453 / 0.363 | +0.090 [+0.041, +0.143] | 14 / 6 | 0.004 | 0.152 | not separated |
| 8 | A | `lindjepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.390 / 0.378 | +0.012 [-0.019, +0.043] | 209 / 139 | 0.003 | 0.123 | not separated |
| 9 | A | `lindjepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.362 / 0.337 | +0.025 [-0.051, +0.097] | 32 / 15 | 0.083 | 1.000 | not separated |
| 10 | A | `lindjepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.297 / 0.177 | +0.120 [+0.092, +0.149] | 321 / 149 | <0.001 | <0.001 | ahead |
| 11 | A | `svreg` | the default version `lejepa`, trained | M-Eva | 180 | 0.379 / 0.351 | +0.029 [+0.010, +0.049] | 110 / 70 | <0.001 | 0.042 | ahead |
| 12 | A | `svreg` | the default version `lejepa`, trained | M-Tuning | 20 | 0.437 / 0.363 | +0.074 [+0.030, +0.123] | 14 / 6 | 0.007 | 0.226 | not separated |
| 13 | A | `svreg` | the default version `lejepa`, trained | U-Eva | 350 | 0.372 / 0.378 | -0.006 [-0.039, +0.027] | 199 / 149 | 0.074 | 1.000 | not separated |
| 14 | A | `svreg` | the default version `lejepa`, trained | U-Tuning | 48 | 0.340 / 0.337 | +0.004 [-0.079, +0.081] | 29 / 18 | 0.224 | 1.000 | not separated |
| 15 | A | `svreg` | the default version `lejepa`, trained | U-Rest | 472 | 0.298 / 0.177 | +0.121 [+0.092, +0.151] | 313 / 157 | <0.001 | <0.001 | ahead |
| 16 | A | `sadl` | the default version `lejepa`, trained | M-Eva | 180 | 0.386 / 0.351 | +0.036 [+0.021, +0.051] | 121 / 59 | <0.001 | <0.001 | ahead |
| 17 | A | `sadl` | the default version `lejepa`, trained | M-Tuning | 20 | 0.448 / 0.363 | +0.085 [+0.037, +0.140] | 16 / 4 | 0.001 | 0.050 | ahead |
| 18 | A | `sadl` | the default version `lejepa`, trained | U-Eva | 350 | 0.408 / 0.378 | +0.029 [+0.006, +0.053] | 218 / 129 | <0.001 | <0.001 | ahead |
| 19 | A | `sadl` | the default version `lejepa`, trained | U-Tuning | 48 | 0.367 / 0.337 | +0.031 [-0.026, +0.091] | 30 / 16 | 0.164 | 1.000 | not separated |
| 20 | A | `sadl` | the default version `lejepa`, trained | U-Rest | 472 | 0.219 / 0.177 | +0.042 [+0.021, +0.063] | 290 / 179 | <0.001 | <0.001 | ahead |
| 21 | A | `hitsjepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.285 / 0.351 | -0.065 [-0.093, -0.040] | 57 / 123 | <0.001 | <0.001 | behind |
| 22 | A | `hitsjepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.325 / 0.363 | -0.038 [-0.107, +0.023] | 6 / 14 | 0.216 | 1.000 | not separated |
| 23 | A | `hitsjepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.360 / 0.378 | -0.018 [-0.045, +0.007] | 180 / 169 | 0.931 | 1.000 | not separated |
| 24 | A | `hitsjepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.329 / 0.337 | -0.007 [-0.108, +0.089] | 23 / 25 | 0.673 | 1.000 | not separated |
| 25 | A | `hitsjepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.143 / 0.177 | -0.034 [-0.055, -0.015] | 226 / 243 | 0.017 | 0.419 | not separated |
| 26 | A | `rejepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.283 / 0.351 | -0.068 [-0.094, -0.042] | 65 / 115 | <0.001 | <0.001 | behind |
| 27 | A | `rejepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.312 / 0.363 | -0.051 [-0.110, -0.001] | 3 / 17 | 0.014 | 0.354 | not separated |
| 28 | A | `rejepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.269 / 0.378 | -0.110 [-0.135, -0.084] | 131 / 218 | <0.001 | <0.001 | behind |
| 29 | A | `rejepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.217 / 0.337 | -0.119 [-0.203, -0.044] | 14 / 34 | 0.007 | 0.215 | not separated |
| 30 | A | `rejepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.089 / 0.177 | -0.089 [-0.109, -0.070] | 157 / 313 | <0.001 | <0.001 | behind |
| 31 | A | `madjepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.362 / 0.351 | +0.011 [+0.004, +0.018] | 120 / 56 | <0.001 | <0.001 | ahead |
| 32 | A | `madjepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.396 / 0.363 | +0.033 [+0.005, +0.077] | 12 / 8 | 0.097 | 1.000 | not separated |
| 33 | A | `madjepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.401 / 0.378 | +0.023 [+0.014, +0.032] | 226 / 115 | <0.001 | <0.001 | ahead |
| 34 | A | `madjepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.373 / 0.337 | +0.036 [+0.009, +0.074] | 31 / 15 | 0.004 | 0.138 | not separated |
| 35 | A | `madjepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.210 / 0.177 | +0.033 [+0.021, +0.045] | 290 / 169 | <0.001 | <0.001 | ahead |
| 36 | B | `logcosh` | its zero-epoch control | M-Eva | 180 | 0.383 / 0.369 | +0.015 [+0.004, +0.026] | 123 / 55 | <0.001 | 0.008 | training helps |
| 37 | B | `logcosh` | its zero-epoch control | M-Tuning | 20 | 0.426 / 0.391 | +0.035 [-0.002, +0.079] | 15 / 5 | 0.053 | 1.000 | not separated |
| 38 | B | `logcosh` | its zero-epoch control | U-Eva | 350 | 0.387 / 0.309 | +0.078 [+0.057, +0.101] | 236 / 107 | <0.001 | <0.001 | training helps |
| 39 | B | `logcosh` | its zero-epoch control | U-Tuning | 48 | 0.400 / 0.304 | +0.096 [+0.040, +0.161] | 27 / 21 | 0.010 | 0.278 | not separated |
| 40 | B | `logcosh` | its zero-epoch control | U-Rest | 472 | 0.203 / 0.143 | +0.060 [+0.041, +0.079] | 291 / 174 | <0.001 | <0.001 | training helps |
| 41 | B | `lindjepa` | its zero-epoch control | M-Eva | 180 | 0.395 / 0.366 | +0.029 [+0.014, +0.044] | 119 / 61 | <0.001 | <0.001 | training helps |
| 42 | B | `lindjepa` | its zero-epoch control | M-Tuning | 20 | 0.453 / 0.385 | +0.068 [+0.016, +0.132] | 13 / 7 | 0.048 | 1.000 | not separated |
| 43 | B | `lindjepa` | its zero-epoch control | U-Eva | 350 | 0.390 / 0.357 | +0.033 [+0.020, +0.047] | 218 / 126 | <0.001 | <0.001 | training helps |
| 44 | B | `lindjepa` | its zero-epoch control | U-Tuning | 48 | 0.362 / 0.331 | +0.031 [+0.005, +0.056] | 32 / 16 | 0.003 | 0.103 | not separated |
| 45 | B | `lindjepa` | its zero-epoch control | U-Rest | 472 | 0.297 / 0.279 | +0.018 [+0.010, +0.028] | 301 / 168 | <0.001 | <0.001 | training helps |
| 46 | B | `svreg` | its zero-epoch control | M-Eva | 180 | 0.379 / 0.352 | +0.027 [+0.011, +0.045] | 120 / 57 | <0.001 | <0.001 | training helps |
| 47 | B | `svreg` | its zero-epoch control | M-Tuning | 20 | 0.437 / 0.380 | +0.057 [+0.015, +0.113] | 16 / 4 | 0.012 | 0.326 | not separated |
| 48 | B | `svreg` | its zero-epoch control | U-Eva | 350 | 0.372 / 0.345 | +0.027 [+0.016, +0.039] | 215 / 128 | <0.001 | <0.001 | training helps |
| 49 | B | `svreg` | its zero-epoch control | U-Tuning | 48 | 0.340 / 0.339 | +0.001 [-0.019, +0.022] | 26 / 22 | 0.964 | 1.000 | not separated |
| 50 | B | `svreg` | its zero-epoch control | U-Rest | 472 | 0.298 / 0.306 | -0.007 [-0.017, +0.002] | 252 / 210 | 0.542 | 1.000 | not separated |
| 51 | B | `sadl` | its zero-epoch control | M-Eva | 180 | 0.386 / 0.348 | +0.039 [+0.023, +0.055] | 121 / 58 | <0.001 | <0.001 | training helps |
| 52 | B | `sadl` | its zero-epoch control | M-Tuning | 20 | 0.448 / 0.384 | +0.063 [+0.004, +0.140] | 12 / 8 | 0.202 | 1.000 | not separated |
| 53 | B | `sadl` | its zero-epoch control | U-Eva | 350 | 0.408 / 0.230 | +0.177 [+0.152, +0.203] | 284 / 62 | <0.001 | <0.001 | training helps |
| 54 | B | `sadl` | its zero-epoch control | U-Tuning | 48 | 0.367 / 0.201 | +0.167 [+0.102, +0.237] | 39 / 8 | <0.001 | <0.001 | training helps |
| 55 | B | `sadl` | its zero-epoch control | U-Rest | 472 | 0.219 / 0.114 | +0.105 [+0.087, +0.123] | 340 / 128 | <0.001 | <0.001 | training helps |
| 56 | B | `hitsjepa` | its zero-epoch control | M-Eva | 180 | 0.285 / 0.123 | +0.162 [+0.127, +0.200] | 148 / 32 | <0.001 | <0.001 | training helps |
| 57 | B | `hitsjepa` | its zero-epoch control | M-Tuning | 20 | 0.325 / 0.155 | +0.170 [+0.079, +0.281] | 16 / 4 | 0.001 | 0.044 | training helps |
| 58 | B | `hitsjepa` | its zero-epoch control | U-Eva | 350 | 0.360 / 0.226 | +0.134 [+0.109, +0.159] | 275 / 75 | <0.001 | <0.001 | training helps |
| 59 | B | `hitsjepa` | its zero-epoch control | U-Tuning | 48 | 0.329 / 0.172 | +0.157 [+0.081, +0.238] | 35 / 13 | <0.001 | <0.001 | training helps |
| 60 | B | `hitsjepa` | its zero-epoch control | U-Rest | 472 | 0.143 / 0.053 | +0.090 [+0.075, +0.106] | 359 / 113 | <0.001 | <0.001 | training helps |
| 61 | B | `rejepa` | its zero-epoch control | M-Eva | 180 | 0.283 / 0.144 | +0.139 [+0.107, +0.174] | 152 / 28 | <0.001 | <0.001 | training helps |
| 62 | B | `rejepa` | its zero-epoch control | M-Tuning | 20 | 0.312 / 0.182 | +0.130 [+0.038, +0.239] | 18 / 2 | 0.001 | 0.044 | training helps |
| 63 | B | `rejepa` | its zero-epoch control | U-Eva | 350 | 0.269 / 0.226 | +0.043 [+0.018, +0.068] | 231 / 119 | <0.001 | <0.001 | training helps |
| 64 | B | `rejepa` | its zero-epoch control | U-Tuning | 48 | 0.217 / 0.141 | +0.076 [+0.023, +0.136] | 36 / 12 | <0.001 | 0.040 | training helps |
| 65 | B | `rejepa` | its zero-epoch control | U-Rest | 472 | 0.089 / 0.063 | +0.025 [+0.015, +0.036] | 269 / 203 | <0.001 | 0.014 | training helps |
| 66 | B | `madjepa` | its zero-epoch control | M-Eva | 180 | 0.362 / 0.348 | +0.013 [+0.006, +0.023] | 122 / 51 | <0.001 | <0.001 | training helps |
| 67 | B | `madjepa` | its zero-epoch control | M-Tuning | 20 | 0.396 / 0.352 | +0.044 [+0.003, +0.107] | 12 / 8 | 0.245 | 1.000 | not separated |
| 68 | B | `madjepa` | its zero-epoch control | U-Eva | 350 | 0.401 / 0.348 | +0.053 [+0.039, +0.069] | 263 / 76 | <0.001 | <0.001 | training helps |
| 69 | B | `madjepa` | its zero-epoch control | U-Tuning | 48 | 0.373 / 0.305 | +0.068 [+0.027, +0.121] | 34 / 10 | <0.001 | 0.001 | training helps |
| 70 | B | `madjepa` | its zero-epoch control | U-Rest | 472 | 0.210 / 0.152 | +0.057 [+0.045, +0.070] | 345 / 107 | <0.001 | <0.001 | training helps |
| 71 | C | `logcosh` | `lewm`, trained | M-Eva | 180 | 0.383 / 0.386 | -0.003 [-0.009, +0.005] | 66 / 112 | <0.001 | 0.006 | behind |
| 72 | C | `logcosh` | `lewm`, trained | M-Tuning | 20 | 0.426 / 0.441 | -0.015 [-0.028, -0.004] | 6 / 14 | 0.008 | 0.249 | not separated |
| 73 | C | `logcosh` | `lewm`, trained | U-Eva | 350 | 0.387 / 0.394 | -0.007 [-0.010, -0.004] | 84 / 240 | <0.001 | <0.001 | behind |
| 74 | C | `logcosh` | `lewm`, trained | U-Tuning | 48 | 0.400 / 0.398 | +0.001 [-0.006, +0.014] | 17 / 27 | 0.009 | 0.251 | not separated |
| 75 | C | `logcosh` | `lewm`, trained | U-Rest | 472 | 0.203 / 0.213 | -0.010 [-0.014, -0.006] | 100 / 330 | <0.001 | <0.001 | behind |
| 76 | C | `lindjepa` | `lewm`, trained | M-Eva | 180 | 0.395 / 0.386 | +0.009 [-0.002, +0.020] | 89 / 91 | 0.472 | 1.000 | not separated |
| 77 | C | `lindjepa` | `lewm`, trained | M-Tuning | 20 | 0.453 / 0.441 | +0.012 [-0.001, +0.026] | 12 / 8 | 0.143 | 1.000 | not separated |
| 78 | C | `lindjepa` | `lewm`, trained | U-Eva | 350 | 0.390 / 0.394 | -0.004 [-0.025, +0.017] | 175 / 170 | 0.974 | 1.000 | not separated |
| 79 | C | `lindjepa` | `lewm`, trained | U-Tuning | 48 | 0.362 / 0.398 | -0.037 [-0.090, +0.005] | 21 / 25 | 0.403 | 1.000 | not separated |
| 80 | C | `lindjepa` | `lewm`, trained | U-Rest | 472 | 0.297 / 0.213 | +0.085 [+0.061, +0.109] | 288 / 178 | <0.001 | <0.001 | ahead |
| 81 | C | `svreg` | `lewm`, trained | M-Eva | 180 | 0.379 / 0.386 | -0.007 [-0.024, +0.011] | 58 / 122 | <0.001 | <0.001 | behind |
| 82 | C | `svreg` | `lewm`, trained | M-Tuning | 20 | 0.437 / 0.441 | -0.004 [-0.027, +0.019] | 7 / 13 | 0.622 | 1.000 | not separated |
| 83 | C | `svreg` | `lewm`, trained | U-Eva | 350 | 0.372 / 0.394 | -0.022 [-0.048, +0.003] | 151 / 196 | 0.007 | 0.226 | not separated |
| 84 | C | `svreg` | `lewm`, trained | U-Tuning | 48 | 0.340 / 0.398 | -0.058 [-0.121, -0.009] | 19 / 28 | 0.052 | 1.000 | not separated |
| 85 | C | `svreg` | `lewm`, trained | U-Rest | 472 | 0.298 / 0.213 | +0.086 [+0.061, +0.112] | 254 / 214 | <0.001 | 0.007 | ahead |
| 86 | C | `sadl` | `lewm`, trained | M-Eva | 180 | 0.386 / 0.386 | +0.000 [-0.008, +0.008] | 81 / 99 | 0.485 | 1.000 | not separated |
| 87 | C | `sadl` | `lewm`, trained | M-Tuning | 20 | 0.448 / 0.441 | +0.006 [-0.009, +0.024] | 10 / 10 | 0.985 | 1.000 | not separated |
| 88 | C | `sadl` | `lewm`, trained | U-Eva | 350 | 0.408 / 0.394 | +0.013 [-0.002, +0.028] | 217 / 130 | <0.001 | 0.024 | ahead |
| 89 | C | `sadl` | `lewm`, trained | U-Tuning | 48 | 0.367 / 0.398 | -0.031 [-0.070, +0.007] | 21 / 26 | 0.465 | 1.000 | not separated |
| 90 | C | `sadl` | `lewm`, trained | U-Rest | 472 | 0.219 / 0.213 | +0.007 [-0.007, +0.020] | 271 / 194 | <0.001 | 0.010 | ahead |

#### Not tested: place of each version among the 34 trained versions, score `pred` (mean VUS-PR, place)

| version | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest |
|---|---|---|---|---|---|
| `logcosh` | 0.383, 7 of 34 | 0.426, 9 of 34 | 0.387, 11 of 34 | 0.400, 3 of 34 | 0.203, 10 of 34 |
| `lindjepa` | 0.395, 3 of 34 | 0.453, 2 of 34 | 0.390, 9 of 34 | 0.362, 10 of 34 | 0.297, 3 of 34 |
| `svreg` | 0.379, 9 of 34 | 0.437, 6 of 34 | 0.372, 15 of 34 | 0.340, 14 of 34 | 0.298, 2 of 34 |
| `sadl` | 0.386, 4 of 34 | 0.448, 3 of 34 | 0.408, 3 of 34 | 0.367, 8 of 34 | 0.219, 6 of 34 |
| `hitsjepa` | 0.285, 28 of 34 | 0.325, 31 of 34 | 0.360, 18 of 34 | 0.329, 19 of 34 | 0.143, 26 of 34 |
| `rejepa` | 0.283, 29 of 34 | 0.312, 32 of 34 | 0.269, 33 of 34 | 0.217, 33 of 34 | 0.089, 34 of 34 |
| `madjepa` | 0.362, 10 of 34 | 0.396, 10 of 34 | 0.401, 4 of 34 | 0.373, 7 of 34 | 0.210, 9 of 34 |
| first of the 34 | straight 0.427 | hepa 0.481 | hepa 0.418 | vicreg 0.410 | lenepa 0.342 |

#### Not tested: time to fit the trained runs on all five lists (shared GPUs, so a rough figure)

| version | series | fitting, hours | seconds per series | relative to lejepa |
|---|---|---|---|---|
| `lejepa` | 1070 | 1.87 | 6.3 | 1.00 |
| `lewm` | 1070 | 1.03 | 3.5 | 0.55 |
| `logcosh` | 1070 | 1.26 | 4.3 | 0.67 |
| `lindjepa` | 1070 | 1.54 | 5.2 | 0.82 |
| `svreg` | 1070 | 1.27 | 4.3 | 0.68 |
| `sadl` | 1070 | 2.11 | 7.1 | 1.13 |
| `hitsjepa` | 1070 | 1.76 | 5.9 | 0.94 |
| `rejepa` | 1070 | 2.59 | 8.7 | 1.39 |
| `madjepa` | 1070 | 1.29 | 4.4 | 0.69 |

#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all 200 multivariate series (the lists pooled)

| dataset | series | lejepa | lewm | logcosh | lindjepa | svreg | sadl | hitsjepa | rejepa | madjepa | highest |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.270 | 0.246 | 0.285 | 0.229 | 0.311 | 0.183 | 0.171 | 0.229 | sadl |
| Exathlon | 27 | 0.898 | 0.901 | 0.901 | 0.895 | 0.877 | 0.881 | 0.745 | 0.719 | 0.900 | lewm |
| SMAP | 27 | 0.286 | 0.376 | 0.386 | 0.378 | 0.398 | 0.380 | 0.152 | 0.178 | 0.305 | svreg |
| GHL | 25 | 0.015 | 0.014 | 0.015 | 0.023 | 0.014 | 0.016 | 0.022 | 0.015 | 0.015 | lindjepa |
| SMD | 22 | 0.434 | 0.436 | 0.439 | 0.480 | 0.444 | 0.415 | 0.260 | 0.264 | 0.434 | lindjepa |
| MSL | 16 | 0.399 | 0.438 | 0.438 | 0.435 | 0.432 | 0.425 | 0.234 | 0.284 | 0.398 | logcosh |
| MITDB | 13 | 0.074 | 0.121 | 0.109 | 0.132 | 0.130 | 0.142 | 0.089 | 0.060 | 0.086 | sadl |
| TAO | 13 | 0.841 | 0.870 | 0.871 | 0.845 | 0.845 | 0.825 | 0.834 | 0.829 | 0.847 | logcosh |
| OPPORTUNITY | 8 | 0.128 | 0.134 | 0.136 | 0.120 | 0.115 | 0.124 | 0.198 | 0.188 | 0.128 | hitsjepa |
| CATSv2 | 6 | 0.161 | 0.171 | 0.156 | 0.227 | 0.273 | 0.156 | 0.143 | 0.088 | 0.111 | svreg |
| LTDB | 5 | 0.295 | 0.409 | 0.375 | 0.433 | 0.348 | 0.454 | 0.321 | 0.327 | 0.334 | sadl |
| SWaT | 2 | 0.357 | 0.338 | 0.351 | 0.332 | 0.320 | 0.370 | 0.410 | 0.444 | 0.380 | rejepa |
| CreditCard | 1 | 0.123 | 0.092 | 0.093 | 0.076 | 0.077 | 0.084 | 0.134 | 0.035 | 0.124 | hitsjepa |
| PSM | 1 | 0.197 | 0.207 | 0.249 | 0.342 | 0.225 | 0.248 | 0.172 | 0.248 | 0.235 | lindjepa |
| Genesis | 1 | 0.030 | 0.211 | 0.039 | 0.122 | 0.038 | 0.305 | 0.021 | 0.020 | 0.047 | sadl |
| GECCO | 1 | 0.039 | 0.035 | 0.037 | 0.232 | 0.226 | 0.041 | 0.380 | 0.330 | 0.037 | hitsjepa |
| Daphnet | 1 | 0.438 | 0.334 | 0.336 | 0.294 | 0.333 | 0.336 | 0.373 | 0.227 | 0.390 | lejepa |
| all | 200 | 0.352 | 0.392 | 0.388 | 0.401 | 0.385 | 0.393 | 0.289 | 0.286 | 0.365 | lindjepa |

#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all 870 univariate series (the lists pooled)

| dataset | series | lejepa | lewm | logcosh | lindjepa | svreg | sadl | hitsjepa | rejepa | madjepa | highest |
|---|---|---|---|---|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.208 | 0.201 | 0.370 | 0.387 | 0.176 | 0.101 | 0.061 | 0.222 | svreg |
| UCR | 228 | 0.036 | 0.089 | 0.075 | 0.082 | 0.064 | 0.146 | 0.078 | 0.038 | 0.051 | sadl |
| WSD | 111 | 0.265 | 0.383 | 0.378 | 0.436 | 0.430 | 0.408 | 0.334 | 0.188 | 0.376 | lindjepa |
| SMD | 38 | 0.506 | 0.689 | 0.687 | 0.708 | 0.696 | 0.676 | 0.637 | 0.338 | 0.606 | lindjepa |
| Exathlon | 32 | 0.923 | 0.787 | 0.789 | 0.793 | 0.842 | 0.828 | 0.941 | 0.814 | 0.939 | hitsjepa |
| OPPORTUNITY | 29 | 0.804 | 0.568 | 0.558 | 0.214 | 0.083 | 0.552 | 0.453 | 0.280 | 0.796 | lejepa |
| NAB | 28 | 0.276 | 0.289 | 0.287 | 0.288 | 0.278 | 0.269 | 0.241 | 0.209 | 0.287 | lewm |
| Stock | 20 | 0.719 | 0.694 | 0.696 | 0.654 | 0.658 | 0.592 | 0.683 | 0.662 | 0.718 | lejepa |
| SVDB | 20 | 0.128 | 0.299 | 0.269 | 0.314 | 0.262 | 0.358 | 0.149 | 0.163 | 0.220 | sadl |
| SMAP | 19 | 0.448 | 0.488 | 0.486 | 0.482 | 0.480 | 0.504 | 0.421 | 0.339 | 0.462 | sadl |
| IOPS | 17 | 0.375 | 0.328 | 0.315 | 0.316 | 0.269 | 0.416 | 0.271 | 0.215 | 0.385 | sadl |
| TODS | 15 | 0.487 | 0.488 | 0.486 | 0.595 | 0.596 | 0.466 | 0.618 | 0.482 | 0.528 | hitsjepa |
| NEK | 9 | 0.947 | 0.932 | 0.933 | 0.862 | 0.802 | 0.806 | 0.610 | 0.457 | 0.944 | lejepa |
| MSL | 9 | 0.388 | 0.410 | 0.407 | 0.434 | 0.403 | 0.332 | 0.228 | 0.229 | 0.403 | lindjepa |
| MGAB | 9 | 0.008 | 0.182 | 0.173 | 0.139 | 0.051 | 0.187 | 0.008 | 0.011 | 0.006 | sadl |
| LTDB | 9 | 0.316 | 0.413 | 0.399 | 0.421 | 0.389 | 0.461 | 0.338 | 0.352 | 0.347 | sadl |
| MITDB | 8 | 0.101 | 0.168 | 0.161 | 0.159 | 0.170 | 0.169 | 0.103 | 0.086 | 0.124 | svreg |
| SED | 3 | 0.048 | 0.067 | 0.065 | 0.068 | 0.071 | 0.082 | 0.054 | 0.053 | 0.044 | sadl |
| TAO | 3 | 0.911 | 0.889 | 0.889 | 0.831 | 0.839 | 0.768 | 0.921 | 0.903 | 0.916 | hitsjepa |
| CATSv2 | 1 | 0.259 | 0.339 | 0.342 | 0.345 | 0.345 | 0.304 | 0.235 | 0.177 | 0.269 | svreg |
| SWaT | 1 | 0.428 | 0.413 | 0.400 | 0.436 | 0.550 | 0.438 | 0.407 | 0.364 | 0.405 | svreg |
| Daphnet | 1 | 0.462 | 0.424 | 0.425 | 0.432 | 0.403 | 0.421 | 0.398 | 0.321 | 0.486 | madjepa |
| Power | 1 | 0.074 | 0.077 | 0.077 | 0.078 | 0.080 | 0.095 | 0.074 | 0.095 | 0.074 | sadl |
| all | 870 | 0.267 | 0.296 | 0.288 | 0.338 | 0.330 | 0.303 | 0.240 | 0.168 | 0.296 | lindjepa |

#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch control

| version | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| lewm | 0.933 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.726 / 0.810 | 0.879 / 0.873 | 0.846 / 0.868 | 0.622 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| logcosh | 0.934 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.714 / 0.810 | 0.863 / 0.873 | 0.834 / 0.868 | 0.619 / 0.661 | 0.642 / 0.642 | 0.655 / 0.662 |
| lindjepa | 0.930 / 0.845 | 0.940 / 0.943 | 0.946 / 0.914 | 0.663 / 0.754 | 0.876 / 0.873 | 0.864 / 0.867 | 0.623 / 0.550 | 0.643 / 0.642 | 0.655 / 0.591 |
| svreg | 0.920 / 0.870 | 0.941 / 0.943 | 0.946 / 0.918 | 0.481 / 0.545 | 0.915 / 0.873 | 0.909 / 0.867 | 0.620 / 0.557 | 0.637 / 0.642 | 0.653 / 0.616 |
| sadl | 0.915 / 0.578 | 0.937 / 0.934 | 0.944 / 0.852 | 0.295 / 0.734 | 0.575 / 0.813 | 0.500 / 0.807 | 0.590 / 0.603 | 0.644 / 0.649 | 0.637 / 0.639 |
| hitsjepa | 0.859 / 0.507 | 0.881 / 0.891 | 0.880 / 0.876 | 0.618 / 0.398 | 0.352 / 0.749 | 0.510 / 0.703 | 0.607 / 0.552 | 0.635 / 0.552 | 0.635 / 0.539 |
| rejepa | 0.816 / 0.455 | 0.892 / 0.891 | 0.906 / 0.878 | 0.584 / 0.458 | 0.568 / 0.749 | 0.638 / 0.667 | 0.616 / 0.479 | 0.578 / 0.552 | 0.607 / 0.524 |
| madjepa | 0.930 / 0.802 | 0.896 / 0.891 | 0.920 / 0.942 | 0.840 / 0.839 | 0.610 / 0.749 | 0.840 / 0.839 | 0.650 / 0.653 | 0.571 / 0.552 | 0.624 / 0.630 |

#### Small benchmarks: the readings of the 54 tests of the addendum (trained, `block[pred]`, ROC-AUC; Holm over the 54)

| version | against | synthetic | SKAB | NAB | in all |
|---|---|---|---|---|---|
| `logcosh` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `lindjepa` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `svreg` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `sadl` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `hitsjepa` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `rejepa` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `madjepa` | the default version `lejepa`, trained | not separated | ahead | not separated | 2 not separated, 1 ahead |
| `logcosh` | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `lindjepa` | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `svreg` | its zero-epoch control | not separated | not separated | not separated | 3 not separated |
| `sadl` | its zero-epoch control | training helps | training hurts | not separated | 1 training helps, 1 training hurts, 1 not separated |
| `hitsjepa` | its zero-epoch control | training helps | training helps | not separated | 2 training helps, 1 not separated |
| `rejepa` | its zero-epoch control | training helps | training helps | not separated | 2 training helps, 1 not separated |
| `madjepa` | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `logcosh` | `lewm`, trained | not separated | not separated | not separated | 3 not separated |
| `lindjepa` | `lewm`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `svreg` | `lewm`, trained | behind | behind | not separated | 2 behind, 1 not separated |
| `sadl` | `lewm`, trained | not separated | behind | not separated | 2 not separated, 1 behind |

#### Small benchmarks: the 54 tests in full

| test |  | A | B | where | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm, 54) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `logcosh` | the default version `lejepa`, trained | synthetic | 15 | 0.934 / 0.941 | -0.007 [-0.021, +0.006] | 5 / 10 | 0.303 | 1.000 | not separated |
| 2 | A | `logcosh` | the default version `lejepa`, trained | SKAB | 16 | 0.714 / 0.825 | -0.111 [-0.155, -0.067] | 3 / 13 | <0.001 | 0.028 | behind |
| 3 | A | `logcosh` | the default version `lejepa`, trained | NAB | 7 | 0.619 / 0.628 | -0.010 [-0.076, +0.057] | 2 / 5 | 0.578 | 1.000 | not separated |
| 4 | A | `lindjepa` | the default version `lejepa`, trained | synthetic | 15 | 0.930 / 0.941 | -0.011 [-0.025, +0.000] | 3 / 12 | 0.107 | 1.000 | not separated |
| 5 | A | `lindjepa` | the default version `lejepa`, trained | SKAB | 16 | 0.663 / 0.825 | -0.162 [-0.201, -0.122] | 0 / 16 | <0.001 | 0.002 | behind |
| 6 | A | `lindjepa` | the default version `lejepa`, trained | NAB | 7 | 0.623 / 0.628 | -0.005 [-0.068, +0.052] | 4 / 3 | 0.938 | 1.000 | not separated |
| 7 | A | `svreg` | the default version `lejepa`, trained | synthetic | 15 | 0.920 / 0.941 | -0.021 [-0.041, -0.004] | 3 / 12 | 0.030 | 0.784 | not separated |
| 8 | A | `svreg` | the default version `lejepa`, trained | SKAB | 16 | 0.481 / 0.825 | -0.344 [-0.437, -0.254] | 0 / 16 | <0.001 | 0.002 | behind |
| 9 | A | `svreg` | the default version `lejepa`, trained | NAB | 7 | 0.620 / 0.628 | -0.008 [-0.070, +0.054] | 3 / 4 | 1.000 | 1.000 | not separated |
| 10 | A | `sadl` | the default version `lejepa`, trained | synthetic | 15 | 0.915 / 0.941 | -0.027 [-0.045, -0.010] | 3 / 12 | 0.012 | 0.361 | not separated |
| 11 | A | `sadl` | the default version `lejepa`, trained | SKAB | 16 | 0.295 / 0.825 | -0.529 [-0.623, -0.430] | 0 / 16 | <0.001 | 0.002 | behind |
| 12 | A | `sadl` | the default version `lejepa`, trained | NAB | 7 | 0.590 / 0.628 | -0.039 [-0.116, +0.045] | 3 / 4 | 0.469 | 1.000 | not separated |
| 13 | A | `hitsjepa` | the default version `lejepa`, trained | synthetic | 15 | 0.859 / 0.941 | -0.082 [-0.143, -0.032] | 3 / 12 | 0.007 | 0.215 | not separated |
| 14 | A | `hitsjepa` | the default version `lejepa`, trained | SKAB | 16 | 0.618 / 0.825 | -0.207 [-0.231, -0.180] | 0 / 16 | <0.001 | 0.002 | behind |
| 15 | A | `hitsjepa` | the default version `lejepa`, trained | NAB | 7 | 0.607 / 0.628 | -0.021 [-0.082, +0.052] | 1 / 6 | 0.297 | 1.000 | not separated |
| 16 | A | `rejepa` | the default version `lejepa`, trained | synthetic | 15 | 0.816 / 0.941 | -0.126 [-0.190, -0.063] | 5 / 10 | 0.008 | 0.259 | not separated |
| 17 | A | `rejepa` | the default version `lejepa`, trained | SKAB | 16 | 0.584 / 0.825 | -0.240 [-0.290, -0.191] | 0 / 16 | <0.001 | 0.002 | behind |
| 18 | A | `rejepa` | the default version `lejepa`, trained | NAB | 7 | 0.616 / 0.628 | -0.012 [-0.047, +0.025] | 2 / 5 | 0.688 | 1.000 | not separated |
| 19 | A | `madjepa` | the default version `lejepa`, trained | synthetic | 15 | 0.930 / 0.941 | -0.011 [-0.038, +0.009] | 9 / 6 | 0.934 | 1.000 | not separated |
| 20 | A | `madjepa` | the default version `lejepa`, trained | SKAB | 16 | 0.840 / 0.825 | +0.015 [+0.011, +0.019] | 16 / 0 | <0.001 | 0.002 | ahead |
| 21 | A | `madjepa` | the default version `lejepa`, trained | NAB | 7 | 0.650 / 0.628 | +0.022 [-0.014, +0.078] | 3 / 4 | 1.000 | 1.000 | not separated |
| 22 | B | `logcosh` | its zero-epoch control | synthetic | 15 | 0.934 / 0.799 | +0.135 [+0.084, +0.189] | 15 / 0 | <0.001 | 0.003 | training helps |
| 23 | B | `logcosh` | its zero-epoch control | SKAB | 16 | 0.714 / 0.810 | -0.096 [-0.163, -0.027] | 4 / 12 | 0.025 | 0.699 | not separated |
| 24 | B | `logcosh` | its zero-epoch control | NAB | 7 | 0.619 / 0.661 | -0.042 [-0.129, +0.051] | 3 / 4 | 0.469 | 1.000 | not separated |
| 25 | B | `lindjepa` | its zero-epoch control | synthetic | 15 | 0.930 / 0.845 | +0.085 [+0.055, +0.118] | 15 / 0 | <0.001 | 0.003 | training helps |
| 26 | B | `lindjepa` | its zero-epoch control | SKAB | 16 | 0.663 / 0.754 | -0.091 [-0.152, -0.021] | 2 / 14 | 0.009 | 0.276 | not separated |
| 27 | B | `lindjepa` | its zero-epoch control | NAB | 7 | 0.623 / 0.550 | +0.073 [-0.003, +0.160] | 4 / 3 | 0.297 | 1.000 | not separated |
| 28 | B | `svreg` | its zero-epoch control | synthetic | 15 | 0.920 / 0.870 | +0.050 [+0.025, +0.076] | 11 / 4 | 0.004 | 0.141 | not separated |
| 29 | B | `svreg` | its zero-epoch control | SKAB | 16 | 0.481 / 0.545 | -0.064 [-0.163, +0.027] | 7 / 9 | 0.274 | 1.000 | not separated |
| 30 | B | `svreg` | its zero-epoch control | NAB | 7 | 0.620 / 0.557 | +0.063 [-0.029, +0.165] | 3 / 4 | 0.688 | 1.000 | not separated |
| 31 | B | `sadl` | its zero-epoch control | synthetic | 15 | 0.915 / 0.578 | +0.336 [+0.269, +0.401] | 15 / 0 | <0.001 | 0.003 | training helps |
| 32 | B | `sadl` | its zero-epoch control | SKAB | 16 | 0.295 / 0.734 | -0.438 [-0.539, -0.333] | 0 / 16 | <0.001 | 0.002 | training hurts |
| 33 | B | `sadl` | its zero-epoch control | NAB | 7 | 0.590 / 0.603 | -0.014 [-0.122, +0.089] | 4 / 3 | 0.688 | 1.000 | not separated |
| 34 | B | `hitsjepa` | its zero-epoch control | synthetic | 15 | 0.859 / 0.507 | +0.352 [+0.282, +0.424] | 15 / 0 | <0.001 | 0.003 | training helps |
| 35 | B | `hitsjepa` | its zero-epoch control | SKAB | 16 | 0.618 / 0.398 | +0.219 [+0.172, +0.272] | 16 / 0 | <0.001 | 0.002 | training helps |
| 36 | B | `hitsjepa` | its zero-epoch control | NAB | 7 | 0.607 / 0.552 | +0.055 [-0.054, +0.156] | 6 / 1 | 0.219 | 1.000 | not separated |
| 37 | B | `rejepa` | its zero-epoch control | synthetic | 15 | 0.816 / 0.455 | +0.361 [+0.225, +0.508] | 15 / 0 | <0.001 | 0.003 | training helps |
| 38 | B | `rejepa` | its zero-epoch control | SKAB | 16 | 0.584 / 0.458 | +0.127 [+0.072, +0.183] | 12 / 4 | 0.001 | 0.046 | training helps |
| 39 | B | `rejepa` | its zero-epoch control | NAB | 7 | 0.616 / 0.479 | +0.137 [+0.026, +0.257] | 6 / 1 | 0.078 | 1.000 | not separated |
| 40 | B | `madjepa` | its zero-epoch control | synthetic | 15 | 0.930 / 0.802 | +0.128 [+0.074, +0.183] | 14 / 1 | <0.001 | 0.031 | training helps |
| 41 | B | `madjepa` | its zero-epoch control | SKAB | 16 | 0.840 / 0.839 | +0.001 [-0.002, +0.003] | 11 / 5 | 0.404 | 1.000 | not separated |
| 42 | B | `madjepa` | its zero-epoch control | NAB | 7 | 0.650 / 0.653 | -0.003 [-0.122, +0.107] | 4 / 3 | 0.938 | 1.000 | not separated |
| 43 | C | `logcosh` | `lewm`, trained | synthetic | 15 | 0.934 / 0.933 | +0.001 [+0.000, +0.002] | 13 / 2 | 0.083 | 1.000 | not separated |
| 44 | C | `logcosh` | `lewm`, trained | SKAB | 16 | 0.714 / 0.726 | -0.012 [-0.023, -0.003] | 5 / 11 | 0.029 | 0.783 | not separated |
| 45 | C | `logcosh` | `lewm`, trained | NAB | 7 | 0.619 / 0.622 | -0.004 [-0.010, +0.002] | 3 / 4 | 0.469 | 1.000 | not separated |
| 46 | C | `lindjepa` | `lewm`, trained | synthetic | 15 | 0.930 / 0.933 | -0.003 [-0.007, -0.000] | 3 / 12 | 0.055 | 1.000 | not separated |
| 47 | C | `lindjepa` | `lewm`, trained | SKAB | 16 | 0.663 / 0.726 | -0.063 [-0.095, -0.037] | 0 / 16 | <0.001 | 0.002 | behind |
| 48 | C | `lindjepa` | `lewm`, trained | NAB | 7 | 0.623 / 0.622 | +0.001 [-0.012, +0.012] | 5 / 2 | 0.812 | 1.000 | not separated |
| 49 | C | `svreg` | `lewm`, trained | synthetic | 15 | 0.920 / 0.933 | -0.013 [-0.021, -0.007] | 2 / 13 | <0.001 | 0.016 | behind |
| 50 | C | `svreg` | `lewm`, trained | SKAB | 16 | 0.481 / 0.726 | -0.245 [-0.313, -0.180] | 0 / 16 | <0.001 | 0.002 | behind |
| 51 | C | `svreg` | `lewm`, trained | NAB | 7 | 0.620 / 0.622 | -0.002 [-0.025, +0.019] | 3 / 4 | 0.938 | 1.000 | not separated |
| 52 | C | `sadl` | `lewm`, trained | synthetic | 15 | 0.915 / 0.933 | -0.019 [-0.026, -0.010] | 1 / 14 | 0.002 | 0.068 | not separated |
| 53 | C | `sadl` | `lewm`, trained | SKAB | 16 | 0.295 / 0.726 | -0.431 [-0.537, -0.326] | 0 / 16 | <0.001 | 0.002 | behind |
| 54 | C | `sadl` | `lewm`, trained | NAB | 7 | 0.590 / 0.622 | -0.033 [-0.087, +0.017] | 3 / 4 | 0.375 | 1.000 | not separated |

<!-- SEVEN:END -->

---

### 7.19 Three versions from papers of November and December 2026: all of TSB-AD and the small benchmarks

<!-- THREE:BEGIN -->

*Added 2026-12-10.* The three versions of Section 4.13 were benchmarked like the seven versions of Section 7.18.

**Setup.** The tests are in the addendum of 2026-12-10 of `results/tsb_more_plan.md`, committed with the code (commit 20f3271) before any benchmark run. On the five TSB-AD lists, trained, default score `pred`, VUS-PR: each of the three against the default version `lejepa` (15 tests), each against its own zero-epoch control (15), and each against `lewm` (15), which is the plain version of what the three do: the same per-patch encoder, with the next embedding predicted by regression; Holm over the 45. In the three small groups, ROC-AUC, five seeds: the same comparisons, 27 tests, Holm over the 27. Before the plan was written, the three had been fitted on one series of the generator that also makes the synthetic group, and after that check `dpc` got a layer normalisation of its latents (the plan says what was printed); so the synthetic group is not unseen for these three, and TSB-AD, SKAB and NAB are. After the commit and before the queue, every version was run on one series of each tuning list to see that it runs on a GPU; the scores were written and no measure was computed. Every constant is as committed with the plan; nothing was tuned afterwards. All 30 TSB-AD runs have every series, none failed, and fitting and scoring took 9.4 hours in all (48 minutes on four H100s shared with other jobs, 30 runs at a time).

**Findings.**

1. **All three are ahead of the default version on one list, the 472 further univariate series, and on no other.** There `dpc` is ahead by 0.139, `midjepa` by 0.122 and `scorejepa` by 0.064 (default 0.177). On the other four lists `midjepa` and `scorejepa` are not separated from the default; their means are higher on seven of those eight cells, by up to 0.065. `dpc` is behind the default on both evaluation lists, by 0.143 (multivariate) and 0.087 (univariate).
2. **None of the three adds to `lewm` anywhere else.** Against `lewm` all three are ahead on the same 472 series (`dpc` +0.104, `midjepa` +0.087, `scorejepa` +0.028). Elsewhere `midjepa` is behind on the univariate evaluation list (by 0.019; it loses on 201 of 350 series), `scorejepa` is behind on both multivariate lists (by 0.026 and 0.056) and `dpc` is behind on three lists (by 0.103 to 0.179). So in this detector a denoiser as predictor (`dpc`, `scorejepa`) does not do more than regression of the next embedding.
3. **The lead on the 472 series is YAHOO and WSD** (not in the plan). On the 259 YAHOO series of all three univariate lists `dpc` has 0.421 and `midjepa` 0.384, against 0.215 for the default and 0.208 for `lewm`; on the 111 WSD series the three have 0.414 to 0.477 against 0.265 and 0.383. YAHOO and WSD are 310 of the 472 further series. On the 611 univariate series that are not YAHOO, `midjepa` has 0.314, `scorejepa` 0.330 and `dpc` 0.255, against 0.333 for `lewm` and 0.289 for the default. For `midjepa` the YAHOO score is mostly there before training (0.346 untrained): its untrained predictor is close to the mean of the two ends of an interval, so its error is close to the curvature of the path of embeddings, which is what a point anomaly produces. That is the reading given for `lindjepa` and `svreg` in Section 7.18, and it was not tested here either. For `dpc` the YAHOO score is learned (0.121 untrained).
4. **`midjepa` has the third highest mean of the 37 versions on the univariate series and the sixth highest on the multivariate ones** (0.335 and 0.391 pooled; no test), level with `lewm` on the multivariate series (0.392). It is strong where a point or a short segment breaks a smooth path (YAHOO; SMAP 0.554 against 0.286 for the default on 27 multivariate series, 0.552 untrained; the univariate SMD series 0.763 against 0.506) and it fails where the normal series itself moves: on the 29 univariate OPPORTUNITY series it has 0.077 against 0.804 for the default (0.063 untrained). Training adds 0.05 to 0.08 on the three univariate lists and nothing that can be separated on the multivariate ones (0.390 against 0.384 untrained on the evaluation list).
5. **`dpc` is next to last of the 37 on the multivariate series and eighth on the univariate ones** (0.218 and 0.304 pooled; no test). It learns the most of the three (untrained 0.151 and 0.145; four of its five tests against the control are significant), and it breaks down on single source datasets: Exathlon 0.286 against 0.898 for the default on the multivariate series, and on the univariate Exathlon series training takes it from 0.719 to 0.287; the multivariate SMD series 0.158 against 0.434. Its `embed` score, the Mahalanobis distance of layer-normalised latents, is the third highest of the 37 on the univariate series (0.471; 0.468 untrained; raw patches without a network 0.508) and the second lowest on the multivariate ones (0.220).
6. **`scorejepa` is a small and even change.** It is never behind the default on TSB-AD, ahead on the 472 series, and has higher means on all five lists (by 0.009 to 0.065); it is better than the default on 120 of the 200 multivariate and 477 of the 870 univariate series. Pooled it is 13th of 37 on the multivariate and 6th on the univariate series (0.363 and 0.309). Against `lewm` it is behind on the multivariate lists.
7. **Training helps the default score of all three.** 11 of the 15 tests against the zero-epoch control are significant, all with the trained model ahead; none is reversed. Three of the four others are on the multivariate tuning list of 20 series; the fourth is `midjepa` on the multivariate evaluation list.
8. **On SKAB all three are behind the default, and two of them fail.** `scorejepa` has 0.764 against 0.825; `midjepa` has 0.520, near chance, while its `embed` score on the same embeddings has 0.861; `dpc` falls below chance after training (0.280; 0.503 untrained; worse than the default on all 16 files), and its `embed` score falls with it (0.484 against 0.650 untrained). SKAB's test files are in another operating regime than the training file. A likely reading, not tested: the middle of a shifted window still lies between its shifted ends, so the error of `midjepa` does not see a change of level, which would also fit OPPORTUNITY; and the latents of `dpc` are normalised, like the targets of the versions that failed on SKAB before (Sections 7.8 and 7.11). On the synthetic series `midjepa` (0.768) and `scorejepa` (0.839) are behind the default (0.941) and `dpc` is not separated from it (0.912; 0.500 untrained); on NAB no version is separated (0.552 to 0.618 against 0.628).
9. **None of the three changes the larger picture** (no tests). None is first of the 37 versions on any list or pooled set (`straight`, `hepa`, `vicreg` and `lenepa` keep the first places). The highest pooled means of the three, 0.391 and 0.335 for `midjepa`, are below PyOD's `TimeSeriesOD` with `KNN` (0.452 and 0.404), below the default version with `score='window'` (0.472 and 0.459), and on the univariate series below the Gaussian on raw patches without a network (0.508).
10. **Cost.** The three fit in 0.73 to 1.10 times the time of the default; no run used more than 0.45 GB of GPU memory.

**What this means.**

* For a user who wants a higher mean on the univariate series of TSB-AD with the default score, `midjepa` has one (0.335 pooled against 0.267 for the default), as `lindjepa` and `svreg` have, and with their restriction: the gain is on point anomalies (YAHOO, WSD), and it turns into a loss where the normal series moves. Only its lead on the 472 further series is a planned test. `scorejepa` has slightly higher means than the default on all five lists, again with one significant test. None of the three holds on SKAB: where the test data may be in another regime the default stays the safer choice.
* Turning the predictor into a denoiser, with the error at pure noise (`dpc`) or the paper's energy at two noise levels (`scorejepa`) as the score, does not beat plain regression of the next embedding (`lewm`) in this detector at this budget. Predicting the middle of an interval from its ends (`midjepa`) scores like the versions whose predictor starts from "no change".
* The default version and the default score are unchanged, as the plan says.
* The limits: one seed on TSB-AD and five on the small benchmarks; one training budget; every recipe is the paper's objective inside this detector, without the actions that all three papers have and, for `midjepa`, without the action heads that its paper calls its supervision, so the results say nothing about the papers' own tasks. The layer normalisation of the latents of `dpc` is ours and was added after a check on one synthetic series. All five TSB-AD lists had been used by earlier sections, although nothing about the three was chosen on them. Findings 3 to 6 and 9 contain numbers that are not planned tests, and the two readings in findings 3 and 8 were not tested.

Coverage: the three versions, trained and with zero epochs (each has its own network), on 5 lists (1070 series); every run has every series; series with an error: 0; fitting and scoring took 9.4 hours in all; largest GPU memory of a run 0.4 GB.

#### Mean VUS-PR, trained / zero epochs, per list and for the two sets pooled; the rows of `lejepa` and `lewm` are from Sections 7.9 to 7.11, the three reference rows from Sections 7.10, 7.16 and 7.14

| version | score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 | 0.352 / 0.347 | 0.267 / 0.235 |
| lejepa (default) | `embed` | 0.353 / 0.352 | 0.373 / 0.375 | 0.461 / 0.467 | 0.449 / 0.459 | 0.432 / 0.435 | 0.355 / 0.355 | 0.445 / 0.449 |
| lejepa (default) | `combined` | 0.352 / 0.351 | 0.368 / 0.368 | 0.455 / 0.458 | 0.443 / 0.447 | 0.401 / 0.403 | 0.354 / 0.353 | 0.425 / 0.427 |
| lewm | `pred` | 0.386 / 0.369 | 0.441 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.213 / 0.143 | 0.392 / 0.371 | 0.296 / 0.219 |
| lewm | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.462 / 0.472 | 0.435 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.447 / 0.454 |
| lewm | `combined` | 0.385 / 0.373 | 0.414 / 0.396 | 0.482 / 0.473 | 0.454 / 0.439 | 0.442 / 0.436 | 0.388 / 0.376 | 0.459 / 0.451 |
| midjepa | `pred` | 0.390 / 0.384 | 0.396 / 0.402 | 0.375 / 0.327 | 0.392 / 0.309 | 0.299 / 0.239 | 0.391 / 0.386 | 0.335 / 0.278 |
| midjepa | `embed` | 0.366 / 0.366 | 0.389 / 0.388 | 0.462 / 0.472 | 0.434 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.447 / 0.454 |
| midjepa | `combined` | 0.396 / 0.393 | 0.403 / 0.400 | 0.483 / 0.486 | 0.457 / 0.439 | 0.433 / 0.430 | 0.397 / 0.394 | 0.454 / 0.453 |
| dpc | `pred` | 0.208 / 0.148 | 0.309 / 0.183 | 0.291 / 0.207 | 0.283 / 0.166 | 0.316 / 0.097 | 0.218 / 0.151 | 0.304 / 0.145 |
| dpc | `embed` | 0.213 / 0.249 | 0.283 / 0.328 | 0.434 / 0.432 | 0.413 / 0.409 | 0.504 / 0.500 | 0.220 / 0.257 | 0.471 / 0.468 |
| dpc | `combined` | 0.224 / 0.241 | 0.302 / 0.320 | 0.439 / 0.434 | 0.419 / 0.409 | 0.507 / 0.499 | 0.232 / 0.249 | 0.475 / 0.468 |
| scorejepa | `pred` | 0.360 / 0.344 | 0.386 / 0.363 | 0.388 / 0.323 | 0.402 / 0.312 | 0.241 / 0.179 | 0.363 / 0.346 | 0.309 / 0.244 |
| scorejepa | `embed` | 0.361 / 0.366 | 0.386 / 0.388 | 0.460 / 0.472 | 0.430 / 0.437 | 0.437 / 0.442 | 0.364 / 0.368 | 0.446 / 0.454 |
| scorejepa | `combined` | 0.366 / 0.366 | 0.390 / 0.387 | 0.463 / 0.467 | 0.439 / 0.435 | 0.431 / 0.436 | 0.368 / 0.368 | 0.444 / 0.448 |
| no network (raw patches) | `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |
| default version, score `window` | `window` | 0.465 | 0.537 | 0.585 | 0.535 | 0.357 | 0.472 | 0.459 |
| PyOD `TimeSeriesOD` with `KNN` |  | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 | 0.452 | 0.404 |

#### The readings of the 45 tests of the addendum, per version and list (trained, `pred`, VUS-PR; two-sided Wilcoxon signed-rank over series, Holm over the 45)

| version | against | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | in all |
|---|---|---|---|---|---|---|---|
| `midjepa` | the default version `lejepa`, trained | not separated | not separated | not separated | not separated | ahead | 4 not separated, 1 ahead |
| `dpc` | the default version `lejepa`, trained | behind | not separated | behind | not separated | ahead | 2 behind, 2 not separated, 1 ahead |
| `scorejepa` | the default version `lejepa`, trained | not separated | not separated | not separated | not separated | ahead | 4 not separated, 1 ahead |
| `midjepa` | its zero-epoch control | not separated | not separated | training helps | training helps | training helps | 3 training helps, 2 not separated |
| `dpc` | its zero-epoch control | training helps | not separated | training helps | training helps | training helps | 4 training helps, 1 not separated |
| `scorejepa` | its zero-epoch control | training helps | not separated | training helps | training helps | training helps | 4 training helps, 1 not separated |
| `midjepa` | `lewm`, trained | not separated | not separated | behind | not separated | ahead | 3 not separated, 1 behind, 1 ahead |
| `dpc` | `lewm`, trained | behind | not separated | behind | behind | ahead | 3 behind, 1 not separated, 1 ahead |
| `scorejepa` | `lewm`, trained | behind | behind | not separated | not separated | ahead | 2 behind, 2 not separated, 1 ahead |

#### The 45 tests in full (CI: bootstrap over series)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 45) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `midjepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.390 / 0.351 | +0.039 [+0.016, +0.065] | 102 / 77 | 0.034 | 0.483 | not separated |
| 2 | A | `midjepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.396 / 0.363 | +0.033 [-0.033, +0.120] | 12 / 8 | 0.430 | 1.000 | not separated |
| 3 | A | `midjepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.375 / 0.378 | -0.003 [-0.037, +0.032] | 178 / 170 | 0.430 | 1.000 | not separated |
| 4 | A | `midjepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.392 / 0.337 | +0.056 [-0.032, +0.141] | 31 / 16 | 0.028 | 0.427 | not separated |
| 5 | A | `midjepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.299 / 0.177 | +0.122 [+0.093, +0.152] | 303 / 165 | <0.001 | <0.001 | ahead |
| 6 | A | `dpc` | the default version `lejepa`, trained | M-Eva | 180 | 0.208 / 0.351 | -0.143 [-0.190, -0.097] | 72 / 108 | <0.001 | <0.001 | behind |
| 7 | A | `dpc` | the default version `lejepa`, trained | M-Tuning | 20 | 0.309 / 0.363 | -0.054 [-0.177, +0.059] | 10 / 10 | 0.674 | 1.000 | not separated |
| 8 | A | `dpc` | the default version `lejepa`, trained | U-Eva | 350 | 0.291 / 0.378 | -0.087 [-0.126, -0.048] | 171 / 176 | 0.001 | 0.029 | behind |
| 9 | A | `dpc` | the default version `lejepa`, trained | U-Tuning | 48 | 0.283 / 0.337 | -0.053 [-0.136, +0.024] | 24 / 24 | 0.357 | 1.000 | not separated |
| 10 | A | `dpc` | the default version `lejepa`, trained | U-Rest | 472 | 0.316 / 0.177 | +0.139 [+0.111, +0.168] | 327 / 142 | <0.001 | <0.001 | ahead |
| 11 | A | `scorejepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.360 / 0.351 | +0.009 [+0.002, +0.017] | 102 / 76 | 0.056 | 0.726 | not separated |
| 12 | A | `scorejepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.386 / 0.363 | +0.023 [+0.004, +0.045] | 18 / 2 | 0.004 | 0.071 | not separated |
| 13 | A | `scorejepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.388 / 0.378 | +0.010 [-0.006, +0.027] | 181 / 165 | 0.379 | 1.000 | not separated |
| 14 | A | `scorejepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.402 / 0.337 | +0.065 [+0.015, +0.124] | 25 / 21 | 0.199 | 1.000 | not separated |
| 15 | A | `scorejepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.241 / 0.177 | +0.064 [+0.043, +0.085] | 271 / 195 | <0.001 | <0.001 | ahead |
| 16 | B | `midjepa` | its zero-epoch control | M-Eva | 180 | 0.390 / 0.384 | +0.006 [-0.004, +0.018] | 89 / 84 | 0.332 | 1.000 | not separated |
| 17 | B | `midjepa` | its zero-epoch control | M-Tuning | 20 | 0.396 / 0.402 | -0.006 [-0.028, +0.017] | 10 / 9 | 0.968 | 1.000 | not separated |
| 18 | B | `midjepa` | its zero-epoch control | U-Eva | 350 | 0.375 / 0.327 | +0.048 [+0.032, +0.066] | 228 / 107 | <0.001 | <0.001 | training helps |
| 19 | B | `midjepa` | its zero-epoch control | U-Tuning | 48 | 0.392 / 0.309 | +0.083 [+0.037, +0.136] | 32 / 14 | <0.001 | 0.024 | training helps |
| 20 | B | `midjepa` | its zero-epoch control | U-Rest | 472 | 0.299 / 0.239 | +0.060 [+0.046, +0.076] | 314 / 124 | <0.001 | <0.001 | training helps |
| 21 | B | `dpc` | its zero-epoch control | M-Eva | 180 | 0.208 / 0.148 | +0.060 [+0.027, +0.093] | 133 / 47 | <0.001 | <0.001 | training helps |
| 22 | B | `dpc` | its zero-epoch control | M-Tuning | 20 | 0.309 / 0.183 | +0.127 [+0.015, +0.243] | 17 / 3 | 0.006 | 0.115 | not separated |
| 23 | B | `dpc` | its zero-epoch control | U-Eva | 350 | 0.291 / 0.207 | +0.084 [+0.049, +0.120] | 235 / 115 | <0.001 | <0.001 | training helps |
| 24 | B | `dpc` | its zero-epoch control | U-Tuning | 48 | 0.283 / 0.166 | +0.117 [+0.045, +0.196] | 34 / 14 | 0.002 | 0.045 | training helps |
| 25 | B | `dpc` | its zero-epoch control | U-Rest | 472 | 0.316 / 0.097 | +0.219 [+0.191, +0.249] | 389 / 83 | <0.001 | <0.001 | training helps |
| 26 | B | `scorejepa` | its zero-epoch control | M-Eva | 180 | 0.360 / 0.344 | +0.016 [+0.009, +0.023] | 125 / 49 | <0.001 | <0.001 | training helps |
| 27 | B | `scorejepa` | its zero-epoch control | M-Tuning | 20 | 0.386 / 0.363 | +0.023 [+0.002, +0.047] | 15 / 5 | 0.015 | 0.245 | not separated |
| 28 | B | `scorejepa` | its zero-epoch control | U-Eva | 350 | 0.388 / 0.323 | +0.065 [+0.048, +0.084] | 236 / 107 | <0.001 | <0.001 | training helps |
| 29 | B | `scorejepa` | its zero-epoch control | U-Tuning | 48 | 0.402 / 0.312 | +0.090 [+0.035, +0.156] | 35 / 11 | <0.001 | 0.004 | training helps |
| 30 | B | `scorejepa` | its zero-epoch control | U-Rest | 472 | 0.241 / 0.179 | +0.062 [+0.045, +0.080] | 272 / 180 | <0.001 | <0.001 | training helps |
| 31 | C | `midjepa` | `lewm`, trained | M-Eva | 180 | 0.390 / 0.386 | +0.004 [-0.018, +0.027] | 87 / 93 | 0.296 | 1.000 | not separated |
| 32 | C | `midjepa` | `lewm`, trained | M-Tuning | 20 | 0.396 / 0.441 | -0.045 [-0.113, +0.028] | 9 / 11 | 0.231 | 1.000 | not separated |
| 33 | C | `midjepa` | `lewm`, trained | U-Eva | 350 | 0.375 / 0.394 | -0.019 [-0.046, +0.008] | 147 / 201 | 0.001 | 0.029 | behind |
| 34 | C | `midjepa` | `lewm`, trained | U-Tuning | 48 | 0.392 / 0.398 | -0.006 [-0.080, +0.059] | 25 / 23 | 0.851 | 1.000 | not separated |
| 35 | C | `midjepa` | `lewm`, trained | U-Rest | 472 | 0.299 / 0.213 | +0.087 [+0.061, +0.114] | 247 / 218 | <0.001 | 0.003 | ahead |
| 36 | C | `dpc` | `lewm`, trained | M-Eva | 180 | 0.208 / 0.386 | -0.179 [-0.224, -0.135] | 53 / 127 | <0.001 | <0.001 | behind |
| 37 | C | `dpc` | `lewm`, trained | M-Tuning | 20 | 0.309 / 0.441 | -0.132 [-0.242, -0.039] | 5 / 15 | 0.008 | 0.141 | not separated |
| 38 | C | `dpc` | `lewm`, trained | U-Eva | 350 | 0.291 / 0.394 | -0.103 [-0.136, -0.071] | 128 / 218 | <0.001 | <0.001 | behind |
| 39 | C | `dpc` | `lewm`, trained | U-Tuning | 48 | 0.283 / 0.398 | -0.115 [-0.180, -0.059] | 14 / 34 | <0.001 | 0.005 | behind |
| 40 | C | `dpc` | `lewm`, trained | U-Rest | 472 | 0.316 / 0.213 | +0.104 [+0.077, +0.132] | 292 / 175 | <0.001 | <0.001 | ahead |
| 41 | C | `scorejepa` | `lewm`, trained | M-Eva | 180 | 0.360 / 0.386 | -0.026 [-0.037, -0.016] | 50 / 130 | <0.001 | <0.001 | behind |
| 42 | C | `scorejepa` | `lewm`, trained | M-Tuning | 20 | 0.386 / 0.441 | -0.056 [-0.088, -0.026] | 5 / 15 | 0.002 | 0.049 | behind |
| 43 | C | `scorejepa` | `lewm`, trained | U-Eva | 350 | 0.388 / 0.394 | -0.006 [-0.020, +0.008] | 148 / 198 | 0.004 | 0.071 | not separated |
| 44 | C | `scorejepa` | `lewm`, trained | U-Tuning | 48 | 0.402 / 0.398 | +0.003 [-0.030, +0.036] | 26 / 20 | 0.789 | 1.000 | not separated |
| 45 | C | `scorejepa` | `lewm`, trained | U-Rest | 472 | 0.241 / 0.213 | +0.028 [+0.013, +0.045] | 271 / 193 | <0.001 | 0.001 | ahead |

#### Not tested: place of each version among the 37 trained versions, score `pred` (mean VUS-PR, place)

| version | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|
| `midjepa` | 0.390, 4 of 37 | 0.396, 10 of 37 | 0.375, 16 of 37 | 0.392, 8 of 37 | 0.299, 3 of 37 | 0.391, 6 of 37 | 0.335, 3 of 37 |
| `dpc` | 0.208, 36 of 37 | 0.309, 35 of 37 | 0.291, 35 of 37 | 0.283, 35 of 37 | 0.316, 2 of 37 | 0.218, 36 of 37 | 0.304, 8 of 37 |
| `scorejepa` | 0.360, 13 of 37 | 0.386, 13 of 37 | 0.388, 10 of 37 | 0.402, 2 of 37 | 0.241, 7 of 37 | 0.363, 13 of 37 | 0.309, 6 of 37 |
| first of the 37 | straight 0.427 | hepa 0.481 | hepa 0.418 | vicreg 0.410 | lenepa 0.342 | straight 0.429 | lenepa 0.348 |
| the default version `lejepa` | 0.351, 17 of 37 | 0.363, 22 of 37 | 0.378, 15 of 37 | 0.337, 18 of 37 | 0.177, 19 of 37 | 0.352, 17 of 37 | 0.267, 18 of 37 |
| `lewm` | 0.386, 6 of 37 | 0.441, 5 of 37 | 0.394, 7 of 37 | 0.398, 5 of 37 | 0.213, 11 of 37 | 0.392, 5 of 37 | 0.296, 10 of 37 |

#### Not tested: time to fit and to score the trained runs on all five lists (shared GPUs, so rough figures)

| version | series | fitting, hours | seconds per series | scoring, hours | largest GPU memory, GB | relative to lejepa |
|---|---|---|---|---|---|---|
| `lejepa` | 1070 | 1.87 | 6.3 | 0.74 | 0.58 | 1.00 |
| `lewm` | 1070 | 1.03 | 3.5 | 0.33 | 0.45 | 0.55 |
| `midjepa` | 1070 | 2.06 | 6.9 | 0.72 | 0.45 | 1.10 |
| `dpc` | 1070 | 1.84 | 6.2 | 0.38 | 0.45 | 0.98 |
| `scorejepa` | 1070 | 1.37 | 4.6 | 0.68 | 0.45 | 0.73 |

#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all 200 multivariate series (the lists pooled)

| dataset | series | lejepa | lewm | midjepa | dpc | scorejepa | highest |
|---|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.270 | 0.187 | 0.233 | 0.185 | lewm |
| Exathlon | 27 | 0.898 | 0.901 | 0.823 | 0.286 | 0.901 | lewm |
| SMAP | 27 | 0.286 | 0.376 | 0.554 | 0.156 | 0.298 | midjepa |
| GHL | 25 | 0.015 | 0.014 | 0.011 | 0.016 | 0.014 | dpc |
| SMD | 22 | 0.434 | 0.436 | 0.441 | 0.158 | 0.456 | scorejepa |
| MSL | 16 | 0.399 | 0.438 | 0.422 | 0.224 | 0.404 | lewm |
| MITDB | 13 | 0.074 | 0.121 | 0.123 | 0.103 | 0.116 | midjepa |
| TAO | 13 | 0.841 | 0.870 | 0.894 | 0.844 | 0.868 | midjepa |
| OPPORTUNITY | 8 | 0.128 | 0.134 | 0.094 | 0.163 | 0.131 | dpc |
| CATSv2 | 6 | 0.161 | 0.171 | 0.205 | 0.066 | 0.116 | midjepa |
| LTDB | 5 | 0.295 | 0.409 | 0.320 | 0.329 | 0.317 | lewm |
| SWaT | 2 | 0.357 | 0.338 | 0.261 | 0.357 | 0.352 | lejepa |
| CreditCard | 1 | 0.123 | 0.092 | 0.091 | 0.028 | 0.107 | lejepa |
| PSM | 1 | 0.197 | 0.207 | 0.228 | 0.236 | 0.176 | dpc |
| Genesis | 1 | 0.030 | 0.211 | 0.042 | 0.093 | 0.019 | lewm |
| GECCO | 1 | 0.039 | 0.035 | 0.530 | 0.176 | 0.032 | midjepa |
| Daphnet | 1 | 0.438 | 0.334 | 0.245 | 0.066 | 0.418 | lejepa |
| all | 200 | 0.352 | 0.392 | 0.391 | 0.218 | 0.363 | lewm |

#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all 870 univariate series (the lists pooled)

| dataset | series | lejepa | lewm | midjepa | dpc | scorejepa | highest |
|---|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.208 | 0.384 | 0.421 | 0.260 | dpc |
| UCR | 228 | 0.036 | 0.089 | 0.044 | 0.063 | 0.038 | lewm |
| WSD | 111 | 0.265 | 0.383 | 0.462 | 0.414 | 0.477 | scorejepa |
| SMD | 38 | 0.506 | 0.689 | 0.763 | 0.558 | 0.679 | midjepa |
| Exathlon | 32 | 0.923 | 0.787 | 0.764 | 0.287 | 0.860 | lejepa |
| OPPORTUNITY | 29 | 0.804 | 0.568 | 0.077 | 0.169 | 0.657 | lejepa |
| NAB | 28 | 0.276 | 0.289 | 0.359 | 0.210 | 0.269 | midjepa |
| Stock | 20 | 0.719 | 0.694 | 0.713 | 0.697 | 0.744 | scorejepa |
| SVDB | 20 | 0.128 | 0.299 | 0.203 | 0.272 | 0.187 | lewm |
| SMAP | 19 | 0.448 | 0.488 | 0.671 | 0.332 | 0.413 | midjepa |
| IOPS | 17 | 0.375 | 0.328 | 0.308 | 0.238 | 0.395 | scorejepa |
| TODS | 15 | 0.487 | 0.488 | 0.478 | 0.510 | 0.463 | dpc |
| NEK | 9 | 0.947 | 0.932 | 0.872 | 0.773 | 0.928 | lejepa |
| MSL | 9 | 0.388 | 0.410 | 0.596 | 0.223 | 0.343 | midjepa |
| MGAB | 9 | 0.008 | 0.182 | 0.007 | 0.018 | 0.017 | lewm |
| LTDB | 9 | 0.316 | 0.413 | 0.358 | 0.311 | 0.333 | lewm |
| MITDB | 8 | 0.101 | 0.168 | 0.141 | 0.112 | 0.132 | lewm |
| SED | 3 | 0.048 | 0.067 | 0.046 | 0.054 | 0.048 | lewm |
| TAO | 3 | 0.911 | 0.889 | 0.901 | 0.928 | 0.917 | dpc |
| CATSv2 | 1 | 0.259 | 0.339 | 0.286 | 0.307 | 0.296 | lewm |
| SWaT | 1 | 0.428 | 0.413 | 0.320 | 0.233 | 0.342 | lejepa |
| Daphnet | 1 | 0.462 | 0.424 | 0.432 | 0.351 | 0.450 | lejepa |
| Power | 1 | 0.074 | 0.077 | 0.079 | 0.086 | 0.089 | scorejepa |
| all | 870 | 0.267 | 0.296 | 0.335 | 0.304 | 0.309 | midjepa |

#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch control

| version | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| lewm | 0.933 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.726 / 0.810 | 0.879 / 0.873 | 0.846 / 0.868 | 0.622 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| midjepa | 0.768 / 0.738 | 0.940 / 0.943 | 0.896 / 0.925 | 0.520 / 0.490 | 0.861 / 0.873 | 0.848 / 0.861 | 0.600 / 0.667 | 0.642 / 0.642 | 0.666 / 0.683 |
| dpc | 0.912 / 0.500 | 0.955 / 0.952 | 0.948 / 0.924 | 0.280 / 0.503 | 0.484 / 0.650 | 0.394 / 0.642 | 0.552 / 0.545 | 0.623 / 0.584 | 0.609 / 0.623 |
| scorejepa | 0.839 / 0.761 | 0.942 / 0.943 | 0.897 / 0.863 | 0.764 / 0.809 | 0.879 / 0.873 | 0.850 / 0.867 | 0.618 / 0.593 | 0.643 / 0.642 | 0.644 / 0.621 |

#### Small benchmarks: the readings of the 27 tests of the addendum (trained, `block[pred]`, ROC-AUC; Holm over the 27)

| version | against | synthetic | SKAB | NAB | in all |
|---|---|---|---|---|---|
| `midjepa` | the default version `lejepa`, trained | behind | behind | not separated | 2 behind, 1 not separated |
| `dpc` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `scorejepa` | the default version `lejepa`, trained | behind | behind | not separated | 2 behind, 1 not separated |
| `midjepa` | its zero-epoch control | not separated | training helps | not separated | 2 not separated, 1 training helps |
| `dpc` | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `scorejepa` | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `midjepa` | `lewm`, trained | behind | behind | not separated | 2 behind, 1 not separated |
| `dpc` | `lewm`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `scorejepa` | `lewm`, trained | behind | not separated | not separated | 2 not separated, 1 behind |

#### Small benchmarks: the 27 tests in full

| test |  | A | B | where | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm, 27) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `midjepa` | the default version `lejepa`, trained | synthetic | 15 | 0.768 / 0.941 | -0.173 [-0.243, -0.106] | 0 / 15 | <0.001 | 0.001 | behind |
| 2 | A | `midjepa` | the default version `lejepa`, trained | SKAB | 16 | 0.520 / 0.825 | -0.305 [-0.348, -0.260] | 0 / 16 | <0.001 | <0.001 | behind |
| 3 | A | `midjepa` | the default version `lejepa`, trained | NAB | 7 | 0.600 / 0.628 | -0.028 [-0.178, +0.101] | 3 / 4 | 0.938 | 1.000 | not separated |
| 4 | A | `dpc` | the default version `lejepa`, trained | synthetic | 15 | 0.912 / 0.941 | -0.030 [-0.060, -0.004] | 4 / 11 | 0.064 | 0.828 | not separated |
| 5 | A | `dpc` | the default version `lejepa`, trained | SKAB | 16 | 0.280 / 0.825 | -0.545 [-0.645, -0.437] | 0 / 16 | <0.001 | <0.001 | behind |
| 6 | A | `dpc` | the default version `lejepa`, trained | NAB | 7 | 0.552 / 0.628 | -0.076 [-0.152, -0.010] | 2 / 5 | 0.109 | 1.000 | not separated |
| 7 | A | `scorejepa` | the default version `lejepa`, trained | synthetic | 15 | 0.839 / 0.941 | -0.103 [-0.166, -0.048] | 0 / 15 | <0.001 | 0.001 | behind |
| 8 | A | `scorejepa` | the default version `lejepa`, trained | SKAB | 16 | 0.764 / 0.825 | -0.061 [-0.085, -0.037] | 2 / 14 | <0.001 | 0.006 | behind |
| 9 | A | `scorejepa` | the default version `lejepa`, trained | NAB | 7 | 0.618 / 0.628 | -0.010 [-0.060, +0.046] | 3 / 4 | 0.812 | 1.000 | not separated |
| 10 | B | `midjepa` | its zero-epoch control | synthetic | 15 | 0.768 / 0.738 | +0.030 [-0.012, +0.079] | 10 / 5 | 0.359 | 1.000 | not separated |
| 11 | B | `midjepa` | its zero-epoch control | SKAB | 16 | 0.520 / 0.490 | +0.031 [+0.016, +0.044] | 13 / 3 | 0.003 | 0.045 | training helps |
| 12 | B | `midjepa` | its zero-epoch control | NAB | 7 | 0.600 / 0.667 | -0.066 [-0.159, +0.039] | 1 / 6 | 0.219 | 1.000 | not separated |
| 13 | B | `dpc` | its zero-epoch control | synthetic | 15 | 0.912 / 0.500 | +0.412 [+0.355, +0.473] | 15 / 0 | <0.001 | 0.001 | training helps |
| 14 | B | `dpc` | its zero-epoch control | SKAB | 16 | 0.280 / 0.503 | -0.223 [-0.344, -0.091] | 3 / 13 | 0.008 | 0.107 | not separated |
| 15 | B | `dpc` | its zero-epoch control | NAB | 7 | 0.552 / 0.545 | +0.007 [-0.160, +0.192] | 4 / 3 | 0.938 | 1.000 | not separated |
| 16 | B | `scorejepa` | its zero-epoch control | synthetic | 15 | 0.839 / 0.761 | +0.078 [+0.030, +0.133] | 12 / 3 | 0.002 | 0.036 | training helps |
| 17 | B | `scorejepa` | its zero-epoch control | SKAB | 16 | 0.764 / 0.809 | -0.045 [-0.064, -0.022] | 1 / 15 | 0.005 | 0.077 | not separated |
| 18 | B | `scorejepa` | its zero-epoch control | NAB | 7 | 0.618 / 0.593 | +0.025 [-0.009, +0.052] | 6 / 1 | 0.219 | 1.000 | not separated |
| 19 | C | `midjepa` | `lewm`, trained | synthetic | 15 | 0.768 / 0.933 | -0.165 [-0.237, -0.096] | 0 / 15 | <0.001 | 0.001 | behind |
| 20 | C | `midjepa` | `lewm`, trained | SKAB | 16 | 0.520 / 0.726 | -0.206 [-0.283, -0.133] | 2 / 14 | <0.001 | 0.004 | behind |
| 21 | C | `midjepa` | `lewm`, trained | NAB | 7 | 0.600 / 0.622 | -0.022 [-0.175, +0.124] | 4 / 3 | 0.812 | 1.000 | not separated |
| 22 | C | `dpc` | `lewm`, trained | synthetic | 15 | 0.912 / 0.933 | -0.021 [-0.044, -0.003] | 3 / 12 | 0.064 | 0.828 | not separated |
| 23 | C | `dpc` | `lewm`, trained | SKAB | 16 | 0.280 / 0.726 | -0.446 [-0.539, -0.352] | 0 / 16 | <0.001 | <0.001 | behind |
| 24 | C | `dpc` | `lewm`, trained | NAB | 7 | 0.552 / 0.622 | -0.070 [-0.161, +0.010] | 2 / 5 | 0.297 | 1.000 | not separated |
| 25 | C | `scorejepa` | `lewm`, trained | synthetic | 15 | 0.839 / 0.933 | -0.095 [-0.165, -0.034] | 2 / 13 | 0.003 | 0.045 | behind |
| 26 | C | `scorejepa` | `lewm`, trained | SKAB | 16 | 0.764 / 0.726 | +0.038 [-0.020, +0.096] | 10 / 6 | 0.252 | 1.000 | not separated |
| 27 | C | `scorejepa` | `lewm`, trained | NAB | 7 | 0.618 / 0.622 | -0.004 [-0.068, +0.040] | 5 / 2 | 0.469 | 1.000 | not separated |

<!-- THREE:END -->

### 7.20 All 37 versions with two more seeds on all of TSB-AD

<!-- SEEDS:BEGIN -->

*Added 2026-12-11.* Every earlier section on TSB-AD has one seed (42) for 35 of the 37 versions. This section runs all 37 with two more seeds and tests whether the readings of one seed hold.

**Setup.** The plan is `results/tsb_seeds_plan.md`, committed and pushed (commit 08ab0d1) before any run of it. The table script was committed (9a01f08) before any measure of the new runs existed; on seed 42 alone it gives 28 leads and 20 deficits against the default version. The runs: the seeds 0 and 1, all 37 versions trained and the 33 networks with zero epochs (four versions share the network of `lewm` and its control), on the five lists, 700 runs. Fourteen of them existed: `lejepa` on the two evaluation lists (read in Section 7.9) and `straight` on all five (read in Section 7.11). The seed sets the initial weights, the mini-batches, the masks and the noise; everything else is as in the earlier runs (class defaults, 10 epochs, no tuning).

The value of a series is its mean VUS-PR over the seeds 0 and 1, default score `pred`. The series are pooled into the 200 multivariate and the 870 univariate ones. (A) Each of the 36 other versions against the default version `lejepa`: 72 tests, Holm over the 72. (B) Each of the 37 versions against its own zero-epoch control with the same seeds: 74 tests, Holm over the 74. Two-sided Wilcoxon signed-rank test over series. The 95 % interval of a mean difference comes from a bootstrap that draws source datasets and then series; a difference is called robust to sources when this interval excludes zero. Seed 42 is in no test. It is what the readings are compared with: the same tests were run on seed 42 alone.

Before the queue, two series each of four runs with seed 42 were run again and gave the stored scores exactly; four runs with seed 0 gave other, finite scores. No measure was computed in that check. All 700 runs have every series. Thirteen series of three runs with seed 1 on the multivariate evaluation list (`ijepa` 6, `lewm` 6, `gmmjepa` 1) failed once, because the memory of a shared GPU was full for half a minute, and were run again once, as the plan allows; no series is left out of any test. The 686 new runs took 255.9 hours of fitting and scoring (197.1 trained, 58.8 untrained), 10 hours 12 minutes on five H100s shared with other jobs, 32 runs at a time.

**Findings.**

1. **The readings against the default version are repeated.** Of the 72 tests (A), 28 are leads, 20 are deficits and 24 are not separated; the same tests on seed 42 alone give 28, 20, 23 and one mixed reading. 65 of the 72 readings are the same. Of the 48 leads and deficits of seed 42, 45 are repeated (26 of 27 on the multivariate set, 19 of 21 on the univariate one), and no lead became a deficit or the reverse.
2. **Seven readings changed, and one of them is a lead that is gone: `dpc` on the univariate set.** With seed 42 it is ahead by 0.037; with the new seeds the difference is -0.009 and not separated (its mean is 0.304 with seed 42, 0.250 and 0.264 with the new seeds; the default has 0.267, 0.266 and 0.266). On the 472 further univariate series, where Section 7.19 found its lead, it has 0.237 and 0.251 against 0.177 for the default; with seed 42 it had 0.316, so about half of that lead is left. This plan has no test for single lists. Two deficits are no longer separated (`vjepa21` on the univariate set, -0.050; `harjepa` on the multivariate one, -0.004), and the mixed reading of `kerjepa` on the univariate set is now "not separated". Three readings are new, all on the multivariate set: `tsjepa` (-0.015) and `phijepa` (-0.060) are behind, and `scorejepa` is ahead (+0.009, better on 141 of the 200 series).
3. **Half of the leads rest on particular source datasets, as before.** 14 of the 28 leads and 6 of the 20 deficits are robust to sources (seed 42: 12 and 7). The robust leads on the multivariate set are those of `straight` (+0.072), `lindjepa` (+0.047), `lewm`, `motionjepa`, `logcosh`, `svreg`, `subjepa` (+0.029 to +0.037) and `vicreg` (+0.011); on the univariate set those of `sadl` (+0.067), `vicreg` (+0.056), `straight` (+0.050), `scorejepa` (+0.042), `madjepa` (+0.033) and `lambdajepa` (+0.032). The lead of `hepa` on the multivariate set (+0.062) is no longer robust: its interval is -0.005 to +0.130. The four largest leads on the univariate set (`lindjepa`, `midjepa`, `svreg`, `lenepa`; +0.072 to +0.087) are not robust either: their intervals start between -0.089 and -0.029.
4. **Training helps the default score in 64 of the 74 tests (B) and hurts in none; for the default version on the multivariate series it is not separated from no training.** Seed 42 alone gives 70. All six changes go from "training helps" to "not separated". On the multivariate set: `lejepa` (+0.004; better on 100 series, worse on 93), `kerjepa` (+0.004), `lpjepa` (+0.009), `scjepa` (+0.010) and `cfjepa` (+0.016, after +0.050 with seed 42). On the univariate set: `svreg` (+0.004). With `hepa`, `midjepa`, `lenepa` and `harjepa`, which seed 42 did not separate either, nine versions show no gain of training on the multivariate series that can be separated. On the univariate set every version but `svreg` gains, the default by 0.029. 61 of the 64 gains are robust to sources.
5. **The order of the 37 versions holds on the multivariate set and less on the univariate one.** The rank correlation (Spearman) of the 37 means between seed 42 and the mean of the new seeds is 0.977 and 0.959; between the seeds 0 and 1 it is 0.978 and 0.908. On the multivariate set the same ten versions hold the first ten places with each seed, the first three in the same order (`straight`, `hepa`, `lindjepa`), and the same 16 versions are above the default with each seed. The mean of a version moves by 0.005 between the three seeds (median of the ranges) and at most by 0.043 (`tjepa`: 0.311, 0.354, 0.341). On the univariate set the median range is 0.012, 13 versions move by more than 0.02, and one version has the same place with all three seeds. Four versions are among the first five with each seed (`lindjepa`, `midjepa`, `svreg`, `lenepa`), and 15 are above the default with each.
6. **The sign of the difference to the default is the same with all three seeds for 34 of the 36 versions on the multivariate set and for 30 of 36 on the univariate one.** The exceptions are `tjepa` and `lenepa` (multivariate) and `lpjepa`, `cfjepa`, `ststjepa`, `hepa`, `dpc` and `scjepa` (univariate). All of these differences but those of `scjepa` are within 0.041 of zero with every seed. `scjepa` has 0.140, 0.111 and 0.277 on the univariate set: last of the 37 with two seeds and 15th with the third.
7. **The seed's effect on the univariate set is mostly YAHOO (not in the plan).** YAHOO has 259 of the 870 series. On them the mean of a version has a standard deviation over the three seeds of 0.017 (median of the 37 versions) and of up to 0.258; on the other 611 series it is 0.007 and at most 0.018. The rank correlation of the versions between the seeds 0 and 1 is 0.739 on YAHOO and 0.982 on the other 611 series. `scjepa` has 0.120, 0.052 and 0.530 on YAHOO, and its untrained network has 0.066, 0.047 and 0.304, so most of this is in the initial weights. `dpc` has 0.421, 0.268 and 0.331 there (untrained 0.121, 0.051, 0.080) and `sadl` 0.176, 0.280 and 0.211; the default has 0.215, 0.216 and 0.220. Sections 7.18 and 7.19 found that the leads on the 472 further series are leads on YAHOO and WSD; YAHOO is also where one seed says least.
8. **The three seeds together** (no test). On the multivariate set: `straight` 0.426, `hepa` 0.417, `lindjepa` 0.400, `sadl` 0.392, `lewm` 0.391; the default has 0.352 and place 17. On the univariate set: `lindjepa` 0.348, `midjepa` 0.347, `svreg` 0.343, `lenepa` 0.341, `sadl` 0.323; the default has 0.266 and place 19. `lenepa`, first on the univariate set with seed 42, is 5th and 4th with the new seeds; `sadl` goes from 9th with seed 42 to 5th over the three.
9. **The other two scores** (no test). On the univariate set `embed` and `combined` are above `pred` for all 37 versions with the new seeds, as with seed 42. The highest cell on the multivariate set is again `cfjepa` with `embed` (0.448, against 0.424 for `straight` with `pred`), and on the univariate set `tsjepa` with `embed` (0.483).

**What this means.**

* The readings that the earlier sections made with one seed stand as far as the seed is concerned: 45 of the 48 leads and deficits against the default hold with two other seeds, and none is reversed.
* Three statements of the earlier sections do not hold with the new seeds. `dpc` is not ahead of the default on the univariate set. The gain of training for the default version on the multivariate series (0.004) is not separated from zero. The gain of training for `cfjepa` on the multivariate series is a third of what seed 42 showed and not separated.
* A place on the univariate leaderboard that comes from one seed can be off by several places, mostly through YAHOO; four versions are among the first five with each seed. On the multivariate set one seed gives the first ten.
* The default version and the default score are unchanged, as the plan says.
* The limits. This section varies the seed and nothing else: the series, the constants and the budget are those of the earlier runs, all five lists had been used before, and what Section 8 says about selection, source datasets and the budget is unchanged. There are two new seeds and three in all. The planned tests use the mean of two seeds and the tests they are compared with use one seed, so the two do not have the same power. Fourteen of the 700 runs existed before the plan, and the two tests of `straight` in (A) had been read. Findings 7 to 9 are outside the plan. The small benchmarks were not run again.

Coverage: 37 versions trained and 33 networks with zero epochs, the seeds 0 and 1, five lists (1070 series), 700 runs of which 686 are new; every run has every series; series that failed once and were run again: 13; series left out: 0; largest GPU memory of a run 5,162 MiB (`tsjepa` on the multivariate OPPORTUNITY series). The seed's effect per version, the five lists, the other two scores, the nine measures and all 146 tests are in `results/tsb_seeds_tables.md`; the tests are also in `results/tsb_seeds_tests.csv`, the means in `results/tsb_seeds_means.csv` and the differences per source dataset in `results/tsb_seeds_sources.csv`.

#### The planned tests: counts

| tests | n | ahead | behind | not separated | mixed | ahead, robust to sources | behind, robust to sources |
|---|---|---|---|---|---|---|---|
| (A) multivariate (200 series) | 36 | 14 | 15 | 7 | 0 | 8 | 4 |
| (A) univariate (870 series) | 36 | 14 | 5 | 17 | 0 | 6 | 2 |

| tests | n | training helps | training hurts | not separated | mixed | training helps, robust to sources | training hurts, robust to sources |
|---|---|---|---|---|---|---|---|
| (B) multivariate (200 series) | 37 | 28 | 0 | 9 | 0 | 26 | 0 |
| (B) univariate (870 series) | 37 | 36 | 0 | 1 | 0 | 35 | 0 |

#### Are the readings of seed 42 repeated?

The same tests on seed 42 alone (rows) against the planned tests on the new seeds (columns).

| (A) multivariate (200 series): seed 42 \ new seeds | ahead | behind | not separated |
|---|---|---|---|
| ahead | 13 | 0 | 0 |
| behind | 0 | 13 | 1 |
| not separated | 1 | 2 | 6 |

Of the 27 leads and deficits of seed 42, 26 are repeated; of all 36 readings, 32.

| (A) univariate (870 series): seed 42 \ new seeds | ahead | behind | not separated |
|---|---|---|---|
| ahead | 14 | 0 | 1 |
| behind | 0 | 5 | 1 |
| mixed | 0 | 0 | 1 |
| not separated | 0 | 0 | 14 |

Of the 21 leads and deficits of seed 42, 19 are repeated; of all 36 readings, 33.

| (B) multivariate (200 series): seed 42 \ new seeds | not separated | training helps |
|---|---|---|
| not separated | 4 | 0 |
| training helps | 5 | 28 |

Of the 33 leads and deficits of seed 42, 28 are repeated; of all 37 readings, 32.

| (B) univariate (870 series): seed 42 \ new seeds | not separated | training helps |
|---|---|---|
| training helps | 1 | 36 |

Of the 37 leads and deficits of seed 42, 36 are repeated; of all 37 readings, 36.

Readings that changed:

| test | version | set | difference, seed 42 | reading, seed 42 | difference, new seeds | reading, new seeds |
|---|---|---|---|---|---|---|
| A | `tsjepa` | M | -0.018 | not separated | -0.015 | behind |
| A | `phijepa` | M | -0.044 | not separated | -0.060 | behind |
| A | `harjepa` | M | -0.005 | behind | -0.004 | not separated |
| A | `scorejepa` | M | +0.011 | not separated | +0.009 | ahead |
| A | `vjepa21` | U | -0.059 | behind | -0.050 | not separated |
| A | `kerjepa` | U | +0.001 | mixed | +0.002 | not separated |
| A | `dpc` | U | +0.037 | ahead | -0.009 | not separated |
| B | `lejepa` | M | +0.005 | training helps | +0.004 | not separated |
| B | `kerjepa` | M | +0.004 | training helps | +0.004 | not separated |
| B | `lpjepa` | M | +0.008 | training helps | +0.009 | not separated |
| B | `cfjepa` | M | +0.050 | training helps | +0.016 | not separated |
| B | `scjepa` | M | +0.015 | training helps | +0.010 | not separated |
| B | `svreg` | U | +0.007 | training helps | +0.004 | not separated |

#### The order of the 37 versions between seeds

| set | between | versions | Spearman | Kendall | largest change of a mean | largest change of a place |
|---|---|---|---|---|---|---|
| multivariate (200 series) | seed 42 and the mean of the new seeds | 37 | 0.977 | 0.910 | 0.036 | 7 |
| multivariate (200 series) | seed 42 and seed 0 | 37 | 0.978 | 0.907 | 0.043 | 6 |
| multivariate (200 series) | seed 42 and seed 1 | 37 | 0.968 | 0.889 | 0.033 | 10 |
| multivariate (200 series) | seed 0 and seed 1 | 37 | 0.978 | 0.904 | 0.020 | 7 |
| univariate (870 series) | seed 42 and the mean of the new seeds | 37 | 0.959 | 0.853 | 0.054 | 13 |
| univariate (870 series) | seed 42 and seed 0 | 37 | 0.947 | 0.844 | 0.054 | 15 |
| univariate (870 series) | seed 42 and seed 1 | 37 | 0.894 | 0.778 | 0.137 | 22 |
| univariate (870 series) | seed 0 and seed 1 | 37 | 0.908 | 0.790 | 0.166 | 22 |

#### Leaderboard, multivariate (200 series)

Mean VUS-PR with each seed and over the three seeds; place by the mean of the three seeds and with each seed alone; (A) and (B) are the readings of the planned tests on the seeds 0 and 1. The difference of (A) is to the default version, with the interval over sources; * marks a difference that is robust to sources.

| version | seed 42 | seed 0 | seed 1 | three seeds | range | place | place, seed 42 | place, seed 0 | place, seed 1 | untrained, new seeds | (A) difference | (A) | (B) gain | (B) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `straight` | 0.429 | 0.424 | 0.425 | 0.426 | 0.005 | 1 | 1 | 1 | 1 | 0.361 | +0.072 [+0.017, +0.145]* | ahead | +0.063 | training helps |
| `hepa` | 0.421 | 0.414 | 0.415 | 0.417 | 0.007 | 2 | 2 | 2 | 2 | 0.394 | +0.062 [-0.005, +0.130] | ahead | +0.020 | not separated |
| `lindjepa` | 0.401 | 0.396 | 0.403 | 0.400 | 0.006 | 3 | 3 | 3 | 3 | 0.358 | +0.047 [+0.016, +0.079]* | ahead | +0.041 | training helps |
| `sadl` | 0.393 | 0.395 | 0.388 | 0.392 | 0.006 | 4 | 4 | 4 | 6 | 0.341 | +0.039 [-0.006, +0.086] | ahead | +0.050 | training helps |
| `lewm` | 0.392 | 0.389 | 0.391 | 0.391 | 0.003 | 5 | 5 | 5 | 4 | 0.361 | +0.037 [+0.009, +0.067]* | ahead | +0.029 | training helps |
| `midjepa` | 0.391 | 0.387 | 0.390 | 0.389 | 0.004 | 6 | 6 | 6 | 5 | 0.391 | +0.036 [-0.022, +0.113] | not separated | -0.003 | not separated |
| `motionjepa` | 0.389 | 0.386 | 0.388 | 0.388 | 0.002 | 7 | 7 | 7 | 7 | 0.361 | +0.035 [+0.007, +0.064]* | ahead | +0.026 | training helps |
| `logcosh` | 0.388 | 0.383 | 0.383 | 0.385 | 0.005 | 8 | 8 | 8 | 9 | 0.361 | +0.031 [+0.006, +0.056]* | ahead | +0.022 | training helps |
| `svreg` | 0.385 | 0.380 | 0.384 | 0.383 | 0.005 | 9 | 9 | 10 | 8 | 0.352 | +0.030 [+0.003, +0.058]* | ahead | +0.030 | training helps |
| `subjepa` | 0.385 | 0.381 | 0.382 | 0.383 | 0.004 | 10 | 10 | 9 | 10 | 0.361 | +0.029 [+0.002, +0.056]* | ahead | +0.020 | training helps |
| `madjepa` | 0.365 | 0.364 | 0.364 | 0.365 | 0.001 | 11 | 11 | 11 | 11 | 0.349 | +0.012 [-0.003, +0.031] | ahead | +0.015 | training helps |
| `vicreg` | 0.363 | 0.364 | 0.363 | 0.363 | 0.001 | 12 | 12 | 12 | 12 | 0.348 | +0.011 [+0.002, +0.024]* | ahead | +0.015 | training helps |
| `scorejepa` | 0.363 | 0.360 | 0.362 | 0.362 | 0.002 | 13 | 13 | 13 | 13 | 0.346 | +0.009 [-0.000, +0.018] | ahead | +0.015 | training helps |
| `ststjepa` | 0.358 | 0.359 | 0.358 | 0.358 | 0.001 | 14 | 14 | 14 | 14 | 0.348 | +0.006 [-0.002, +0.016] | ahead | +0.010 | training helps |
| `lambdajepa` | 0.357 | 0.358 | 0.356 | 0.357 | 0.001 | 15 | 15 | 15 | 15 | 0.348 | +0.005 [-0.002, +0.011] | ahead | +0.009 | training helps |
| `lpjepa` | 0.356 | 0.357 | 0.356 | 0.356 | 0.001 | 16 | 16 | 16 | 16 | 0.348 | +0.004 [-0.004, +0.015] | not separated | +0.009 | not separated |
| `lejepa` | 0.352 | 0.353 | 0.352 | 0.352 | 0.001 | 17 | 17 | 18 | 18 | 0.348 | reference | reference | +0.004 | not separated |
| `kerjepa` | 0.351 | 0.353 | 0.351 | 0.352 | 0.001 | 18 | 18 | 20 | 19 | 0.348 | -0.000 [-0.002, +0.001] | not separated | +0.004 | not separated |
| `lenepa` | 0.348 | 0.353 | 0.355 | 0.352 | 0.007 | 19 | 19 | 19 | 17 | 0.350 | +0.001 [-0.037, +0.042] | not separated | +0.004 | not separated |
| `harjepa` | 0.347 | 0.349 | 0.348 | 0.348 | 0.002 | 20 | 20 | 21 | 20 | 0.348 | -0.004 [-0.013, +0.002] | not separated | +0.000 | not separated |
| `tsjepa` | 0.334 | 0.344 | 0.332 | 0.336 | 0.012 | 21 | 21 | 22 | 22 | 0.175 | -0.015 [-0.059, +0.022] | behind | +0.162 | training helps |
| `tjepa` | 0.311 | 0.354 | 0.341 | 0.335 | 0.043 | 22 | 22 | 17 | 21 | 0.153 | -0.005 [-0.081, +0.065] | not separated | +0.195 | training helps |
| `cjepa` | 0.301 | 0.307 | 0.303 | 0.304 | 0.006 | 23 | 27 | 23 | 26 | 0.140 | -0.047 [-0.128, +0.037] | behind | +0.165 | training helps |
| `variational` | 0.305 | 0.295 | 0.311 | 0.304 | 0.016 | 24 | 25 | 28 | 24 | 0.131 | -0.049 [-0.142, +0.038] | not separated | +0.172 | training helps |
| `sjepa` | 0.302 | 0.301 | 0.306 | 0.303 | 0.004 | 25 | 26 | 26 | 25 | 0.140 | -0.049 [-0.122, +0.028] | behind | +0.164 | training helps |
| `salt` | 0.310 | 0.302 | 0.289 | 0.300 | 0.021 | 26 | 23 | 25 | 31 | 0.126 | -0.057 [-0.139, +0.021] | behind | +0.170 | training helps |
| `phijepa` | 0.308 | 0.294 | 0.291 | 0.298 | 0.016 | 27 | 24 | 29 | 30 | 0.111 | -0.060 [-0.144, +0.025] | behind | +0.182 | training helps |
| `hitsjepa` | 0.289 | 0.304 | 0.296 | 0.297 | 0.015 | 28 | 30 | 24 | 28 | 0.141 | -0.052 [-0.096, -0.008]* | behind | +0.159 | training helps |
| `ijepa` | 0.295 | 0.297 | 0.295 | 0.296 | 0.002 | 29 | 29 | 27 | 29 | 0.140 | -0.057 [-0.137, +0.029] | behind | +0.156 | training helps |
| `gmmjepa` | 0.279 | 0.293 | 0.312 | 0.294 | 0.033 | 30 | 33 | 30 | 23 | 0.140 | -0.050 [-0.120, +0.022] | behind | +0.162 | training helps |
| `vjepa` | 0.286 | 0.280 | 0.300 | 0.288 | 0.020 | 31 | 32 | 31 | 27 | 0.140 | -0.063 [-0.142, +0.014] | behind | +0.150 | training helps |
| `rejepa` | 0.286 | 0.274 | 0.286 | 0.282 | 0.012 | 32 | 31 | 33 | 32 | 0.146 | -0.072 [-0.120, -0.026]* | behind | +0.134 | training helps |
| `vjepa21` | 0.297 | 0.261 | 0.281 | 0.280 | 0.036 | 33 | 28 | 34 | 33 | 0.146 | -0.082 [-0.170, +0.003] | behind | +0.125 | training helps |
| `njepa` | 0.274 | 0.276 | 0.274 | 0.275 | 0.002 | 34 | 34 | 32 | 34 | 0.140 | -0.078 [-0.137, -0.019]* | behind | +0.135 | training helps |
| `cfjepa` | 0.265 | 0.248 | 0.245 | 0.253 | 0.019 | 35 | 35 | 35 | 35 | 0.230 | -0.106 [-0.286, +0.028] | behind | +0.016 | not separated |
| `dpc` | 0.218 | 0.218 | 0.222 | 0.219 | 0.005 | 36 | 36 | 36 | 36 | 0.145 | -0.133 [-0.298, +0.003] | behind | +0.075 | training helps |
| `scjepa` | 0.128 | 0.130 | 0.133 | 0.130 | 0.005 | 37 | 37 | 37 | 37 | 0.121 | -0.221 [-0.413, -0.061]* | behind | +0.010 | not separated |

#### Leaderboard, univariate (870 series)

Mean VUS-PR with each seed and over the three seeds; place by the mean of the three seeds and with each seed alone; (A) and (B) are the readings of the planned tests on the seeds 0 and 1. The difference of (A) is to the default version, with the interval over sources; * marks a difference that is robust to sources.

| version | seed 42 | seed 0 | seed 1 | three seeds | range | place | place, seed 42 | place, seed 0 | place, seed 1 | untrained, new seeds | (A) difference | (A) | (B) gain | (B) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `lindjepa` | 0.338 | 0.355 | 0.351 | 0.348 | 0.017 | 1 | 2 | 2 | 1 | 0.303 | +0.087 [-0.029, +0.154] | ahead | +0.050 | training helps |
| `midjepa` | 0.335 | 0.359 | 0.346 | 0.347 | 0.024 | 2 | 3 | 1 | 3 | 0.305 | +0.086 [-0.056, +0.173] | ahead | +0.047 | training helps |
| `svreg` | 0.330 | 0.349 | 0.350 | 0.343 | 0.020 | 3 | 4 | 4 | 2 | 0.345 | +0.083 [-0.064, +0.168] | ahead | +0.004 | not separated |
| `lenepa` | 0.348 | 0.341 | 0.336 | 0.341 | 0.012 | 4 | 1 | 5 | 4 | 0.295 | +0.072 [-0.089, +0.155] | ahead | +0.044 | training helps |
| `sadl` | 0.303 | 0.351 | 0.316 | 0.323 | 0.048 | 5 | 9 | 3 | 6 | 0.187 | +0.067 [+0.009, +0.115]* | ahead | +0.146 | training helps |
| `vicreg` | 0.322 | 0.321 | 0.324 | 0.322 | 0.003 | 6 | 5 | 7 | 5 | 0.238 | +0.056 [+0.012, +0.141]* | ahead | +0.085 | training helps |
| `straight` | 0.308 | 0.329 | 0.303 | 0.313 | 0.026 | 7 | 7 | 6 | 7 | 0.238 | +0.050 [+0.018, +0.096]* | ahead | +0.079 | training helps |
| `scorejepa` | 0.309 | 0.313 | 0.302 | 0.308 | 0.011 | 8 | 6 | 11 | 8 | 0.242 | +0.042 [+0.000, +0.115]* | ahead | +0.065 | training helps |
| `lewm` | 0.296 | 0.319 | 0.295 | 0.304 | 0.024 | 9 | 10 | 9 | 11 | 0.238 | +0.041 [-0.001, +0.098] | ahead | +0.070 | training helps |
| `subjepa` | 0.292 | 0.320 | 0.289 | 0.300 | 0.031 | 10 | 13 | 8 | 14 | 0.238 | +0.038 [-0.002, +0.096] | ahead | +0.067 | training helps |
| `madjepa` | 0.296 | 0.303 | 0.296 | 0.298 | 0.008 | 11 | 11 | 13 | 10 | 0.242 | +0.033 [+0.010, +0.079]* | ahead | +0.058 | training helps |
| `motionjepa` | 0.287 | 0.314 | 0.292 | 0.297 | 0.027 | 12 | 15 | 10 | 12 | 0.238 | +0.037 [-0.003, +0.093] | ahead | +0.065 | training helps |
| `lambdajepa` | 0.295 | 0.298 | 0.297 | 0.297 | 0.003 | 13 | 12 | 14 | 9 | 0.238 | +0.032 [+0.002, +0.099]* | ahead | +0.060 | training helps |
| `logcosh` | 0.288 | 0.313 | 0.290 | 0.297 | 0.025 | 14 | 14 | 12 | 13 | 0.238 | +0.035 [-0.006, +0.091] | ahead | +0.064 | training helps |
| `dpc` | 0.304 | 0.250 | 0.264 | 0.273 | 0.054 | 15 | 8 | 23 | 20 | 0.081 | -0.009 [-0.174, +0.054] | not separated | +0.176 | training helps |
| `kerjepa` | 0.267 | 0.268 | 0.269 | 0.268 | 0.001 | 16 | 17 | 16 | 17 | 0.238 | +0.002 [-0.002, +0.010] | not separated | +0.031 | training helps |
| `lpjepa` | 0.262 | 0.271 | 0.268 | 0.267 | 0.009 | 17 | 19 | 15 | 18 | 0.239 | +0.004 [-0.022, +0.015] | not separated | +0.031 | training helps |
| `ststjepa` | 0.268 | 0.268 | 0.263 | 0.266 | 0.005 | 18 | 16 | 17 | 21 | 0.238 | -0.000 [-0.014, +0.016] | not separated | +0.028 | training helps |
| `lejepa` | 0.267 | 0.266 | 0.266 | 0.266 | 0.001 | 19 | 18 | 19 | 19 | 0.238 | reference | reference | +0.029 | training helps |
| `hepa` | 0.260 | 0.266 | 0.255 | 0.260 | 0.012 | 20 | 20 | 18 | 22 | 0.217 | -0.006 [-0.052, +0.064] | not separated | +0.043 | training helps |
| `cfjepa` | 0.241 | 0.252 | 0.274 | 0.256 | 0.033 | 21 | 24 | 21 | 16 | 0.158 | -0.003 [-0.067, +0.052] | not separated | +0.105 | training helps |
| `tjepa` | 0.254 | 0.261 | 0.236 | 0.250 | 0.025 | 22 | 21 | 20 | 25 | 0.081 | -0.018 [-0.074, +0.040] | not separated | +0.168 | training helps |
| `tsjepa` | 0.254 | 0.250 | 0.236 | 0.246 | 0.018 | 23 | 22 | 22 | 27 | 0.079 | -0.023 [-0.075, +0.041] | behind | +0.164 | training helps |
| `hitsjepa` | 0.240 | 0.249 | 0.236 | 0.242 | 0.013 | 24 | 25 | 24 | 26 | 0.091 | -0.024 [-0.092, +0.039] | not separated | +0.151 | training helps |
| `variational` | 0.249 | 0.243 | 0.231 | 0.241 | 0.018 | 25 | 23 | 25 | 28 | 0.077 | -0.029 [-0.121, +0.040] | not separated | +0.160 | training helps |
| `harjepa` | 0.238 | 0.238 | 0.240 | 0.239 | 0.002 | 26 | 26 | 26 | 24 | 0.238 | -0.027 [-0.064, -0.009]* | behind | +0.002 | training helps |
| `phijepa` | 0.228 | 0.234 | 0.251 | 0.238 | 0.023 | 27 | 28 | 27 | 23 | 0.089 | -0.024 [-0.103, +0.027] | not separated | +0.153 | training helps |
| `salt` | 0.233 | 0.224 | 0.225 | 0.228 | 0.009 | 28 | 27 | 32 | 30 | 0.077 | -0.041 [-0.121, +0.024] | not separated | +0.148 | training helps |
| `gmmjepa` | 0.220 | 0.231 | 0.228 | 0.227 | 0.011 | 29 | 31 | 28 | 29 | 0.089 | -0.036 [-0.117, +0.034] | not separated | +0.141 | training helps |
| `cjepa` | 0.224 | 0.231 | 0.225 | 0.226 | 0.007 | 30 | 29 | 29 | 31 | 0.089 | -0.038 [-0.117, +0.030] | not separated | +0.139 | training helps |
| `ijepa` | 0.222 | 0.229 | 0.224 | 0.225 | 0.007 | 31 | 30 | 30 | 32 | 0.089 | -0.040 [-0.113, +0.028] | not separated | +0.137 | training helps |
| `sjepa` | 0.219 | 0.229 | 0.220 | 0.223 | 0.009 | 32 | 32 | 31 | 33 | 0.091 | -0.042 [-0.120, +0.024] | not separated | +0.133 | training helps |
| `vjepa` | 0.212 | 0.216 | 0.215 | 0.215 | 0.004 | 33 | 33 | 33 | 35 | 0.089 | -0.050 [-0.123, +0.014] | not separated | +0.127 | training helps |
| `vjepa21` | 0.208 | 0.214 | 0.218 | 0.213 | 0.010 | 34 | 34 | 34 | 34 | 0.072 | -0.050 [-0.132, +0.005] | not separated | +0.144 | training helps |
| `njepa` | 0.206 | 0.210 | 0.207 | 0.208 | 0.004 | 35 | 35 | 35 | 36 | 0.089 | -0.058 [-0.123, +0.003] | behind | +0.120 | training helps |
| `rejepa` | 0.168 | 0.168 | 0.196 | 0.177 | 0.028 | 36 | 36 | 36 | 37 | 0.072 | -0.084 [-0.162, -0.022]* | behind | +0.110 | training helps |
| `scjepa` | 0.140 | 0.111 | 0.277 | 0.176 | 0.166 | 37 | 37 | 37 | 15 | 0.127 | -0.072 [-0.306, +0.016] | behind | +0.067 | training helps |

<!-- SEEDS:END -->

### 7.21 Four versions from papers of the middle of December 2026: all of TSB-AD and the small benchmarks

<!-- FOUR:BEGIN -->

*Added 2026-12-15.* The four versions of Section 4.14 were benchmarked like the three versions of Section 7.19. Section 7.22 repeats the tests on the pooled sets with two more seeds; three of the readings in finding 2 do not hold there.

**Setup.** The tests are in the addendum of 2026-12-15 of `results/tsb_more_plan.md`, committed with the code and with the script that computes them (commit 435301f) before any benchmark run. Default score `pred`. On the five TSB-AD lists, trained, VUS-PR: (A) each of the four against the default version `lejepa`, (B) each against its own zero-epoch control, (C) each against the plain version of what it does, `ijepa` for `glimpse` and `decjepa` and `lewm` for `strokejepa` and `tdcare`: 60 tests, Holm over the 60. On the two pooled sets (200 multivariate and 870 univariate series): (A) and (B), 16 tests, Holm over the 16, with an interval that resamples the source datasets; they use the same runs and are a second reading of them. In the three small groups, ROC-AUC, five seeds: (A), (B) and (C), 36 tests, Holm over the 36. Before the plan was written the four had been fitted on one series of the generator that also makes the synthetic group (the plan says what was printed and what was changed afterwards), so that group is not unseen for them; TSB-AD, SKAB and NAB are. Every constant is as committed; nothing was tuned afterwards. All 35 TSB-AD runs have every series and none failed. Fitting and scoring took 10.8 hours in all (about 55 minutes on three or four shared H100s, up to 20 runs at a time; the queue was started again after a few minutes to leave out a GPU without free memory, and finished series were kept).

**Findings.**

1. **No version is ahead of the default on more than two of the five lists.** `tdcare` is ahead on the two multivariate lists (by 0.034 and 0.068). `strokejepa` (by 0.109) and `glimpse` (by 0.046) are ahead on the 472 further univariate series and on no other list. `decjepa` is ahead on none and behind on the multivariate evaluation list (by 0.094). The other 15 of these 20 tests do not separate the version from the default.
2. **On the pooled sets one lead is robust to sources: `tdcare` on the multivariate series** (0.390 against 0.352; interval over sources 0.012 to 0.064). `glimpse` (+0.020), `strokejepa` (+0.020) and `tdcare` (+0.007) are ahead on the univariate series, and `decjepa` (both sets, by 0.085 and 0.055) and `strokejepa` (multivariate, by 0.087) are behind; none of these six is robust to sources.
3. **What the papers add helps in one case of four.**
   * `tdcare` does nothing for `lewm`: the two auxiliary tasks leave it level on the multivariate lists and on the univariate tuning list, and behind on the two large univariate lists (by 0.022 and 0.023). Its lead over the default in findings 1 and 2 is the lead that `lewm` has (0.392 pooled).
   * `glimpse` is ahead of `ijepa` on three lists (by 0.046 to 0.079; on the univariate evaluation list the corrected p is 0.0496) and level on the two tuning lists.
   * `decjepa` is behind `ijepa` on two lists (by 0.031 and 0.012) and level on the others.
   * `strokejepa` is behind `lewm` on three lists (by 0.104 to 0.133) and ahead on the 472 further series (by 0.074). It changes several things at once (the target sees the whole window, an EMA copy in place of SIGReg, the order of the patches enters by the causal mask), and which of them costs the score was not tested.
4. **The lead of `strokejepa` is YAHOO and WSD** (not in the plan), as for the versions of Sections 7.18 and 7.19. On the 259 YAHOO series it has 0.367 against 0.215 for the default, on the 111 WSD series 0.377 against 0.265, and on the 611 univariate series that are not YAHOO 0.253 against 0.289. It is strong on GHL (0.216 against 0.015 for the default on 25 multivariate series; only `straight` is higher there, 0.348, and every other version has 0.045 or less) and breaks down on Exathlon (0.377 against 0.898; univariate 0.424 against 0.923) and on the univariate OPPORTUNITY series (0.106 against 0.804).
5. **`glimpse` has one of the better `embed` scores, and it is there before training** (no test). The Mahalanobis distance of its embeddings has the second highest mean of the 41 versions on the multivariate series (0.398; `cfjepa` 0.444) and the third highest on the univariate ones (0.472; `tsjepa` 0.495, `hepa` 0.476). Untrained it has 0.390 and 0.469. What sets its network apart from the others here is the convolution inside each patch, which `tsjepa` has as well; that this is the reason was not tested.
6. **Training helps the default score of all four, most where the untrained score is worst.** 17 of the 20 tests on the lists and all 8 on the pooled sets are significant, all with the trained model ahead; the three others are on the two small tuning lists. The untrained `glimpse`, `decjepa` and `strokejepa` have 0.059 to 0.170 on the pooled sets, far below the untrained default (0.347 and 0.235), like `ijepa` (0.137 and 0.090). So the gain of training says little about the score that is reached: `decjepa` gains 0.141 on the multivariate series and ends 0.085 below the default.
7. **On SKAB all four are behind the default**, by 0.156 to 0.283 (default 0.825). `glimpse` (0.669) and `decjepa` (0.610) are ahead of `ijepa` there (0.431); `strokejepa` (0.542) and `tdcare` (0.659) are behind `lewm` (0.726). Training does not help `tdcare` on SKAB (0.810 before, 0.659 after; not separated after the correction). The `embed` score of `glimpse` has 0.909 on SKAB (0.881 untrained; default 0.825; the second highest of the versions after `svreg`; no test). On the synthetic series and on NAB none of the four is separated from the default.
8. **None of the four changes the larger picture** (no tests). Their places among the 41 versions, pooled, are 7th (`tdcare`), 20th (`glimpse`), 37th (`decjepa`) and 38th (`strokejepa`) on the multivariate series and 15th (`glimpse`), 16th (`strokejepa`), 18th (`tdcare`) and 37th (`decjepa`) on the univariate ones; none is first on any list. All are below PyOD's `TimeSeriesOD` with `KNN` (0.452 and 0.404), below the default version with `score='window'` (0.472 and 0.459) and, on the univariate series, below the Gaussian on raw patches without a network (0.508).
9. **Cost.** The four fit in 0.83 to 1.06 times the time of the default. `glimpse` encodes the whole window once per mask position when it scores, so it needs more memory there: up to 5.3 GB of GPU memory in these runs, which score 2,048 windows at a time (the class scores 64 at a time); the others stay below 0.6 GB.

**What this means.**

* None of the four is a reason to leave the default. `tdcare` has a lead on multivariate series, but `lewm` has the same one without the two classifiers and fits faster. `strokejepa` is a further version for point anomalies of the YAHOO kind, with the restriction of the others: its univariate lead is YAHOO and WSD, and it loses much on Exathlon and OPPORTUNITY.
* Of the two reconstruction versions, replacing the hidden samples at the input and encoding the whole window (`glimpse`) does better in this detector than I-JEPA's scheme; adding a decoder and a spectral corruption to I-JEPA (`decjepa`) does not. Both differ from `ijepa` in more than one thing, so neither result can be given to a single change.
* The `embed` score of `glimpse` is the part worth a planned test of its own; here it was not tested.
* The default version and the default score are unchanged, as the plan says.
* The limits: one seed on TSB-AD, where the other 37 versions have three, and five on the small benchmarks; one training budget of 10 epochs; every recipe is the paper's objective inside this detector, on tokens, masks and sizes that are not the paper's, and what was left out is in Section 4.14, so the results say nothing about the papers' own tasks. All five TSB-AD lists had been used by earlier sections, although nothing about the four was chosen on them. Findings 4, 5 and 8 contain numbers that are not planned tests.

Coverage: the four versions, trained and with zero epochs (the control of `tdcare` is the stored one of `lewm`), on 5 lists (1070 series); every run has every series; series with an error: 0; fitting and scoring took 10.8 hours in all; largest GPU memory of a run 5.3 GB.

#### Mean VUS-PR, trained / zero epochs, per list and for the two sets pooled; the rows of `lejepa`, `ijepa` and `lewm` are from Sections 7.9 to 7.11, the three reference rows from Sections 7.10, 7.16 and 7.14

| version | score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 | 0.352 / 0.347 | 0.267 / 0.235 |
| lejepa (default) | `embed` | 0.353 / 0.352 | 0.373 / 0.375 | 0.461 / 0.467 | 0.449 / 0.459 | 0.432 / 0.435 | 0.355 / 0.355 | 0.445 / 0.449 |
| lejepa (default) | `combined` | 0.352 / 0.351 | 0.368 / 0.368 | 0.455 / 0.458 | 0.443 / 0.447 | 0.401 / 0.403 | 0.354 / 0.353 | 0.425 / 0.427 |
| ijepa | `pred` | 0.288 / 0.135 | 0.359 / 0.159 | 0.315 / 0.141 | 0.305 / 0.127 | 0.144 / 0.048 | 0.295 / 0.137 | 0.222 / 0.090 |
| ijepa | `embed` | 0.288 / 0.287 | 0.328 / 0.319 | 0.299 / 0.288 | 0.287 / 0.282 | 0.404 / 0.396 | 0.292 / 0.290 | 0.355 / 0.346 |
| ijepa | `combined` | 0.301 / 0.286 | 0.355 / 0.314 | 0.347 / 0.294 | 0.381 / 0.282 | 0.430 / 0.404 | 0.306 / 0.289 | 0.394 / 0.353 |
| lewm | `pred` | 0.386 / 0.369 | 0.441 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.213 / 0.143 | 0.392 / 0.371 | 0.296 / 0.219 |
| lewm | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.462 / 0.472 | 0.435 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.447 / 0.454 |
| lewm | `combined` | 0.385 / 0.373 | 0.414 / 0.396 | 0.482 / 0.473 | 0.454 / 0.439 | 0.442 / 0.436 | 0.388 / 0.376 | 0.459 / 0.451 |
| glimpse | `pred` | 0.345 / 0.163 | 0.391 / 0.230 | 0.361 / 0.081 | 0.373 / 0.084 | 0.223 / 0.039 | 0.350 / 0.170 | 0.287 / 0.059 |
| glimpse | `embed` | 0.393 / 0.385 | 0.448 / 0.431 | 0.532 / 0.524 | 0.507 / 0.508 | 0.425 / 0.424 | 0.398 / 0.390 | 0.472 / 0.469 |
| glimpse | `combined` | 0.393 / 0.382 | 0.441 / 0.427 | 0.523 / 0.525 | 0.507 / 0.508 | 0.417 / 0.436 | 0.398 / 0.386 | 0.465 / 0.475 |
| decjepa | `pred` | 0.257 / 0.123 | 0.356 / 0.155 | 0.305 / 0.226 | 0.306 / 0.172 | 0.133 / 0.053 | 0.267 / 0.126 | 0.212 / 0.129 |
| decjepa | `embed` | 0.262 / 0.287 | 0.312 / 0.319 | 0.305 / 0.288 | 0.298 / 0.282 | 0.406 / 0.396 | 0.267 / 0.290 | 0.359 / 0.346 |
| decjepa | `combined` | 0.270 / 0.287 | 0.337 / 0.314 | 0.350 / 0.302 | 0.389 / 0.286 | 0.443 / 0.411 | 0.277 / 0.289 | 0.403 / 0.360 |
| strokejepa | `pred` | 0.254 / 0.162 | 0.371 / 0.214 | 0.290 / 0.201 | 0.271 / 0.143 | 0.286 / 0.082 | 0.265 / 0.167 | 0.287 / 0.133 |
| strokejepa | `embed` | 0.266 / 0.266 | 0.354 / 0.348 | 0.469 / 0.471 | 0.434 / 0.441 | 0.466 / 0.467 | 0.275 / 0.274 | 0.466 / 0.467 |
| strokejepa | `combined` | 0.263 / 0.269 | 0.354 / 0.350 | 0.461 / 0.471 | 0.429 / 0.439 | 0.466 / 0.467 | 0.272 / 0.277 | 0.462 / 0.467 |
| tdcare | `pred` | 0.385 / 0.369 | 0.431 / 0.391 | 0.373 / 0.309 | 0.382 / 0.304 | 0.190 / 0.143 | 0.390 / 0.371 | 0.274 / 0.219 |
| tdcare | `embed` | 0.366 / 0.366 | 0.388 / 0.388 | 0.462 / 0.472 | 0.434 / 0.437 | 0.438 / 0.442 | 0.368 / 0.368 | 0.448 / 0.454 |
| tdcare | `combined` | 0.383 / 0.373 | 0.406 / 0.396 | 0.478 / 0.473 | 0.452 / 0.439 | 0.439 / 0.436 | 0.385 / 0.376 | 0.455 / 0.451 |
| no network (raw patches) | `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |
| default version, score `window` | `window` | 0.465 | 0.537 | 0.585 | 0.535 | 0.357 | 0.472 | 0.459 |
| PyOD `TimeSeriesOD` with `KNN` |  | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 | 0.452 | 0.404 |

#### The readings of the 60 tests of the addendum, per version and list (trained, `pred`, VUS-PR; two-sided Wilcoxon signed-rank over series, Holm over the 60)

| version | against | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | in all |
|---|---|---|---|---|---|---|---|
| `glimpse` | the default version `lejepa`, trained | not separated | not separated | not separated | not separated | ahead | 4 not separated, 1 ahead |
| `decjepa` | the default version `lejepa`, trained | behind | not separated | not separated | not separated | not separated | 4 not separated, 1 behind |
| `strokejepa` | the default version `lejepa`, trained | not separated | not separated | not separated | not separated | ahead | 4 not separated, 1 ahead |
| `tdcare` | the default version `lejepa`, trained | ahead | ahead | not separated | not separated | not separated | 3 not separated, 2 ahead |
| `glimpse` | its zero-epoch control | training helps | training helps | training helps | training helps | training helps | 5 training helps |
| `decjepa` | its zero-epoch control | training helps | training helps | training helps | training helps | training helps | 5 training helps |
| `strokejepa` | its zero-epoch control | training helps | not separated | training helps | training helps | training helps | 4 training helps, 1 not separated |
| `tdcare` | its zero-epoch control | training helps | not separated | training helps | not separated | training helps | 3 training helps, 2 not separated |
| `glimpse` | `ijepa`, trained | ahead | not separated | ahead | not separated | ahead | 3 ahead, 2 not separated |
| `decjepa` | `ijepa`, trained | behind | not separated | not separated | not separated | behind | 3 not separated, 2 behind |
| `strokejepa` | `lewm`, trained | behind | not separated | behind | behind | ahead | 3 behind, 1 not separated, 1 ahead |
| `tdcare` | `lewm`, trained | not separated | not separated | behind | not separated | behind | 3 not separated, 2 behind |

#### The 60 tests in full (CI: bootstrap over series)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 60) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `glimpse` | the default version `lejepa`, trained | M-Eva | 180 | 0.345 / 0.351 | -0.005 [-0.034, +0.023] | 87 / 93 | 0.748 | 1.000 | not separated |
| 2 | A | `glimpse` | the default version `lejepa`, trained | M-Tuning | 20 | 0.391 / 0.363 | +0.028 [-0.031, +0.090] | 6 / 14 | 0.812 | 1.000 | not separated |
| 3 | A | `glimpse` | the default version `lejepa`, trained | U-Eva | 350 | 0.361 / 0.378 | -0.017 [-0.045, +0.010] | 182 / 165 | 0.684 | 1.000 | not separated |
| 4 | A | `glimpse` | the default version `lejepa`, trained | U-Tuning | 48 | 0.373 / 0.337 | +0.036 [-0.040, +0.111] | 23 / 24 | 0.759 | 1.000 | not separated |
| 5 | A | `glimpse` | the default version `lejepa`, trained | U-Rest | 472 | 0.223 / 0.177 | +0.046 [+0.029, +0.064] | 269 / 198 | <0.001 | 0.003 | ahead |
| 6 | A | `decjepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.257 / 0.351 | -0.094 [-0.126, -0.062] | 65 / 115 | <0.001 | <0.001 | behind |
| 7 | A | `decjepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.356 / 0.363 | -0.007 [-0.089, +0.079] | 5 / 15 | 0.330 | 1.000 | not separated |
| 8 | A | `decjepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.305 / 0.378 | -0.073 [-0.106, -0.042] | 181 / 169 | 0.051 | 0.916 | not separated |
| 9 | A | `decjepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.306 / 0.337 | -0.030 [-0.121, +0.057] | 23 / 25 | 0.424 | 1.000 | not separated |
| 10 | A | `decjepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.133 / 0.177 | -0.044 [-0.063, -0.026] | 235 / 234 | 0.006 | 0.173 | not separated |
| 11 | A | `strokejepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.254 / 0.351 | -0.097 [-0.143, -0.053] | 80 / 100 | 0.010 | 0.238 | not separated |
| 12 | A | `strokejepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.371 / 0.363 | +0.008 [-0.113, +0.119] | 11 / 9 | 0.648 | 1.000 | not separated |
| 13 | A | `strokejepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.290 / 0.378 | -0.088 [-0.127, -0.050] | 173 / 176 | 0.017 | 0.391 | not separated |
| 14 | A | `strokejepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.271 / 0.337 | -0.065 [-0.150, +0.009] | 26 / 22 | 0.658 | 1.000 | not separated |
| 15 | A | `strokejepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.286 / 0.177 | +0.109 [+0.081, +0.137] | 321 / 150 | <0.001 | <0.001 | ahead |
| 16 | A | `tdcare` | the default version `lejepa`, trained | M-Eva | 180 | 0.385 / 0.351 | +0.034 [+0.024, +0.046] | 141 / 39 | <0.001 | <0.001 | ahead |
| 17 | A | `tdcare` | the default version `lejepa`, trained | M-Tuning | 20 | 0.431 / 0.363 | +0.068 [+0.032, +0.107] | 18 / 2 | <0.001 | 0.005 | ahead |
| 18 | A | `tdcare` | the default version `lejepa`, trained | U-Eva | 350 | 0.373 / 0.378 | -0.005 [-0.024, +0.013] | 193 / 151 | 0.062 | 1.000 | not separated |
| 19 | A | `tdcare` | the default version `lejepa`, trained | U-Tuning | 48 | 0.382 / 0.337 | +0.045 [+0.009, +0.086] | 31 / 16 | 0.018 | 0.391 | not separated |
| 20 | A | `tdcare` | the default version `lejepa`, trained | U-Rest | 472 | 0.190 / 0.177 | +0.013 [-0.002, +0.028] | 252 / 215 | 0.092 | 1.000 | not separated |
| 21 | B | `glimpse` | its zero-epoch control | M-Eva | 180 | 0.345 / 0.163 | +0.182 [+0.146, +0.221] | 155 / 25 | <0.001 | <0.001 | training helps |
| 22 | B | `glimpse` | its zero-epoch control | M-Tuning | 20 | 0.391 / 0.230 | +0.162 [+0.073, +0.262] | 17 / 3 | 0.001 | 0.036 | training helps |
| 23 | B | `glimpse` | its zero-epoch control | U-Eva | 350 | 0.361 / 0.081 | +0.280 [+0.246, +0.314] | 305 / 45 | <0.001 | <0.001 | training helps |
| 24 | B | `glimpse` | its zero-epoch control | U-Tuning | 48 | 0.373 / 0.084 | +0.289 [+0.187, +0.394] | 42 / 6 | <0.001 | <0.001 | training helps |
| 25 | B | `glimpse` | its zero-epoch control | U-Rest | 472 | 0.223 / 0.039 | +0.184 [+0.159, +0.211] | 370 / 102 | <0.001 | <0.001 | training helps |
| 26 | B | `decjepa` | its zero-epoch control | M-Eva | 180 | 0.257 / 0.123 | +0.134 [+0.104, +0.166] | 138 / 42 | <0.001 | <0.001 | training helps |
| 27 | B | `decjepa` | its zero-epoch control | M-Tuning | 20 | 0.356 / 0.155 | +0.201 [+0.100, +0.317] | 15 / 5 | 0.001 | 0.042 | training helps |
| 28 | B | `decjepa` | its zero-epoch control | U-Eva | 350 | 0.305 / 0.226 | +0.079 [+0.053, +0.103] | 254 / 96 | <0.001 | <0.001 | training helps |
| 29 | B | `decjepa` | its zero-epoch control | U-Tuning | 48 | 0.306 / 0.172 | +0.134 [+0.067, +0.209] | 37 / 11 | <0.001 | <0.001 | training helps |
| 30 | B | `decjepa` | its zero-epoch control | U-Rest | 472 | 0.133 / 0.053 | +0.080 [+0.065, +0.095] | 345 / 127 | <0.001 | <0.001 | training helps |
| 31 | B | `strokejepa` | its zero-epoch control | M-Eva | 180 | 0.254 / 0.162 | +0.092 [+0.057, +0.126] | 126 / 54 | <0.001 | <0.001 | training helps |
| 32 | B | `strokejepa` | its zero-epoch control | M-Tuning | 20 | 0.371 / 0.214 | +0.157 [+0.058, +0.266] | 15 / 5 | 0.007 | 0.190 | not separated |
| 33 | B | `strokejepa` | its zero-epoch control | U-Eva | 350 | 0.290 / 0.201 | +0.089 [+0.062, +0.117] | 241 / 109 | <0.001 | <0.001 | training helps |
| 34 | B | `strokejepa` | its zero-epoch control | U-Tuning | 48 | 0.271 / 0.143 | +0.128 [+0.065, +0.197] | 41 / 7 | <0.001 | <0.001 | training helps |
| 35 | B | `strokejepa` | its zero-epoch control | U-Rest | 472 | 0.286 / 0.082 | +0.204 [+0.180, +0.230] | 413 / 59 | <0.001 | <0.001 | training helps |
| 36 | B | `tdcare` | its zero-epoch control | M-Eva | 180 | 0.385 / 0.369 | +0.017 [+0.006, +0.027] | 125 / 54 | <0.001 | <0.001 | training helps |
| 37 | B | `tdcare` | its zero-epoch control | M-Tuning | 20 | 0.431 / 0.391 | +0.040 [+0.003, +0.082] | 16 / 4 | 0.014 | 0.327 | not separated |
| 38 | B | `tdcare` | its zero-epoch control | U-Eva | 350 | 0.373 / 0.309 | +0.064 [+0.045, +0.083] | 230 / 113 | <0.001 | <0.001 | training helps |
| 39 | B | `tdcare` | its zero-epoch control | U-Tuning | 48 | 0.382 / 0.304 | +0.078 [+0.032, +0.132] | 26 / 22 | 0.018 | 0.391 | not separated |
| 40 | B | `tdcare` | its zero-epoch control | U-Rest | 472 | 0.190 / 0.143 | +0.047 [+0.030, +0.063] | 285 / 179 | <0.001 | <0.001 | training helps |
| 41 | C | `glimpse` | `ijepa`, trained | M-Eva | 180 | 0.345 / 0.288 | +0.057 [+0.035, +0.081] | 126 / 54 | <0.001 | <0.001 | ahead |
| 42 | C | `glimpse` | `ijepa`, trained | M-Tuning | 20 | 0.391 / 0.359 | +0.032 [-0.009, +0.073] | 13 / 7 | 0.165 | 1.000 | not separated |
| 43 | C | `glimpse` | `ijepa`, trained | U-Eva | 350 | 0.361 / 0.315 | +0.046 [+0.021, +0.073] | 192 / 158 | 0.002 | 0.050 | ahead |
| 44 | C | `glimpse` | `ijepa`, trained | U-Tuning | 48 | 0.373 / 0.305 | +0.067 [+0.003, +0.139] | 29 / 19 | 0.068 | 1.000 | not separated |
| 45 | C | `glimpse` | `ijepa`, trained | U-Rest | 472 | 0.223 / 0.144 | +0.079 [+0.056, +0.103] | 268 / 202 | <0.001 | <0.001 | ahead |
| 46 | C | `decjepa` | `ijepa`, trained | M-Eva | 180 | 0.257 / 0.288 | -0.031 [-0.045, -0.018] | 47 / 133 | <0.001 | <0.001 | behind |
| 47 | C | `decjepa` | `ijepa`, trained | M-Tuning | 20 | 0.356 / 0.359 | -0.003 [-0.030, +0.024] | 9 / 11 | 0.729 | 1.000 | not separated |
| 48 | C | `decjepa` | `ijepa`, trained | U-Eva | 350 | 0.305 / 0.315 | -0.010 [-0.022, +0.001] | 154 / 194 | 0.042 | 0.801 | not separated |
| 49 | C | `decjepa` | `ijepa`, trained | U-Tuning | 48 | 0.306 / 0.305 | +0.001 [-0.016, +0.018] | 21 / 27 | 0.749 | 1.000 | not separated |
| 50 | C | `decjepa` | `ijepa`, trained | U-Rest | 472 | 0.133 / 0.144 | -0.012 [-0.018, -0.006] | 182 / 288 | <0.001 | <0.001 | behind |
| 51 | C | `strokejepa` | `lewm`, trained | M-Eva | 180 | 0.254 / 0.386 | -0.133 [-0.177, -0.089] | 59 / 121 | <0.001 | <0.001 | behind |
| 52 | C | `strokejepa` | `lewm`, trained | M-Tuning | 20 | 0.371 / 0.441 | -0.070 [-0.185, +0.037] | 6 / 14 | 0.261 | 1.000 | not separated |
| 53 | C | `strokejepa` | `lewm`, trained | U-Eva | 350 | 0.290 / 0.394 | -0.104 [-0.138, -0.071] | 127 / 222 | <0.001 | <0.001 | behind |
| 54 | C | `strokejepa` | `lewm`, trained | U-Tuning | 48 | 0.271 / 0.398 | -0.127 [-0.199, -0.067] | 13 / 35 | <0.001 | <0.001 | behind |
| 55 | C | `strokejepa` | `lewm`, trained | U-Rest | 472 | 0.286 / 0.213 | +0.074 [+0.048, +0.100] | 274 / 194 | <0.001 | <0.001 | ahead |
| 56 | C | `tdcare` | `lewm`, trained | M-Eva | 180 | 0.385 / 0.386 | -0.001 [-0.006, +0.003] | 102 / 75 | 0.539 | 1.000 | not separated |
| 57 | C | `tdcare` | `lewm`, trained | M-Tuning | 20 | 0.431 / 0.441 | -0.010 [-0.028, +0.005] | 9 / 11 | 0.430 | 1.000 | not separated |
| 58 | C | `tdcare` | `lewm`, trained | U-Eva | 350 | 0.373 / 0.394 | -0.022 [-0.030, -0.014] | 131 / 203 | <0.001 | <0.001 | behind |
| 59 | C | `tdcare` | `lewm`, trained | U-Tuning | 48 | 0.382 / 0.398 | -0.017 [-0.036, +0.003] | 19 / 27 | 0.033 | 0.654 | not separated |
| 60 | C | `tdcare` | `lewm`, trained | U-Rest | 472 | 0.190 / 0.213 | -0.023 [-0.032, -0.015] | 171 / 264 | <0.001 | <0.001 | behind |

#### The 16 tests on the two pooled sets (trained, `pred`, VUS-PR; Holm over the 16; first CI: bootstrap over series, second: over source datasets and the series within each)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 16) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `glimpse` | the default version `lejepa`, trained | M (200) | 200 | 0.350 / 0.352 | -0.002 [-0.028, +0.024] | 93 / 107 | 0.690 | 0.690 | not separated | [-0.060, +0.057] | no |
| 2 | A | `glimpse` | the default version `lejepa`, trained | U (870) | 870 | 0.287 / 0.267 | +0.020 [+0.005, +0.035] | 474 / 387 | 0.002 | 0.006 | ahead | [-0.063, +0.067] | no |
| 3 | A | `decjepa` | the default version `lejepa`, trained | M (200) | 200 | 0.267 / 0.352 | -0.085 [-0.116, -0.056] | 70 / 130 | <0.001 | <0.001 | behind | [-0.181, +0.014] | no |
| 4 | A | `decjepa` | the default version `lejepa`, trained | U (870) | 870 | 0.212 / 0.267 | -0.055 [-0.073, -0.038] | 439 / 428 | <0.001 | 0.004 | behind | [-0.134, +0.006] | no |
| 5 | A | `strokejepa` | the default version `lejepa`, trained | M (200) | 200 | 0.265 / 0.352 | -0.087 [-0.131, -0.045] | 91 / 109 | 0.022 | 0.044 | behind | [-0.249, +0.055] | no |
| 6 | A | `strokejepa` | the default version `lejepa`, trained | U (870) | 870 | 0.287 / 0.267 | +0.020 [-0.003, +0.043] | 520 / 348 | <0.001 | <0.001 | ahead | [-0.166, +0.097] | no |
| 7 | A | `tdcare` | the default version `lejepa`, trained | M (200) | 200 | 0.390 / 0.352 | +0.038 [+0.027, +0.048] | 159 / 41 | <0.001 | <0.001 | ahead | [+0.012, +0.064] | yes |
| 8 | A | `tdcare` | the default version `lejepa`, trained | U (870) | 870 | 0.274 / 0.267 | +0.007 [-0.004, +0.019] | 476 / 382 | 0.002 | 0.006 | ahead | [-0.032, +0.038] | no |
| 9 | B | `glimpse` | its zero-epoch control | M (200) | 200 | 0.350 / 0.170 | +0.180 [+0.147, +0.215] | 172 / 28 | <0.001 | <0.001 | training helps | [+0.083, +0.298] | yes |
| 10 | B | `glimpse` | its zero-epoch control | U (870) | 870 | 0.287 / 0.059 | +0.228 [+0.207, +0.250] | 717 / 153 | <0.001 | <0.001 | training helps | [+0.125, +0.381] | yes |
| 11 | B | `decjepa` | its zero-epoch control | M (200) | 200 | 0.267 / 0.126 | +0.141 [+0.112, +0.171] | 153 / 47 | <0.001 | <0.001 | training helps | [+0.051, +0.246] | yes |
| 12 | B | `decjepa` | its zero-epoch control | U (870) | 870 | 0.212 / 0.129 | +0.082 [+0.069, +0.096] | 636 / 234 | <0.001 | <0.001 | training helps | [+0.038, +0.146] | yes |
| 13 | B | `strokejepa` | its zero-epoch control | M (200) | 200 | 0.265 / 0.167 | +0.098 [+0.065, +0.131] | 141 / 59 | <0.001 | <0.001 | training helps | [+0.036, +0.151] | yes |
| 14 | B | `strokejepa` | its zero-epoch control | U (870) | 870 | 0.287 / 0.133 | +0.154 [+0.135, +0.173] | 695 / 175 | <0.001 | <0.001 | training helps | [+0.051, +0.239] | yes |
| 15 | B | `tdcare` | its zero-epoch control | M (200) | 200 | 0.390 / 0.371 | +0.019 [+0.009, +0.030] | 141 / 58 | <0.001 | <0.001 | training helps | [-0.002, +0.049] | no |
| 16 | B | `tdcare` | its zero-epoch control | U (870) | 870 | 0.274 / 0.219 | +0.055 [+0.043, +0.067] | 541 / 314 | <0.001 | <0.001 | training helps | [+0.001, +0.148] | yes |

#### Not tested: place of each version among the 41 trained versions, score `pred` (mean VUS-PR, place)

| version | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|
| `glimpse` | 0.345, 22 of 41 | 0.391, 13 of 41 | 0.361, 21 of 41 | 0.373, 11 of 41 | 0.223, 10 of 41 | 0.350, 20 of 41 | 0.287, 15 of 41 |
| `decjepa` | 0.257, 37 of 41 | 0.356, 29 of 41 | 0.305, 36 of 41 | 0.306, 30 of 41 | 0.133, 37 of 41 | 0.267, 37 of 41 | 0.212, 37 of 41 |
| `strokejepa` | 0.254, 39 of 41 | 0.371, 21 of 41 | 0.290, 39 of 41 | 0.271, 39 of 41 | 0.286, 6 of 41 | 0.265, 38 of 41 | 0.287, 16 of 41 |
| `tdcare` | 0.385, 7 of 41 | 0.431, 8 of 41 | 0.373, 17 of 41 | 0.382, 9 of 41 | 0.190, 18 of 41 | 0.390, 7 of 41 | 0.274, 18 of 41 |
| first of the 41 | straight 0.427 | hepa 0.481 | hepa 0.418 | vicreg 0.410 | lenepa 0.342 | straight 0.429 | lenepa 0.348 |
| the default version `lejepa` | 0.351, 18 of 41 | 0.363, 25 of 41 | 0.378, 15 of 41 | 0.337, 20 of 41 | 0.177, 22 of 41 | 0.352, 18 of 41 | 0.267, 21 of 41 |
| `ijepa` | 0.288, 31 of 41 | 0.359, 27 of 41 | 0.315, 33 of 41 | 0.305, 33 of 41 | 0.144, 31 of 41 | 0.295, 31 of 41 | 0.222, 33 of 41 |
| `lewm` | 0.386, 6 of 41 | 0.441, 5 of 41 | 0.394, 7 of 41 | 0.398, 5 of 41 | 0.213, 13 of 41 | 0.392, 5 of 41 | 0.296, 10 of 41 |

#### Not tested: time to fit and to score the trained runs on all five lists (shared GPUs, so rough figures)

| version | series | fitting, hours | seconds per series | scoring, hours | largest GPU memory, GB | relative to lejepa |
|---|---|---|---|---|---|---|
| `lejepa` | 1070 | 1.87 | 6.3 | 0.74 | 0.58 | 1.00 |
| `ijepa` | 1070 | 1.41 | 4.7 | 0.70 | 0.58 | 0.75 |
| `lewm` | 1070 | 1.03 | 3.5 | 0.33 | 0.45 | 0.55 |
| `glimpse` | 1070 | 1.55 | 5.2 | 0.73 | 5.31 | 0.83 |
| `decjepa` | 1070 | 1.99 | 6.7 | 0.66 | 0.54 | 1.06 |
| `strokejepa` | 1070 | 1.89 | 6.4 | 0.36 | 0.45 | 1.01 |
| `tdcare` | 1070 | 1.71 | 5.7 | 0.31 | 0.45 | 0.91 |

#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all 200 multivariate series (the lists pooled)

| dataset | series | lejepa | ijepa | lewm | glimpse | decjepa | strokejepa | tdcare | highest |
|---|---|---|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.284 | 0.270 | 0.290 | 0.250 | 0.267 | 0.256 | glimpse |
| Exathlon | 27 | 0.898 | 0.675 | 0.901 | 0.854 | 0.564 | 0.377 | 0.902 | tdcare |
| SMAP | 27 | 0.286 | 0.169 | 0.376 | 0.278 | 0.125 | 0.189 | 0.376 | tdcare |
| GHL | 25 | 0.015 | 0.021 | 0.014 | 0.014 | 0.013 | 0.216 | 0.028 | strokejepa |
| SMD | 22 | 0.434 | 0.259 | 0.436 | 0.326 | 0.253 | 0.211 | 0.443 | tdcare |
| MSL | 16 | 0.399 | 0.230 | 0.438 | 0.240 | 0.213 | 0.223 | 0.438 | tdcare |
| MITDB | 13 | 0.074 | 0.121 | 0.121 | 0.150 | 0.104 | 0.116 | 0.105 | glimpse |
| TAO | 13 | 0.841 | 0.815 | 0.870 | 0.841 | 0.822 | 0.754 | 0.871 | tdcare |
| OPPORTUNITY | 8 | 0.128 | 0.132 | 0.134 | 0.129 | 0.098 | 0.123 | 0.132 | lewm |
| CATSv2 | 6 | 0.161 | 0.102 | 0.171 | 0.280 | 0.174 | 0.088 | 0.142 | glimpse |
| LTDB | 5 | 0.295 | 0.365 | 0.409 | 0.399 | 0.346 | 0.383 | 0.385 | lewm |
| SWaT | 2 | 0.357 | 0.462 | 0.338 | 0.382 | 0.493 | 0.299 | 0.352 | decjepa |
| CreditCard | 1 | 0.123 | 0.092 | 0.092 | 0.057 | 0.178 | 0.023 | 0.093 | decjepa |
| PSM | 1 | 0.197 | 0.321 | 0.207 | 0.194 | 0.171 | 0.146 | 0.298 | ijepa |
| Genesis | 1 | 0.030 | 0.023 | 0.211 | 0.067 | 0.045 | 0.045 | 0.032 | lewm |
| GECCO | 1 | 0.039 | 0.244 | 0.035 | 0.184 | 0.508 | 0.192 | 0.046 | decjepa |
| Daphnet | 1 | 0.438 | 0.271 | 0.334 | 0.219 | 0.186 | 0.129 | 0.360 | lejepa |
| all | 200 | 0.352 | 0.295 | 0.392 | 0.350 | 0.267 | 0.265 | 0.390 | lewm |

#### Not in the plan: mean VUS-PR of trained `pred` per source dataset, all 870 univariate series (the lists pooled)

| dataset | series | lejepa | ijepa | lewm | glimpse | decjepa | strokejepa | tdcare | highest |
|---|---|---|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.125 | 0.208 | 0.268 | 0.120 | 0.367 | 0.206 | strokejepa |
| UCR | 228 | 0.036 | 0.092 | 0.089 | 0.052 | 0.077 | 0.071 | 0.069 | ijepa |
| WSD | 111 | 0.265 | 0.232 | 0.383 | 0.371 | 0.217 | 0.377 | 0.298 | lewm |
| SMD | 38 | 0.506 | 0.401 | 0.689 | 0.643 | 0.430 | 0.435 | 0.625 | lewm |
| Exathlon | 32 | 0.923 | 0.762 | 0.787 | 0.683 | 0.674 | 0.424 | 0.802 | lejepa |
| OPPORTUNITY | 29 | 0.804 | 0.302 | 0.568 | 0.285 | 0.328 | 0.106 | 0.568 | lejepa |
| NAB | 28 | 0.276 | 0.256 | 0.289 | 0.264 | 0.243 | 0.216 | 0.286 | lewm |
| Stock | 20 | 0.719 | 0.699 | 0.694 | 0.699 | 0.702 | 0.673 | 0.696 | lejepa |
| SVDB | 20 | 0.128 | 0.321 | 0.299 | 0.305 | 0.269 | 0.277 | 0.274 | ijepa |
| SMAP | 19 | 0.448 | 0.449 | 0.488 | 0.549 | 0.440 | 0.380 | 0.462 | glimpse |
| IOPS | 17 | 0.375 | 0.197 | 0.328 | 0.303 | 0.179 | 0.196 | 0.346 | lejepa |
| TODS | 15 | 0.487 | 0.608 | 0.488 | 0.581 | 0.607 | 0.604 | 0.486 | ijepa |
| NEK | 9 | 0.947 | 0.611 | 0.932 | 0.864 | 0.695 | 0.706 | 0.934 | lejepa |
| MSL | 9 | 0.388 | 0.263 | 0.410 | 0.455 | 0.252 | 0.235 | 0.409 | glimpse |
| MGAB | 9 | 0.008 | 0.016 | 0.182 | 0.020 | 0.011 | 0.073 | 0.035 | lewm |
| LTDB | 9 | 0.316 | 0.393 | 0.413 | 0.396 | 0.371 | 0.396 | 0.397 | lewm |
| MITDB | 8 | 0.101 | 0.145 | 0.168 | 0.146 | 0.130 | 0.109 | 0.148 | lewm |
| SED | 3 | 0.048 | 0.077 | 0.067 | 0.061 | 0.079 | 0.416 | 0.064 | strokejepa |
| TAO | 3 | 0.911 | 0.919 | 0.889 | 0.906 | 0.921 | 0.913 | 0.889 | decjepa |
| CATSv2 | 1 | 0.259 | 0.322 | 0.339 | 0.341 | 0.285 | 0.275 | 0.327 | glimpse |
| SWaT | 1 | 0.428 | 0.390 | 0.413 | 0.394 | 0.416 | 0.230 | 0.353 | lejepa |
| Daphnet | 1 | 0.462 | 0.377 | 0.424 | 0.410 | 0.375 | 0.395 | 0.399 | lejepa |
| Power | 1 | 0.074 | 0.077 | 0.077 | 0.086 | 0.078 | 0.075 | 0.101 | tdcare |
| all | 870 | 0.267 | 0.222 | 0.296 | 0.287 | 0.212 | 0.287 | 0.274 | lewm |

#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch control

| version | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| ijepa | 0.885 / 0.519 | 0.904 / 0.891 | 0.901 / 0.879 | 0.431 / 0.422 | 0.530 / 0.749 | 0.472 / 0.710 | 0.614 / 0.521 | 0.589 / 0.552 | 0.609 / 0.536 |
| lewm | 0.933 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.726 / 0.810 | 0.879 / 0.873 | 0.846 / 0.868 | 0.622 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| glimpse | 0.895 / 0.493 | 0.933 / 0.937 | 0.925 / 0.837 | 0.669 / 0.622 | 0.909 / 0.881 | 0.909 / 0.881 | 0.582 / 0.517 | 0.722 / 0.700 | 0.679 / 0.669 |
| decjepa | 0.869 / 0.507 | 0.895 / 0.891 | 0.889 / 0.876 | 0.610 / 0.398 | 0.698 / 0.749 | 0.671 / 0.703 | 0.606 / 0.552 | 0.584 / 0.552 | 0.604 / 0.538 |
| strokejepa | 0.920 / 0.486 | 0.936 / 0.937 | 0.938 / 0.910 | 0.542 / 0.574 | 0.682 / 0.632 | 0.660 / 0.655 | 0.622 / 0.513 | 0.585 / 0.588 | 0.615 / 0.605 |
| tdcare | 0.927 / 0.799 | 0.940 / 0.943 | 0.946 / 0.888 | 0.659 / 0.810 | 0.769 / 0.873 | 0.735 / 0.868 | 0.620 / 0.661 | 0.642 / 0.642 | 0.649 / 0.662 |

#### Small benchmarks: the readings of the 36 tests of the addendum (trained, `block[pred]`, ROC-AUC; Holm over the 36)

| version | against | synthetic | SKAB | NAB | in all |
|---|---|---|---|---|---|
| `glimpse` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `decjepa` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `strokejepa` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `tdcare` | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `glimpse` | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `decjepa` | its zero-epoch control | training helps | training helps | not separated | 2 training helps, 1 not separated |
| `strokejepa` | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `tdcare` | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `glimpse` | `ijepa`, trained | not separated | ahead | not separated | 2 not separated, 1 ahead |
| `decjepa` | `ijepa`, trained | behind | ahead | not separated | 1 behind, 1 ahead, 1 not separated |
| `strokejepa` | `lewm`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `tdcare` | `lewm`, trained | not separated | behind | not separated | 2 not separated, 1 behind |

#### Small benchmarks: the 36 tests in full

| test |  | A | B | where | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm, 36) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `glimpse` | the default version `lejepa`, trained | synthetic | 15 | 0.895 / 0.941 | -0.046 [-0.077, -0.017] | 5 / 10 | 0.018 | 0.397 | not separated |
| 2 | A | `glimpse` | the default version `lejepa`, trained | SKAB | 16 | 0.669 / 0.825 | -0.156 [-0.184, -0.128] | 0 / 16 | <0.001 | 0.001 | behind |
| 3 | A | `glimpse` | the default version `lejepa`, trained | NAB | 7 | 0.582 / 0.628 | -0.046 [-0.140, +0.028] | 3 / 4 | 0.469 | 1.000 | not separated |
| 4 | A | `decjepa` | the default version `lejepa`, trained | synthetic | 15 | 0.869 / 0.941 | -0.072 [-0.129, -0.022] | 3 / 12 | 0.030 | 0.603 | not separated |
| 5 | A | `decjepa` | the default version `lejepa`, trained | SKAB | 16 | 0.610 / 0.825 | -0.215 [-0.274, -0.157] | 0 / 16 | <0.001 | 0.001 | behind |
| 6 | A | `decjepa` | the default version `lejepa`, trained | NAB | 7 | 0.606 / 0.628 | -0.022 [-0.091, +0.051] | 3 / 4 | 0.578 | 1.000 | not separated |
| 7 | A | `strokejepa` | the default version `lejepa`, trained | synthetic | 15 | 0.920 / 0.941 | -0.022 [-0.051, +0.007] | 3 / 12 | 0.107 | 1.000 | not separated |
| 8 | A | `strokejepa` | the default version `lejepa`, trained | SKAB | 16 | 0.542 / 0.825 | -0.283 [-0.343, -0.223] | 0 / 16 | <0.001 | 0.001 | behind |
| 9 | A | `strokejepa` | the default version `lejepa`, trained | NAB | 7 | 0.622 / 0.628 | -0.006 [-0.091, +0.084] | 4 / 3 | 1.000 | 1.000 | not separated |
| 10 | A | `tdcare` | the default version `lejepa`, trained | synthetic | 15 | 0.927 / 0.941 | -0.014 [-0.027, -0.003] | 5 / 10 | 0.095 | 1.000 | not separated |
| 11 | A | `tdcare` | the default version `lejepa`, trained | SKAB | 16 | 0.659 / 0.825 | -0.166 [-0.243, -0.091] | 3 / 13 | 0.001 | 0.023 | behind |
| 12 | A | `tdcare` | the default version `lejepa`, trained | NAB | 7 | 0.620 / 0.628 | -0.008 [-0.055, +0.040] | 3 / 4 | 0.812 | 1.000 | not separated |
| 13 | B | `glimpse` | its zero-epoch control | synthetic | 15 | 0.895 / 0.493 | +0.402 [+0.316, +0.492] | 15 / 0 | <0.001 | 0.002 | training helps |
| 14 | B | `glimpse` | its zero-epoch control | SKAB | 16 | 0.669 / 0.622 | +0.047 [+0.003, +0.094] | 10 / 6 | 0.117 | 1.000 | not separated |
| 15 | B | `glimpse` | its zero-epoch control | NAB | 7 | 0.582 / 0.517 | +0.066 [-0.020, +0.160] | 5 / 2 | 0.219 | 1.000 | not separated |
| 16 | B | `decjepa` | its zero-epoch control | synthetic | 15 | 0.869 / 0.507 | +0.363 [+0.295, +0.428] | 15 / 0 | <0.001 | 0.002 | training helps |
| 17 | B | `decjepa` | its zero-epoch control | SKAB | 16 | 0.610 / 0.398 | +0.212 [+0.133, +0.298] | 14 / 2 | <0.001 | 0.004 | training helps |
| 18 | B | `decjepa` | its zero-epoch control | NAB | 7 | 0.606 / 0.552 | +0.054 [-0.055, +0.150] | 6 / 1 | 0.219 | 1.000 | not separated |
| 19 | B | `strokejepa` | its zero-epoch control | synthetic | 15 | 0.920 / 0.486 | +0.434 [+0.353, +0.517] | 15 / 0 | <0.001 | 0.002 | training helps |
| 20 | B | `strokejepa` | its zero-epoch control | SKAB | 16 | 0.542 / 0.574 | -0.033 [-0.080, +0.005] | 5 / 11 | 0.144 | 1.000 | not separated |
| 21 | B | `strokejepa` | its zero-epoch control | NAB | 7 | 0.622 / 0.513 | +0.109 [-0.019, +0.232] | 5 / 2 | 0.297 | 1.000 | not separated |
| 22 | B | `tdcare` | its zero-epoch control | synthetic | 15 | 0.927 / 0.799 | +0.128 [+0.080, +0.180] | 15 / 0 | <0.001 | 0.002 | training helps |
| 23 | B | `tdcare` | its zero-epoch control | SKAB | 16 | 0.659 / 0.810 | -0.151 [-0.251, -0.053] | 4 / 12 | 0.025 | 0.524 | not separated |
| 24 | B | `tdcare` | its zero-epoch control | NAB | 7 | 0.620 / 0.661 | -0.040 [-0.111, +0.034] | 3 / 4 | 0.469 | 1.000 | not separated |
| 25 | C | `glimpse` | `ijepa`, trained | synthetic | 15 | 0.895 / 0.885 | +0.010 [-0.042, +0.059] | 10 / 5 | 0.599 | 1.000 | not separated |
| 26 | C | `glimpse` | `ijepa`, trained | SKAB | 16 | 0.669 / 0.431 | +0.238 [+0.152, +0.317] | 15 / 1 | <0.001 | 0.006 | ahead |
| 27 | C | `glimpse` | `ijepa`, trained | NAB | 7 | 0.582 / 0.614 | -0.032 [-0.137, +0.067] | 5 / 2 | 0.938 | 1.000 | not separated |
| 28 | C | `decjepa` | `ijepa`, trained | synthetic | 15 | 0.869 / 0.885 | -0.016 [-0.024, -0.008] | 3 / 12 | <0.001 | 0.021 | behind |
| 29 | C | `decjepa` | `ijepa`, trained | SKAB | 16 | 0.610 / 0.431 | +0.179 [+0.125, +0.221] | 15 / 1 | <0.001 | 0.003 | ahead |
| 30 | C | `decjepa` | `ijepa`, trained | NAB | 7 | 0.606 / 0.614 | -0.008 [-0.020, +0.003] | 2 / 5 | 0.219 | 1.000 | not separated |
| 31 | C | `strokejepa` | `lewm`, trained | synthetic | 15 | 0.920 / 0.933 | -0.014 [-0.032, +0.005] | 5 / 10 | 0.169 | 1.000 | not separated |
| 32 | C | `strokejepa` | `lewm`, trained | SKAB | 16 | 0.542 / 0.726 | -0.185 [-0.273, -0.099] | 2 / 14 | <0.001 | 0.019 | behind |
| 33 | C | `strokejepa` | `lewm`, trained | NAB | 7 | 0.622 / 0.622 | -0.000 [-0.082, +0.059] | 5 / 2 | 0.578 | 1.000 | not separated |
| 34 | C | `tdcare` | `lewm`, trained | synthetic | 15 | 0.927 / 0.933 | -0.006 [-0.016, +0.001] | 7 / 8 | 0.639 | 1.000 | not separated |
| 35 | C | `tdcare` | `lewm`, trained | SKAB | 16 | 0.659 / 0.726 | -0.067 [-0.102, -0.036] | 1 / 15 | <0.001 | 0.006 | behind |
| 36 | C | `tdcare` | `lewm`, trained | NAB | 7 | 0.620 / 0.622 | -0.002 [-0.027, +0.027] | 2 / 5 | 0.938 | 1.000 | not separated |

<!-- FOUR:END -->

---

### 7.22 The four versions of Section 7.21 with two more seeds on all of TSB-AD

<!-- FOURSEEDS:BEGIN -->

*Added 2026-12-16.* Section 7.20 gave the 37 versions before them two more seeds. This section does the same for `glimpse`, `decjepa`, `strokejepa` and `tdcare`, so that all 41 have three.

**Setup.** The plan is the addendum of 2026-12-15 of `results/tsb_seeds_plan.md`, committed with the script that computes the tests (commit d5b873c) before any of these runs. The seeds 0 and 1, the five lists, trained and with zero epochs: 70 runs (`tdcare` starts from the network of `lewm`, so its untrained control is the stored one). Measure, value of a series, sets, test and interval are those of Section 7.20. (A2) Each of the four against the default version `lejepa`: 8 tests, Holm over the 8. (B2) Each against its own zero-epoch control with the same seeds: 8 tests, Holm over the 8. All 70 runs have every series and none failed. Fitting and scoring took 27.2 hours in all, 1 hour 44 minutes on two H100s shared with other jobs, 14 runs at a time.

**Findings.**

1. **Five of the eight readings against the default version are repeated, and none is reversed.** `tdcare` is ahead on both sets (+0.038 and +0.025), `strokejepa` on the univariate set (+0.019) and `decjepa` is behind on the multivariate set (-0.075); `glimpse` is not separated on the multivariate set, as with seed 42. Only the lead of `tdcare` on the multivariate set is robust to sources.
2. **Three leads or deficits of seed 42 are no longer separated.** `glimpse` is not ahead on the univariate set (+0.009 after +0.020), `decjepa` is not behind there (-0.043 after -0.055; better on 481 series and worse on 388, so the mean and the count point in different directions), and `strokejepa` is not behind on the multivariate set (-0.069 after -0.087; better on 95 series and worse on 105). Of the seven leads and deficits that seed 42 gave these four, four are repeated; of the 48 it gave the 36 versions of Section 7.20, 45 were.
3. **Training helps in all eight tests (B2)**, as with seed 42, and all eight gains are robust to sources.
4. **`tdcare` is still `lewm`** (no test). With the new seeds its mean differs from that of `lewm` by less than 0.001 on the multivariate set (better on 102 series, worse on 97) and is 0.016 lower on the univariate one.
5. **The seed matters most for `strokejepa`** (no test). Its means are 0.265, 0.296 and 0.271 on the multivariate set and 0.287, 0.301 and 0.270 on the univariate one. What Section 7.21 said of its source datasets holds with each seed: GHL 0.216, 0.278 and 0.216 (default 0.015), Exathlon 0.377, 0.516 and 0.443 (default 0.898), YAHOO 0.367, 0.406 and 0.349 (default 0.215 to 0.220), and on the univariate series that are not YAHOO it is below the default with each seed.
6. **The `embed` score of `glimpse` holds its place on the multivariate set** (no test): 0.398, 0.400 and 0.399, second of the 41 over the three seeds (`cfjepa` 0.447), and 0.390 to 0.395 untrained. On the univariate set it is sixth (0.472; `tsjepa` 0.487, and four versions within 0.004 of `glimpse`).
7. **Places among the 41 by the mean of the three seeds** (no test): `tdcare` 6th, `glimpse` 19th, `strokejepa` 36th and `decjepa` 38th on the multivariate set, the default 18th; `strokejepa` 15th, `tdcare` 16th, `glimpse` 17th and `decjepa` 36th on the univariate set, the default 22nd.

**What this means.** Nothing changes for the default. `tdcare` keeps the lead that `lewm` has, and `strokejepa` the univariate lead that rests on YAHOO and WSD; the univariate lead of `glimpse` was one seed. The limits are those of Section 7.20: the series are the same, and the new tests use the mean of two seeds. With one Holm correction over the tests of both plans together no reading changes.

#### (A2) The four, trained, against the default version, trained: 8 tests

| version | set | mean A / B | difference [95 % over sources] | better / worse | p (Holm, 8) | reading | robust to sources | seed 42: difference, reading |
|---|---|---|---|---|---|---|---|---|
| `glimpse` | M | 0.353 / 0.352 | +0.001 [-0.054, +0.056] | 84 / 116 | 0.607 | not separated | no | -0.002, not separated |
| `decjepa` | M | 0.278 / 0.352 | -0.075 [-0.176, +0.023] | 77 / 123 | <0.001 | behind | no | -0.085, behind |
| `strokejepa` | M | 0.283 / 0.352 | -0.069 [-0.206, +0.064] | 95 / 105 | 0.130 | not separated | no | -0.087, behind |
| `tdcare` | M | 0.390 / 0.352 | +0.038 [+0.012, +0.062] | 160 / 40 | <0.001 | ahead | yes | +0.038, ahead |
| `glimpse` | U | 0.275 / 0.266 | +0.009 [-0.077, +0.051] | 451 / 413 | 0.507 | not separated | no | +0.020, ahead |
| `decjepa` | U | 0.223 / 0.266 | -0.043 [-0.122, +0.018] | 481 / 388 | 0.607 | not separated | no | -0.055, behind |
| `strokejepa` | U | 0.286 / 0.266 | +0.019 [-0.159, +0.099] | 517 / 350 | <0.001 | ahead | no | +0.020, ahead |
| `tdcare` | U | 0.291 / 0.266 | +0.025 [-0.003, +0.058] | 527 / 337 | <0.001 | ahead | no | +0.007, ahead |

#### (B2) The four, trained, against the zero-epoch control: 8 tests

| version | set | mean A / B | difference [95 % over sources] | better / worse | p (Holm, 8) | reading | robust to sources | seed 42: difference, reading |
|---|---|---|---|---|---|---|---|---|
| `glimpse` | M | 0.353 / 0.173 | +0.180 [+0.072, +0.299] | 158 / 42 | <0.001 | training helps | yes | +0.180, training helps |
| `decjepa` | M | 0.278 / 0.141 | +0.137 [+0.075, +0.203] | 154 / 46 | <0.001 | training helps | yes | +0.141, training helps |
| `strokejepa` | M | 0.283 / 0.136 | +0.147 [+0.076, +0.221] | 172 / 28 | <0.001 | training helps | yes | +0.098, training helps |
| `tdcare` | M | 0.390 / 0.361 | +0.029 [+0.009, +0.055] | 158 / 41 | <0.001 | training helps | yes | +0.019, training helps |
| `glimpse` | U | 0.275 / 0.086 | +0.189 [+0.108, +0.321] | 711 / 159 | <0.001 | training helps | yes | +0.228, training helps |
| `decjepa` | U | 0.223 / 0.091 | +0.132 [+0.092, +0.222] | 691 / 179 | <0.001 | training helps | yes | +0.082, training helps |
| `strokejepa` | U | 0.286 / 0.098 | +0.188 [+0.086, +0.273] | 731 / 139 | <0.001 | training helps | yes | +0.154, training helps |
| `tdcare` | U | 0.291 / 0.238 | +0.054 [+0.017, +0.110] | 584 / 277 | <0.001 | training helps | yes | +0.055, training helps |

13 of the 16 readings are those of the same tests on seed 42 alone. With one Holm correction over (A) and (A2) together (80 tests) and over (B) and (B2) together (82), no reading of either plan changes.

#### Means with each seed, multivariate (200 series)

| version | seed 42 | seed 0 | seed 1 | mean of the three seeds | place of 41 |
|---|---|---|---|---|---|
| `glimpse` | 0.350 | 0.357 | 0.349 | 0.352 | 19 |
| `decjepa` | 0.267 | 0.271 | 0.285 | 0.274 | 38 |
| `strokejepa` | 0.265 | 0.296 | 0.271 | 0.277 | 36 |
| `tdcare` | 0.390 | 0.388 | 0.392 | 0.390 | 6 |
| `lejepa` | 0.352 | 0.353 | 0.352 | 0.352 | 18 |

Rank correlation of the 41 means: 0.977 between seed 42 and the mean of the new seeds, 0.971 between the seeds 0 and 1.

#### Means with each seed, univariate (870 series)

| version | seed 42 | seed 0 | seed 1 | mean of the three seeds | place of 41 |
|---|---|---|---|---|---|
| `glimpse` | 0.287 | 0.268 | 0.281 | 0.279 | 17 |
| `decjepa` | 0.212 | 0.223 | 0.224 | 0.219 | 36 |
| `strokejepa` | 0.287 | 0.301 | 0.270 | 0.286 | 15 |
| `tdcare` | 0.274 | 0.303 | 0.279 | 0.285 | 16 |
| `lejepa` | 0.267 | 0.266 | 0.266 | 0.266 | 22 |

Rank correlation of the 41 means: 0.959 between seed 42 and the mean of the new seeds, 0.915 between the seeds 0 and 1.

<!-- FOURSEEDS:END -->

---

### 7.23 `intact-4od-jepa`: all of TSB-AD with three seeds, and the small benchmarks

<!-- INTACT:BEGIN -->

*Added 2026-12-18.* The version of Section 4.15 was benchmarked like the versions before it, with three seeds from the start. It is read in two ways: with its default `pred` score, the error in latent space (`intact-4od-jepa`), and with the score of its operator (`intact-4od-jepa [action]`, `variant_params={'pred_score': 'action'}`). Both are the same network after the same training. Nothing here is a result about INTACT: the version puts the change of the series in the place of the actions that INTACT is trained on.

**Setup.** The tests are in the addendum of 2026-12-18 of `results/tsb_more_plan.md`, committed with the code before any benchmark run (commit 3f80e0d); the script that computes them was committed before any measure of the version existed (commit 294376b). Score `pred`, VUS-PR on TSB-AD, two-sided Wilcoxon signed-rank test over series. The comparisons: (A) trained against the default version `lejepa`; (B) trained against its zero-epoch control, which for the default score is that of `lewm` (the version starts from the network of `lewm`; the check before the queue found the same scores on a GPU); (C) trained against `lewm`, the version it extends; (D) the score `action` against the default score. With seed 42: 35 tests on the five lists and 14 on the two pooled sets (200 multivariate and 870 univariate series), a Holm correction each; the 14 use the same runs and are a second reading. With the seeds 0 and 1, on the pooled sets, a series counting with its mean over the two: 14 tests in four families, as for the versions before; these are the tests that the comparison with the other versions rests on. On the three small groups, ROC-AUC, five seeds: 21 tests. Before the plan the version had been fitted on one series of the generator that also makes the synthetic group (the plan gives the numbers), so that group is not unseen; TSB-AD, SKAB and NAB are. Every constant is as committed and nothing was tuned. All 45 TSB-AD runs have every series and none failed; fitting and scoring took 11.3 hours in all (47 minutes on four shared H100s, up to 20 runs at a time).

**Findings.**

1. **With its default score the version is ahead of the default version on both sets, with every seed.** Seed 42: 0.393 against 0.352 on the multivariate and 0.314 against 0.267 on the univariate series. The seeds 0 and 1: 0.390 against 0.352 and 0.323 against 0.266. All four differences are robust to sources. On the lists it is ahead on four of five (by 0.029 to 0.069); the multivariate tuning list, with 20 series, does not separate them.
2. **Most of that lead is the lead of `lewm`.** Against `lewm` the version is level on the multivariate series (+0.001 and 0.000) and ahead on the univariate ones by 0.018 (seed 42, robust to sources) and 0.016 (the seeds 0 and 1; the interval over sources reaches zero). On the lists the gain is on the two large univariate ones (0.013 and 0.024). So what the operator adds to the training does something for the latent error on univariate series, and it is small. It is not known which part does it: the version also has SIGReg at 0.02 where `lewm` has 0.1, and the two were not varied apart.
3. **Training helps the default score** on both sets with every seed (multivariate +0.022 and +0.029, univariate +0.096 and +0.085; robust to sources with the seeds 0 and 1, and on the univariate set with seed 42).
4. **The score `action` has the highest `pred` mean of all 42 versions on univariate series, and it is not robust to sources.** 0.388 with seed 42 and 0.385 over the three seeds; the highest of the 41 versions before it is 0.348. It is ahead of the default version (by 0.121 and 0.118), of `lewm` (0.092 and 0.077) and of the version's own default score (0.073 and 0.061) on the pooled univariate set with both readings of the seeds. None of these six intervals over sources excludes zero. On the lists it is ahead on the 472 further univariate series only (0.404 against 0.177 for the default version); on the univariate evaluation list it is not separated from the default version (0.367 against 0.378).
5. **That lead is YAHOO, WSD and a few small sources** (not in the plan). With seed 42 the score `action` has 0.540 on the 259 YAHOO series (default score of the version 0.240, default version 0.215), 0.519 on the 111 WSD series (0.411), 0.806 on TODS (0.510), 0.339 on MGAB (0.117) and 0.127 on UCR (0.094). It loses on Exathlon (0.400 against 0.857), on the univariate OPPORTUNITY series (0.070 against 0.625) and on SMD (0.533 against 0.654).
6. **Much of the score `action` is there before training.** With zero epochs it has 0.341 (seed 42) and 0.334 (three seeds) on the univariate series, close to the highest trained `pred` of the 41 versions before it. Training adds 0.047 and 0.053 there (significant, not robust to sources). On the multivariate series training does not help it: 0.312 trained against 0.340 with zero epochs (not separated).
7. **On multivariate series the score `action` is behind.** It is behind `lewm` and behind the version's own default score by 0.080 to 0.081 with both readings of the seeds, and not separated from the default version (0.312 against 0.352).
8. **With the score `action` the scores of 11 multivariate series were not finite** (six of OPPORTUNITY, five of Exathlon; between 867 and 72,791 timestamps of a series), in every run, trained or not. The values of these series leave the range of their training part by many orders of magnitude, and the product of an embedding and a move overflows in the operator. The evaluation sets such a score to the median of the finite scores of the series, as for every run of the study, so every test above has a measure for these series. They do not decide finding 7: on the other 189 multivariate series the score `action` has 0.323 against 0.402 for the default score. The default score of the version has no such value in any run. The library was changed afterwards so that such a score is a large finite value (Section 4.15), and the 12 multivariate runs with the score `action` were repeated with the change, as an exploratory addition: no score is then outside the finite numbers. The measures of these series do not gain from it. With seed 42 their mean falls from 0.121 to 0.083, and that of all 200 multivariate series goes from 0.312 to 0.310 (untrained: 0.340 to 0.336); counting the timestamps at which the operator overflows as most surprising does worse on these series than putting them at the median. The change makes the score usable where it was not a number; it does not make it better.
9. **On the small benchmarks neither reading is ahead anywhere.** With the default score the version is behind the default version on SKAB (0.670 against 0.825) and behind `lewm` there (0.726), and not separated on the synthetic series and on NAB. The score `action` is behind the default version on the synthetic series (0.843 against 0.941) and on SKAB (0.528, near chance), and not separated on NAB. The check before the plan, on one synthetic series with shorter windows and three epochs, had shown the score `action` ahead of the latent error; on the 15 series of the benchmark it is behind it by 0.087.
10. **Against the larger picture** (no tests). Among the 41 versions before it and itself, the default score is 4th on the multivariate and 6th on the univariate series with seed 42, and 5th and 7th over the three seeds. The score `action` is 24th and 25th on the multivariate series and first on the univariate ones. Both are below PyOD's `TimeSeriesOD` with `KNN` (0.452 and 0.404), below the default version with `score='window'` (0.472 and 0.459) and, on the univariate series, below the Gaussian on raw patches without a network (0.508). The `embed` score of the version is that of `lewm` (0.368 and 0.451 against 0.369 and 0.447).
11. **Cost.** The version fits in 0.79 times the time of the default version and 1.44 times that of `lewm`. Scoring with `action` took up to 1.7 GB of GPU memory in these runs, which score 2,048 windows at a time; the default score 0.5 GB.

**What this means.**

* With its default score the version is `lewm` with a small gain on univariate series and a loss on SKAB. That is no reason to leave the default version, and on multivariate series nothing separates it from `lewm`, which fits faster.
* The score `action` is a different kind of score: it is in the units of the series and comes with its own spread for every value. It does well on series with point anomalies of the YAHOO kind and badly on multivariate series, on Exathlon and on OPPORTUNITY, and most of its level is there without training. Like the univariate leads of `strokejepa` and of the versions of Sections 7.18 and 7.19, its lead is YAHOO and WSD.
* The default version and the default score of the detector are unchanged, as the plan says, and so is the default score of this version.
* The limits: one training budget of 10 epochs; the stand-in for the action is one choice among several and was not varied; SIGReg at 0.02 and the operator were not varied apart; all five TSB-AD lists had been used by earlier sections, although nothing about the version was chosen on them. Findings 5, 10 and 11 and the second half of 8 are not planned tests, and the repeated runs of finding 8 were decided after the results were read.

Coverage: the version trained, trained with the score `action`, and with zero epochs and the score `action`, with the seeds 42, 0 and 1 on 5 lists (1070 series), 45 runs; every run has every series; series with an error: 0; fitting and scoring took 11.3 hours in all; largest GPU memory of a run 1.7 GB.

#### Series whose `pred` score is not finite at some timestamps (11 series; the evaluation sets such a value to the median of the finite scores of the series)

| reading | series | runs with such values | values that are not finite, per run |
|---|---|---|---|
| `intact-4od-jepa [action]` | 129_OPPORTUNITY_id_1_HumanActivity_tr_1801_1st_1901.csv | 6 of 6 | 4596 |
| `intact-4od-jepa [action]` | 130_OPPORTUNITY_id_2_HumanActivity_tr_1045_1st_1145.csv | 6 of 6 | 867 |
| `intact-4od-jepa [action]` | 132_OPPORTUNITY_id_4_HumanActivity_tr_895_1st_995.csv | 6 of 6 | 2337 |
| `intact-4od-jepa [action]` | 134_OPPORTUNITY_id_6_HumanActivity_tr_1477_1st_1577.csv | 6 of 6 | 4550 |
| `intact-4od-jepa [action]` | 135_OPPORTUNITY_id_7_HumanActivity_tr_2085_1st_2185.csv | 6 of 6 | 3822 |
| `intact-4od-jepa [action]` | 136_OPPORTUNITY_id_8_HumanActivity_tr_1495_1st_1595.csv | 6 of 6 | 5056 |
| `intact-4od-jepa [action]` | 178_Exathlon_id_5_Facility_tr_12538_1st_12638.csv | 6 of 6 | 72791 |
| `intact-4od-jepa [action]` | 188_Exathlon_id_15_Facility_tr_12538_1st_12638.csv | 6 of 6 | 72791 |
| `intact-4od-jepa [action]` | 190_Exathlon_id_17_Facility_tr_12538_1st_12638.csv | 6 of 6 | 72791 |
| `intact-4od-jepa [action]` | 198_Exathlon_id_25_Facility_tr_12538_1st_12638.csv | 6 of 6 | 72791 |
| `intact-4od-jepa [action]` | 199_Exathlon_id_26_Facility_tr_12538_1st_12638.csv | 6 of 6 | 72791 |

#### Mean VUS-PR with seed 42, trained / zero epochs, per list and for the two sets pooled; the rows of `lejepa` and `lewm` are the stored runs, the three reference rows are from Sections 7.10, 7.16 and 7.14. The two readings of the version are one network after the same training, fitted in two runs: over all series and the three seeds their `embed` measures differ by at most 0.0000

| version | score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 | 0.352 / 0.347 | 0.267 / 0.235 |
| lejepa (default) | `embed` | 0.353 / 0.352 | 0.373 / 0.375 | 0.461 / 0.467 | 0.449 / 0.459 | 0.432 / 0.435 | 0.355 / 0.355 | 0.445 / 0.449 |
| lejepa (default) | `combined` | 0.352 / 0.351 | 0.368 / 0.368 | 0.455 / 0.458 | 0.443 / 0.447 | 0.401 / 0.403 | 0.354 / 0.353 | 0.425 / 0.427 |
| lewm | `pred` | 0.386 / 0.369 | 0.441 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.213 / 0.143 | 0.392 / 0.371 | 0.296 / 0.219 |
| lewm | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.462 / 0.472 | 0.435 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.447 / 0.454 |
| lewm | `combined` | 0.385 / 0.373 | 0.414 / 0.396 | 0.482 / 0.473 | 0.454 / 0.439 | 0.442 / 0.436 | 0.388 / 0.376 | 0.459 / 0.451 |
| intact-4od-jepa | `pred` | 0.388 / 0.369 | 0.435 / 0.391 | 0.407 / 0.309 | 0.406 / 0.304 | 0.236 / 0.143 | 0.393 / 0.371 | 0.314 / 0.219 |
| intact-4od-jepa | `embed` | 0.366 / 0.366 | 0.388 / 0.388 | 0.467 / 0.472 | 0.436 / 0.437 | 0.440 / 0.442 | 0.368 / 0.368 | 0.451 / 0.454 |
| intact-4od-jepa | `combined` | 0.384 / 0.373 | 0.410 / 0.396 | 0.485 / 0.473 | 0.453 / 0.439 | 0.446 / 0.436 | 0.387 / 0.376 | 0.462 / 0.451 |
| intact-4od-jepa [action] | `pred` | 0.306 / 0.338 | 0.367 / 0.353 | 0.367 / 0.348 | 0.378 / 0.331 | 0.404 / 0.336 | 0.312 / 0.340 | 0.388 / 0.341 |
| intact-4od-jepa [action] | `embed` | 0.366 / 0.366 | 0.388 / 0.388 | 0.467 / 0.472 | 0.436 / 0.437 | 0.440 / 0.442 | 0.368 / 0.368 | 0.451 / 0.454 |
| intact-4od-jepa [action] | `combined` | 0.365 / 0.370 | 0.401 / 0.381 | 0.485 / 0.476 | 0.469 / 0.440 | 0.449 / 0.443 | 0.368 / 0.371 | 0.465 / 0.456 |
| no network (raw patches) | `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |
| default version, score `window` | `window` | 0.465 | 0.537 | 0.585 | 0.535 | 0.357 | 0.472 | 0.459 |
| PyOD `TimeSeriesOD` with `KNN` |  | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 | 0.452 | 0.404 |

#### Seed 42: the readings of the 35 tests of the addendum, per comparison and list (`pred`, VUS-PR; two-sided Wilcoxon signed-rank over series, Holm over the 35)

| version |  | against | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | in all |
|---|---|---|---|---|---|---|---|---|
| `intact-4od-jepa` | A | the default version `lejepa`, trained | ahead | not separated | ahead | ahead | ahead | 4 ahead, 1 not separated |
| `intact-4od-jepa [action]` | A | the default version `lejepa`, trained | not separated | not separated | not separated | not separated | ahead | 4 not separated, 1 ahead |
| `intact-4od-jepa` | B | its zero-epoch control (that of `lewm`) | training helps | not separated | training helps | training helps | training helps | 4 training helps, 1 not separated |
| `intact-4od-jepa [action]` | B | its zero-epoch control | not separated | not separated | training helps | not separated | training helps | 3 not separated, 2 training helps |
| `intact-4od-jepa` | C | `lewm`, trained | not separated | not separated | ahead | not separated | ahead | 3 not separated, 2 ahead |
| `intact-4od-jepa [action]` | C | `lewm`, trained | behind | not separated | not separated | not separated | ahead | 3 not separated, 1 behind, 1 ahead |
| `intact-4od-jepa [action]` | D | the default score of the version, trained | behind | not separated | not separated | not separated | ahead | 3 not separated, 1 behind, 1 ahead |

#### Seed 42: the 35 tests in full (CI: bootstrap over series)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 35) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `intact-4od-jepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.388 / 0.351 | +0.038 [+0.025, +0.051] | 122 / 58 | <0.001 | <0.001 | ahead |
| 2 | A | `intact-4od-jepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.435 / 0.363 | +0.072 [+0.026, +0.122] | 14 / 6 | 0.014 | 0.245 | not separated |
| 3 | A | `intact-4od-jepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.407 / 0.378 | +0.029 [+0.010, +0.048] | 218 / 127 | <0.001 | <0.001 | ahead |
| 4 | A | `intact-4od-jepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.406 / 0.337 | +0.069 [+0.028, +0.116] | 35 / 11 | <0.001 | 0.007 | ahead |
| 5 | A | `intact-4od-jepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.236 / 0.177 | +0.059 [+0.041, +0.079] | 300 / 169 | <0.001 | <0.001 | ahead |
| 6 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | M-Eva | 180 | 0.306 / 0.351 | -0.045 [-0.079, -0.012] | 92 / 88 | 0.635 | 1.000 | not separated |
| 7 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | M-Tuning | 20 | 0.367 / 0.363 | +0.004 [-0.085, +0.079] | 12 / 8 | 0.368 | 1.000 | not separated |
| 8 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | U-Eva | 350 | 0.367 / 0.378 | -0.011 [-0.054, +0.031] | 190 / 158 | 0.415 | 1.000 | not separated |
| 9 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | U-Tuning | 48 | 0.378 / 0.337 | +0.042 [-0.059, +0.138] | 31 / 16 | 0.061 | 0.916 | not separated |
| 10 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | U-Rest | 472 | 0.404 / 0.177 | +0.227 [+0.197, +0.258] | 372 / 94 | <0.001 | <0.001 | ahead |
| 11 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | M-Eva | 180 | 0.388 / 0.369 | +0.020 [+0.007, +0.033] | 115 / 61 | <0.001 | <0.001 | training helps |
| 12 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | M-Tuning | 20 | 0.435 / 0.391 | +0.044 [+0.002, +0.095] | 12 / 8 | 0.312 | 1.000 | not separated |
| 13 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | U-Eva | 350 | 0.407 / 0.309 | +0.098 [+0.077, +0.121] | 254 / 90 | <0.001 | <0.001 | training helps |
| 14 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | U-Tuning | 48 | 0.406 / 0.304 | +0.102 [+0.048, +0.165] | 30 / 16 | <0.001 | 0.006 | training helps |
| 15 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | U-Rest | 472 | 0.236 / 0.143 | +0.093 [+0.073, +0.113] | 344 / 114 | <0.001 | <0.001 | training helps |
| 16 | B | `intact-4od-jepa [action]` | its zero-epoch control | M-Eva | 180 | 0.306 / 0.338 | -0.032 [-0.059, -0.007] | 101 / 78 | 0.696 | 1.000 | not separated |
| 17 | B | `intact-4od-jepa [action]` | its zero-epoch control | M-Tuning | 20 | 0.367 / 0.353 | +0.014 [-0.073, +0.092] | 13 / 7 | 0.312 | 1.000 | not separated |
| 18 | B | `intact-4od-jepa [action]` | its zero-epoch control | U-Eva | 350 | 0.367 / 0.348 | +0.019 [-0.007, +0.044] | 232 / 118 | <0.001 | <0.001 | training helps |
| 19 | B | `intact-4od-jepa [action]` | its zero-epoch control | U-Tuning | 48 | 0.378 / 0.331 | +0.047 [-0.015, +0.108] | 29 / 17 | 0.016 | 0.280 | not separated |
| 20 | B | `intact-4od-jepa [action]` | its zero-epoch control | U-Rest | 472 | 0.404 / 0.336 | +0.068 [+0.052, +0.085] | 359 / 110 | <0.001 | <0.001 | training helps |
| 21 | C | `intact-4od-jepa` | `lewm`, trained | M-Eva | 180 | 0.388 / 0.386 | +0.002 [-0.004, +0.007] | 76 / 102 | 0.664 | 1.000 | not separated |
| 22 | C | `intact-4od-jepa` | `lewm`, trained | M-Tuning | 20 | 0.435 / 0.441 | -0.006 [-0.016, +0.003] | 5 / 15 | 0.123 | 1.000 | not separated |
| 23 | C | `intact-4od-jepa` | `lewm`, trained | U-Eva | 350 | 0.407 / 0.394 | +0.013 [+0.006, +0.021] | 202 / 139 | <0.001 | 0.001 | ahead |
| 24 | C | `intact-4od-jepa` | `lewm`, trained | U-Tuning | 48 | 0.406 / 0.398 | +0.008 [-0.010, +0.027] | 25 / 21 | 0.658 | 1.000 | not separated |
| 25 | C | `intact-4od-jepa` | `lewm`, trained | U-Rest | 472 | 0.236 / 0.213 | +0.024 [+0.016, +0.032] | 334 / 120 | <0.001 | <0.001 | ahead |
| 26 | C | `intact-4od-jepa [action]` | `lewm`, trained | M-Eva | 180 | 0.306 / 0.386 | -0.080 [-0.112, -0.050] | 60 / 120 | <0.001 | <0.001 | behind |
| 27 | C | `intact-4od-jepa [action]` | `lewm`, trained | M-Tuning | 20 | 0.367 / 0.441 | -0.074 [-0.149, -0.017] | 8 / 12 | 0.076 | 1.000 | not separated |
| 28 | C | `intact-4od-jepa [action]` | `lewm`, trained | U-Eva | 350 | 0.367 / 0.394 | -0.027 [-0.064, +0.009] | 158 / 190 | 0.189 | 1.000 | not separated |
| 29 | C | `intact-4od-jepa [action]` | `lewm`, trained | U-Tuning | 48 | 0.378 / 0.398 | -0.020 [-0.103, +0.054] | 28 / 20 | 0.389 | 1.000 | not separated |
| 30 | C | `intact-4od-jepa [action]` | `lewm`, trained | U-Rest | 472 | 0.404 / 0.213 | +0.192 [+0.163, +0.221] | 332 / 135 | <0.001 | <0.001 | ahead |
| 31 | D | `intact-4od-jepa [action]` | the default score of the version, trained | M-Eva | 180 | 0.306 / 0.388 | -0.082 [-0.114, -0.052] | 70 / 110 | <0.001 | 0.001 | behind |
| 32 | D | `intact-4od-jepa [action]` | the default score of the version, trained | M-Tuning | 20 | 0.367 / 0.435 | -0.068 [-0.143, -0.010] | 9 / 11 | 0.154 | 1.000 | not separated |
| 33 | D | `intact-4od-jepa [action]` | the default score of the version, trained | U-Eva | 350 | 0.367 / 0.407 | -0.040 [-0.077, -0.004] | 159 / 189 | 0.049 | 0.785 | not separated |
| 34 | D | `intact-4od-jepa [action]` | the default score of the version, trained | U-Tuning | 48 | 0.378 / 0.406 | -0.028 [-0.112, +0.047] | 24 / 23 | 0.604 | 1.000 | not separated |
| 35 | D | `intact-4od-jepa [action]` | the default score of the version, trained | U-Rest | 472 | 0.404 / 0.236 | +0.168 [+0.141, +0.196] | 329 / 138 | <0.001 | <0.001 | ahead |

#### Seed 42: the 14 tests on the two pooled sets (`pred`, VUS-PR; Holm over the 14; first CI: bootstrap over series, second: over source datasets and the series within each). The same runs as the 35, so a second reading of them

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 14) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `intact-4od-jepa` | the default version `lejepa`, trained | M (200) | 200 | 0.393 / 0.352 | +0.041 [+0.029, +0.054] | 136 / 64 | <0.001 | <0.001 | ahead | [+0.007, +0.076] | yes |
| 2 | A | `intact-4od-jepa` | the default version `lejepa`, trained | U (870) | 870 | 0.314 / 0.267 | +0.048 [+0.034, +0.061] | 553 / 307 | <0.001 | <0.001 | ahead | [+0.004, +0.092] | yes |
| 3 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | M (200) | 200 | 0.312 / 0.352 | -0.040 [-0.071, -0.010] | 104 / 96 | 0.839 | 1.000 | not separated | [-0.182, +0.054] | no |
| 4 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | U (870) | 870 | 0.388 / 0.267 | +0.121 [+0.096, +0.147] | 593 / 268 | <0.001 | <0.001 | ahead | [-0.106, +0.237] | no |
| 5 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.393 / 0.371 | +0.022 [+0.010, +0.035] | 127 / 69 | <0.001 | <0.001 | training helps | [-0.006, +0.062] | no |
| 6 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.314 / 0.219 | +0.096 [+0.081, +0.110] | 628 / 220 | <0.001 | <0.001 | training helps | [+0.033, +0.210] | yes |
| 7 | B | `intact-4od-jepa [action]` | its zero-epoch control | M (200) | 200 | 0.312 / 0.340 | -0.028 [-0.053, -0.004] | 114 / 85 | 0.489 | 1.000 | not separated | [-0.129, +0.056] | no |
| 8 | B | `intact-4od-jepa [action]` | its zero-epoch control | U (870) | 870 | 0.388 / 0.341 | +0.047 [+0.033, +0.061] | 620 / 245 | <0.001 | <0.001 | training helps | [-0.043, +0.088] | no |
| 9 | C | `intact-4od-jepa` | `lewm`, trained | M (200) | 200 | 0.393 / 0.392 | +0.001 [-0.004, +0.006] | 81 / 117 | 0.373 | 1.000 | not separated | [-0.008, +0.009] | no |
| 10 | C | `intact-4od-jepa` | `lewm`, trained | U (870) | 870 | 0.314 / 0.296 | +0.018 [+0.013, +0.024] | 561 / 280 | <0.001 | <0.001 | ahead | [+0.002, +0.033] | yes |
| 11 | C | `intact-4od-jepa [action]` | `lewm`, trained | M (200) | 200 | 0.312 / 0.392 | -0.080 [-0.109, -0.052] | 68 / 132 | <0.001 | <0.001 | behind | [-0.205, -0.002] | yes |
| 12 | C | `intact-4od-jepa [action]` | `lewm`, trained | U (870) | 870 | 0.388 / 0.296 | +0.092 [+0.069, +0.115] | 518 / 345 | <0.001 | <0.001 | ahead | [-0.111, +0.222] | no |
| 13 | D | `intact-4od-jepa [action]` | the default score of the version, trained | M (200) | 200 | 0.312 / 0.393 | -0.081 [-0.109, -0.053] | 79 / 121 | <0.001 | <0.001 | behind | [-0.205, -0.005] | yes |
| 14 | D | `intact-4od-jepa [action]` | the default score of the version, trained | U (870) | 870 | 0.388 / 0.314 | +0.073 [+0.051, +0.096] | 512 / 350 | <0.001 | <0.001 | ahead | [-0.123, +0.193] | no |

#### The seeds 0 and 1: the 14 tests on the two pooled sets, a series counting with its mean over the two seeds (`pred`, VUS-PR; (A2), (B2), (C2) and (D2) are families of their own with a Holm correction each; intervals as above)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, per family) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A2 | `intact-4od-jepa` | the default version `lejepa`, trained | M (200) | 200 | 0.390 / 0.352 | +0.038 [+0.026, +0.049] | 139 / 61 | <0.001 | <0.001 | ahead | [+0.006, +0.071] | yes |
| 2 | A2 | `intact-4od-jepa` | the default version `lejepa`, trained | U (870) | 870 | 0.323 / 0.266 | +0.057 [+0.046, +0.067] | 612 / 251 | <0.001 | <0.001 | ahead | [+0.018, +0.108] | yes |
| 3 | A2 | `intact-4od-jepa [action]` | the default version `lejepa`, trained | M (200) | 200 | 0.310 / 0.352 | -0.042 [-0.075, -0.011] | 106 / 94 | 0.835 | 0.835 | not separated | [-0.184, +0.055] | no |
| 4 | A2 | `intact-4od-jepa [action]` | the default version `lejepa`, trained | U (870) | 870 | 0.384 / 0.266 | +0.118 [+0.093, +0.144] | 603 / 259 | <0.001 | <0.001 | ahead | [-0.112, +0.232] | no |
| 5 | B2 | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.390 / 0.361 | +0.029 [+0.018, +0.041] | 140 / 59 | <0.001 | <0.001 | training helps | [+0.004, +0.066] | yes |
| 6 | B2 | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.323 / 0.238 | +0.085 [+0.074, +0.097] | 667 / 193 | <0.001 | <0.001 | training helps | [+0.036, +0.162] | yes |
| 7 | B2 | `intact-4od-jepa [action]` | its zero-epoch control | M (200) | 200 | 0.310 / 0.339 | -0.029 [-0.056, -0.004] | 118 / 81 | 0.312 | 0.312 | not separated | [-0.137, +0.055] | no |
| 8 | B2 | `intact-4od-jepa [action]` | its zero-epoch control | U (870) | 870 | 0.384 / 0.331 | +0.053 [+0.039, +0.066] | 629 / 236 | <0.001 | <0.001 | training helps | [-0.038, +0.095] | no |
| 9 | C2 | `intact-4od-jepa` | `lewm`, trained | M (200) | 200 | 0.390 / 0.390 | +0.000 [-0.004, +0.005] | 90 / 109 | 0.499 | 0.499 | not separated | [-0.008, +0.008] | no |
| 10 | C2 | `intact-4od-jepa` | `lewm`, trained | U (870) | 870 | 0.323 / 0.307 | +0.016 [+0.012, +0.020] | 567 / 283 | <0.001 | <0.001 | ahead | [-0.000, +0.027] | no |
| 11 | C2 | `intact-4od-jepa [action]` | `lewm`, trained | M (200) | 200 | 0.310 / 0.390 | -0.080 [-0.110, -0.051] | 77 / 123 | <0.001 | <0.001 | behind | [-0.211, +0.002] | no |
| 12 | C2 | `intact-4od-jepa [action]` | `lewm`, trained | U (870) | 870 | 0.384 / 0.307 | +0.077 [+0.054, +0.100] | 528 / 335 | <0.001 | <0.001 | ahead | [-0.150, +0.208] | no |
| 13 | D2 | `intact-4od-jepa [action]` | the default score of the version, trained | M (200) | 200 | 0.310 / 0.390 | -0.080 [-0.109, -0.051] | 83 / 117 | <0.001 | <0.001 | behind | [-0.210, -0.000] | yes |
| 14 | D2 | `intact-4od-jepa [action]` | the default score of the version, trained | U (870) | 870 | 0.384 / 0.323 | +0.061 [+0.039, +0.084] | 517 / 345 | <0.001 | <0.001 | ahead | [-0.153, +0.183] | no |

#### Not tested: the readings on the pooled sets with seed 42 and with the seeds 0 and 1 (14 of 14 repeated)

| comparison | version | where | reading with seed 42 | reading with the seeds 0 and 1 | repeated |
|---|---|---|---|---|---|
| A | `intact-4od-jepa` | M (200) | ahead | ahead | yes |
| A | `intact-4od-jepa` | U (870) | ahead | ahead | yes |
| A | `intact-4od-jepa [action]` | M (200) | not separated | not separated | yes |
| A | `intact-4od-jepa [action]` | U (870) | ahead | ahead | yes |
| B | `intact-4od-jepa` | M (200) | training helps | training helps | yes |
| B | `intact-4od-jepa` | U (870) | training helps | training helps | yes |
| B | `intact-4od-jepa [action]` | M (200) | not separated | not separated | yes |
| B | `intact-4od-jepa [action]` | U (870) | training helps | training helps | yes |
| C | `intact-4od-jepa` | M (200) | not separated | not separated | yes |
| C | `intact-4od-jepa` | U (870) | ahead | ahead | yes |
| C | `intact-4od-jepa [action]` | M (200) | behind | behind | yes |
| C | `intact-4od-jepa [action]` | U (870) | ahead | ahead | yes |
| D | `intact-4od-jepa [action]` | M (200) | behind | behind | yes |
| D | `intact-4od-jepa [action]` | U (870) | ahead | ahead | yes |

#### Not in the plan: mean VUS-PR of `pred` on the 11 multivariate series where the score `action` is not finite at some timestamps, and on the other multivariate series

| seeds | run | [action], the 11 series | default score, the 11 series | [action], the other 189 | default score, the other 189 | `lewm`, the other 189 |
|---|---|---|---|---|---|---|
| seed 42 | trained | 0.121 | 0.239 | 0.323 | 0.402 | 0.401 |
| seed 42 | zero epochs | 0.158 | 0.239 | 0.350 | 0.378 | 0.378 |
| the seeds 0 and 1 | trained | 0.125 | 0.240 | 0.321 | 0.399 | 0.399 |
| the seeds 0 and 1 | zero epochs | 0.158 | 0.239 | 0.349 | 0.368 | 0.368 |

#### Exploratory, after the results were read: the multivariate runs with the score `action` repeated after that score was made finite (a patch at which the operator overflows now gets a large finite score). Mean VUS-PR of `pred`; 12 series differ in some run, of which 11 are among the 11; series with a score that is not finite in the repeated runs: 0

| seed | run | as planned, the 11 series | finite, the 11 series | as planned, all 200 | finite, all 200 | series whose measure differs |
|---|---|---|---|---|---|---|
| 42 | trained | 0.121 | 0.083 | 0.312 | 0.310 | 12 |
| 42 | zero epochs | 0.158 | 0.085 | 0.340 | 0.336 | 11 |
| 0 | trained | 0.119 | 0.083 | 0.309 | 0.307 | 12 |
| 0 | zero epochs | 0.158 | 0.085 | 0.338 | 0.334 | 11 |
| 1 | trained | 0.130 | 0.084 | 0.311 | 0.309 | 12 |
| 1 | zero epochs | 0.157 | 0.085 | 0.339 | 0.335 | 11 |

#### Not tested: mean VUS-PR of `pred` on the two pooled sets with each seed

| version | run | M (200), seed 42 | M (200), seed 0 | M (200), seed 1 | M (200), mean of three | U (870), seed 42 | U (870), seed 0 | U (870), seed 1 | U (870), mean of three |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | trained | 0.352 | 0.353 | 0.352 | 0.352 | 0.267 | 0.266 | 0.266 | 0.266 |
| lejepa (default) | zero epochs | 0.347 | 0.348 | 0.348 | 0.348 | 0.235 | 0.236 | 0.239 | 0.237 |
| lewm | trained | 0.392 | 0.389 | 0.391 | 0.391 | 0.296 | 0.319 | 0.295 | 0.304 |
| lewm | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| intact-4od-jepa | trained | 0.393 | 0.388 | 0.392 | 0.391 | 0.314 | 0.331 | 0.314 | 0.320 |
| intact-4od-jepa | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| intact-4od-jepa [action] | trained | 0.312 | 0.309 | 0.311 | 0.311 | 0.388 | 0.383 | 0.384 | 0.385 |
| intact-4od-jepa [action] | zero epochs | 0.340 | 0.338 | 0.339 | 0.339 | 0.341 | 0.348 | 0.314 | 0.334 |

#### Not tested: place of each reading among the 41 trained versions before it and itself, score `pred`, the two pooled sets (mean VUS-PR, place)

| version | by | M (200) | U (870) |
|---|---|---|---|
| `intact-4od-jepa` | seed 42 | 0.393, 4 of 42 (first: straight 0.429; `lejepa` 19., `lewm` 6.) | 0.314, 6 of 42 (first: lenepa 0.348; `lejepa` 22., `lewm` 11.) |
| `intact-4od-jepa [action]` | seed 42 | 0.312, 24 of 42 (first: straight 0.429; `lejepa` 18., `lewm` 5.) | 0.388, 1 of 42 (first: intact-4od-jepa [action] 0.388; `lejepa` 22., `lewm` 11.) |
| `intact-4od-jepa` | mean of the seeds 42, 0 and 1 | 0.391, 5 of 42 (first: straight 0.426; `lejepa` 19., `lewm` 6.) | 0.320, 7 of 42 (first: lindjepa 0.348; `lejepa` 23., `lewm` 10.) |
| `intact-4od-jepa [action]` | mean of the seeds 42, 0 and 1 | 0.311, 25 of 42 (first: straight 0.426; `lejepa` 18., `lewm` 5.) | 0.385, 1 of 42 (first: intact-4od-jepa [action] 0.385; `lejepa` 23., `lewm` 10.) |

#### Not tested: time to fit and to score the trained runs with seed 42 on all five lists (shared GPUs, so rough figures)

| version | series | fitting, hours | seconds per series | scoring, hours | largest GPU memory, GB | relative to lejepa |
|---|---|---|---|---|---|---|
| `lejepa` | 1070 | 1.87 | 6.3 | 0.74 | 0.58 | 1.00 |
| `lewm` | 1070 | 1.03 | 3.5 | 0.33 | 0.45 | 0.55 |
| `intact-4od-jepa` | 1070 | 1.48 | 5.0 | 0.28 | 0.46 | 0.79 |
| `intact-4od-jepa [action]` | 1070 | 1.47 | 5.0 | 0.29 | 1.65 | 0.79 |

#### Not tested: mean VUS-PR of trained `pred` per source dataset, seed 42, all 200 multivariate series (the lists pooled)

| dataset | series | lejepa | lewm | intact-4od-jepa | intact-4od-jepa [action] | highest |
|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.270 | 0.287 | 0.280 | intact-4od-jepa |
| Exathlon | 27 | 0.898 | 0.901 | 0.896 | 0.441 | lewm |
| SMAP | 27 | 0.286 | 0.376 | 0.380 | 0.345 | intact-4od-jepa |
| GHL | 25 | 0.015 | 0.014 | 0.012 | 0.017 | intact-4od-jepa [action] |
| SMD | 22 | 0.434 | 0.436 | 0.443 | 0.417 | intact-4od-jepa |
| MSL | 16 | 0.399 | 0.438 | 0.438 | 0.377 | intact-4od-jepa |
| MITDB | 13 | 0.074 | 0.121 | 0.115 | 0.052 | lewm |
| TAO | 13 | 0.841 | 0.870 | 0.861 | 0.879 | intact-4od-jepa [action] |
| OPPORTUNITY | 8 | 0.128 | 0.134 | 0.131 | 0.072 | lewm |
| CATSv2 | 6 | 0.161 | 0.171 | 0.108 | 0.146 | lewm |
| LTDB | 5 | 0.295 | 0.409 | 0.437 | 0.383 | intact-4od-jepa |
| SWaT | 2 | 0.357 | 0.338 | 0.377 | 0.205 | intact-4od-jepa |
| CreditCard | 1 | 0.123 | 0.092 | 0.096 | 0.072 | lejepa |
| PSM | 1 | 0.197 | 0.207 | 0.222 | 0.230 | intact-4od-jepa [action] |
| Genesis | 1 | 0.030 | 0.211 | 0.158 | 0.019 | lewm |
| GECCO | 1 | 0.039 | 0.035 | 0.042 | 0.379 | intact-4od-jepa [action] |
| Daphnet | 1 | 0.438 | 0.334 | 0.337 | 0.298 | lejepa |
| all | 200 | 0.352 | 0.392 | 0.393 | 0.312 | intact-4od-jepa |

#### Not tested: mean VUS-PR of trained `pred` per source dataset, seed 42, all 870 univariate series (the lists pooled)

| dataset | series | lejepa | lewm | intact-4od-jepa | intact-4od-jepa [action] | highest |
|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.208 | 0.240 | 0.540 | intact-4od-jepa [action] |
| UCR | 228 | 0.036 | 0.089 | 0.094 | 0.127 | intact-4od-jepa [action] |
| WSD | 111 | 0.265 | 0.383 | 0.411 | 0.519 | intact-4od-jepa [action] |
| SMD | 38 | 0.506 | 0.689 | 0.654 | 0.533 | lewm |
| Exathlon | 32 | 0.923 | 0.787 | 0.857 | 0.400 | lejepa |
| OPPORTUNITY | 29 | 0.804 | 0.568 | 0.625 | 0.070 | lejepa |
| NAB | 28 | 0.276 | 0.289 | 0.297 | 0.269 | intact-4od-jepa |
| Stock | 20 | 0.719 | 0.694 | 0.691 | 0.689 | lejepa |
| SVDB | 20 | 0.128 | 0.299 | 0.303 | 0.252 | intact-4od-jepa |
| SMAP | 19 | 0.448 | 0.488 | 0.492 | 0.488 | intact-4od-jepa |
| IOPS | 17 | 0.375 | 0.328 | 0.386 | 0.362 | intact-4od-jepa |
| TODS | 15 | 0.487 | 0.488 | 0.510 | 0.806 | intact-4od-jepa [action] |
| NEK | 9 | 0.947 | 0.932 | 0.935 | 0.816 | lejepa |
| MSL | 9 | 0.388 | 0.410 | 0.413 | 0.375 | intact-4od-jepa |
| MGAB | 9 | 0.008 | 0.182 | 0.117 | 0.339 | intact-4od-jepa [action] |
| LTDB | 9 | 0.316 | 0.413 | 0.394 | 0.422 | intact-4od-jepa [action] |
| MITDB | 8 | 0.101 | 0.168 | 0.165 | 0.074 | lewm |
| SED | 3 | 0.048 | 0.067 | 0.057 | 0.167 | intact-4od-jepa [action] |
| TAO | 3 | 0.911 | 0.889 | 0.886 | 0.886 | lejepa |
| CATSv2 | 1 | 0.259 | 0.339 | 0.336 | 0.327 | lewm |
| SWaT | 1 | 0.428 | 0.413 | 0.467 | 0.217 | intact-4od-jepa |
| Daphnet | 1 | 0.462 | 0.424 | 0.424 | 0.243 | lejepa |
| Power | 1 | 0.074 | 0.077 | 0.083 | 0.075 | intact-4od-jepa |
| all | 870 | 0.267 | 0.296 | 0.314 | 0.388 | intact-4od-jepa [action] |

#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch control

| version | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| lewm | 0.933 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.726 / 0.810 | 0.879 / 0.873 | 0.846 / 0.868 | 0.622 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| intact-4od-jepa | 0.931 / 0.799 | 0.941 / 0.943 | 0.948 / 0.888 | 0.670 / 0.810 | 0.890 / 0.873 | 0.855 / 0.868 | 0.617 / 0.661 | 0.640 / 0.642 | 0.653 / 0.662 |
| intact-4od-jepa [action] | 0.843 / 0.861 | 0.941 / 0.943 | 0.931 / 0.921 | 0.528 / 0.491 | 0.890 / 0.873 | 0.884 / 0.867 | 0.602 / 0.525 | 0.640 / 0.642 | 0.651 / 0.613 |

#### Small benchmarks: the readings of the 21 tests of the addendum (`block[pred]`, ROC-AUC; Holm over the 21)

| version |  | against | synthetic | SKAB | NAB | in all |
|---|---|---|---|---|---|---|
| `intact-4od-jepa` | A | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `intact-4od-jepa [action]` | A | the default version `lejepa`, trained | behind | behind | not separated | 2 behind, 1 not separated |
| `intact-4od-jepa` | B | its zero-epoch control (that of `lewm`) | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `intact-4od-jepa [action]` | B | its zero-epoch control | not separated | not separated | not separated | 3 not separated |
| `intact-4od-jepa` | C | `lewm`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `intact-4od-jepa [action]` | C | `lewm`, trained | behind | behind | not separated | 2 behind, 1 not separated |
| `intact-4od-jepa [action]` | D | the default score of the version, trained | behind | not separated | not separated | 2 not separated, 1 behind |

#### Small benchmarks: the 21 tests in full

| test |  | A | B | where | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm, 21) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `intact-4od-jepa` | the default version `lejepa`, trained | synthetic | 15 | 0.931 / 0.941 | -0.011 [-0.026, +0.004] | 5 / 10 | 0.121 | 1.000 | not separated |
| 2 | A | `intact-4od-jepa` | the default version `lejepa`, trained | SKAB | 16 | 0.670 / 0.825 | -0.155 [-0.221, -0.091] | 3 / 13 | <0.001 | 0.012 | behind |
| 3 | A | `intact-4od-jepa` | the default version `lejepa`, trained | NAB | 7 | 0.617 / 0.628 | -0.011 [-0.077, +0.059] | 3 / 4 | 0.812 | 1.000 | not separated |
| 4 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | synthetic | 15 | 0.843 / 0.941 | -0.098 [-0.141, -0.054] | 1 / 14 | 0.001 | 0.017 | behind |
| 5 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | SKAB | 16 | 0.528 / 0.825 | -0.297 [-0.357, -0.235] | 0 / 16 | <0.001 | <0.001 | behind |
| 6 | A | `intact-4od-jepa [action]` | the default version `lejepa`, trained | NAB | 7 | 0.602 / 0.628 | -0.026 [-0.086, +0.033] | 2 / 5 | 0.688 | 1.000 | not separated |
| 7 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | synthetic | 15 | 0.931 / 0.799 | +0.132 [+0.078, +0.189] | 15 / 0 | <0.001 | 0.001 | training helps |
| 8 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | SKAB | 16 | 0.670 / 0.810 | -0.140 [-0.229, -0.051] | 4 / 12 | 0.011 | 0.143 | not separated |
| 9 | B | `intact-4od-jepa` | its zero-epoch control (that of `lewm`) | NAB | 7 | 0.617 / 0.661 | -0.043 [-0.140, +0.061] | 3 / 4 | 0.469 | 1.000 | not separated |
| 10 | B | `intact-4od-jepa [action]` | its zero-epoch control | synthetic | 15 | 0.843 / 0.861 | -0.017 [-0.072, +0.037] | 8 / 7 | 0.639 | 1.000 | not separated |
| 11 | B | `intact-4od-jepa [action]` | its zero-epoch control | SKAB | 16 | 0.528 / 0.491 | +0.037 [+0.009, +0.064] | 12 / 4 | 0.021 | 0.257 | not separated |
| 12 | B | `intact-4od-jepa [action]` | its zero-epoch control | NAB | 7 | 0.602 / 0.525 | +0.078 [-0.007, +0.170] | 5 / 2 | 0.156 | 1.000 | not separated |
| 13 | C | `intact-4od-jepa` | `lewm`, trained | synthetic | 15 | 0.931 / 0.933 | -0.003 [-0.007, +0.001] | 5 / 10 | 0.151 | 1.000 | not separated |
| 14 | C | `intact-4od-jepa` | `lewm`, trained | SKAB | 16 | 0.670 / 0.726 | -0.056 [-0.081, -0.034] | 0 / 16 | <0.001 | <0.001 | behind |
| 15 | C | `intact-4od-jepa` | `lewm`, trained | NAB | 7 | 0.617 / 0.622 | -0.005 [-0.022, +0.008] | 5 / 2 | 0.812 | 1.000 | not separated |
| 16 | C | `intact-4od-jepa [action]` | `lewm`, trained | synthetic | 15 | 0.843 / 0.933 | -0.090 [-0.127, -0.053] | 1 / 14 | <0.001 | 0.002 | behind |
| 17 | C | `intact-4od-jepa [action]` | `lewm`, trained | SKAB | 16 | 0.528 / 0.726 | -0.198 [-0.287, -0.115] | 3 / 13 | 0.001 | 0.018 | behind |
| 18 | C | `intact-4od-jepa [action]` | `lewm`, trained | NAB | 7 | 0.602 / 0.622 | -0.020 [-0.073, +0.036] | 3 / 4 | 0.578 | 1.000 | not separated |
| 19 | D | `intact-4od-jepa [action]` | the default score of the version, trained | synthetic | 15 | 0.843 / 0.931 | -0.087 [-0.124, -0.050] | 1 / 14 | <0.001 | 0.002 | behind |
| 20 | D | `intact-4od-jepa [action]` | the default score of the version, trained | SKAB | 16 | 0.528 / 0.670 | -0.142 [-0.243, -0.045] | 6 / 10 | 0.021 | 0.257 | not separated |
| 21 | D | `intact-4od-jepa [action]` | the default score of the version, trained | NAB | 7 | 0.602 / 0.617 | -0.015 [-0.060, +0.035] | 3 / 4 | 0.812 | 1.000 | not separated |

<!-- INTACT:END -->

### 7.24 `adajepa`: all of TSB-AD with three seeds, and the small benchmarks

<!-- ADA:BEGIN -->

*Added 2026-12-18.* The version of Section 4.16 was benchmarked like the versions before it, with three seeds from the start. It is trained exactly like `straight` and differs from it only while a series is scored: every new patch gives one update of the end of the predictor and of the per-patch encoder. So the stored runs of `straight` are this version with the adaptation switched off, and the comparison with them is the question of this section. Nothing here is a result about AdaJEPA: there are no actions and no planner, and a series is far longer than an episode of the paper.

**Setup.** The tests are in the addendum of 2026-12-18 for `adajepa` of `results/tsb_more_plan.md`, committed with the code before any benchmark run (commit f02c14f); the script that computes them was committed while the runs were going and before any measure of the version was read (commit 0e990f3). Score `pred`, VUS-PR on TSB-AD, two-sided Wilcoxon signed-rank test over series. The comparisons: (A) `adajepa` against the default version `lejepa`; (B) `adajepa` against `adajepa [e0]`, the run with zero epochs, which only learns while it scores; (C) `adajepa` against `straight`, the same fitted weights without the adaptation; (D) `adajepa [e0]` against `lewm [e0]`, the same untrained weights without the adaptation. With seed 42: 20 tests on the five lists and 8 on the two pooled sets (200 multivariate and 870 univariate series), a Holm correction each; the 8 use the same runs and are a second reading. With the seeds 0 and 1, on the pooled sets, a series counting with its mean over the two: 8 tests in four families, as for the versions before. On the three small groups, ROC-AUC, five seeds: 12 tests. No measure of detection quality had been computed for the version on any series before the plan. Every constant is as committed and nothing was tuned.

The runs differ from those of the other versions in three ways, all for their cost, and the plan names them. One update of one window takes about 16 ms on a GPU and 3 ms on one CPU core, so the network was fitted on a GPU, as for every version, and moved to the CPU for every pass that adapts. The `pred` and the `embed` score of a series were read from one adapting pass. The three long lists were run in four parts each. Three checks were made before the queue, with scores only. On six series the version without updates, fitted on a GPU, returned the stored scores of `straight` with every value identical, so (C) compares the same fitted weights. On one series of each tuning list, trained and with zero epochs, a second adapting pass returned the scores of the kept pass exactly. On the same four runs the class itself, which adapts on the GPU, differed from the benchmark's scores by 0.1 to 0.4 % of the range of the scores (Spearman correlation 0.9995 to 0.9999): the scores of this section are not those of the class on a GPU to the last digit. All 30 runs have every series and none failed; no score is outside the finite numbers in any run. Fitting and scoring took 42.5 hours in all (65 minutes, up to 56 processes at a time; five were stopped once when another job came to their GPU, and continued).

**Findings.**

1. **On the multivariate series the adaptation hurts, and all of that is one source dataset.** `adajepa` has 0.394 against 0.429 for `straight` with seed 42 and 0.393 against 0.424 with the seeds 0 and 1 (significant on the pooled set, not robust to sources; on neither multivariate list is it separated among the 20 tests). The 25 GHL series fall from 0.348 to 0.016, which is the level of the other versions there (default version 0.015). GHL is where `straight` has its lead over `lewm` on the multivariate series (Section 7.11), and the adaptation removes it. Without GHL the difference is +0.008 with both readings of the seeds and nothing separates the two (not in the plan). The adaptation also loses on Exathlon (0.835 against 0.899) and SVDB, and gains on SMAP (0.431 against 0.373), SMD, CATSv2 and on all 13 TAO series.
2. **On the univariate series the adaptation helps, and all of that is one source dataset as well.** 0.357 against 0.308 with seed 42 and 0.383 against 0.316 with the seeds 0 and 1 (significant, not robust to sources). Of the three univariate lists only the 472 further series show it (0.337 against 0.232); on the evaluation list and the tuning list `adajepa` is not separated from `straight` and its mean is lower (0.382 against 0.398, 0.378 against 0.396). The 259 YAHOO series rise from 0.240 to 0.415. Without YAHOO the difference is -0.003 and -0.004 and nothing separates the two (not in the plan). Beside YAHOO the adaptation gains on WSD (0.543 against 0.412), TODS, MSL, SMAP and SMD, and loses on the 29 univariate OPPORTUNITY series (0.145 against 0.571; 0.588 lower with the seeds 0 and 1), on Exathlon (0.767 against 0.878) and on UCR (0.059 against 0.076, lower on 146 of 228 series).
3. **Where it helps and where it hurts goes with the length of the anomalies** (no tests). In three groups of equal size by the mean length of an anomalous stretch, the difference to `straight` is +0.057, -0.018 and -0.142 on the multivariate and +0.160, +0.056 and -0.067 on the univariate series, from the shortest anomalies (up to 122 and up to 3 timestamps) to the longest. By the length of the series it is +0.046, -0.025 and -0.125, and +0.157, +0.032 and -0.040, from the shortest to the longest. Both go the way that was written down before the runs: a model that keeps learning from the series also learns from an anomaly while the anomaly lasts. But the length of a series and of its anomalies come with the source dataset (YAHOO: series of 1,680 timestamps at the median, with anomalies of single timestamps; GHL: 200,000 timestamps, with anomalous stretches of about 970), so these views do not separate the kind of anomaly from the dataset.
4. **Against the default version it is ahead on both sets with every seed, and not robustly.** 0.394 against 0.352 and 0.357 against 0.267 with seed 42, 0.393 against 0.352 and 0.383 against 0.266 with the seeds 0 and 1; none of the four intervals over sources excludes zero. On the lists it is ahead on the multivariate evaluation list and on the 472 further univariate series (0.337 against 0.177), and not separated on the other three (univariate evaluation list: 0.382 against 0.378).
5. **Training still matters for a network that learns while it scores.** The trained run is ahead of the run with zero epochs by 0.023 and 0.024 on the multivariate and by 0.126 and 0.110 on the univariate series; all four are robust to sources, and four of the five lists show it.
6. **On its own the adaptation does little.** An untrained network that only learns while it scores is not separated from the same network frozen on the multivariate series (0.372 against 0.371; 0.369 against 0.361) and is ahead of it by 0.013 and 0.035 on the univariate ones (significant, not robust to sources; on the lists only the 472 further series show it). It stays far below the trained runs. The updates while scoring do not replace the fit.
7. **All eight readings on the pooled sets repeat** between seed 42 and the seeds 0 and 1.
8. **Against the larger picture** (no tests). Among the 42 versions before it and itself, with the default `pred` score, the version has the highest mean on the univariate series (0.357 with seed 42, 0.375 over the three seeds; the highest before it were 0.348) and the fourth on the multivariate series (0.394; first is `straight`). The optional score `action` of `intact-4od-jepa`, which is not a default score, is higher on the univariate series (0.388 and 0.385). `adajepa` stays below PyOD's `TimeSeriesOD` with `KNN` (0.452 and 0.404), below the default version with `score='window'` (0.472 and 0.459) and, on the univariate series, below the Gaussian on raw patches without a network (0.508). Its `embed` score is a little below that of `straight` (0.359 against 0.366 and 0.443 against 0.452).
9. **On the small benchmarks the adaptation hurts on two groups of three.** On the synthetic series `adajepa` is behind `straight` (0.864 against 0.894, on all 15 series) and on SKAB far behind it (0.368 against 0.632); on NAB the two are not separated (0.676 against 0.622). A ROC-AUC below 0.5 means that on SKAB the anomalous stretches get lower scores than the rest; with zero epochs the same happens (0.318 against 0.810 for the frozen network). Why the order turns around was not looked into. Every SKAB series has one anomalous stretch of about 400 of its 1,150 timestamps, a change of operation that lasts, which is the case of finding 3. Against the default version the version is behind on the synthetic series (0.941) and on SKAB (0.825). Training is not separated from zero epochs in any group.
10. **Cost.** Scoring all 1070 series took 6.0 hours against 0.3 for `straight`, 19 times as long, and the fit 1.9 hours against 0.9, because `fit` scores the training part with an adapting pass for its threshold. These are sums over the runs, with the adapting passes on one CPU core each.

**What this means.**

* Adaptation while scoring is not a general gain for this detector. On each set its whole effect is one source dataset: YAHOO up on the univariate series, GHL down on the multivariate ones. Elsewhere it gains on some sources and loses on others, and loses most where an anomaly is a change that lasts (GHL, OPPORTUNITY, SKAB).
* The highest `pred` mean on the univariate series is, like the univariate leads of `strokejepa`, of the score `action` of `intact-4od-jepa` and of the versions of Sections 7.18 and 7.19, a lead on YAHOO and WSD that does not hold when the source datasets are resampled.
* The default version and the default score of the detector are unchanged, as the plan says. The version is behind the default version on the synthetic series and on SKAB, and scoring costs 19 times as much as for `straight`.
* A property of the update that may matter for long series, not tested: the step is the first step of a newly made Adam, which moves every adapted weight by about its rate whatever the size of the error (5e-4 for the end of the predictor, 1e-5 for the encoder). An episode of the paper has at most 30 such steps. A series here has up to 90,000, and nothing pulls the weights back within it.
* The limits: one training budget of 10 epochs; the rates, the number of steps, the buffer, what is adapted and how often are the paper's values for short episodes and were not varied; the fits ran on GPUs and the updates on a CPU, where the class on a GPU gives slightly different scores; all five TSB-AD lists had been used by earlier sections, although nothing about the version was chosen on them. Findings 3, 8 and 10 and the statements about single source datasets in findings 1 and 2 are not planned tests, and the table with one source dataset left out was added after the results were read.

Coverage: the version trained and with zero epochs, both with adaptation, with the seeds 42, 0 and 1 on 5 lists (1070 series), 30 runs; every run has every series; series with an error: 0; fitting and scoring took 42.5 hours in all (the fits on shared GPUs, the passes that adapt on one CPU core each); largest GPU memory of a run 0.2 GB.

No run has a `pred` score that is not finite.

#### Mean VUS-PR with seed 42, trained / zero epochs, per list and for the two sets pooled. The rows of `lejepa` and `straight` are the stored runs; the zero-epoch run of `straight` is that of `lewm`, the untrained network without adaptation. The three reference rows are from Sections 7.10, 7.16 and 7.14

| version | score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 | 0.352 / 0.347 | 0.267 / 0.235 |
| lejepa (default) | `embed` | 0.353 / 0.352 | 0.373 / 0.375 | 0.461 / 0.467 | 0.449 / 0.459 | 0.432 / 0.435 | 0.355 / 0.355 | 0.445 / 0.449 |
| lejepa (default) | `combined` | 0.352 / 0.351 | 0.368 / 0.368 | 0.455 / 0.458 | 0.443 / 0.447 | 0.401 / 0.403 | 0.354 / 0.353 | 0.425 / 0.427 |
| straight | `pred` | 0.427 / 0.369 | 0.444 / 0.391 | 0.398 / 0.309 | 0.396 / 0.304 | 0.232 / 0.143 | 0.429 / 0.371 | 0.308 / 0.219 |
| straight | `embed` | 0.364 / 0.366 | 0.389 / 0.388 | 0.468 / 0.472 | 0.435 / 0.437 | 0.442 / 0.442 | 0.366 / 0.368 | 0.452 / 0.454 |
| straight | `combined` | 0.381 / 0.373 | 0.404 / 0.396 | 0.484 / 0.473 | 0.452 / 0.439 | 0.443 / 0.436 | 0.383 / 0.376 | 0.460 / 0.451 |
| adajepa | `pred` | 0.395 / 0.371 | 0.390 / 0.377 | 0.382 / 0.291 | 0.378 / 0.283 | 0.337 / 0.182 | 0.394 / 0.372 | 0.357 / 0.232 |
| adajepa | `embed` | 0.357 / 0.357 | 0.381 / 0.378 | 0.456 / 0.454 | 0.417 / 0.419 | 0.436 / 0.431 | 0.359 / 0.359 | 0.443 / 0.440 |
| adajepa | `combined` | 0.374 / 0.367 | 0.389 / 0.382 | 0.465 / 0.454 | 0.434 / 0.418 | 0.440 / 0.431 | 0.375 / 0.368 | 0.450 / 0.439 |
| no network (raw patches) | `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |
| default version, score `window` | `window` | 0.465 | 0.537 | 0.585 | 0.535 | 0.357 | 0.472 | 0.459 |
| PyOD `TimeSeriesOD` with `KNN` |  | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 | 0.452 | 0.404 |

#### Seed 42: the readings of the 20 tests of the addendum, per comparison and list (`pred`, VUS-PR; two-sided Wilcoxon signed-rank over series, Holm over the 20)

|  | A | against | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | in all |
|---|---|---|---|---|---|---|---|---|
| A | `adajepa` | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | ahead | 3 not separated, 2 ahead |
| B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | training helps | not separated | training helps | training helps | training helps | 4 training helps, 1 not separated |
| C | `adajepa` | `straight`: the same fitted weights, no adaptation | not separated | not separated | not separated | not separated | adaptation helps | 4 not separated, 1 adaptation helps |
| D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | not separated | not separated | not separated | not separated | adaptation helps | 4 not separated, 1 adaptation helps |

#### Seed 42: the 20 tests in full (CI: bootstrap over series)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 20) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `adajepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.395 / 0.351 | +0.044 [+0.022, +0.067] | 122 / 58 | <0.001 | <0.001 | ahead |
| 2 | A | `adajepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.390 / 0.363 | +0.027 [-0.009, +0.065] | 14 / 6 | 0.090 | 0.807 | not separated |
| 3 | A | `adajepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.382 / 0.378 | +0.004 [-0.029, +0.036] | 204 / 143 | 0.012 | 0.146 | not separated |
| 4 | A | `adajepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.378 / 0.337 | +0.042 [-0.037, +0.121] | 27 / 20 | 0.153 | 1.000 | not separated |
| 5 | A | `adajepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.337 / 0.177 | +0.160 [+0.132, +0.189] | 341 / 126 | <0.001 | <0.001 | ahead |
| 6 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | M-Eva | 180 | 0.395 / 0.371 | +0.024 [+0.016, +0.032] | 140 / 39 | <0.001 | <0.001 | training helps |
| 7 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | M-Tuning | 20 | 0.390 / 0.377 | +0.013 [-0.010, +0.039] | 14 / 6 | 0.189 | 1.000 | not separated |
| 8 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | U-Eva | 350 | 0.382 / 0.291 | +0.091 [+0.073, +0.109] | 303 / 42 | <0.001 | <0.001 | training helps |
| 9 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | U-Tuning | 48 | 0.378 / 0.283 | +0.095 [+0.047, +0.149] | 37 / 9 | <0.001 | <0.001 | training helps |
| 10 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | U-Rest | 472 | 0.337 / 0.182 | +0.154 [+0.133, +0.178] | 413 / 38 | <0.001 | <0.001 | training helps |
| 11 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | M-Eva | 180 | 0.395 / 0.427 | -0.033 [-0.060, -0.006] | 73 / 106 | 0.019 | 0.214 | not separated |
| 12 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | M-Tuning | 20 | 0.390 / 0.444 | -0.053 [-0.113, -0.005] | 6 / 14 | 0.048 | 0.484 | not separated |
| 13 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | U-Eva | 350 | 0.382 / 0.398 | -0.016 [-0.040, +0.009] | 168 / 178 | 0.255 | 1.000 | not separated |
| 14 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | U-Tuning | 48 | 0.378 / 0.396 | -0.018 [-0.074, +0.034] | 21 / 25 | 0.756 | 1.000 | not separated |
| 15 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | U-Rest | 472 | 0.337 / 0.232 | +0.105 [+0.081, +0.129] | 298 / 160 | <0.001 | <0.001 | adaptation helps |
| 16 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | M-Eva | 180 | 0.371 / 0.369 | +0.002 [-0.016, +0.021] | 80 / 99 | 0.536 | 1.000 | not separated |
| 17 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | M-Tuning | 20 | 0.377 / 0.391 | -0.013 [-0.033, +0.003] | 6 / 14 | 0.165 | 1.000 | not separated |
| 18 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | U-Eva | 350 | 0.291 / 0.309 | -0.018 [-0.039, +0.003] | 170 / 175 | 0.390 | 1.000 | not separated |
| 19 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | U-Tuning | 48 | 0.283 / 0.304 | -0.020 [-0.083, +0.032] | 24 / 22 | 0.781 | 1.000 | not separated |
| 20 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | U-Rest | 472 | 0.182 / 0.143 | +0.039 [+0.025, +0.053] | 297 / 164 | <0.001 | <0.001 | adaptation helps |

#### Seed 42: the 8 tests on the two pooled sets (`pred`, VUS-PR; Holm over the 8; first CI: bootstrap over series, second: over source datasets and the series within each). The same runs as the 20, so a second reading of them

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 8) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `adajepa` | the default version `lejepa`, trained | M (200) | 200 | 0.394 / 0.352 | +0.042 [+0.022, +0.063] | 136 / 64 | <0.001 | <0.001 | ahead | [-0.002, +0.088] | no |
| 2 | A | `adajepa` | the default version `lejepa`, trained | U (870) | 870 | 0.357 / 0.267 | +0.091 [+0.070, +0.112] | 572 / 289 | <0.001 | <0.001 | ahead | [-0.053, +0.181] | no |
| 3 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | M (200) | 200 | 0.394 / 0.372 | +0.023 [+0.015, +0.030] | 154 / 45 | <0.001 | <0.001 | training helps | [+0.009, +0.039] | yes |
| 4 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | U (870) | 870 | 0.357 / 0.232 | +0.126 [+0.111, +0.140] | 753 / 89 | <0.001 | <0.001 | training helps | [+0.044, +0.193] | yes |
| 5 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | M (200) | 200 | 0.394 / 0.429 | -0.035 [-0.060, -0.010] | 79 / 120 | 0.005 | 0.010 | adaptation hurts | [-0.126, +0.036] | no |
| 6 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | U (870) | 870 | 0.357 / 0.308 | +0.050 [+0.033, +0.067] | 487 / 363 | <0.001 | <0.001 | adaptation helps | [-0.058, +0.127] | no |
| 7 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | M (200) | 200 | 0.372 / 0.371 | +0.001 [-0.016, +0.018] | 86 / 113 | 0.319 | 0.319 | not separated | [-0.026, +0.026] | no |
| 8 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | U (870) | 870 | 0.232 / 0.219 | +0.013 [+0.001, +0.025] | 491 / 361 | <0.001 | <0.001 | adaptation helps | [-0.052, +0.081] | no |

#### The seeds 0 and 1: the 8 tests on the two pooled sets, a series counting with its mean over the two seeds (`pred`, VUS-PR; (A2), (B2), (C2) and (D2) are families of their own with a Holm correction each; intervals as above)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, per family) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A2 | `adajepa` | the default version `lejepa`, trained | M (200) | 200 | 0.393 / 0.352 | +0.041 [+0.020, +0.061] | 134 / 66 | <0.001 | <0.001 | ahead | [-0.003, +0.087] | no |
| 2 | A2 | `adajepa` | the default version `lejepa`, trained | U (870) | 870 | 0.383 / 0.266 | +0.117 [+0.095, +0.139] | 610 / 251 | <0.001 | <0.001 | ahead | [-0.042, +0.216] | no |
| 3 | B2 | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | M (200) | 200 | 0.393 / 0.369 | +0.024 [+0.017, +0.032] | 157 / 43 | <0.001 | <0.001 | training helps | [+0.010, +0.040] | yes |
| 4 | B2 | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | U (870) | 870 | 0.383 / 0.273 | +0.110 [+0.098, +0.123] | 728 / 106 | <0.001 | <0.001 | training helps | [+0.045, +0.160] | yes |
| 5 | C2 | `adajepa` | `straight`: the same fitted weights, no adaptation | M (200) | 200 | 0.393 / 0.424 | -0.031 [-0.055, -0.007] | 83 / 117 | 0.027 | 0.027 | adaptation hurts | [-0.116, +0.037] | no |
| 6 | C2 | `adajepa` | `straight`: the same fitted weights, no adaptation | U (870) | 870 | 0.383 / 0.316 | +0.067 [+0.048, +0.087] | 507 / 351 | <0.001 | <0.001 | adaptation helps | [-0.078, +0.168] | no |
| 7 | D2 | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | M (200) | 200 | 0.369 / 0.361 | +0.008 [-0.010, +0.025] | 89 / 110 | 0.675 | 0.675 | not separated | [-0.021, +0.037] | no |
| 8 | D2 | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | U (870) | 870 | 0.273 / 0.238 | +0.035 [+0.018, +0.053] | 482 / 383 | <0.001 | <0.001 | adaptation helps | [-0.082, +0.104] | no |

#### Not tested: the readings on the pooled sets with seed 42 and with the seeds 0 and 1 (8 of 8 repeated)

| comparison | A | where | reading with seed 42 | reading with the seeds 0 and 1 | repeated |
|---|---|---|---|---|---|
| A | `adajepa` | M (200) | ahead | ahead | yes |
| A | `adajepa` | U (870) | ahead | ahead | yes |
| B | `adajepa` | M (200) | training helps | training helps | yes |
| B | `adajepa` | U (870) | training helps | training helps | yes |
| C | `adajepa` | M (200) | adaptation hurts | adaptation hurts | yes |
| C | `adajepa` | U (870) | adaptation helps | adaptation helps | yes |
| D | `adajepa [e0]` | M (200) | not separated | not separated | yes |
| D | `adajepa [e0]` | U (870) | adaptation helps | adaptation helps | yes |

#### Not tested: mean VUS-PR of `pred` on the two pooled sets with each seed

| run | M (200), seed 42 | M (200), seed 0 | M (200), seed 1 | M (200), mean of three | U (870), seed 42 | U (870), seed 0 | U (870), seed 1 | U (870), mean of three |
|---|---|---|---|---|---|---|---|---|
| `lejepa` (default) | 0.352 | 0.353 | 0.352 | 0.352 | 0.267 | 0.266 | 0.266 | 0.266 |
| `lejepa [e0]` | 0.347 | 0.348 | 0.348 | 0.348 | 0.235 | 0.236 | 0.239 | 0.237 |
| `straight` | 0.429 | 0.424 | 0.425 | 0.426 | 0.308 | 0.329 | 0.303 | 0.313 |
| `lewm [e0]` | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| `adajepa` | 0.394 | 0.394 | 0.393 | 0.393 | 0.357 | 0.387 | 0.379 | 0.375 |
| `adajepa [e0]` | 0.372 | 0.368 | 0.370 | 0.370 | 0.232 | 0.270 | 0.276 | 0.259 |

#### Not tested: place of `adajepa` among the 42 trained versions before it and itself, score `pred`, the two pooled sets (mean VUS-PR, place). Not among them, because it is not a default score: `intact-4od-jepa` with `pred_score='action'`, 0.388 on the univariate set with seed 42 and 0.385 as the mean of the three seeds (Section 7.23)

| by | M (200) | U (870) |
|---|---|---|
| seed 42 | 0.394, 4 of 43 (first: straight 0.429; `lejepa` 20., `straight` 1.) | 0.357, 1 of 43 (first: adajepa 0.357; `lejepa` 23., `straight` 9.) |
| mean of the seeds 42, 0 and 1 | 0.393, 4 of 43 (first: straight 0.426; `lejepa` 20., `straight` 1.) | 0.375, 1 of 43 (first: adajepa 0.375; `lejepa` 24., `straight` 9.) |

#### Not tested: time to fit and to score the runs with seed 42 on all five lists (rough figures: shared GPUs, and many runs at a time on the CPU). For `adajepa` the fit includes the adapting pass over the training part that gives the threshold, and both passes that adapt run on one CPU core; the other versions are scored on the GPU

| run | series | fitting, hours | scoring, hours | both, seconds per series | largest GPU memory, GB |
|---|---|---|---|---|---|
| `lejepa` | 1070 | 1.87 | 0.74 | 8.8 | 0.58 |
| `straight` | 1070 | 0.90 | 0.32 | 4.1 | 0.45 |
| `adajepa` | 1070 | 1.91 | 6.02 | 26.7 | 0.23 |
| `adajepa [e0]` | 1070 | 0.88 | 5.84 | 22.6 | 0.19 |

#### Not tested: mean VUS-PR of `pred` per source dataset, seed 42, all 200 multivariate series (the lists pooled)

| dataset | series | lejepa | straight | adajepa | lewm [e0] | adajepa [e0] | (C): adajepa − straight | adajepa / straight better |
|---|---|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.244 | 0.216 | 0.160 | 0.181 | -0.028 | 9 / 22 |
| Exathlon | 27 | 0.898 | 0.899 | 0.835 | 0.899 | 0.839 | -0.064 | 4 / 23 |
| SMAP | 27 | 0.286 | 0.373 | 0.431 | 0.380 | 0.387 | +0.058 | 17 / 10 |
| GHL | 25 | 0.015 | 0.348 | 0.016 | 0.022 | 0.007 | -0.333 | 1 / 24 |
| SMD | 22 | 0.434 | 0.450 | 0.498 | 0.454 | 0.489 | +0.047 | 15 / 7 |
| MSL | 16 | 0.399 | 0.439 | 0.474 | 0.430 | 0.456 | +0.035 | 6 / 9 |
| MITDB | 13 | 0.074 | 0.113 | 0.092 | 0.080 | 0.076 | -0.021 | 3 / 10 |
| TAO | 13 | 0.841 | 0.858 | 0.888 | 0.869 | 0.866 | +0.030 | 13 / 0 |
| OPPORTUNITY | 8 | 0.128 | 0.132 | 0.120 | 0.131 | 0.119 | -0.012 | 3 / 5 |
| CATSv2 | 6 | 0.161 | 0.136 | 0.269 | 0.119 | 0.139 | +0.133 | 5 / 1 |
| LTDB | 5 | 0.295 | 0.360 | 0.344 | 0.304 | 0.281 | -0.016 | 1 / 4 |
| SWaT | 2 | 0.357 | 0.403 | 0.328 | 0.382 | 0.298 | -0.075 | 0 / 2 |
| CreditCard | 1 | 0.123 | 0.095 | 0.101 | 0.092 | 0.100 | +0.005 | 1 / 0 |
| PSM | 1 | 0.197 | 0.274 | 0.203 | 0.235 | 0.246 | -0.070 | 0 / 1 |
| Genesis | 1 | 0.030 | 0.020 | 0.018 | 0.008 | 0.012 | -0.002 | 0 / 1 |
| GECCO | 1 | 0.039 | 0.329 | 0.709 | 0.037 | 0.653 | +0.380 | 1 / 0 |
| Daphnet | 1 | 0.438 | 0.415 | 0.308 | 0.469 | 0.316 | -0.107 | 0 / 1 |
| all | 200 | 0.352 | 0.429 | 0.394 | 0.371 | 0.372 | -0.035 | 79 / 120 |

#### Not tested: mean VUS-PR of `pred` per source dataset, seed 42, all 870 univariate series (the lists pooled)

| dataset | series | lejepa | straight | adajepa | lewm [e0] | adajepa [e0] | (C): adajepa − straight | adajepa / straight better |
|---|---|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.240 | 0.415 | 0.226 | 0.228 | +0.174 | 194 / 55 |
| UCR | 228 | 0.036 | 0.076 | 0.059 | 0.031 | 0.026 | -0.016 | 82 / 146 |
| WSD | 111 | 0.265 | 0.412 | 0.543 | 0.072 | 0.261 | +0.131 | 84 / 20 |
| SMD | 38 | 0.506 | 0.681 | 0.739 | 0.348 | 0.464 | +0.057 | 27 / 11 |
| Exathlon | 32 | 0.923 | 0.878 | 0.767 | 0.882 | 0.756 | -0.111 | 9 / 23 |
| OPPORTUNITY | 29 | 0.804 | 0.571 | 0.145 | 0.519 | 0.135 | -0.426 | 2 / 27 |
| NAB | 28 | 0.276 | 0.307 | 0.289 | 0.291 | 0.222 | -0.018 | 13 / 15 |
| Stock | 20 | 0.719 | 0.690 | 0.711 | 0.700 | 0.689 | +0.021 | 19 / 1 |
| SVDB | 20 | 0.128 | 0.233 | 0.206 | 0.122 | 0.122 | -0.027 | 5 / 15 |
| SMAP | 19 | 0.448 | 0.485 | 0.566 | 0.398 | 0.447 | +0.081 | 13 / 6 |
| IOPS | 17 | 0.375 | 0.371 | 0.320 | 0.147 | 0.253 | -0.051 | 7 / 8 |
| TODS | 15 | 0.487 | 0.500 | 0.592 | 0.456 | 0.504 | +0.092 | 13 / 2 |
| NEK | 9 | 0.947 | 0.938 | 0.941 | 0.921 | 0.916 | +0.002 | 4 / 4 |
| MSL | 9 | 0.388 | 0.415 | 0.503 | 0.337 | 0.387 | +0.088 | 7 / 2 |
| MGAB | 9 | 0.008 | 0.072 | 0.036 | 0.005 | 0.005 | -0.036 | 0 / 9 |
| LTDB | 9 | 0.316 | 0.377 | 0.338 | 0.332 | 0.311 | -0.038 | 2 / 7 |
| MITDB | 8 | 0.101 | 0.155 | 0.140 | 0.105 | 0.107 | -0.014 | 2 / 6 |
| SED | 3 | 0.048 | 0.118 | 0.047 | 0.048 | 0.043 | -0.070 | 0 / 3 |
| TAO | 3 | 0.911 | 0.886 | 0.905 | 0.896 | 0.893 | +0.019 | 3 / 0 |
| CATSv2 | 1 | 0.259 | 0.389 | 0.363 | 0.175 | 0.285 | -0.026 | 0 / 1 |
| SWaT | 1 | 0.428 | 0.430 | 0.165 | 0.294 | 0.144 | -0.264 | 0 / 1 |
| Daphnet | 1 | 0.462 | 0.450 | 0.451 | 0.243 | 0.441 | +0.002 | 1 / 0 |
| Power | 1 | 0.074 | 0.088 | 0.076 | 0.165 | 0.071 | -0.011 | 0 / 1 |
| all | 870 | 0.267 | 0.308 | 0.357 | 0.219 | 0.232 | +0.050 | 487 / 363 |

#### Not in the plan, added after the results were read: (C) with one source dataset left out, for the two source datasets that move the sum of the differences most (`pred`, mean difference in VUS-PR, `adajepa` minus `straight`; the p-values are of a two-sided Wilcoxon signed-rank test, not corrected, and belong to no family of the plan)

| set | seeds | (C) on all series | left out | its series | (C) on its series | (C) on the other series | adajepa / straight better on the others | p on the others (not corrected) |
|---|---|---|---|---|---|---|---|---|
| M (200) | seed 42 | -0.035 | GHL | 25 | -0.333 | +0.008 | 78 / 96 | 0.701 |
| M (200) | seed 42 | -0.035 | Exathlon | 27 | -0.064 | -0.030 | 75 / 97 | 0.062 |
| M (200) | the seeds 0 and 1 | -0.031 | GHL | 25 | -0.308 | +0.008 | 82 / 93 | 0.746 |
| M (200) | the seeds 0 and 1 | -0.031 | Exathlon | 27 | -0.062 | -0.026 | 81 / 92 | 0.188 |
| U (870) | seed 42 | +0.050 | YAHOO | 259 | +0.174 | -0.003 | 293 / 308 | 0.804 |
| U (870) | seed 42 | +0.050 | WSD | 111 | +0.131 | +0.038 | 403 / 343 | <0.001 |
| U (870) | the seeds 0 and 1 | +0.067 | YAHOO | 259 | +0.236 | -0.004 | 313 / 289 | 0.153 |
| U (870) | the seeds 0 and 1 | +0.067 | OPPORTUNITY | 29 | -0.588 | +0.090 | 506 / 323 | <0.001 |

#### Not tested: (C) by the length of the series (timestamps), in three groups of equal size per set (seed 42, `pred`, mean VUS-PR)

| set | group | from | to | series | `straight` | `adajepa` | (C): adajepa − straight | adajepa / straight better |
|---|---|---|---|---|---|---|---|---|
| M (200) | lowest third | 1,096 | 23,687 | 67 | 0.462 | 0.508 | +0.046 | 42 / 24 |
| M (200) | middle third | 23,689 | 150,000 | 66 | 0.570 | 0.546 | -0.025 | 20 / 46 |
| M (200) | highest third | 150,000 | 650,000 | 67 | 0.257 | 0.131 | -0.125 | 17 / 50 |
| U (870) | lowest third | 1,000 | 4,031 | 290 | 0.271 | 0.428 | +0.157 | 209 / 70 |
| U (870) | middle third | 4,031 | 20,000 | 290 | 0.342 | 0.374 | +0.032 | 180 / 103 |
| U (870) | highest third | 20,000 | 900,000 | 290 | 0.309 | 0.270 | -0.040 | 98 / 190 |

#### Not tested: (C) by the share of anomalous timestamps, in three groups of equal size per set (seed 42, `pred`, mean VUS-PR)

| set | group | from | to | series | `straight` | `adajepa` | (C): adajepa − straight | adajepa / straight better |
|---|---|---|---|---|---|---|---|---|
| M (200) | lowest third | 0.0016 | 0.0179 | 67 | 0.326 | 0.256 | -0.070 | 23 / 43 |
| M (200) | middle third | 0.0187 | 0.0628 | 66 | 0.332 | 0.322 | -0.009 | 28 / 38 |
| M (200) | highest third | 0.0628 | 0.3156 | 67 | 0.628 | 0.603 | -0.025 | 28 / 39 |
| U (870) | lowest third | 0.0000 | 0.0033 | 290 | 0.172 | 0.272 | +0.100 | 157 / 114 |
| U (870) | middle third | 0.0033 | 0.0098 | 290 | 0.279 | 0.372 | +0.093 | 201 / 89 |
| U (870) | highest third | 0.0099 | 0.3156 | 290 | 0.473 | 0.429 | -0.044 | 129 / 160 |

#### Not tested: (C) by the mean length of an anomalous stretch (timestamps; not named in the addendum, added before any measure was read), in three groups of equal size per set (seed 42, `pred`, mean VUS-PR)

| set | group | from | to | series | `straight` | `adajepa` | (C): adajepa − straight | adajepa / straight better |
|---|---|---|---|---|---|---|---|---|
| M (200) | lowest third | 1 | 122 | 67 | 0.469 | 0.525 | +0.057 | 47 / 19 |
| M (200) | middle third | 125 | 524 | 66 | 0.265 | 0.247 | -0.018 | 20 / 46 |
| M (200) | highest third | 532 | 18,610 | 67 | 0.551 | 0.409 | -0.142 | 12 / 55 |
| U (870) | lowest third | 1 | 3 | 290 | 0.267 | 0.427 | +0.160 | 226 / 53 |
| U (870) | middle third | 3 | 100 | 290 | 0.302 | 0.358 | +0.056 | 163 / 118 |
| U (870) | highest third | 101 | 1,876 | 290 | 0.354 | 0.287 | -0.067 | 98 / 192 |

#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero epochs; the zero-epoch run of `straight` is that of `lewm`

| version | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| straight | 0.894 / 0.799 | 0.938 / 0.943 | 0.936 / 0.888 | 0.632 / 0.810 | 0.756 / 0.873 | 0.701 / 0.868 | 0.622 / 0.661 | 0.646 / 0.642 | 0.665 / 0.662 |
| adajepa | 0.864 / 0.830 | 0.938 / 0.939 | 0.926 / 0.905 | 0.368 / 0.318 | 0.793 / 0.887 | 0.624 / 0.753 | 0.676 / 0.586 | 0.659 / 0.670 | 0.691 / 0.664 |

#### Small benchmarks: the readings of the 12 tests of the addendum (`block[pred]`, ROC-AUC; Holm over the 12)

|  | A | against | synthetic | SKAB | NAB | in all |
|---|---|---|---|---|---|---|
| A | `adajepa` | the default version `lejepa`, trained | behind | behind | not separated | 2 behind, 1 not separated |
| B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | not separated | not separated | not separated | 3 not separated |
| C | `adajepa` | `straight`: the same fitted weights, no adaptation | adaptation hurts | adaptation hurts | not separated | 2 adaptation hurts, 1 not separated |
| D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | not separated | adaptation hurts | not separated | 2 not separated, 1 adaptation hurts |

#### Small benchmarks: the 12 tests in full

| test |  | A | B | where | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm, 12) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `adajepa` | the default version `lejepa`, trained | synthetic | 15 | 0.864 / 0.941 | -0.077 [-0.098, -0.053] | 1 / 14 | <0.001 | 0.003 | behind |
| 2 | A | `adajepa` | the default version `lejepa`, trained | SKAB | 16 | 0.368 / 0.825 | -0.457 [-0.502, -0.412] | 0 / 16 | <0.001 | <0.001 | behind |
| 3 | A | `adajepa` | the default version `lejepa`, trained | NAB | 7 | 0.676 / 0.628 | +0.048 [-0.024, +0.121] | 4 / 3 | 0.375 | 0.908 | not separated |
| 4 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | synthetic | 15 | 0.864 / 0.830 | +0.034 [-0.006, +0.079] | 6 / 9 | 0.599 | 0.908 | not separated |
| 5 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | SKAB | 16 | 0.368 / 0.318 | +0.050 [+0.000, +0.104] | 10 / 6 | 0.193 | 0.781 | not separated |
| 6 | B | `adajepa` | `adajepa [e0]`: zero epochs, with adaptation | NAB | 7 | 0.676 / 0.586 | +0.090 [+0.020, +0.157] | 5 / 2 | 0.078 | 0.547 | not separated |
| 7 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | synthetic | 15 | 0.864 / 0.894 | -0.030 [-0.040, -0.021] | 0 / 15 | <0.001 | <0.001 | adaptation hurts |
| 8 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | SKAB | 16 | 0.368 / 0.632 | -0.264 [-0.346, -0.178] | 2 / 14 | <0.001 | 0.003 | adaptation hurts |
| 9 | C | `adajepa` | `straight`: the same fitted weights, no adaptation | NAB | 7 | 0.676 / 0.622 | +0.054 [+0.014, +0.098] | 5 / 2 | 0.109 | 0.656 | not separated |
| 10 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | synthetic | 15 | 0.830 / 0.799 | +0.031 [+0.003, +0.060] | 8 / 7 | 0.303 | 0.908 | not separated |
| 11 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | SKAB | 16 | 0.318 / 0.810 | -0.492 [-0.539, -0.442] | 0 / 16 | <0.001 | <0.001 | adaptation hurts |
| 12 | D | `adajepa [e0]` | `lewm [e0]`: the same untrained weights, no adaptation | NAB | 7 | 0.586 / 0.661 | -0.075 [-0.167, +0.012] | 2 / 5 | 0.156 | 0.781 | not separated |

<!-- ADA:END -->

### 7.25 `rewm`, `migreg`, `apjepa` and `phasejepa`: all of TSB-AD with three seeds, and the small benchmarks

<!-- LATE:BEGIN -->

*Added 2026-12-25.* The four versions of Section 4.17 were benchmarked like the versions before them, with three seeds from the start. `rewm` and `migreg` are `lewm` with one thing added or replaced, so the stored runs of `lewm` are their reference. `apjepa` and `phasejepa` have networks of their own. `phasejepa` is read twice: with the detector's `pred` score and with the anomaly score of its paper (`phasejepa [paper]`), from the same network after the same training. Nothing here is a result about ReWorldModel, MIGReg, AP-JEPA or PhaseJEPA as their papers use them: there are no actions and no planner, three of the four were made for images, and PhaseJEPA is here without its second loss and with an encoder, a stretch length and a curriculum of this library.

**Setup.** The tests are in the addendum of 2026-12-24 of `results/tsb_more_plan.md`, committed with the code before any benchmark run (commit 956171b); the script that computes them was committed while the runs were going and before any measure of the versions was read (commit 9d041e8). Score `pred`, VUS-PR on TSB-AD, two-sided Wilcoxon signed-rank test over series. The comparisons, for each of the five readings: (A) against the default version `lejepa`; (B) against its own run with zero epochs, which for `rewm` and `migreg` is that of `lewm`; (C) against `lewm`, trained; and (C') `migreg` against `subjepa`, the version with random subspaces that MIGReg sets out to improve; (D) `phasejepa [paper]` against `phasejepa`. With seed 42: 85 tests on the five lists and 34 on the two pooled sets (200 multivariate and 870 univariate series), a Holm correction each; the 34 use the same runs and are a second reading. With the seeds 0 and 1, on the pooled sets, a series counting with its mean over the two: 34 tests in four families, as for the versions before. On the three small groups, ROC-AUC, five seeds: 51 tests. Every constant is as committed and nothing was tuned.

More had been seen before the plan than for the versions before, and the addendum lists it. While the four were written, ROC-AUC values on series of the generator of the synthetic group were printed, and the losses of `apjepa` and `phasejepa` were changed after diagnostics on such series (Section 4.17). So the synthetic group is not unseen for these versions. No measure had been computed on TSB-AD, SKAB or NAB.

All 120 runs (the eight runs of a seed on each of the five lists) have every series and none failed; no score is outside the finite numbers in any run. Before the queue every reading was run on one series of each tuning list, trained and with zero epochs, with scores only; three fits with one seed on a GPU returned the same scores to the last digit for each version. The queue took 6.2 hours with up to 28 processes at a time on four GPUs; fitting and scoring add up to 23.8 hours over the runs. The two readings of `phasejepa` were fitted in separate runs, and their `embed` measures agree on every series, so (D) compares two scores of one network.

**Findings.**

1. **`apjepa` has the highest `pred` mean of all versions on the univariate series with seed 42, through two source datasets, and most of it is there without training.** 0.373 against 0.267 for the default version with seed 42 and 0.375 against 0.266 with the seeds 0 and 1 (significant, not robust to sources). Of the three univariate lists only the 472 further series show it (0.340 against 0.177); on the evaluation list (0.413 against 0.378) and the tuning list (0.413 against 0.337) the two are not separated. The 259 YAHOO series rise from 0.215 to 0.461 and the 111 WSD series from 0.265 to 0.549. Without these two sources the difference on the other 500 series is -0.005 with seed 42 and +0.002 with the seeds 0 and 1, and nothing separates the two versions (not in the plan). `apjepa` loses on the 29 univariate OPPORTUNITY series (0.477 against 0.804) and on Exathlon (0.835 against 0.923), and is level on UCR (0.035 against 0.036). Its run with zero epochs, a random encoder whose coefficients are fitted in closed form, has 0.348 and 0.364: training adds 0.025 with seed 42 (robust to sources) and 0.011 with the seeds 0 and 1 (not robust). On YAHOO the untrained network already has 0.431. The lead comes with the form of the score, the change of an embedding from one patch to the next, and not with what training learns.
2. **On the multivariate series `apjepa` is ahead of the default version and behind `lewm`.** 0.371 against 0.352 with both readings of the seeds (significant and robust to sources; on the lists the evaluation list shows it). Against `lewm` it has 0.371 against 0.392 and 0.390 (significant, not robust). Training adds 0.004 and 0.006 (significant, not robust).
3. **`migreg` cannot be told from `lewm`.** The differences on the pooled sets are -0.000 and -0.001 with seed 42 and +0.001 and +0.000 with the seeds 0 and 1; no list and no set separates the two. Replacing SIGReg by the test in rotated subspaces gives the same detector under this budget. Against the default version `migreg` therefore reads as `lewm` does: ahead on the multivariate series (0.392 against 0.352, robust to sources) and on the univariate ones (0.295 against 0.267; 0.308 against 0.266 with the seeds 0 and 1; not robust). Against `subjepa` it is ahead by small amounts: on the univariate set with every seed (+0.003, not robust to sources; of the lists the 472 further series show it, 0.211 against 0.203), and on the multivariate set with the seeds 0 and 1 (+0.009, robust).
4. **The backward task of `rewm` costs a little.** `rewm` is behind `lewm` by 0.007 on the multivariate and 0.009 on the univariate series with seed 42, and by 0.006 and 0.010 with the seeds 0 and 1. All four differences are significant and robust to sources, and three of the five lists show them. It keeps most of the lead of `lewm` over the default version: 0.385 against 0.352 (robust) and 0.287 against 0.267 (not robust).
5. **`phasejepa` is not separated from its untrained network on any list or set.** 0.382 against 0.381 on the multivariate and 0.231 against 0.226 on the univariate series with seed 42; 0.383 against 0.380 and 0.233 against 0.233 with the seeds 0 and 1. Ten epochs of the detector's budget do not change what its `pred` score finds. In the diagnostics before the plan, on made-up series of pure tones, the error of its predictor was still about three quarters of the error of an unrelated latent after 10 epochs and about a sixth after 40; a longer budget was not run on the benchmark. Against the default version it is behind on the univariate series (0.231 against 0.267 and 0.233 against 0.266; significant, not robust; of the lists only the 472 further series show it). On the multivariate series it is not separated with seed 42 and ahead with the seeds 0 and 1 (0.383 against 0.352), not robust: it is higher on 7 of the 17 sources, most on SVDB (0.278 against 0.168) and SMAP (0.430 against 0.286), and without those two the difference is -0.008 (not in the plan). Against `lewm` it is behind on the univariate series by 0.065 and 0.074, robust to sources.
6. **The paper's score of `phasejepa` changes little.** With seed 42 `phasejepa [paper]` is not separated from `phasejepa` on any list or set (0.385 against 0.382 and 0.236 against 0.231). With the seeds 0 and 1 the univariate reading is mixed: the mean is 0.004 higher and 489 of the 855 series that differ are lower. With this score the version is ahead of the default version on the multivariate series with every seed (0.385 against 0.352, not robust) and behind it on the univariate ones. Its mean of 0.385 on the 200 multivariate series stands next to the 0.167 that the paper reports there for its own protocol; the two are not comparable as numbers.
7. **28 of the 34 readings on the pooled sets repeat** between seed 42 and the seeds 0 and 1, and none is reversed. The six that differ are not separated with seed 42 (corrected p from 0.058 to 0.077) and significant with the other two seeds, whose families are smaller: five on the multivariate set (`phasejepa` against the default version and against `lewm`, training for `rewm` and for `phasejepa [paper]`, `migreg` against `subjepa`) and the mixed reading of finding 6.
8. **Against the larger picture** (no tests). Among the 43 versions before them and itself, with the default `pred` score: `apjepa` is first on the univariate series with seed 42 (0.373; the highest before it was `adajepa` with 0.357) and second over the three seeds, 0.0001 behind `adajepa` (both 0.375), and 14th on the multivariate series. `migreg` is 8th and 15th, next to `lewm` (7th and 12th); `rewm` 12th and 17th; `phasejepa` 14th and 33rd. The default version is 21st and 24th. The optional score `action` of `intact-4od-jepa` is higher than `apjepa` on the univariate series (0.388). All four stay below PyOD's `TimeSeriesOD` with `KNN` (0.452 and 0.404) and below the default version with `score='window'` (0.472 and 0.459), and on the univariate series below the Gaussian on raw patches without a network (0.508). The `embed` scores of `rewm`, `migreg` and `apjepa` are those of `lewm` to within 0.01 (three-seed means 0.365 to 0.368 on the multivariate and 0.453 to 0.460 on the univariate series); that of `phasejepa`, the moduli of its modes, is lower on the univariate series (0.392).
9. **Small benchmarks.** On the synthetic series no reading is ahead of the default version (0.941): `apjepa` (0.922), `phasejepa` (0.845) and `phasejepa [paper]` (0.816) are behind, `rewm` (0.928) and `migreg` (0.937) are not separated. These are the series that had been seen. On SKAB `phasejepa [paper]` is ahead of the default version (0.880 against 0.825, on all 16 files). `apjepa` (0.867, higher on 14 files) and `phasejepa` (0.845) are not separated from it after the correction over 51 tests, and neither are `rewm` (0.762) and `migreg` (0.743). The three are the highest SKAB means of the `pred` score among the trained runs of all 47 versions (not tested; the highest before was 0.840). Against `lewm`, which is low on SKAB (0.726), `rewm`, `migreg` and both readings of `phasejepa` are ahead there. On NAB, with seven series, nothing is separated. Training is ahead of zero epochs on the synthetic series for `rewm`, `migreg` and `apjepa`, and on SKAB for `phasejepa [paper]`.
10. **Cost.** All four fit faster than the default version: `apjepa`, which has no Transformer, in 0.42 of its time, `phasejepa` in 0.49, `migreg` in 0.64 and `rewm` in 0.84, which is 1.5 times `lewm` because its predictor reads every window twice. The largest GPU memory of a run is 0.45 GB for the three with the encoder of `lewm` and 1.0 GB for `phasejepa` with the paper's score.

**What this means.**

* None of the four is a reason to leave the default version. The largest difference, `apjepa` on the univariate series, is like the univariate leads of `adajepa`, `strokejepa` and the score `action` of `intact-4od-jepa`: a lead on YAHOO and WSD that does not hold when the source datasets are resampled. It is mostly there before training, and the version is behind the default version on the synthetic series.
* For this detector MIGReg is SIGReg: `migreg` and `lewm` give the same VUS-PR on every list. The backward task of `rewm` does not help a detector that only scores forward; it costs about 0.01. Both keep the lead of `lewm` on the multivariate series, which is robust to sources.
* `phasejepa` is the one version made for time series, and under ten epochs its trained network scores like its untrained one. Whether it learns more with a longer budget, with the paper's stretch of 16 timestamps or with its second loss was not tested.
* SKAB is the one place where the new versions lead: the two without a Transformer over the patches have the three highest means there, and one reading is ahead of the default version after the correction. SKAB has 16 files of one test rig, and the same versions are behind on the synthetic series.
* The default version and the default score of the detector are unchanged, as the plan says, and so is the default score of `phasejepa`.
* The limits: one training budget of 10 epochs; the constants are the papers' and were not varied; two losses were changed before the plan after diagnostics on synthetic series, and ROC-AUC values of all four on such series had been printed, so the synthetic group is not a clean test here; all five TSB-AD lists had been used by earlier sections, although nothing about these versions was chosen on them; with the seeds 0 and 1 the correction is per family of 2 to 12 tests. Findings 8 and 10, the statements about single source datasets in findings 1 and 5 and the places on SKAB in finding 9 are not planned tests, and the differences with source datasets left out were computed after the results were read.

Coverage: the four versions trained, `apjepa` and `phasejepa` with zero epochs, and `phasejepa` with the paper's score trained and with zero epochs, with the seeds 42, 0 and 1 on 5 lists (1070 series), 120 runs; every run has every series; series with an error: 0; fitting and scoring took 23.8 hours in all; largest GPU memory of a run 1.0 GB.

No run has a `pred` score that is not finite.

#### Mean VUS-PR with seed 42, trained / zero epochs, per list and for the two sets pooled; the rows of `lejepa`, `lewm` and `subjepa` are the stored runs, the three reference rows are from Sections 7.10, 7.16 and 7.14. The two readings of `phasejepa` are one network after the same training, fitted in two runs: over all series and the three seeds their `embed` measures differ by at most 0.0000

| version | score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 | 0.352 / 0.347 | 0.267 / 0.235 |
| lejepa (default) | `embed` | 0.353 / 0.352 | 0.373 / 0.375 | 0.461 / 0.467 | 0.449 / 0.459 | 0.432 / 0.435 | 0.355 / 0.355 | 0.445 / 0.449 |
| lejepa (default) | `combined` | 0.352 / 0.351 | 0.368 / 0.368 | 0.455 / 0.458 | 0.443 / 0.447 | 0.401 / 0.403 | 0.354 / 0.353 | 0.425 / 0.427 |
| lewm | `pred` | 0.386 / 0.369 | 0.441 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.213 / 0.143 | 0.392 / 0.371 | 0.296 / 0.219 |
| lewm | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.462 / 0.472 | 0.435 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.447 / 0.454 |
| lewm | `combined` | 0.385 / 0.373 | 0.414 / 0.396 | 0.482 / 0.473 | 0.454 / 0.439 | 0.442 / 0.436 | 0.388 / 0.376 | 0.459 / 0.451 |
| subjepa | `pred` | 0.380 / 0.369 | 0.426 / 0.391 | 0.397 / 0.309 | 0.401 / 0.304 | 0.203 / 0.143 | 0.385 / 0.371 | 0.292 / 0.219 |
| subjepa | `embed` | 0.364 / 0.366 | 0.385 / 0.388 | 0.466 / 0.472 | 0.433 / 0.437 | 0.438 / 0.442 | 0.367 / 0.368 | 0.449 / 0.454 |
| subjepa | `combined` | 0.381 / 0.373 | 0.403 / 0.396 | 0.482 / 0.473 | 0.450 / 0.439 | 0.440 / 0.436 | 0.383 / 0.376 | 0.457 / 0.451 |
| rewm | `pred` | 0.380 / 0.369 | 0.430 / 0.391 | 0.383 / 0.309 | 0.392 / 0.304 | 0.205 / 0.143 | 0.385 / 0.371 | 0.287 / 0.219 |
| rewm | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.462 / 0.472 | 0.435 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.448 / 0.454 |
| rewm | `combined` | 0.383 / 0.373 | 0.406 / 0.396 | 0.481 / 0.473 | 0.451 / 0.439 | 0.438 / 0.436 | 0.385 / 0.376 | 0.456 / 0.451 |
| migreg | `pred` | 0.386 / 0.369 | 0.442 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.211 / 0.143 | 0.392 / 0.371 | 0.295 / 0.219 |
| migreg | `embed` | 0.365 / 0.366 | 0.386 / 0.388 | 0.465 / 0.472 | 0.433 / 0.437 | 0.438 / 0.442 | 0.367 / 0.368 | 0.448 / 0.454 |
| migreg | `combined` | 0.385 / 0.373 | 0.415 / 0.396 | 0.486 / 0.473 | 0.455 / 0.439 | 0.443 / 0.436 | 0.388 / 0.376 | 0.461 / 0.451 |
| apjepa | `pred` | 0.370 / 0.367 | 0.382 / 0.368 | 0.413 / 0.383 | 0.413 / 0.377 | 0.340 / 0.320 | 0.371 / 0.367 | 0.373 / 0.348 |
| apjepa | `embed` | 0.363 / 0.366 | 0.385 / 0.388 | 0.473 / 0.472 | 0.456 / 0.437 | 0.443 / 0.442 | 0.365 / 0.368 | 0.455 / 0.454 |
| apjepa | `combined` | 0.371 / 0.373 | 0.387 / 0.387 | 0.472 / 0.472 | 0.443 / 0.443 | 0.443 / 0.442 | 0.373 / 0.375 | 0.455 / 0.454 |
| phasejepa | `pred` | 0.376 / 0.377 | 0.444 / 0.410 | 0.360 / 0.361 | 0.314 / 0.310 | 0.127 / 0.118 | 0.382 / 0.381 | 0.231 / 0.226 |
| phasejepa | `embed` | 0.361 / 0.362 | 0.389 / 0.391 | 0.426 / 0.446 | 0.408 / 0.436 | 0.358 / 0.361 | 0.364 / 0.365 | 0.388 / 0.399 |
| phasejepa | `combined` | 0.386 / 0.380 | 0.429 / 0.414 | 0.446 / 0.457 | 0.437 / 0.445 | 0.354 / 0.355 | 0.391 / 0.384 | 0.396 / 0.401 |
| phasejepa [paper] | `pred` | 0.380 / 0.371 | 0.431 / 0.397 | 0.372 / 0.357 | 0.314 / 0.322 | 0.127 / 0.133 | 0.385 / 0.374 | 0.236 / 0.234 |
| phasejepa [paper] | `embed` | 0.361 / 0.362 | 0.389 / 0.391 | 0.426 / 0.446 | 0.408 / 0.436 | 0.358 / 0.361 | 0.364 / 0.365 | 0.388 / 0.399 |
| phasejepa [paper] | `combined` | 0.382 / 0.379 | 0.426 / 0.407 | 0.442 / 0.454 | 0.431 / 0.441 | 0.351 / 0.354 | 0.387 / 0.381 | 0.392 / 0.399 |
| no network (raw patches) | `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |
| default version, score `window` | `window` | 0.465 | 0.537 | 0.585 | 0.535 | 0.357 | 0.472 | 0.459 |
| PyOD `TimeSeriesOD` with `KNN` |  | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 | 0.452 | 0.404 |

#### Seed 42: the readings of the 85 tests of the addendum, per comparison and list (`pred`, VUS-PR; two-sided Wilcoxon signed-rank over series, Holm over the 85)

| version |  | against | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | in all |
|---|---|---|---|---|---|---|---|---|
| `rewm` | A | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | not separated | 4 not separated, 1 ahead |
| `migreg` | A | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | ahead | 3 not separated, 2 ahead |
| `apjepa` | A | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | ahead | 3 not separated, 2 ahead |
| `phasejepa` | A | the default version `lejepa`, trained | not separated | not separated | not separated | not separated | behind | 4 not separated, 1 behind |
| `phasejepa [paper]` | A | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | behind | 3 not separated, 1 ahead, 1 behind |
| `rewm` | B | its zero-epoch control (that of `lewm`) | not separated | not separated | training helps | not separated | training helps | 3 not separated, 2 training helps |
| `migreg` | B | its zero-epoch control (that of `lewm`) | not separated | not separated | training helps | not separated | training helps | 3 not separated, 2 training helps |
| `apjepa` | B | its zero-epoch control | not separated | not separated | training helps | not separated | training helps | 3 not separated, 2 training helps |
| `phasejepa` | B | its zero-epoch control | not separated | not separated | not separated | not separated | not separated | 5 not separated |
| `phasejepa [paper]` | B | its zero-epoch control | not separated | not separated | not separated | not separated | not separated | 5 not separated |
| `rewm` | C | `lewm`, trained | behind | not separated | behind | not separated | behind | 3 behind, 2 not separated |
| `migreg` | C | `lewm`, trained | not separated | not separated | not separated | not separated | not separated | 5 not separated |
| `apjepa` | C | `lewm`, trained | behind | not separated | not separated | not separated | ahead | 3 not separated, 1 behind, 1 ahead |
| `phasejepa` | C | `lewm`, trained | not separated | not separated | behind | not separated | behind | 3 not separated, 2 behind |
| `phasejepa [paper]` | C | `lewm`, trained | not separated | not separated | not separated | not separated | behind | 4 not separated, 1 behind |
| `migreg` | C' | `subjepa`, trained | not separated | not separated | not separated | not separated | ahead | 4 not separated, 1 ahead |
| `phasejepa [paper]` | D | the default score of `phasejepa`, trained | not separated | not separated | not separated | not separated | not separated | 5 not separated |

#### Seed 42: the 85 tests in full (CI: bootstrap over series)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 85) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `rewm` | the default version `lejepa`, trained | M-Eva | 180 | 0.380 / 0.351 | +0.030 [+0.019, +0.041] | 129 / 51 | <0.001 | <0.001 | ahead |
| 2 | A | `rewm` | the default version `lejepa`, trained | M-Tuning | 20 | 0.430 / 0.363 | +0.067 [+0.029, +0.109] | 16 / 4 | 0.002 | 0.111 | not separated |
| 3 | A | `rewm` | the default version `lejepa`, trained | U-Eva | 350 | 0.383 / 0.378 | +0.005 [-0.016, +0.026] | 193 / 152 | 0.038 | 1.000 | not separated |
| 4 | A | `rewm` | the default version `lejepa`, trained | U-Tuning | 48 | 0.392 / 0.337 | +0.056 [+0.013, +0.104] | 31 / 16 | 0.021 | 0.894 | not separated |
| 5 | A | `rewm` | the default version `lejepa`, trained | U-Rest | 472 | 0.205 / 0.177 | +0.027 [+0.011, +0.045] | 270 / 198 | 0.004 | 0.196 | not separated |
| 6 | A | `migreg` | the default version `lejepa`, trained | M-Eva | 180 | 0.386 / 0.351 | +0.035 [+0.023, +0.048] | 129 / 51 | <0.001 | <0.001 | ahead |
| 7 | A | `migreg` | the default version `lejepa`, trained | M-Tuning | 20 | 0.442 / 0.363 | +0.079 [+0.034, +0.130] | 17 / 3 | 0.001 | 0.063 | not separated |
| 8 | A | `migreg` | the default version `lejepa`, trained | U-Eva | 350 | 0.394 / 0.378 | +0.016 [-0.005, +0.037] | 202 / 143 | 0.001 | 0.079 | not separated |
| 9 | A | `migreg` | the default version `lejepa`, trained | U-Tuning | 48 | 0.398 / 0.337 | +0.061 [+0.020, +0.109] | 34 / 14 | 0.004 | 0.211 | not separated |
| 10 | A | `migreg` | the default version `lejepa`, trained | U-Rest | 472 | 0.211 / 0.177 | +0.034 [+0.017, +0.052] | 278 / 190 | <0.001 | 0.006 | ahead |
| 11 | A | `apjepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.370 / 0.351 | +0.019 [+0.009, +0.030] | 114 / 66 | <0.001 | <0.001 | ahead |
| 12 | A | `apjepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.382 / 0.363 | +0.019 [-0.001, +0.041] | 13 / 7 | 0.143 | 1.000 | not separated |
| 13 | A | `apjepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.413 / 0.378 | +0.034 [+0.006, +0.063] | 187 / 161 | 0.010 | 0.468 | not separated |
| 14 | A | `apjepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.413 / 0.337 | +0.076 [+0.011, +0.149] | 29 / 17 | 0.018 | 0.793 | not separated |
| 15 | A | `apjepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.340 / 0.177 | +0.163 [+0.133, +0.195] | 309 / 158 | <0.001 | <0.001 | ahead |
| 16 | A | `phasejepa` | the default version `lejepa`, trained | M-Eva | 180 | 0.376 / 0.351 | +0.025 [+0.004, +0.044] | 98 / 82 | 0.014 | 0.672 | not separated |
| 17 | A | `phasejepa` | the default version `lejepa`, trained | M-Tuning | 20 | 0.444 / 0.363 | +0.081 [+0.021, +0.156] | 11 / 9 | 0.133 | 1.000 | not separated |
| 18 | A | `phasejepa` | the default version `lejepa`, trained | U-Eva | 350 | 0.360 / 0.378 | -0.018 [-0.041, +0.006] | 183 / 163 | 0.438 | 1.000 | not separated |
| 19 | A | `phasejepa` | the default version `lejepa`, trained | U-Tuning | 48 | 0.314 / 0.337 | -0.023 [-0.091, +0.040] | 24 / 24 | 0.899 | 1.000 | not separated |
| 20 | A | `phasejepa` | the default version `lejepa`, trained | U-Rest | 472 | 0.127 / 0.177 | -0.050 [-0.066, -0.034] | 164 / 306 | <0.001 | <0.001 | behind |
| 21 | A | `phasejepa [paper]` | the default version `lejepa`, trained | M-Eva | 180 | 0.380 / 0.351 | +0.029 [+0.015, +0.044] | 108 / 72 | <0.001 | 0.006 | ahead |
| 22 | A | `phasejepa [paper]` | the default version `lejepa`, trained | M-Tuning | 20 | 0.431 / 0.363 | +0.068 [+0.012, +0.143] | 10 / 10 | 0.245 | 1.000 | not separated |
| 23 | A | `phasejepa [paper]` | the default version `lejepa`, trained | U-Eva | 350 | 0.372 / 0.378 | -0.006 [-0.027, +0.014] | 180 / 166 | 0.173 | 1.000 | not separated |
| 24 | A | `phasejepa [paper]` | the default version `lejepa`, trained | U-Tuning | 48 | 0.314 / 0.337 | -0.023 [-0.085, +0.032] | 20 / 27 | 0.727 | 1.000 | not separated |
| 25 | A | `phasejepa [paper]` | the default version `lejepa`, trained | U-Rest | 472 | 0.127 / 0.177 | -0.050 [-0.065, -0.035] | 144 / 325 | <0.001 | <0.001 | behind |
| 26 | B | `rewm` | its zero-epoch control (that of `lewm`) | M-Eva | 180 | 0.380 / 0.369 | +0.012 [+0.002, +0.022] | 105 / 73 | 0.015 | 0.704 | not separated |
| 27 | B | `rewm` | its zero-epoch control (that of `lewm`) | M-Tuning | 20 | 0.430 / 0.391 | +0.039 [+0.002, +0.083] | 14 / 6 | 0.105 | 1.000 | not separated |
| 28 | B | `rewm` | its zero-epoch control (that of `lewm`) | U-Eva | 350 | 0.383 / 0.309 | +0.075 [+0.052, +0.097] | 237 / 107 | <0.001 | <0.001 | training helps |
| 29 | B | `rewm` | its zero-epoch control (that of `lewm`) | U-Tuning | 48 | 0.392 / 0.304 | +0.089 [+0.032, +0.155] | 26 / 21 | 0.024 | 0.942 | not separated |
| 30 | B | `rewm` | its zero-epoch control (that of `lewm`) | U-Rest | 472 | 0.205 / 0.143 | +0.061 [+0.043, +0.080] | 294 / 169 | <0.001 | <0.001 | training helps |
| 31 | B | `migreg` | its zero-epoch control (that of `lewm`) | M-Eva | 180 | 0.386 / 0.369 | +0.017 [+0.006, +0.030] | 110 / 68 | 0.002 | 0.101 | not separated |
| 32 | B | `migreg` | its zero-epoch control (that of `lewm`) | M-Tuning | 20 | 0.442 / 0.391 | +0.051 [+0.005, +0.106] | 15 / 5 | 0.048 | 1.000 | not separated |
| 33 | B | `migreg` | its zero-epoch control (that of `lewm`) | U-Eva | 350 | 0.394 / 0.309 | +0.085 [+0.063, +0.109] | 237 / 106 | <0.001 | <0.001 | training helps |
| 34 | B | `migreg` | its zero-epoch control (that of `lewm`) | U-Tuning | 48 | 0.398 / 0.304 | +0.094 [+0.039, +0.160] | 27 / 20 | 0.013 | 0.637 | not separated |
| 35 | B | `migreg` | its zero-epoch control (that of `lewm`) | U-Rest | 472 | 0.211 / 0.143 | +0.067 [+0.047, +0.088] | 296 / 168 | <0.001 | <0.001 | training helps |
| 36 | B | `apjepa` | its zero-epoch control | M-Eva | 180 | 0.370 / 0.367 | +0.003 [-0.004, +0.010] | 111 / 67 | 0.002 | 0.110 | not separated |
| 37 | B | `apjepa` | its zero-epoch control | M-Tuning | 20 | 0.382 / 0.368 | +0.015 [-0.013, +0.047] | 12 / 8 | 0.388 | 1.000 | not separated |
| 38 | B | `apjepa` | its zero-epoch control | U-Eva | 350 | 0.413 / 0.383 | +0.029 [+0.019, +0.041] | 222 / 115 | <0.001 | <0.001 | training helps |
| 39 | B | `apjepa` | its zero-epoch control | U-Tuning | 48 | 0.413 / 0.377 | +0.036 [+0.008, +0.075] | 30 / 15 | 0.018 | 0.788 | not separated |
| 40 | B | `apjepa` | its zero-epoch control | U-Rest | 472 | 0.340 / 0.320 | +0.021 [+0.014, +0.028] | 315 / 130 | <0.001 | <0.001 | training helps |
| 41 | B | `phasejepa` | its zero-epoch control | M-Eva | 180 | 0.376 / 0.377 | -0.002 [-0.017, +0.012] | 87 / 93 | 0.769 | 1.000 | not separated |
| 42 | B | `phasejepa` | its zero-epoch control | M-Tuning | 20 | 0.444 / 0.410 | +0.034 [-0.001, +0.074] | 12 / 8 | 0.330 | 1.000 | not separated |
| 43 | B | `phasejepa` | its zero-epoch control | U-Eva | 350 | 0.360 / 0.361 | -0.001 [-0.024, +0.022] | 179 / 163 | 0.285 | 1.000 | not separated |
| 44 | B | `phasejepa` | its zero-epoch control | U-Tuning | 48 | 0.314 / 0.310 | +0.004 [-0.060, +0.068] | 23 / 25 | 0.629 | 1.000 | not separated |
| 45 | B | `phasejepa` | its zero-epoch control | U-Rest | 472 | 0.127 / 0.118 | +0.009 [-0.003, +0.022] | 218 / 251 | 0.965 | 1.000 | not separated |
| 46 | B | `phasejepa [paper]` | its zero-epoch control | M-Eva | 180 | 0.380 / 0.371 | +0.009 [+0.001, +0.017] | 102 / 76 | 0.009 | 0.433 | not separated |
| 47 | B | `phasejepa [paper]` | its zero-epoch control | M-Tuning | 20 | 0.431 / 0.397 | +0.035 [-0.000, +0.080] | 12 / 8 | 0.261 | 1.000 | not separated |
| 48 | B | `phasejepa [paper]` | its zero-epoch control | U-Eva | 350 | 0.372 / 0.357 | +0.015 [-0.005, +0.035] | 185 / 156 | 0.002 | 0.111 | not separated |
| 49 | B | `phasejepa [paper]` | its zero-epoch control | U-Tuning | 48 | 0.314 / 0.322 | -0.008 [-0.076, +0.056] | 21 / 27 | 0.622 | 1.000 | not separated |
| 50 | B | `phasejepa [paper]` | its zero-epoch control | U-Rest | 472 | 0.127 / 0.133 | -0.006 [-0.020, +0.007] | 207 / 262 | 0.245 | 1.000 | not separated |
| 51 | C | `rewm` | `lewm`, trained | M-Eva | 180 | 0.380 / 0.386 | -0.006 [-0.010, -0.003] | 62 / 113 | <0.001 | 0.001 | behind |
| 52 | C | `rewm` | `lewm`, trained | M-Tuning | 20 | 0.430 / 0.441 | -0.011 [-0.025, -0.000] | 7 / 13 | 0.076 | 1.000 | not separated |
| 53 | C | `rewm` | `lewm`, trained | U-Eva | 350 | 0.383 / 0.394 | -0.011 [-0.017, -0.006] | 129 / 202 | <0.001 | <0.001 | behind |
| 54 | C | `rewm` | `lewm`, trained | U-Tuning | 48 | 0.392 / 0.398 | -0.006 [-0.013, +0.000] | 15 / 27 | 0.065 | 1.000 | not separated |
| 55 | C | `rewm` | `lewm`, trained | U-Rest | 472 | 0.205 / 0.213 | -0.008 [-0.012, -0.005] | 150 / 277 | <0.001 | <0.001 | behind |
| 56 | C | `migreg` | `lewm`, trained | M-Eva | 180 | 0.386 / 0.386 | -0.000 [-0.003, +0.002] | 96 / 81 | 0.389 | 1.000 | not separated |
| 57 | C | `migreg` | `lewm`, trained | M-Tuning | 20 | 0.442 / 0.441 | +0.001 [-0.005, +0.007] | 14 / 6 | 0.498 | 1.000 | not separated |
| 58 | C | `migreg` | `lewm`, trained | U-Eva | 350 | 0.394 / 0.394 | -0.000 [-0.003, +0.003] | 162 / 172 | 0.675 | 1.000 | not separated |
| 59 | C | `migreg` | `lewm`, trained | U-Tuning | 48 | 0.398 / 0.398 | -0.000 [-0.007, +0.007] | 23 / 24 | 0.434 | 1.000 | not separated |
| 60 | C | `migreg` | `lewm`, trained | U-Rest | 472 | 0.211 / 0.213 | -0.002 [-0.007, +0.002] | 203 / 242 | 0.574 | 1.000 | not separated |
| 61 | C | `apjepa` | `lewm`, trained | M-Eva | 180 | 0.370 / 0.386 | -0.016 [-0.028, -0.005] | 59 / 121 | <0.001 | 0.001 | behind |
| 62 | C | `apjepa` | `lewm`, trained | M-Tuning | 20 | 0.382 / 0.441 | -0.059 [-0.090, -0.031] | 6 / 14 | 0.005 | 0.248 | not separated |
| 63 | C | `apjepa` | `lewm`, trained | U-Eva | 350 | 0.413 / 0.394 | +0.018 [-0.006, +0.043] | 160 / 188 | 0.531 | 1.000 | not separated |
| 64 | C | `apjepa` | `lewm`, trained | U-Tuning | 48 | 0.413 / 0.398 | +0.014 [-0.032, +0.066] | 24 / 22 | 0.619 | 1.000 | not separated |
| 65 | C | `apjepa` | `lewm`, trained | U-Rest | 472 | 0.340 / 0.213 | +0.128 [+0.100, +0.157] | 295 / 171 | <0.001 | <0.001 | ahead |
| 66 | C | `phasejepa` | `lewm`, trained | M-Eva | 180 | 0.376 / 0.386 | -0.011 [-0.028, +0.006] | 72 / 108 | 0.022 | 0.903 | not separated |
| 67 | C | `phasejepa` | `lewm`, trained | M-Tuning | 20 | 0.444 / 0.441 | +0.003 [-0.044, +0.057] | 5 / 15 | 0.245 | 1.000 | not separated |
| 68 | C | `phasejepa` | `lewm`, trained | U-Eva | 350 | 0.360 / 0.394 | -0.034 [-0.052, -0.016] | 134 / 211 | <0.001 | <0.001 | behind |
| 69 | C | `phasejepa` | `lewm`, trained | U-Tuning | 48 | 0.314 / 0.398 | -0.085 [-0.143, -0.036] | 15 / 32 | 0.001 | 0.073 | not separated |
| 70 | C | `phasejepa` | `lewm`, trained | U-Rest | 472 | 0.127 / 0.213 | -0.085 [-0.106, -0.066] | 104 / 360 | <0.001 | <0.001 | behind |
| 71 | C | `phasejepa [paper]` | `lewm`, trained | M-Eva | 180 | 0.380 / 0.386 | -0.006 [-0.017, +0.005] | 84 / 96 | 0.140 | 1.000 | not separated |
| 72 | C | `phasejepa [paper]` | `lewm`, trained | M-Tuning | 20 | 0.431 / 0.441 | -0.010 [-0.052, +0.043] | 6 / 14 | 0.083 | 1.000 | not separated |
| 73 | C | `phasejepa [paper]` | `lewm`, trained | U-Eva | 350 | 0.372 / 0.394 | -0.023 [-0.040, -0.005] | 152 / 193 | 0.004 | 0.196 | not separated |
| 74 | C | `phasejepa [paper]` | `lewm`, trained | U-Tuning | 48 | 0.314 / 0.398 | -0.085 [-0.140, -0.039] | 17 / 29 | 0.002 | 0.105 | not separated |
| 75 | C | `phasejepa [paper]` | `lewm`, trained | U-Rest | 472 | 0.127 / 0.213 | -0.085 [-0.105, -0.066] | 112 / 353 | <0.001 | <0.001 | behind |
| 76 | C' | `migreg` | `subjepa`, trained | M-Eva | 180 | 0.386 / 0.380 | +0.006 [+0.002, +0.011] | 95 / 83 | 0.021 | 0.894 | not separated |
| 77 | C' | `migreg` | `subjepa`, trained | M-Tuning | 20 | 0.442 / 0.426 | +0.016 [+0.001, +0.034] | 13 / 7 | 0.097 | 1.000 | not separated |
| 78 | C' | `migreg` | `subjepa`, trained | U-Eva | 350 | 0.394 / 0.397 | -0.003 [-0.008, +0.003] | 172 / 166 | 0.570 | 1.000 | not separated |
| 79 | C' | `migreg` | `subjepa`, trained | U-Tuning | 48 | 0.398 / 0.401 | -0.003 [-0.021, +0.012] | 25 / 22 | 0.727 | 1.000 | not separated |
| 80 | C' | `migreg` | `subjepa`, trained | U-Rest | 472 | 0.211 / 0.203 | +0.008 [+0.002, +0.015] | 292 / 152 | <0.001 | <0.001 | ahead |
| 81 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | M-Eva | 180 | 0.380 / 0.376 | +0.005 [-0.007, +0.018] | 99 / 77 | 0.187 | 1.000 | not separated |
| 82 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | M-Tuning | 20 | 0.431 / 0.444 | -0.013 [-0.045, +0.017] | 10 / 10 | 0.956 | 1.000 | not separated |
| 83 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | U-Eva | 350 | 0.372 / 0.360 | +0.011 [+0.002, +0.022] | 148 / 189 | 0.027 | 1.000 | not separated |
| 84 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | U-Tuning | 48 | 0.314 / 0.314 | -0.000 [-0.012, +0.012] | 20 / 26 | 0.596 | 1.000 | not separated |
| 85 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | U-Rest | 472 | 0.127 / 0.127 | +0.000 [-0.002, +0.003] | 204 / 260 | 0.230 | 1.000 | not separated |

#### Seed 42: the 34 tests on the two pooled sets (`pred`, VUS-PR; Holm over the 34; first CI: bootstrap over series, second: over source datasets and the series within each). The same runs as the 85, so a second reading of them

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 34) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `rewm` | the default version `lejepa`, trained | M (200) | 200 | 0.385 / 0.352 | +0.033 [+0.023, +0.044] | 145 / 55 | <0.001 | <0.001 | ahead | [+0.009, +0.059] | yes |
| 2 | A | `rewm` | the default version `lejepa`, trained | U (870) | 870 | 0.287 / 0.267 | +0.020 [+0.007, +0.033] | 494 / 366 | <0.001 | <0.001 | ahead | [-0.029, +0.070] | no |
| 3 | A | `migreg` | the default version `lejepa`, trained | M (200) | 200 | 0.392 / 0.352 | +0.040 [+0.028, +0.052] | 146 / 54 | <0.001 | <0.001 | ahead | [+0.009, +0.072] | yes |
| 4 | A | `migreg` | the default version `lejepa`, trained | U (870) | 870 | 0.295 / 0.267 | +0.028 [+0.015, +0.041] | 514 / 347 | <0.001 | <0.001 | ahead | [-0.024, +0.083] | no |
| 5 | A | `apjepa` | the default version `lejepa`, trained | M (200) | 200 | 0.371 / 0.352 | +0.019 [+0.010, +0.029] | 127 / 73 | <0.001 | <0.001 | ahead | [+0.005, +0.037] | yes |
| 6 | A | `apjepa` | the default version `lejepa`, trained | U (870) | 870 | 0.373 / 0.267 | +0.107 [+0.086, +0.128] | 525 / 336 | <0.001 | <0.001 | ahead | [-0.025, +0.203] | no |
| 7 | A | `phasejepa` | the default version `lejepa`, trained | M (200) | 200 | 0.382 / 0.352 | +0.031 [+0.011, +0.050] | 109 / 91 | 0.005 | 0.058 | not separated | [-0.019, +0.081] | no |
| 8 | A | `phasejepa` | the default version `lejepa`, trained | U (870) | 870 | 0.231 / 0.267 | -0.036 [-0.049, -0.022] | 371 / 493 | <0.001 | <0.001 | behind | [-0.088, +0.026] | no |
| 9 | A | `phasejepa [paper]` | the default version `lejepa`, trained | M (200) | 200 | 0.385 / 0.352 | +0.033 [+0.019, +0.048] | 118 / 82 | <0.001 | <0.001 | ahead | [-0.003, +0.074] | no |
| 10 | A | `phasejepa [paper]` | the default version `lejepa`, trained | U (870) | 870 | 0.236 / 0.267 | -0.031 [-0.043, -0.019] | 344 / 518 | <0.001 | <0.001 | behind | [-0.076, +0.029] | no |
| 11 | B | `rewm` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.385 / 0.371 | +0.015 [+0.005, +0.025] | 119 / 79 | 0.005 | 0.058 | not separated | [-0.008, +0.045] | no |
| 12 | B | `rewm` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.287 / 0.219 | +0.068 [+0.054, +0.082] | 557 / 297 | <0.001 | <0.001 | training helps | [+0.004, +0.185] | yes |
| 13 | B | `migreg` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.392 / 0.371 | +0.021 [+0.009, +0.033] | 125 / 73 | <0.001 | 0.005 | training helps | [-0.006, +0.058] | no |
| 14 | B | `migreg` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.295 / 0.219 | +0.076 [+0.062, +0.091] | 560 / 294 | <0.001 | <0.001 | training helps | [+0.003, +0.195] | yes |
| 15 | B | `apjepa` | its zero-epoch control | M (200) | 200 | 0.371 / 0.367 | +0.004 [-0.002, +0.011] | 123 / 75 | 0.002 | 0.023 | training helps | [-0.012, +0.023] | no |
| 16 | B | `apjepa` | its zero-epoch control | U (870) | 870 | 0.373 / 0.348 | +0.025 [+0.019, +0.031] | 567 / 260 | <0.001 | <0.001 | training helps | [+0.012, +0.044] | yes |
| 17 | B | `phasejepa` | its zero-epoch control | M (200) | 200 | 0.382 / 0.381 | +0.002 [-0.012, +0.015] | 99 / 101 | 0.535 | 1.000 | not separated | [-0.027, +0.032] | no |
| 18 | B | `phasejepa` | its zero-epoch control | U (870) | 870 | 0.231 / 0.226 | +0.005 [-0.007, +0.017] | 420 / 439 | 0.511 | 1.000 | not separated | [-0.052, +0.074] | no |
| 19 | B | `phasejepa [paper]` | its zero-epoch control | M (200) | 200 | 0.385 / 0.374 | +0.012 [+0.003, +0.020] | 114 / 84 | 0.004 | 0.058 | not separated | [-0.008, +0.035] | no |
| 20 | B | `phasejepa [paper]` | its zero-epoch control | U (870) | 870 | 0.236 / 0.234 | +0.002 [-0.009, +0.014] | 413 / 445 | 0.261 | 1.000 | not separated | [-0.045, +0.069] | no |
| 21 | C | `rewm` | `lewm`, trained | M (200) | 200 | 0.385 / 0.392 | -0.007 [-0.010, -0.004] | 69 / 126 | <0.001 | <0.001 | behind | [-0.013, -0.002] | yes |
| 22 | C | `rewm` | `lewm`, trained | U (870) | 870 | 0.287 / 0.296 | -0.009 [-0.012, -0.006] | 294 / 506 | <0.001 | <0.001 | behind | [-0.019, -0.001] | yes |
| 23 | C | `migreg` | `lewm`, trained | M (200) | 200 | 0.392 / 0.392 | -0.000 [-0.002, +0.002] | 110 / 87 | 0.301 | 1.000 | not separated | [-0.004, +0.003] | no |
| 24 | C | `migreg` | `lewm`, trained | U (870) | 870 | 0.295 / 0.296 | -0.001 [-0.004, +0.001] | 388 / 438 | 0.751 | 1.000 | not separated | [-0.007, +0.006] | no |
| 25 | C | `apjepa` | `lewm`, trained | M (200) | 200 | 0.371 / 0.392 | -0.021 [-0.031, -0.010] | 65 / 135 | <0.001 | <0.001 | behind | [-0.046, +0.003] | no |
| 26 | C | `apjepa` | `lewm`, trained | U (870) | 870 | 0.373 / 0.296 | +0.077 [+0.059, +0.096] | 479 / 381 | <0.001 | <0.001 | ahead | [-0.043, +0.183] | no |
| 27 | C | `phasejepa` | `lewm`, trained | M (200) | 200 | 0.382 / 0.392 | -0.009 [-0.026, +0.006] | 77 / 123 | 0.008 | 0.076 | not separated | [-0.040, +0.019] | no |
| 28 | C | `phasejepa` | `lewm`, trained | U (870) | 870 | 0.231 / 0.296 | -0.065 [-0.078, -0.051] | 253 / 603 | <0.001 | <0.001 | behind | [-0.103, -0.015] | yes |
| 29 | C | `phasejepa [paper]` | `lewm`, trained | M (200) | 200 | 0.385 / 0.392 | -0.007 [-0.017, +0.004] | 90 / 110 | 0.043 | 0.298 | not separated | [-0.028, +0.017] | no |
| 30 | C | `phasejepa [paper]` | `lewm`, trained | U (870) | 870 | 0.236 / 0.296 | -0.060 [-0.073, -0.047] | 281 / 575 | <0.001 | <0.001 | behind | [-0.100, -0.001] | yes |
| 31 | C' | `migreg` | `subjepa`, trained | M (200) | 200 | 0.392 / 0.385 | +0.007 [+0.003, +0.012] | 108 / 90 | 0.007 | 0.065 | not separated | [-0.001, +0.018] | no |
| 32 | C' | `migreg` | `subjepa`, trained | U (870) | 870 | 0.295 / 0.292 | +0.003 [-0.001, +0.008] | 489 / 340 | 0.002 | 0.025 | ahead | [-0.014, +0.014] | no |
| 33 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | M (200) | 200 | 0.385 / 0.382 | +0.003 [-0.008, +0.016] | 109 / 87 | 0.227 | 1.000 | not separated | [-0.020, +0.027] | no |
| 34 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | U (870) | 870 | 0.236 / 0.231 | +0.005 [+0.000, +0.009] | 372 / 475 | 0.010 | 0.077 | not separated | [-0.006, +0.023] | no |

#### The seeds 0 and 1: the 34 tests on the two pooled sets, a series counting with its mean over the two seeds (`pred`, VUS-PR; (A2), (B2), (C2) with (C'2), and (D2) are families of their own with a Holm correction each; intervals as above)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, per family) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A2 | `rewm` | the default version `lejepa`, trained | M (200) | 200 | 0.384 / 0.352 | +0.031 [+0.021, +0.041] | 140 / 60 | <0.001 | <0.001 | ahead | [+0.007, +0.057] | yes |
| 2 | A2 | `rewm` | the default version `lejepa`, trained | U (870) | 870 | 0.297 / 0.266 | +0.031 [+0.021, +0.041] | 542 / 322 | <0.001 | <0.001 | ahead | [-0.007, +0.088] | no |
| 3 | A2 | `migreg` | the default version `lejepa`, trained | M (200) | 200 | 0.391 / 0.352 | +0.038 [+0.027, +0.050] | 144 / 56 | <0.001 | <0.001 | ahead | [+0.009, +0.070] | yes |
| 4 | A2 | `migreg` | the default version `lejepa`, trained | U (870) | 870 | 0.308 / 0.266 | +0.042 [+0.031, +0.052] | 556 / 309 | <0.001 | <0.001 | ahead | [-0.002, +0.099] | no |
| 5 | A2 | `apjepa` | the default version `lejepa`, trained | M (200) | 200 | 0.371 / 0.352 | +0.019 [+0.010, +0.029] | 131 / 69 | <0.001 | <0.001 | ahead | [+0.005, +0.035] | yes |
| 6 | A2 | `apjepa` | the default version `lejepa`, trained | U (870) | 870 | 0.375 / 0.266 | +0.109 [+0.089, +0.129] | 537 / 323 | <0.001 | <0.001 | ahead | [-0.018, +0.201] | no |
| 7 | A2 | `phasejepa` | the default version `lejepa`, trained | M (200) | 200 | 0.383 / 0.352 | +0.030 [+0.011, +0.049] | 108 / 92 | 0.005 | 0.005 | ahead | [-0.020, +0.081] | no |
| 8 | A2 | `phasejepa` | the default version `lejepa`, trained | U (870) | 870 | 0.233 / 0.266 | -0.033 [-0.046, -0.020] | 373 / 493 | <0.001 | <0.001 | behind | [-0.086, +0.029] | no |
| 9 | A2 | `phasejepa [paper]` | the default version `lejepa`, trained | M (200) | 200 | 0.386 / 0.352 | +0.033 [+0.019, +0.048] | 120 / 80 | <0.001 | <0.001 | ahead | [-0.004, +0.074] | no |
| 10 | A2 | `phasejepa [paper]` | the default version `lejepa`, trained | U (870) | 870 | 0.237 / 0.266 | -0.029 [-0.041, -0.017] | 352 / 513 | <0.001 | <0.001 | behind | [-0.077, +0.034] | no |
| 11 | B2 | `rewm` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.384 / 0.361 | +0.022 [+0.013, +0.033] | 140 / 58 | <0.001 | <0.001 | training helps | [+0.003, +0.051] | yes |
| 12 | B2 | `rewm` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.297 / 0.238 | +0.059 [+0.048, +0.071] | 583 / 278 | <0.001 | <0.001 | training helps | [+0.011, +0.143] | yes |
| 13 | B2 | `migreg` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.391 / 0.361 | +0.029 [+0.018, +0.041] | 151 / 48 | <0.001 | <0.001 | training helps | [+0.006, +0.063] | yes |
| 14 | B2 | `migreg` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.308 / 0.238 | +0.070 [+0.058, +0.082] | 596 / 265 | <0.001 | <0.001 | training helps | [+0.019, +0.150] | yes |
| 15 | B2 | `apjepa` | its zero-epoch control | M (200) | 200 | 0.371 / 0.365 | +0.006 [+0.000, +0.013] | 123 / 75 | 0.001 | 0.007 | training helps | [-0.008, +0.023] | no |
| 16 | B2 | `apjepa` | its zero-epoch control | U (870) | 870 | 0.375 / 0.364 | +0.011 [+0.006, +0.015] | 544 / 303 | <0.001 | <0.001 | training helps | [-0.006, +0.022] | no |
| 17 | B2 | `phasejepa` | its zero-epoch control | M (200) | 200 | 0.383 / 0.380 | +0.003 [-0.011, +0.015] | 94 / 105 | 0.525 | 0.981 | not separated | [-0.026, +0.033] | no |
| 18 | B2 | `phasejepa` | its zero-epoch control | U (870) | 870 | 0.233 / 0.233 | +0.000 [-0.012, +0.011] | 395 / 467 | 0.245 | 0.736 | not separated | [-0.054, +0.067] | no |
| 19 | B2 | `phasejepa [paper]` | its zero-epoch control | M (200) | 200 | 0.386 / 0.373 | +0.012 [+0.004, +0.021] | 112 / 86 | 0.004 | 0.015 | training helps | [-0.007, +0.035] | no |
| 20 | B2 | `phasejepa [paper]` | its zero-epoch control | U (870) | 870 | 0.237 / 0.239 | -0.002 [-0.014, +0.009] | 389 / 467 | 0.490 | 0.981 | not separated | [-0.052, +0.064] | no |
| 21 | C2 | `rewm` | `lewm`, trained | M (200) | 200 | 0.384 / 0.390 | -0.006 [-0.010, -0.003] | 86 / 112 | <0.001 | 0.003 | behind | [-0.012, -0.001] | yes |
| 22 | C2 | `rewm` | `lewm`, trained | U (870) | 870 | 0.297 / 0.307 | -0.010 [-0.013, -0.008] | 337 / 509 | <0.001 | <0.001 | behind | [-0.022, -0.001] | yes |
| 23 | C2 | `migreg` | `lewm`, trained | M (200) | 200 | 0.391 / 0.390 | +0.001 [-0.001, +0.003] | 103 / 96 | 0.932 | 0.932 | not separated | [-0.002, +0.004] | no |
| 24 | C2 | `migreg` | `lewm`, trained | U (870) | 870 | 0.308 / 0.307 | +0.000 [-0.001, +0.002] | 431 / 412 | 0.392 | 0.785 | not separated | [-0.003, +0.002] | no |
| 25 | C2 | `apjepa` | `lewm`, trained | M (200) | 200 | 0.371 / 0.390 | -0.019 [-0.029, -0.008] | 61 / 139 | <0.001 | <0.001 | behind | [-0.045, +0.006] | no |
| 26 | C2 | `apjepa` | `lewm`, trained | U (870) | 870 | 0.375 / 0.307 | +0.068 [+0.050, +0.086] | 471 / 389 | <0.001 | <0.001 | ahead | [-0.052, +0.175] | no |
| 27 | C2 | `phasejepa` | `lewm`, trained | M (200) | 200 | 0.383 / 0.390 | -0.007 [-0.022, +0.007] | 72 / 128 | 0.006 | 0.024 | behind | [-0.035, +0.021] | no |
| 28 | C2 | `phasejepa` | `lewm`, trained | U (870) | 870 | 0.233 / 0.307 | -0.074 [-0.085, -0.063] | 221 / 643 | <0.001 | <0.001 | behind | [-0.115, -0.028] | yes |
| 29 | C2 | `phasejepa [paper]` | `lewm`, trained | M (200) | 200 | 0.386 / 0.390 | -0.004 [-0.015, +0.006] | 86 / 114 | 0.054 | 0.163 | not separated | [-0.025, +0.018] | no |
| 30 | C2 | `phasejepa [paper]` | `lewm`, trained | U (870) | 870 | 0.237 / 0.307 | -0.070 [-0.081, -0.059] | 242 / 620 | <0.001 | <0.001 | behind | [-0.113, -0.022] | yes |
| 31 | C'2 | `migreg` | `subjepa`, trained | M (200) | 200 | 0.391 / 0.381 | +0.009 [+0.005, +0.014] | 125 / 74 | <0.001 | <0.001 | ahead | [+0.001, +0.019] | yes |
| 32 | C'2 | `migreg` | `subjepa`, trained | U (870) | 870 | 0.308 / 0.304 | +0.003 [+0.000, +0.007] | 472 / 380 | <0.001 | 0.001 | ahead | [-0.007, +0.010] | no |
| 33 | D2 | `phasejepa [paper]` | the default score of `phasejepa`, trained | M (200) | 200 | 0.386 / 0.383 | +0.003 [-0.008, +0.014] | 104 / 92 | 0.579 | 0.579 | not separated | [-0.020, +0.026] | no |
| 34 | D2 | `phasejepa [paper]` | the default score of `phasejepa`, trained | U (870) | 870 | 0.237 / 0.233 | +0.004 [+0.000, +0.008] | 366 / 489 | 0.004 | 0.009 | mixed | [-0.005, +0.020] | no |

#### Not tested: the readings on the pooled sets with seed 42 and with the seeds 0 and 1 (28 of 34 repeated)

| comparison | version | against | where | reading with seed 42 | reading with the seeds 0 and 1 | repeated |
|---|---|---|---|---|---|---|
| A | `rewm` | the default version `lejepa`, trained | M (200) | ahead | ahead | yes |
| A | `rewm` | the default version `lejepa`, trained | U (870) | ahead | ahead | yes |
| A | `migreg` | the default version `lejepa`, trained | M (200) | ahead | ahead | yes |
| A | `migreg` | the default version `lejepa`, trained | U (870) | ahead | ahead | yes |
| A | `apjepa` | the default version `lejepa`, trained | M (200) | ahead | ahead | yes |
| A | `apjepa` | the default version `lejepa`, trained | U (870) | ahead | ahead | yes |
| A | `phasejepa` | the default version `lejepa`, trained | M (200) | not separated | ahead | no |
| A | `phasejepa` | the default version `lejepa`, trained | U (870) | behind | behind | yes |
| A | `phasejepa [paper]` | the default version `lejepa`, trained | M (200) | ahead | ahead | yes |
| A | `phasejepa [paper]` | the default version `lejepa`, trained | U (870) | behind | behind | yes |
| B | `rewm` | its zero-epoch control (that of `lewm`) | M (200) | not separated | training helps | no |
| B | `rewm` | its zero-epoch control (that of `lewm`) | U (870) | training helps | training helps | yes |
| B | `migreg` | its zero-epoch control (that of `lewm`) | M (200) | training helps | training helps | yes |
| B | `migreg` | its zero-epoch control (that of `lewm`) | U (870) | training helps | training helps | yes |
| B | `apjepa` | its zero-epoch control | M (200) | training helps | training helps | yes |
| B | `apjepa` | its zero-epoch control | U (870) | training helps | training helps | yes |
| B | `phasejepa` | its zero-epoch control | M (200) | not separated | not separated | yes |
| B | `phasejepa` | its zero-epoch control | U (870) | not separated | not separated | yes |
| B | `phasejepa [paper]` | its zero-epoch control | M (200) | not separated | training helps | no |
| B | `phasejepa [paper]` | its zero-epoch control | U (870) | not separated | not separated | yes |
| C | `rewm` | `lewm`, trained | M (200) | behind | behind | yes |
| C | `rewm` | `lewm`, trained | U (870) | behind | behind | yes |
| C | `migreg` | `lewm`, trained | M (200) | not separated | not separated | yes |
| C | `migreg` | `lewm`, trained | U (870) | not separated | not separated | yes |
| C | `apjepa` | `lewm`, trained | M (200) | behind | behind | yes |
| C | `apjepa` | `lewm`, trained | U (870) | ahead | ahead | yes |
| C | `phasejepa` | `lewm`, trained | M (200) | not separated | behind | no |
| C | `phasejepa` | `lewm`, trained | U (870) | behind | behind | yes |
| C | `phasejepa [paper]` | `lewm`, trained | M (200) | not separated | not separated | yes |
| C | `phasejepa [paper]` | `lewm`, trained | U (870) | behind | behind | yes |
| C' | `migreg` | `subjepa`, trained | M (200) | not separated | ahead | no |
| C' | `migreg` | `subjepa`, trained | U (870) | ahead | ahead | yes |
| D | `phasejepa [paper]` | the default score of `phasejepa`, trained | M (200) | not separated | not separated | yes |
| D | `phasejepa [paper]` | the default score of `phasejepa`, trained | U (870) | not separated | mixed | no |

#### Not tested: mean VUS-PR of `pred` on the two pooled sets with each seed

| version | run | M (200), seed 42 | M (200), seed 0 | M (200), seed 1 | M (200), mean of three | U (870), seed 42 | U (870), seed 0 | U (870), seed 1 | U (870), mean of three |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | trained | 0.352 | 0.353 | 0.352 | 0.352 | 0.267 | 0.266 | 0.266 | 0.266 |
| lejepa (default) | zero epochs | 0.347 | 0.348 | 0.348 | 0.348 | 0.235 | 0.236 | 0.239 | 0.237 |
| lewm | trained | 0.392 | 0.389 | 0.391 | 0.391 | 0.296 | 0.319 | 0.295 | 0.304 |
| lewm | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| subjepa | trained | 0.385 | 0.381 | 0.382 | 0.383 | 0.292 | 0.320 | 0.289 | 0.300 |
| subjepa | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| rewm | trained | 0.385 | 0.383 | 0.385 | 0.384 | 0.287 | 0.308 | 0.287 | 0.294 |
| rewm | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| migreg | trained | 0.392 | 0.390 | 0.391 | 0.391 | 0.295 | 0.319 | 0.296 | 0.304 |
| migreg | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| apjepa | trained | 0.371 | 0.371 | 0.371 | 0.371 | 0.373 | 0.381 | 0.369 | 0.375 |
| apjepa | zero epochs | 0.367 | 0.364 | 0.366 | 0.365 | 0.348 | 0.367 | 0.362 | 0.359 |
| phasejepa | trained | 0.382 | 0.383 | 0.383 | 0.383 | 0.231 | 0.234 | 0.232 | 0.232 |
| phasejepa | zero epochs | 0.381 | 0.380 | 0.381 | 0.380 | 0.226 | 0.222 | 0.244 | 0.231 |
| phasejepa [paper] | trained | 0.385 | 0.385 | 0.386 | 0.386 | 0.236 | 0.237 | 0.237 | 0.237 |
| phasejepa [paper] | zero epochs | 0.374 | 0.372 | 0.374 | 0.373 | 0.234 | 0.229 | 0.250 | 0.237 |

Not tested: `phasejepa [paper]` has a mean VUS-PR of 0.385 on the 200 multivariate series with seed 42 and 0.386 over the three seeds. The paper of PhaseJEPA reports 0.167 there for its own score. The two are not comparable as numbers: the paper trains for 1,000 updates on stretches of 16 timestamps with its own encoder, and its way of putting the two terms of the score together is not known.

#### Not tested: place of each reading among the 43 trained versions before it and itself, score `pred`, the two pooled sets (mean VUS-PR, place)

| version | by | M (200) | U (870) |
|---|---|---|---|
| `rewm` | seed 42 | 0.385, 12 of 44 (first: straight 0.429; `lejepa` 21., `lewm` 7.) | 0.287, 17 of 44 (first: adajepa 0.357; `lejepa` 24., `lewm` 12.) |
| `migreg` | seed 42 | 0.392, 8 of 44 (first: straight 0.429; `lejepa` 21., `lewm` 7.) | 0.295, 15 of 44 (first: adajepa 0.357; `lejepa` 24., `lewm` 12.) |
| `apjepa` | seed 42 | 0.371, 14 of 44 (first: straight 0.429; `lejepa` 21., `lewm` 7.) | 0.373, 1 of 44 (first: apjepa 0.373; `lejepa` 24., `lewm` 13.) |
| `phasejepa` | seed 42 | 0.382, 14 of 44 (first: straight 0.429; `lejepa` 21., `lewm` 7.) | 0.231, 33 of 44 (first: adajepa 0.357; `lejepa` 23., `lewm` 12.) |
| `phasejepa [paper]` | seed 42 | 0.385, 12 of 44 (first: straight 0.429; `lejepa` 21., `lewm` 7.) | 0.236, 32 of 44 (first: adajepa 0.357; `lejepa` 23., `lewm` 12.) |
| `rewm` | mean of the seeds 42, 0 and 1 | 0.384, 12 of 44 (first: straight 0.426; `lejepa` 21., `lewm` 7.) | 0.294, 17 of 44 (first: adajepa 0.375; `lejepa` 25., `lewm` 11.) |
| `migreg` | mean of the seeds 42, 0 and 1 | 0.391, 7 of 44 (first: straight 0.426; `lejepa` 21., `lewm` 8.) | 0.304, 12 of 44 (first: adajepa 0.375; `lejepa` 25., `lewm` 11.) |
| `apjepa` | mean of the seeds 42, 0 and 1 | 0.371, 14 of 44 (first: straight 0.426; `lejepa` 21., `lewm` 7.) | 0.375, 2 of 44 (first: adajepa 0.375; `lejepa` 25., `lewm` 12.) |
| `phasejepa` | mean of the seeds 42, 0 and 1 | 0.383, 13 of 44 (first: straight 0.426; `lejepa` 21., `lewm` 7.) | 0.232, 33 of 44 (first: adajepa 0.375; `lejepa` 24., `lewm` 11.) |
| `phasejepa [paper]` | mean of the seeds 42, 0 and 1 | 0.386, 11 of 44 (first: straight 0.426; `lejepa` 21., `lewm` 7.) | 0.237, 33 of 44 (first: adajepa 0.375; `lejepa` 24., `lewm` 11.) |

#### Not tested: time to fit and to score the trained runs with seed 42 on all five lists (shared GPUs, so rough figures)

| version | series | fitting, hours | seconds per series | scoring, hours | largest GPU memory, GB | relative to lejepa |
|---|---|---|---|---|---|---|
| `lejepa` | 1070 | 1.87 | 6.3 | 0.74 | 0.58 | 1.00 |
| `lewm` | 1070 | 1.03 | 3.5 | 0.33 | 0.45 | 0.55 |
| `subjepa` | 1070 | 0.99 | 3.3 | 0.33 | 0.45 | 0.53 |
| `rewm` | 1070 | 1.58 | 5.3 | 0.28 | 0.45 | 0.84 |
| `migreg` | 1070 | 1.19 | 4.0 | 0.28 | 0.45 | 0.64 |
| `apjepa` | 1070 | 0.79 | 2.7 | 0.25 | 0.45 | 0.42 |
| `phasejepa` | 1070 | 0.92 | 3.1 | 0.38 | 0.84 | 0.49 |
| `phasejepa [paper]` | 1070 | 0.97 | 3.3 | 0.37 | 1.02 | 0.52 |

#### Not tested: mean VUS-PR of trained `pred` per source dataset, seed 42, all 200 multivariate series (the lists pooled)

| dataset | series | lejepa | lewm | subjepa | rewm | migreg | apjepa | phasejepa | phasejepa [paper] | highest |
|---|---|---|---|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.270 | 0.240 | 0.253 | 0.275 | 0.188 | 0.278 | 0.247 | phasejepa |
| Exathlon | 27 | 0.898 | 0.901 | 0.903 | 0.900 | 0.901 | 0.900 | 0.843 | 0.901 | subjepa |
| SMAP | 27 | 0.286 | 0.376 | 0.370 | 0.365 | 0.376 | 0.336 | 0.430 | 0.432 | phasejepa [paper] |
| GHL | 25 | 0.015 | 0.014 | 0.014 | 0.015 | 0.015 | 0.012 | 0.009 | 0.030 | phasejepa [paper] |
| SMD | 22 | 0.434 | 0.436 | 0.428 | 0.437 | 0.431 | 0.445 | 0.397 | 0.410 | apjepa |
| MSL | 16 | 0.399 | 0.438 | 0.441 | 0.437 | 0.437 | 0.432 | 0.449 | 0.411 | phasejepa |
| MITDB | 13 | 0.074 | 0.121 | 0.108 | 0.110 | 0.117 | 0.079 | 0.068 | 0.090 | lewm |
| TAO | 13 | 0.841 | 0.870 | 0.871 | 0.871 | 0.870 | 0.891 | 0.807 | 0.831 | apjepa |
| OPPORTUNITY | 8 | 0.128 | 0.134 | 0.132 | 0.131 | 0.131 | 0.120 | 0.128 | 0.128 | lewm |
| CATSv2 | 6 | 0.161 | 0.171 | 0.158 | 0.159 | 0.144 | 0.166 | 0.204 | 0.109 | phasejepa |
| LTDB | 5 | 0.295 | 0.409 | 0.405 | 0.381 | 0.422 | 0.321 | 0.399 | 0.373 | migreg |
| SWaT | 2 | 0.357 | 0.338 | 0.358 | 0.332 | 0.352 | 0.330 | 0.379 | 0.401 | phasejepa [paper] |
| CreditCard | 1 | 0.123 | 0.092 | 0.093 | 0.093 | 0.092 | 0.102 | 0.089 | 0.114 | lejepa |
| PSM | 1 | 0.197 | 0.207 | 0.330 | 0.210 | 0.237 | 0.224 | 0.175 | 0.178 | subjepa |
| Genesis | 1 | 0.030 | 0.211 | 0.027 | 0.096 | 0.201 | 0.029 | 0.020 | 0.017 | lewm |
| GECCO | 1 | 0.039 | 0.035 | 0.039 | 0.035 | 0.042 | 0.488 | 0.459 | 0.110 | apjepa |
| Daphnet | 1 | 0.438 | 0.334 | 0.351 | 0.319 | 0.335 | 0.371 | 0.255 | 0.346 | lejepa |
| all | 200 | 0.352 | 0.392 | 0.385 | 0.385 | 0.392 | 0.371 | 0.382 | 0.385 | lewm |

#### Not tested: mean VUS-PR of trained `pred` per source dataset, seed 42, all 870 univariate series (the lists pooled)

| dataset | series | lejepa | lewm | subjepa | rewm | migreg | apjepa | phasejepa | phasejepa [paper] | highest |
|---|---|---|---|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.208 | 0.193 | 0.209 | 0.199 | 0.461 | 0.119 | 0.125 | apjepa |
| UCR | 228 | 0.036 | 0.089 | 0.073 | 0.067 | 0.091 | 0.035 | 0.045 | 0.044 | migreg |
| WSD | 111 | 0.265 | 0.383 | 0.416 | 0.374 | 0.394 | 0.549 | 0.231 | 0.211 | apjepa |
| SMD | 38 | 0.506 | 0.689 | 0.662 | 0.691 | 0.675 | 0.683 | 0.686 | 0.685 | rewm |
| Exathlon | 32 | 0.923 | 0.787 | 0.844 | 0.765 | 0.779 | 0.835 | 0.571 | 0.666 | lejepa |
| OPPORTUNITY | 29 | 0.804 | 0.568 | 0.556 | 0.550 | 0.566 | 0.477 | 0.742 | 0.794 | lejepa |
| NAB | 28 | 0.276 | 0.289 | 0.289 | 0.293 | 0.288 | 0.277 | 0.341 | 0.316 | phasejepa |
| Stock | 20 | 0.719 | 0.694 | 0.693 | 0.695 | 0.695 | 0.741 | 0.666 | 0.700 | apjepa |
| SVDB | 20 | 0.128 | 0.299 | 0.256 | 0.293 | 0.311 | 0.152 | 0.276 | 0.270 | migreg |
| SMAP | 19 | 0.448 | 0.488 | 0.495 | 0.479 | 0.488 | 0.441 | 0.438 | 0.445 | subjepa |
| IOPS | 17 | 0.375 | 0.328 | 0.379 | 0.327 | 0.347 | 0.424 | 0.296 | 0.308 | apjepa |
| TODS | 15 | 0.487 | 0.488 | 0.486 | 0.484 | 0.487 | 0.601 | 0.470 | 0.466 | apjepa |
| NEK | 9 | 0.947 | 0.932 | 0.932 | 0.931 | 0.932 | 0.936 | 0.804 | 0.867 | lejepa |
| MSL | 9 | 0.388 | 0.410 | 0.400 | 0.415 | 0.409 | 0.384 | 0.372 | 0.359 | rewm |
| MGAB | 9 | 0.008 | 0.182 | 0.164 | 0.121 | 0.163 | 0.005 | 0.005 | 0.005 | lewm |
| LTDB | 9 | 0.316 | 0.413 | 0.412 | 0.395 | 0.420 | 0.314 | 0.465 | 0.441 | phasejepa |
| MITDB | 8 | 0.101 | 0.168 | 0.168 | 0.159 | 0.171 | 0.099 | 0.120 | 0.120 | migreg |
| SED | 3 | 0.048 | 0.067 | 0.056 | 0.060 | 0.060 | 0.048 | 0.042 | 0.042 | lewm |
| TAO | 3 | 0.911 | 0.889 | 0.888 | 0.889 | 0.889 | 0.915 | 0.858 | 0.902 | apjepa |
| CATSv2 | 1 | 0.259 | 0.339 | 0.339 | 0.350 | 0.336 | 0.250 | 0.350 | 0.345 | rewm |
| SWaT | 1 | 0.428 | 0.413 | 0.521 | 0.386 | 0.412 | 0.457 | 0.508 | 0.500 | subjepa |
| Daphnet | 1 | 0.462 | 0.424 | 0.447 | 0.424 | 0.422 | 0.502 | 0.432 | 0.420 | apjepa |
| Power | 1 | 0.074 | 0.077 | 0.082 | 0.078 | 0.082 | 0.089 | 0.094 | 0.147 | phasejepa [paper] |
| all | 870 | 0.267 | 0.296 | 0.292 | 0.287 | 0.295 | 0.373 | 0.231 | 0.236 | apjepa |

#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch control

| version | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| lewm | 0.933 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.726 / 0.810 | 0.879 / 0.873 | 0.846 / 0.868 | 0.622 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| subjepa | 0.946 / 0.799 | 0.942 / 0.943 | 0.951 / 0.888 | 0.762 / 0.810 | 0.852 / 0.873 | 0.835 / 0.868 | 0.640 / 0.661 | 0.643 / 0.642 | 0.658 / 0.662 |
| rewm | 0.928 / 0.799 | 0.940 / 0.943 | 0.946 / 0.888 | 0.762 / 0.810 | 0.877 / 0.873 | 0.856 / 0.868 | 0.605 / 0.661 | 0.642 / 0.642 | 0.651 / 0.662 |
| migreg | 0.937 / 0.799 | 0.941 / 0.943 | 0.950 / 0.888 | 0.743 / 0.810 | 0.854 / 0.873 | 0.838 / 0.868 | 0.625 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| apjepa | 0.922 / 0.890 | 0.943 / 0.943 | 0.936 / 0.923 | 0.867 / 0.789 | 0.865 / 0.873 | 0.869 / 0.864 | 0.589 / 0.607 | 0.643 / 0.642 | 0.629 / 0.639 |
| phasejepa | 0.845 / 0.804 | 0.947 / 0.945 | 0.918 / 0.887 | 0.845 / 0.841 | 0.819 / 0.828 | 0.814 / 0.826 | 0.621 / 0.686 | 0.649 / 0.648 | 0.669 / 0.678 |
| phasejepa [paper] | 0.816 / 0.806 | 0.947 / 0.945 | 0.898 / 0.886 | 0.880 / 0.847 | 0.819 / 0.828 | 0.817 / 0.826 | 0.676 / 0.679 | 0.649 / 0.648 | 0.682 / 0.673 |

#### Small benchmarks: the readings of the 51 tests of the addendum (`block[pred]`, ROC-AUC; Holm over the 51)

| version |  | against | synthetic | SKAB | NAB | in all |
|---|---|---|---|---|---|---|
| `rewm` | A | the default version `lejepa`, trained | not separated | not separated | not separated | 3 not separated |
| `migreg` | A | the default version `lejepa`, trained | not separated | not separated | not separated | 3 not separated |
| `apjepa` | A | the default version `lejepa`, trained | behind | not separated | not separated | 2 not separated, 1 behind |
| `phasejepa` | A | the default version `lejepa`, trained | behind | not separated | not separated | 2 not separated, 1 behind |
| `phasejepa [paper]` | A | the default version `lejepa`, trained | behind | ahead | not separated | 1 behind, 1 ahead, 1 not separated |
| `rewm` | B | its zero-epoch control (that of `lewm`) | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `migreg` | B | its zero-epoch control (that of `lewm`) | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `apjepa` | B | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `phasejepa` | B | its zero-epoch control | not separated | not separated | not separated | 3 not separated |
| `phasejepa [paper]` | B | its zero-epoch control | not separated | training helps | not separated | 2 not separated, 1 training helps |
| `rewm` | C | `lewm`, trained | not separated | ahead | not separated | 2 not separated, 1 ahead |
| `migreg` | C | `lewm`, trained | ahead | ahead | not separated | 2 ahead, 1 not separated |
| `apjepa` | C | `lewm`, trained | not separated | not separated | not separated | 3 not separated |
| `phasejepa` | C | `lewm`, trained | behind | ahead | not separated | 1 behind, 1 ahead, 1 not separated |
| `phasejepa [paper]` | C | `lewm`, trained | behind | ahead | not separated | 1 behind, 1 ahead, 1 not separated |
| `migreg` | C' | `subjepa`, trained | behind | not separated | not separated | 2 not separated, 1 behind |
| `phasejepa [paper]` | D | the default score of `phasejepa`, trained | not separated | not separated | not separated | 3 not separated |

#### Small benchmarks: the 51 tests in full

| test |  | A | B | where | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm, 51) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `rewm` | the default version `lejepa`, trained | synthetic | 15 | 0.928 / 0.941 | -0.014 [-0.030, +0.001] | 3 / 12 | 0.048 | 1.000 | not separated |
| 2 | A | `rewm` | the default version `lejepa`, trained | SKAB | 16 | 0.762 / 0.825 | -0.063 [-0.099, -0.028] | 3 / 13 | 0.008 | 0.229 | not separated |
| 3 | A | `rewm` | the default version `lejepa`, trained | NAB | 7 | 0.605 / 0.628 | -0.023 [-0.078, +0.033] | 3 / 4 | 0.578 | 1.000 | not separated |
| 4 | A | `migreg` | the default version `lejepa`, trained | synthetic | 15 | 0.937 / 0.941 | -0.004 [-0.018, +0.008] | 6 / 9 | 0.720 | 1.000 | not separated |
| 5 | A | `migreg` | the default version `lejepa`, trained | SKAB | 16 | 0.743 / 0.825 | -0.082 [-0.121, -0.042] | 3 / 13 | 0.002 | 0.073 | not separated |
| 6 | A | `migreg` | the default version `lejepa`, trained | NAB | 7 | 0.625 / 0.628 | -0.003 [-0.075, +0.064] | 4 / 3 | 0.938 | 1.000 | not separated |
| 7 | A | `apjepa` | the default version `lejepa`, trained | synthetic | 15 | 0.922 / 0.941 | -0.019 [-0.033, -0.008] | 2 / 13 | 0.001 | 0.042 | behind |
| 8 | A | `apjepa` | the default version `lejepa`, trained | SKAB | 16 | 0.867 / 0.825 | +0.042 [-0.004, +0.079] | 14 / 2 | 0.006 | 0.201 | not separated |
| 9 | A | `apjepa` | the default version `lejepa`, trained | NAB | 7 | 0.589 / 0.628 | -0.039 [-0.103, +0.029] | 3 / 4 | 0.469 | 1.000 | not separated |
| 10 | A | `phasejepa` | the default version `lejepa`, trained | synthetic | 15 | 0.845 / 0.941 | -0.096 [-0.141, -0.056] | 0 / 15 | <0.001 | 0.003 | behind |
| 11 | A | `phasejepa` | the default version `lejepa`, trained | SKAB | 16 | 0.845 / 0.825 | +0.020 [+0.005, +0.034] | 13 / 3 | 0.018 | 0.529 | not separated |
| 12 | A | `phasejepa` | the default version `lejepa`, trained | NAB | 7 | 0.621 / 0.628 | -0.007 [-0.105, +0.088] | 4 / 3 | 0.938 | 1.000 | not separated |
| 13 | A | `phasejepa [paper]` | the default version `lejepa`, trained | synthetic | 15 | 0.816 / 0.941 | -0.126 [-0.180, -0.074] | 0 / 15 | <0.001 | 0.003 | behind |
| 14 | A | `phasejepa [paper]` | the default version `lejepa`, trained | SKAB | 16 | 0.880 / 0.825 | +0.056 [+0.049, +0.063] | 16 / 0 | <0.001 | 0.002 | ahead |
| 15 | A | `phasejepa [paper]` | the default version `lejepa`, trained | NAB | 7 | 0.676 / 0.628 | +0.048 [-0.032, +0.143] | 4 / 3 | 0.578 | 1.000 | not separated |
| 16 | B | `rewm` | its zero-epoch control (that of `lewm`) | synthetic | 15 | 0.928 / 0.799 | +0.129 [+0.079, +0.181] | 15 / 0 | <0.001 | 0.003 | training helps |
| 17 | B | `rewm` | its zero-epoch control (that of `lewm`) | SKAB | 16 | 0.762 / 0.810 | -0.048 [-0.106, +0.012] | 6 / 10 | 0.159 | 1.000 | not separated |
| 18 | B | `rewm` | its zero-epoch control (that of `lewm`) | NAB | 7 | 0.605 / 0.661 | -0.055 [-0.143, +0.035] | 3 / 4 | 0.375 | 1.000 | not separated |
| 19 | B | `migreg` | its zero-epoch control (that of `lewm`) | synthetic | 15 | 0.937 / 0.799 | +0.138 [+0.085, +0.194] | 15 / 0 | <0.001 | 0.003 | training helps |
| 20 | B | `migreg` | its zero-epoch control (that of `lewm`) | SKAB | 16 | 0.743 / 0.810 | -0.067 [-0.129, -0.002] | 5 / 11 | 0.074 | 1.000 | not separated |
| 21 | B | `migreg` | its zero-epoch control (that of `lewm`) | NAB | 7 | 0.625 / 0.661 | -0.035 [-0.122, +0.055] | 3 / 4 | 0.578 | 1.000 | not separated |
| 22 | B | `apjepa` | its zero-epoch control | synthetic | 15 | 0.922 / 0.890 | +0.032 [+0.017, +0.048] | 13 / 2 | <0.001 | 0.012 | training helps |
| 23 | B | `apjepa` | its zero-epoch control | SKAB | 16 | 0.867 / 0.789 | +0.079 [+0.036, +0.118] | 15 / 1 | 0.002 | 0.059 | not separated |
| 24 | B | `apjepa` | its zero-epoch control | NAB | 7 | 0.589 / 0.607 | -0.018 [-0.039, -0.001] | 2 / 5 | 0.156 | 1.000 | not separated |
| 25 | B | `phasejepa` | its zero-epoch control | synthetic | 15 | 0.845 / 0.804 | +0.041 [+0.008, +0.074] | 11 / 4 | 0.048 | 1.000 | not separated |
| 26 | B | `phasejepa` | its zero-epoch control | SKAB | 16 | 0.845 / 0.841 | +0.003 [-0.012, +0.017] | 11 / 5 | 0.298 | 1.000 | not separated |
| 27 | B | `phasejepa` | its zero-epoch control | NAB | 7 | 0.621 / 0.686 | -0.065 [-0.183, +0.042] | 2 / 5 | 0.297 | 1.000 | not separated |
| 28 | B | `phasejepa [paper]` | its zero-epoch control | synthetic | 15 | 0.816 / 0.806 | +0.010 [-0.026, +0.044] | 9 / 6 | 0.599 | 1.000 | not separated |
| 29 | B | `phasejepa [paper]` | its zero-epoch control | SKAB | 16 | 0.880 / 0.847 | +0.033 [+0.023, +0.042] | 15 / 1 | <0.001 | 0.004 | training helps |
| 30 | B | `phasejepa [paper]` | its zero-epoch control | NAB | 7 | 0.676 / 0.679 | -0.003 [-0.035, +0.035] | 2 / 5 | 0.938 | 1.000 | not separated |
| 31 | C | `rewm` | `lewm`, trained | synthetic | 15 | 0.928 / 0.933 | -0.006 [-0.011, -0.001] | 4 / 11 | 0.035 | 0.954 | not separated |
| 32 | C | `rewm` | `lewm`, trained | SKAB | 16 | 0.762 / 0.726 | +0.036 [+0.024, +0.048] | 16 / 0 | <0.001 | 0.002 | ahead |
| 33 | C | `rewm` | `lewm`, trained | NAB | 7 | 0.605 / 0.622 | -0.017 [-0.040, +0.004] | 3 / 4 | 0.375 | 1.000 | not separated |
| 34 | C | `migreg` | `lewm`, trained | synthetic | 15 | 0.937 / 0.933 | +0.004 [+0.002, +0.006] | 15 / 0 | <0.001 | 0.003 | ahead |
| 35 | C | `migreg` | `lewm`, trained | SKAB | 16 | 0.743 / 0.726 | +0.017 [+0.011, +0.024] | 14 / 2 | <0.001 | 0.006 | ahead |
| 36 | C | `migreg` | `lewm`, trained | NAB | 7 | 0.625 / 0.622 | +0.003 [-0.005, +0.012] | 4 / 3 | 0.812 | 1.000 | not separated |
| 37 | C | `apjepa` | `lewm`, trained | synthetic | 15 | 0.922 / 0.933 | -0.011 [-0.031, +0.006] | 5 / 10 | 0.421 | 1.000 | not separated |
| 38 | C | `apjepa` | `lewm`, trained | SKAB | 16 | 0.867 / 0.726 | +0.141 [+0.068, +0.207] | 14 / 2 | 0.003 | 0.089 | not separated |
| 39 | C | `apjepa` | `lewm`, trained | NAB | 7 | 0.589 / 0.622 | -0.033 [-0.121, +0.022] | 4 / 3 | 1.000 | 1.000 | not separated |
| 40 | C | `phasejepa` | `lewm`, trained | synthetic | 15 | 0.845 / 0.933 | -0.088 [-0.136, -0.046] | 0 / 15 | <0.001 | 0.003 | behind |
| 41 | C | `phasejepa` | `lewm`, trained | SKAB | 16 | 0.845 / 0.726 | +0.119 [+0.068, +0.170] | 14 / 2 | <0.001 | 0.012 | ahead |
| 42 | C | `phasejepa` | `lewm`, trained | NAB | 7 | 0.621 / 0.622 | -0.001 [-0.088, +0.084] | 3 / 4 | 0.938 | 1.000 | not separated |
| 43 | C | `phasejepa [paper]` | `lewm`, trained | synthetic | 15 | 0.816 / 0.933 | -0.118 [-0.175, -0.064] | 0 / 15 | <0.001 | 0.003 | behind |
| 44 | C | `phasejepa [paper]` | `lewm`, trained | SKAB | 16 | 0.880 / 0.726 | +0.154 [+0.107, +0.201] | 16 / 0 | <0.001 | 0.002 | ahead |
| 45 | C | `phasejepa [paper]` | `lewm`, trained | NAB | 7 | 0.676 / 0.622 | +0.054 [-0.030, +0.134] | 5 / 2 | 0.375 | 1.000 | not separated |
| 46 | C' | `migreg` | `subjepa`, trained | synthetic | 15 | 0.937 / 0.946 | -0.009 [-0.012, -0.005] | 2 / 13 | <0.001 | 0.016 | behind |
| 47 | C' | `migreg` | `subjepa`, trained | SKAB | 16 | 0.743 / 0.762 | -0.019 [-0.056, +0.021] | 5 / 11 | 0.348 | 1.000 | not separated |
| 48 | C' | `migreg` | `subjepa`, trained | NAB | 7 | 0.625 / 0.640 | -0.014 [-0.032, -0.000] | 2 / 5 | 0.219 | 1.000 | not separated |
| 49 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | synthetic | 15 | 0.816 / 0.845 | -0.029 [-0.048, -0.012] | 5 / 10 | 0.022 | 0.603 | not separated |
| 50 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | SKAB | 16 | 0.880 / 0.845 | +0.036 [+0.017, +0.056] | 12 / 4 | 0.006 | 0.201 | not separated |
| 51 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | NAB | 7 | 0.676 / 0.621 | +0.055 [-0.024, +0.150] | 5 / 2 | 0.297 | 1.000 | not separated |

<!-- LATE:END -->

### 7.26 ASD and HAI: two real datasets outside TSB-AD

<!-- REAL:BEGIN -->

*Added 2026-12-25.* Every benchmark of the time-series detector before this one is a generator, SKAB, NAB or TSB-AD. This section adds two real, multivariate datasets that TSB-AD does not hold, and runs the default version, `lewm` and the four versions of Section 4.17 on them: **ASD**, 45 days of 19 metrics from each of 12 servers of an internet company (InterFusion, KDD 2021), and **HAI**, a testbed of industrial control (a boiler, a turbine and a water-treatment process) recorded once a second in normal operation and under attacks on its controllers, in its versions 21.03 (79 channels) and 22.04 (86 channels). Both are public without a request form; WADI is not and was left out. That makes 21 series: the 12 servers of ASD, five test recordings of HAI 21.03 and four of HAI 22.04.

**Setup.** The plan is `results/real_plan.md`, committed with the conversion script and the queue before any detector was run on these data (commit bd319ad); the script that computes the tests was committed before the queue was started (commit 4af4b73). `benchmarks/prepare_real_sets.py` writes the series in the file format of TSB-AD, so the runner and the nine measures are those of Section 7.9. A server of ASD is one series, its 30 days of training data followed by its 15 days of test data. A test recording of HAI is one series; its training prefix is the last 100,000 rows (about 28 hours) of the last training recording of its version, which is ours and was not varied. Class defaults, no tuning, the seeds 42, 0 and 1; the value of a series is its mean VUS-PR over the three.

Before the plan only the data had been looked at, and one property of them shaped it. The detector divides every channel by its standard deviation in the training prefix plus 1e-8, so a channel that is constant there and has another value later is multiplied by 1e8 (Section 7.9, finding 8). In HAI 21 and 27 channels are constant in the prefix, and in HAI 22.04 two to nine of them have another value in every row of the test recordings. The plan therefore fixed two readings of every run: **shipped**, the detector as it is, and **unit**, in which such a channel is divided by 1 when a series is scored (`bench_tsb.py --unit-const`). The comparison of the versions was to rest on unit, and each reading has the same 17 tests on the 21 series with a Holm correction of its own: every version against the default version (A), against its zero-epoch control (B) and against `lewm` (C), and the paper's score of `phasejepa` against its default score (D). The plan has no tests per dataset: nine HAI series cannot pass a correction over 17.

All 228 runs of the queue have every series, none failed and no score is outside the finite numbers (51 minutes, up to 14 processes at a time on two GPUs; a check on one series of each list came before it, with scores only). The references without a JEPA were run after it with one seed.

**Findings.**

1. **On the 21 series no version is separated from the default version.** In the reading unit the means are 0.121 for the default version, 0.108 for `lewm`, 0.094 for `rewm`, 0.103 for `migreg`, 0.169 for `apjepa`, 0.171 for `phasejepa` and 0.121 for `phasejepa` with the score of its paper. One of the 17 tests is significant after the correction: `rewm` is behind `lewm` (0.014 lower, on 18 of the 21 series), as on TSB-AD (Section 7.25, finding 4). `migreg` is not separated from `lewm` here either.
2. **The two datasets put the versions in opposite orders** (no tests). On ASD the versions with the network of `lewm` are in front (`migreg` 0.128, `lewm` 0.118, `rewm` 0.104, the default version 0.103) and `phasejepa` is last (0.045, below the default version on 10 of the 12 servers). On HAI it is the other way round: `phasejepa` has 0.508 and `apjepa` 0.410 on HAI 21.03, where the default version has 0.220 and the three with the network of `lewm` 0.088 to 0.123; on HAI 22.04 they have 0.126 and 0.097 against 0.052. `phasejepa` and `apjepa` are above the default version on all nine HAI recordings. The differences cancel on the 21 series, which is why the tests of finding 1 separate nothing.
3. **`phasejepa` learns on HAI.** Trained, it has 0.508 against 0.225 with zero epochs on HAI 21.03 and 0.126 against 0.055 on HAI 22.04, higher on all nine recordings (no test). On ASD training changes nothing for it (0.045 against 0.052), and on TSB-AD it did not either (Section 7.25, finding 5). HAI is the data of this study that is closest to what its paper is about: many channels of one plant, sampled densely. The score of its paper is below its default score on HAI (0.323 against 0.508 and 0.080 against 0.126).
4. **`apjepa` is ahead on HAI without training**, as on TSB-AD: 0.410 against 0.404 with zero epochs on HAI 21.03 and 0.097 against 0.093 on HAI 22.04.
5. **Training hurts the versions with the network of `lewm` on HAI 21.03** (no test). `lewm`, `rewm` and `migreg` have 0.123, 0.104 and 0.088 trained and 0.193 before training, lower on all five recordings; their `embed` score falls as well (0.084 to 0.093 against 0.147). On ASD training helps the same three on 10 or 11 of the 12 servers (by 0.049 to 0.073). The default version gains 0.047 on ASD (11 of 12 servers) and is not moved on HAI (+0.028 and -0.006).
6. **The controls without a network are above every version** (one seed, no tests). A Gaussian on raw windows of 100 timestamps has 0.232 on ASD, 0.592 on HAI 21.03 and 0.338 on HAI 22.04, 0.338 over the 21 series, twice the best `pred` mean of a version (0.171) and above the best score of any version (`embed` of `phasejepa`, 0.221). A Gaussian on raw patches has the highest value of all rows on ASD (0.299). The scores of whole windows of the default version are above its `pred` score, as on TSB-AD (`window` 0.199 and `multiscale` 0.191 against 0.122 with the same seed), and below both controls. PyOD's `TimeSeriesOD` with `KNN` and with `AutoEncoder` have 0.158 and 0.168 over the 21 series: above the default version (0.121) and level with `apjepa` and `phasejepa`. They are not above them everywhere: on ASD both are higher than the `pred` score of every version (0.150 and 0.183 against 0.128 at most), and on HAI `phasejepa` and `apjepa` are far above both (0.508 and 0.410 against 0.244 and 0.230 on HAI 21.03, 0.126 and 0.097 against 0.075 and 0.044 on HAI 22.04). `IForest` in the same wrapper has 0.098. The Gaussian on raw windows is above all three of PyOD's detectors on every dataset.
7. **Neither reading of the constant channels is the right one.** On ASD the detector as it is has higher means than the reading unit for every version (0.183 against 0.103 for the default version). The reason is in the data (looked at for all servers after the results; the plan had looked at two): on eight of the twelve servers one channel that is constant in the training part moves in the test part, in 0.02 to 7.6 % of its rows, and on seven of the eight every one of those rows is labelled anomalous. The factor 1e8 makes that move the whole score, and there it is a correct alarm; divided by 1, the same move, at most 0.5 in the units of the data, is small next to the standardised channels. On HAI 21.03 the two readings agree to within 0.015. On HAI 22.04 the detector as it is says little, as the plan expected: `phasejepa` falls from 0.126 to 0.044 and every version is between 0.044 and 0.088, where 0.5 to 2.4 % of the rows are anomalous. So a floor of 1e-8 turns any change of such a channel into the whole score, which is right when the change is the anomaly and wrong when the plant is in another setting for a whole recording, and a divisor of 1 hides a change that matters.
8. **The planned tests read the same in both readings but one.** In the detector as it is, `apjepa` is ahead of the default version on the 21 series (0.234 against 0.170, on 16 series; corrected p = 0.03); in the reading unit that test is not significant (0.169 against 0.121, on 13 series). The other 16 tests agree, `rewm` behind `lewm` among them.
9. **Seeds and measures** (no tests). Between the three seeds the mean of a trained version on the 21 series moves by 0.002 to 0.020. The nine measures do not rank the versions alike: `phasejepa` has the highest VUS-PR, AUC-PR and Standard-F1 of the seven readings and, with the score of its paper, the two lowest VUS-ROC and AUC-ROC.
10. **Cost.** A fit takes 4 to 8 seconds on a server of ASD and 19 to 43 seconds on a HAI series, scoring up to 40 seconds; no run needs more than 0.5 GB of GPU memory. PyOD's `KNN` and `AutoEncoder` needed 10 to 30 minutes for a HAI series on CPU cores of a busy machine.

**What this means.**

* What the study says on its other benchmarks holds on these two datasets: no version is ahead of the default version on all data, which version leads depends on the dataset, training adds little or, for `lewm` and its relatives on HAI, takes away, a Gaussian without a network is above every JEPA version, and PyOD's windowed `KNN` and `AutoEncoder` are above the default version.
* `phasejepa` and `apjepa` are the two to try on recordings of a plant. They are the versions without a Transformer over the patches, they lead on all nine HAI recordings, and they had the highest means on SKAB, the other testbed of the study (Section 7.25, finding 9). On the servers of ASD both are behind the default version. This rests on nine recordings of one testbed and on no planned test.
* How the detector scales a channel that is constant in the training data decides results on real multivariate data: 8 of the 12 servers of ASD and every HAI recording have such channels. The current rule is right on ASD and fails on HAI 22.04. Changing it in the library is a decision of its own and was not part of the plan.
* The default version and the default score of the detector are unchanged, as the plan says.
* The limits: 21 series from two sources, 12 of them from one, so a test on the 21 is mostly a test on ASD and nothing here shows that a difference would hold on other data; the statements per dataset are not planned tests; the length of the HAI prefix is ours and was not varied; one training budget; the references have one seed. Findings 2 to 7, 9 and 10 are not planned tests, and the description of the constant channels on all servers of ASD was made after the results were read.

Coverage: 216 of 216 runs of the queue are there (two readings, three lists, the seeds 42, 0 and 1, twelve runs each); series with an error: 0; fitting and scoring took 9.1 hours in all; largest GPU memory of a run 0.5 GB.

No run has a `pred` score that is not finite or constant.

#### The 21 series (`results/real/manifest.csv`)

| dataset | series | timestamps of a series | channels | training prefix | anomalous timestamps, % | anomalous stretches of a series | channels constant in the prefix |
|---|---|---|---|---|---|---|---|
| ASD | 12 | 11,611 to 12,960 | 19 | 7,291 to 8,640 | 0.4 to 3.4 | 3 to 10 | 0 to 2 |
| HAI 21.03 | 5 | 139,601 to 218,801 | 79 | 100,000 | 0.4 to 1.6 | 5 to 20 | 21 to 21 |
| HAI 22.04 | 4 | 162,400 to 229,600 | 86 | 100,000 | 0.5 to 2.4 | 7 to 24 | 27 to 27 |

#### Mean VUS-PR, **reading unit** (a channel that is constant in the training prefix is scaled by 1): trained / zero epochs, mean of the seeds 42, 0 and 1; the rows below the versions have one seed and no zero-epoch run

| version | score | ASD (12) | HAI 21.03 (5) | HAI 22.04 (4) | all 21 series |
|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.103 / 0.056 | 0.220 / 0.192 | 0.052 / 0.058 | 0.121 / 0.089 |
| lejepa (default) | `embed` | 0.107 / 0.110 | 0.200 / 0.189 | 0.050 / 0.055 | 0.118 / 0.118 |
| lejepa (default) | `combined` | 0.105 / 0.091 | 0.209 / 0.190 | 0.051 / 0.056 | 0.119 / 0.108 |
| lewm | `pred` | 0.118 / 0.055 | 0.123 / 0.193 | 0.059 / 0.058 | 0.108 / 0.088 |
| lewm | `embed` | 0.134 / 0.159 | 0.089 / 0.147 | 0.056 / 0.058 | 0.109 / 0.137 |
| lewm | `combined` | 0.140 / 0.136 | 0.121 / 0.151 | 0.060 / 0.058 | 0.120 / 0.125 |
| rewm | `pred` | 0.104 / 0.055 | 0.104 / 0.193 | 0.054 / 0.058 | 0.094 / 0.088 |
| rewm | `embed` | 0.136 / 0.159 | 0.093 / 0.147 | 0.047 / 0.058 | 0.109 / 0.137 |
| rewm | `combined` | 0.137 / 0.136 | 0.107 / 0.151 | 0.050 / 0.058 | 0.113 / 0.125 |
| migreg | `pred` | 0.128 / 0.055 | 0.088 / 0.193 | 0.050 / 0.058 | 0.103 / 0.088 |
| migreg | `embed` | 0.142 / 0.159 | 0.084 / 0.147 | 0.051 / 0.058 | 0.111 / 0.137 |
| migreg | `combined` | 0.149 / 0.136 | 0.088 / 0.151 | 0.050 / 0.058 | 0.116 / 0.125 |
| apjepa | `pred` | 0.093 / 0.088 | 0.410 / 0.404 | 0.097 / 0.093 | 0.169 / 0.164 |
| apjepa | `embed` | 0.138 / 0.159 | 0.177 / 0.147 | 0.047 / 0.058 | 0.130 / 0.137 |
| apjepa | `combined` | 0.122 / 0.140 | 0.230 / 0.166 | 0.060 / 0.063 | 0.136 / 0.131 |
| phasejepa | `pred` | 0.045 / 0.052 | 0.508 / 0.225 | 0.126 / 0.055 | 0.171 / 0.094 |
| phasejepa | `embed` | 0.177 / 0.144 | 0.444 / 0.428 | 0.077 / 0.069 | 0.221 / 0.198 |
| phasejepa | `combined` | 0.145 / 0.114 | 0.494 / 0.335 | 0.086 / 0.070 | 0.217 / 0.158 |
| phasejepa [paper] | `pred` | 0.050 / 0.059 | 0.323 / 0.224 | 0.080 / 0.055 | 0.121 / 0.098 |
| phasejepa [paper] | `embed` | 0.177 / 0.144 | 0.444 / 0.428 | 0.077 / 0.069 | 0.221 / 0.198 |
| phasejepa [paper] | `combined` | 0.140 / 0.116 | 0.402 / 0.334 | 0.080 / 0.069 | 0.191 / 0.159 |
| default version, score `window` |  | 0.219 | 0.247 | 0.082 | 0.199 |
| default version, score `multiscale` |  | 0.195 | 0.267 | 0.082 | 0.191 |
| no network: Gaussian on raw patches |  | 0.299 | 0.272 | 0.124 | 0.259 |
| no network: Gaussian on raw windows of 100 timestamps |  | 0.232 | 0.592 | 0.338 | 0.338 |
| PyOD `TimeSeriesOD` with `KNN` |  | 0.150 | 0.244 | 0.075 | 0.158 |
| PyOD `TimeSeriesOD` with `AutoEncoder` |  | 0.183 | 0.230 | 0.044 | 0.168 |
| PyOD `TimeSeriesOD` with `IForest` |  | 0.118 | 0.072 | 0.070 | 0.098 |

#### Mean VUS-PR, **reading shipped** (the detector as it is): trained / zero epochs, mean of the seeds 42, 0 and 1; the rows below the versions have one seed and no zero-epoch run

| version | score | ASD (12) | HAI 21.03 (5) | HAI 22.04 (4) | all 21 series |
|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.183 / 0.137 | 0.224 / 0.196 | 0.064 / 0.062 | 0.170 / 0.137 |
| lejepa (default) | `embed` | 0.186 / 0.189 | 0.204 / 0.193 | 0.058 / 0.057 | 0.166 / 0.165 |
| lejepa (default) | `combined` | 0.184 / 0.169 | 0.213 / 0.194 | 0.061 / 0.053 | 0.168 / 0.153 |
| lewm | `pred` | 0.222 / 0.156 | 0.128 / 0.196 | 0.055 / 0.062 | 0.168 / 0.148 |
| lewm | `embed` | 0.221 / 0.236 | 0.093 / 0.150 | 0.060 / 0.067 | 0.160 / 0.183 |
| lewm | `combined` | 0.247 / 0.229 | 0.127 / 0.156 | 0.058 / 0.074 | 0.183 / 0.182 |
| rewm | `pred` | 0.211 / 0.156 | 0.109 / 0.196 | 0.072 / 0.062 | 0.160 / 0.148 |
| rewm | `embed` | 0.220 / 0.236 | 0.097 / 0.150 | 0.068 / 0.067 | 0.162 / 0.183 |
| rewm | `combined` | 0.243 / 0.229 | 0.112 / 0.156 | 0.070 / 0.074 | 0.179 / 0.182 |
| migreg | `pred` | 0.234 / 0.156 | 0.093 / 0.196 | 0.070 / 0.062 | 0.169 / 0.148 |
| migreg | `embed` | 0.227 / 0.236 | 0.089 / 0.150 | 0.054 / 0.067 | 0.161 / 0.183 |
| migreg | `combined` | 0.256 / 0.229 | 0.094 / 0.156 | 0.062 / 0.074 | 0.180 / 0.182 |
| apjepa | `pred` | 0.206 / 0.201 | 0.416 / 0.408 | 0.088 / 0.073 | 0.234 / 0.226 |
| apjepa | `embed` | 0.215 / 0.236 | 0.182 / 0.150 | 0.054 / 0.067 | 0.177 / 0.183 |
| apjepa | `combined` | 0.224 / 0.238 | 0.235 / 0.169 | 0.056 / 0.070 | 0.195 / 0.190 |
| phasejepa | `pred` | 0.145 / 0.171 | 0.515 / 0.232 | 0.044 / 0.044 | 0.214 / 0.161 |
| phasejepa | `embed` | 0.286 / 0.248 | 0.448 / 0.432 | 0.113 / 0.092 | 0.292 / 0.262 |
| phasejepa | `combined` | 0.263 / 0.230 | 0.497 / 0.336 | 0.116 / 0.094 | 0.291 / 0.229 |
| phasejepa [paper] | `pred` | 0.150 / 0.184 | 0.328 / 0.230 | 0.044 / 0.044 | 0.172 / 0.168 |
| phasejepa [paper] | `embed` | 0.286 / 0.248 | 0.448 / 0.432 | 0.113 / 0.092 | 0.292 / 0.262 |
| phasejepa [paper] | `combined` | 0.257 / 0.232 | 0.405 / 0.336 | 0.115 / 0.094 | 0.265 / 0.230 |
| default version, score `window` |  | 0.211 | 0.247 | 0.067 | 0.192 |
| default version, score `multiscale` |  | 0.208 | 0.268 | 0.082 | 0.199 |
| no network: Gaussian on raw patches |  | 0.324 | 0.274 | 0.043 | 0.258 |

#### The 17 tests of the plan, reading unit: `pred`, VUS-PR, all 21 series, the value of a series is its mean over the three seeds (two-sided Wilcoxon signed-rank; Holm over the 17; CI: bootstrap over series)

| test |  | A | B | reading of the detector | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 17) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `rewm` | the default version `lejepa`, trained | unit | 21 | 0.094 / 0.121 | -0.027 [-0.062, +0.000] | 10 / 11 | 0.473 | 1.000 | not separated |
| 2 | A | `migreg` | the default version `lejepa`, trained | unit | 21 | 0.103 / 0.121 | -0.018 [-0.057, +0.015] | 13 / 8 | 1.000 | 1.000 | not separated |
| 3 | A | `apjepa` | the default version `lejepa`, trained | unit | 21 | 0.169 / 0.121 | +0.048 [+0.009, +0.095] | 13 / 8 | 0.076 | 0.988 | not separated |
| 4 | A | `phasejepa` | the default version `lejepa`, trained | unit | 21 | 0.171 / 0.121 | +0.050 [-0.014, +0.119] | 11 / 10 | 0.452 | 1.000 | not separated |
| 5 | A | `phasejepa [paper]` | the default version `lejepa`, trained | unit | 21 | 0.121 / 0.121 | -0.000 [-0.033, +0.033] | 10 / 11 | 0.838 | 1.000 | not separated |
| 6 | B | `rewm` | its zero-epoch control (that of `lewm`) | unit | 21 | 0.094 / 0.088 | +0.006 [-0.026, +0.037] | 12 / 9 | 0.658 | 1.000 | not separated |
| 7 | B | `migreg` | its zero-epoch control (that of `lewm`) | unit | 21 | 0.103 / 0.088 | +0.015 [-0.023, +0.053] | 13 / 8 | 0.432 | 1.000 | not separated |
| 8 | B | `apjepa` | its zero-epoch control | unit | 21 | 0.169 / 0.164 | +0.005 [-0.008, +0.018] | 14 / 7 | 0.243 | 1.000 | not separated |
| 9 | B | `phasejepa` | its zero-epoch control | unit | 21 | 0.171 / 0.094 | +0.077 [+0.025, +0.137] | 15 / 6 | 0.014 | 0.212 | not separated |
| 10 | B | `phasejepa [paper]` | its zero-epoch control | unit | 21 | 0.121 / 0.098 | +0.023 [-0.001, +0.050] | 14 / 7 | 0.103 | 1.000 | not separated |
| 11 | B | `lejepa` | its zero-epoch control | unit | 21 | 0.121 / 0.089 | +0.032 [+0.012, +0.054] | 15 / 6 | 0.009 | 0.144 | not separated |
| 12 | C | `rewm` | `lewm`, trained | unit | 21 | 0.094 / 0.108 | -0.014 [-0.018, -0.009] | 3 / 18 | <0.001 | <0.001 | behind |
| 13 | C | `migreg` | `lewm`, trained | unit | 21 | 0.103 / 0.108 | -0.004 [-0.017, +0.007] | 12 / 9 | 0.838 | 1.000 | not separated |
| 14 | C | `apjepa` | `lewm`, trained | unit | 21 | 0.169 / 0.108 | +0.062 [+0.007, +0.124] | 10 / 11 | 0.473 | 1.000 | not separated |
| 15 | C | `phasejepa` | `lewm`, trained | unit | 21 | 0.171 / 0.108 | +0.063 [-0.018, +0.150] | 11 / 10 | 0.562 | 1.000 | not separated |
| 16 | C | `phasejepa [paper]` | `lewm`, trained | unit | 21 | 0.121 / 0.108 | +0.013 [-0.040, +0.072] | 10 / 11 | 1.000 | 1.000 | not separated |
| 17 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | unit | 21 | 0.121 / 0.171 | -0.050 [-0.095, -0.013] | 7 / 14 | 0.032 | 0.447 | not separated |

#### The 17 tests of the plan, reading shipped: `pred`, VUS-PR, all 21 series, the value of a series is its mean over the three seeds (two-sided Wilcoxon signed-rank; Holm over the 17; CI: bootstrap over series)

| test |  | A | B | reading of the detector | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 17) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `rewm` | the default version `lejepa`, trained | shipped | 21 | 0.160 / 0.170 | -0.010 [-0.048, +0.020] | 12 / 9 | 0.633 | 1.000 | not separated |
| 2 | A | `migreg` | the default version `lejepa`, trained | shipped | 21 | 0.169 / 0.170 | -0.001 [-0.044, +0.037] | 14 / 7 | 0.393 | 1.000 | not separated |
| 3 | A | `apjepa` | the default version `lejepa`, trained | shipped | 21 | 0.234 / 0.170 | +0.064 [+0.027, +0.108] | 16 / 5 | 0.002 | 0.032 | ahead |
| 4 | A | `phasejepa` | the default version `lejepa`, trained | shipped | 21 | 0.214 / 0.170 | +0.044 [-0.020, +0.115] | 9 / 12 | 0.658 | 1.000 | not separated |
| 5 | A | `phasejepa [paper]` | the default version `lejepa`, trained | shipped | 21 | 0.172 / 0.170 | +0.002 [-0.033, +0.039] | 9 / 12 | 0.919 | 1.000 | not separated |
| 6 | B | `rewm` | its zero-epoch control (that of `lewm`) | shipped | 21 | 0.160 / 0.148 | +0.012 [-0.023, +0.047] | 14 / 7 | 0.304 | 1.000 | not separated |
| 7 | B | `migreg` | its zero-epoch control (that of `lewm`) | shipped | 21 | 0.169 / 0.148 | +0.021 [-0.020, +0.063] | 15 / 6 | 0.229 | 1.000 | not separated |
| 8 | B | `apjepa` | its zero-epoch control | shipped | 21 | 0.234 / 0.226 | +0.008 [-0.007, +0.024] | 13 / 8 | 0.304 | 1.000 | not separated |
| 9 | B | `phasejepa` | its zero-epoch control | shipped | 21 | 0.214 / 0.161 | +0.053 [-0.009, +0.120] | 10 / 11 | 0.432 | 1.000 | not separated |
| 10 | B | `phasejepa [paper]` | its zero-epoch control | shipped | 21 | 0.172 / 0.168 | +0.004 [-0.035, +0.039] | 10 / 11 | 0.919 | 1.000 | not separated |
| 11 | B | `lejepa` | its zero-epoch control | shipped | 21 | 0.170 / 0.137 | +0.033 [+0.012, +0.056] | 16 / 5 | 0.011 | 0.170 | not separated |
| 12 | C | `rewm` | `lewm`, trained | shipped | 21 | 0.160 / 0.168 | -0.008 [-0.016, +0.002] | 4 / 17 | 0.003 | 0.046 | behind |
| 13 | C | `migreg` | `lewm`, trained | shipped | 21 | 0.169 / 0.168 | +0.001 [-0.012, +0.013] | 15 / 6 | 0.412 | 1.000 | not separated |
| 14 | C | `apjepa` | `lewm`, trained | shipped | 21 | 0.234 / 0.168 | +0.066 [+0.012, +0.128] | 11 / 10 | 0.229 | 1.000 | not separated |
| 15 | C | `phasejepa` | `lewm`, trained | shipped | 21 | 0.214 / 0.168 | +0.046 [-0.039, +0.138] | 8 / 13 | 0.946 | 1.000 | not separated |
| 16 | C | `phasejepa [paper]` | `lewm`, trained | shipped | 21 | 0.172 / 0.168 | +0.004 [-0.054, +0.067] | 8 / 13 | 0.633 | 1.000 | not separated |
| 17 | D | `phasejepa [paper]` | the default score of `phasejepa`, trained | shipped | 21 | 0.172 / 0.214 | -0.042 [-0.088, -0.004] | 10 / 11 | 0.320 | 1.000 | not separated |

#### The two readings of the detector side by side (16 of 17 tests read the same)

| comparison | version | against | reading unit | reading shipped | the same |
|---|---|---|---|---|---|
| A | `rewm` | the default version `lejepa`, trained | not separated | not separated | yes |
| A | `migreg` | the default version `lejepa`, trained | not separated | not separated | yes |
| A | `apjepa` | the default version `lejepa`, trained | not separated | ahead | no |
| A | `phasejepa` | the default version `lejepa`, trained | not separated | not separated | yes |
| A | `phasejepa [paper]` | the default version `lejepa`, trained | not separated | not separated | yes |
| B | `rewm` | its zero-epoch control (that of `lewm`) | not separated | not separated | yes |
| B | `migreg` | its zero-epoch control (that of `lewm`) | not separated | not separated | yes |
| B | `apjepa` | its zero-epoch control | not separated | not separated | yes |
| B | `phasejepa` | its zero-epoch control | not separated | not separated | yes |
| B | `phasejepa [paper]` | its zero-epoch control | not separated | not separated | yes |
| B | `lejepa` | its zero-epoch control | not separated | not separated | yes |
| C | `rewm` | `lewm`, trained | behind | behind | yes |
| C | `migreg` | `lewm`, trained | not separated | not separated | yes |
| C | `apjepa` | `lewm`, trained | not separated | not separated | yes |
| C | `phasejepa` | `lewm`, trained | not separated | not separated | yes |
| C | `phasejepa [paper]` | `lewm`, trained | not separated | not separated | yes |
| D | `phasejepa [paper]` | the default score of `phasejepa`, trained | not separated | not separated | yes |

#### Not tested: the comparisons per dataset, reading unit: mean difference A − B of VUS-PR (`pred`, mean of three seeds), in brackets the series on which A / B is better

|  | A | B | ASD (12) | HAI 21.03 (5) | HAI 22.04 (4) | all 21 series |
|---|---|---|---|---|---|---|
| A | `rewm` | the default version `lejepa`, trained | +0.001 (7 / 5) | -0.116 (0 / 5) | +0.001 (3 / 1) | -0.027 (10 / 11) |
| A | `migreg` | the default version `lejepa`, trained | +0.025 (10 / 2) | -0.132 (1 / 4) | -0.002 (2 / 2) | -0.018 (13 / 8) |
| A | `apjepa` | the default version `lejepa`, trained | -0.010 (4 / 8) | +0.190 (5 / 0) | +0.045 (4 / 0) | +0.048 (13 / 8) |
| A | `phasejepa` | the default version `lejepa`, trained | -0.058 (2 / 10) | +0.288 (5 / 0) | +0.074 (4 / 0) | +0.050 (11 / 10) |
| A | `phasejepa [paper]` | the default version `lejepa`, trained | -0.053 (2 / 10) | +0.103 (5 / 0) | +0.027 (3 / 1) | -0.000 (10 / 11) |
| B | `rewm` | its zero-epoch control (that of `lewm`) | +0.049 (10 / 2) | -0.089 (0 / 5) | -0.005 (2 / 2) | +0.006 (12 / 9) |
| B | `migreg` | its zero-epoch control (that of `lewm`) | +0.073 (11 / 1) | -0.105 (0 / 5) | -0.008 (2 / 2) | +0.015 (13 / 8) |
| B | `apjepa` | its zero-epoch control | +0.005 (7 / 5) | +0.006 (3 / 2) | +0.005 (4 / 0) | +0.005 (14 / 7) |
| B | `phasejepa` | its zero-epoch control | -0.007 (6 / 6) | +0.283 (5 / 0) | +0.071 (4 / 0) | +0.077 (15 / 6) |
| B | `phasejepa [paper]` | its zero-epoch control | -0.009 (5 / 7) | +0.100 (5 / 0) | +0.024 (4 / 0) | +0.023 (14 / 7) |
| B | `lejepa` | its zero-epoch control | +0.047 (11 / 1) | +0.028 (2 / 3) | -0.006 (2 / 2) | +0.032 (15 / 6) |
| C | `rewm` | `lewm`, trained | -0.014 (0 / 12) | -0.019 (1 / 4) | -0.006 (2 / 2) | -0.014 (3 / 18) |
| C | `migreg` | `lewm`, trained | +0.010 (10 / 2) | -0.035 (1 / 4) | -0.009 (1 / 3) | -0.004 (12 / 9) |
| C | `apjepa` | `lewm`, trained | -0.025 (2 / 10) | +0.287 (5 / 0) | +0.038 (3 / 1) | +0.062 (10 / 11) |
| C | `phasejepa` | `lewm`, trained | -0.072 (2 / 10) | +0.385 (5 / 0) | +0.067 (4 / 0) | +0.063 (11 / 10) |
| C | `phasejepa [paper]` | `lewm`, trained | -0.067 (2 / 10) | +0.200 (5 / 0) | +0.020 (3 / 1) | +0.013 (10 / 11) |
| D | `phasejepa [paper]` | the default score of `phasejepa`, trained | +0.005 (6 / 6) | -0.185 (1 / 4) | -0.047 (0 / 4) | -0.050 (7 / 14) |

#### Not tested: the comparisons per dataset, reading shipped: mean difference A − B of VUS-PR (`pred`, mean of three seeds), in brackets the series on which A / B is better

|  | A | B | ASD (12) | HAI 21.03 (5) | HAI 22.04 (4) | all 21 series |
|---|---|---|---|---|---|---|
| A | `rewm` | the default version `lejepa`, trained | +0.028 (9 / 3) | -0.116 (1 / 4) | +0.008 (2 / 2) | -0.010 (12 / 9) |
| A | `migreg` | the default version `lejepa`, trained | +0.051 (11 / 1) | -0.131 (1 / 4) | +0.005 (2 / 2) | -0.001 (14 / 7) |
| A | `apjepa` | the default version `lejepa`, trained | +0.023 (8 / 4) | +0.192 (5 / 0) | +0.023 (3 / 1) | +0.064 (16 / 5) |
| A | `phasejepa` | the default version `lejepa`, trained | -0.038 (4 / 8) | +0.291 (5 / 0) | -0.021 (0 / 4) | +0.044 (9 / 12) |
| A | `phasejepa [paper]` | the default version `lejepa`, trained | -0.033 (4 / 8) | +0.104 (5 / 0) | -0.021 (0 / 4) | +0.002 (9 / 12) |
| B | `rewm` | its zero-epoch control (that of `lewm`) | +0.055 (11 / 1) | -0.088 (0 / 5) | +0.011 (3 / 1) | +0.012 (14 / 7) |
| B | `migreg` | its zero-epoch control (that of `lewm`) | +0.078 (11 / 1) | -0.103 (0 / 5) | +0.008 (4 / 0) | +0.021 (15 / 6) |
| B | `apjepa` | its zero-epoch control | +0.006 (6 / 6) | +0.008 (3 / 2) | +0.015 (4 / 0) | +0.008 (13 / 8) |
| B | `phasejepa` | its zero-epoch control | -0.026 (4 / 8) | +0.283 (5 / 0) | +0.000 (1 / 3) | +0.053 (10 / 11) |
| B | `phasejepa [paper]` | its zero-epoch control | -0.035 (4 / 8) | +0.098 (5 / 0) | -0.000 (1 / 3) | +0.004 (10 / 11) |
| B | `lejepa` | its zero-epoch control | +0.046 (11 / 1) | +0.028 (2 / 3) | +0.003 (3 / 1) | +0.033 (16 / 5) |
| C | `rewm` | `lewm`, trained | -0.011 (1 / 11) | -0.020 (0 / 5) | +0.017 (3 / 1) | -0.008 (4 / 17) |
| C | `migreg` | `lewm`, trained | +0.012 (10 / 2) | -0.035 (1 / 4) | +0.015 (4 / 0) | +0.001 (15 / 6) |
| C | `apjepa` | `lewm`, trained | -0.016 (2 / 10) | +0.288 (5 / 0) | +0.032 (4 / 0) | +0.066 (11 / 10) |
| C | `phasejepa` | `lewm`, trained | -0.077 (2 / 10) | +0.387 (5 / 0) | -0.012 (1 / 3) | +0.046 (8 / 13) |
| C | `phasejepa [paper]` | `lewm`, trained | -0.072 (2 / 10) | +0.200 (5 / 0) | -0.012 (1 / 3) | +0.004 (8 / 13) |
| D | `phasejepa [paper]` | the default score of `phasejepa`, trained | +0.005 (6 / 6) | -0.187 (1 / 4) | -0.000 (3 / 1) | -0.042 (10 / 11) |

#### Not tested: mean VUS-PR of `pred` on all 21 series with each seed

| reading | version | run | seed 42 | seed 0 | seed 1 | largest difference between seeds |
|---|---|---|---|---|---|---|
| unit | lejepa | trained | 0.122 | 0.122 | 0.120 | 0.002 |
| unit | lejepa | zero epochs | 0.093 | 0.087 | 0.088 | 0.006 |
| unit | lewm | trained | 0.120 | 0.099 | 0.104 | 0.020 |
| unit | lewm | zero epochs | 0.099 | 0.094 | 0.072 | 0.026 |
| unit | rewm | trained | 0.098 | 0.094 | 0.091 | 0.007 |
| unit | rewm | zero epochs | 0.099 | 0.094 | 0.072 | 0.026 |
| unit | migreg | trained | 0.104 | 0.100 | 0.107 | 0.007 |
| unit | migreg | zero epochs | 0.099 | 0.094 | 0.072 | 0.026 |
| unit | apjepa | trained | 0.169 | 0.168 | 0.171 | 0.003 |
| unit | apjepa | zero epochs | 0.169 | 0.167 | 0.156 | 0.013 |
| unit | phasejepa | trained | 0.169 | 0.170 | 0.174 | 0.004 |
| unit | phasejepa | zero epochs | 0.091 | 0.095 | 0.096 | 0.005 |
| unit | phasejepa [paper] | trained | 0.113 | 0.129 | 0.120 | 0.016 |
| unit | phasejepa [paper] | zero epochs | 0.096 | 0.100 | 0.097 | 0.004 |
| shipped | lejepa | trained | 0.173 | 0.170 | 0.168 | 0.005 |
| shipped | lejepa | zero epochs | 0.142 | 0.136 | 0.132 | 0.010 |
| shipped | lewm | trained | 0.175 | 0.167 | 0.162 | 0.013 |
| shipped | lewm | zero epochs | 0.155 | 0.155 | 0.133 | 0.023 |
| shipped | rewm | trained | 0.158 | 0.164 | 0.158 | 0.007 |
| shipped | rewm | zero epochs | 0.155 | 0.155 | 0.133 | 0.023 |
| shipped | migreg | trained | 0.166 | 0.171 | 0.171 | 0.005 |
| shipped | migreg | zero epochs | 0.155 | 0.155 | 0.133 | 0.023 |
| shipped | apjepa | trained | 0.235 | 0.233 | 0.233 | 0.002 |
| shipped | apjepa | zero epochs | 0.227 | 0.230 | 0.221 | 0.009 |
| shipped | phasejepa | trained | 0.212 | 0.212 | 0.217 | 0.005 |
| shipped | phasejepa | zero epochs | 0.158 | 0.160 | 0.165 | 0.007 |
| shipped | phasejepa [paper] | trained | 0.164 | 0.179 | 0.173 | 0.015 |
| shipped | phasejepa [paper] | zero epochs | 0.166 | 0.169 | 0.170 | 0.004 |

#### Not tested: the nine measures of TSB-AD, reading unit: trained, `pred`, all 21 series, mean of three seeds

| version | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.121 | 0.801 | 0.163 | 0.816 | 0.255 | 0.470 | 0.304 | 0.253 | 0.741 |
| lewm | 0.108 | 0.803 | 0.173 | 0.809 | 0.240 | 0.503 | 0.357 | 0.254 | 0.734 |
| rewm | 0.094 | 0.784 | 0.155 | 0.796 | 0.225 | 0.500 | 0.344 | 0.232 | 0.728 |
| migreg | 0.103 | 0.804 | 0.184 | 0.813 | 0.245 | 0.520 | 0.383 | 0.263 | 0.735 |
| apjepa | 0.169 | 0.820 | 0.196 | 0.814 | 0.278 | 0.512 | 0.359 | 0.216 | 0.739 |
| phasejepa | 0.171 | 0.729 | 0.225 | 0.746 | 0.301 | 0.509 | 0.362 | 0.200 | 0.717 |
| phasejepa [paper] | 0.121 | 0.701 | 0.197 | 0.740 | 0.273 | 0.504 | 0.362 | 0.260 | 0.717 |

#### Not tested: the nine measures of TSB-AD, reading shipped: trained, `pred`, all 21 series, mean of three seeds

| version | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.170 | 0.825 | 0.247 | 0.838 | 0.321 | 0.496 | 0.362 | 0.238 | 0.700 |
| lewm | 0.168 | 0.819 | 0.266 | 0.824 | 0.337 | 0.497 | 0.382 | 0.253 | 0.708 |
| rewm | 0.160 | 0.808 | 0.257 | 0.819 | 0.332 | 0.497 | 0.381 | 0.247 | 0.704 |
| migreg | 0.169 | 0.826 | 0.273 | 0.833 | 0.344 | 0.500 | 0.389 | 0.258 | 0.711 |
| apjepa | 0.234 | 0.847 | 0.288 | 0.841 | 0.359 | 0.507 | 0.384 | 0.237 | 0.700 |
| phasejepa | 0.214 | 0.763 | 0.305 | 0.791 | 0.390 | 0.490 | 0.383 | 0.265 | 0.694 |
| phasejepa [paper] | 0.172 | 0.735 | 0.287 | 0.778 | 0.377 | 0.498 | 0.389 | 0.283 | 0.694 |

#### Not tested: every series, reading unit: VUS-PR of trained `pred`, mean of three seeds

| series | anomalous, % | lejepa | lewm | rewm | migreg | apjepa | phasejepa | phasejepa [paper] | PyOD `KNN` |
|---|---|---|---|---|---|---|---|---|---|
| ASD, 1 | 3.4 | 0.049 | 0.059 | 0.055 | 0.076 | 0.049 | 0.037 | 0.041 | 0.092 |
| ASD, 2 | 0.4 | 0.168 | 0.193 | 0.167 | 0.222 | 0.155 | 0.083 | 0.103 | 0.225 |
| ASD, 3 | 1.1 | 0.019 | 0.020 | 0.020 | 0.020 | 0.018 | 0.029 | 0.025 | 0.087 |
| ASD, 4 | 1.2 | 0.032 | 0.044 | 0.030 | 0.054 | 0.027 | 0.025 | 0.021 | 0.093 |
| ASD, 5 | 0.6 | 0.154 | 0.165 | 0.138 | 0.155 | 0.082 | 0.025 | 0.031 | 0.071 |
| ASD, 6 | 1.5 | 0.100 | 0.148 | 0.133 | 0.179 | 0.115 | 0.035 | 0.029 | 0.142 |
| ASD, 7 | 0.7 | 0.022 | 0.059 | 0.045 | 0.081 | 0.059 | 0.028 | 0.027 | 0.060 |
| ASD, 8 | 1.5 | 0.100 | 0.035 | 0.030 | 0.040 | 0.050 | 0.077 | 0.087 | 0.194 |
| ASD, 9 | 2.3 | 0.223 | 0.168 | 0.152 | 0.195 | 0.164 | 0.073 | 0.118 | 0.159 |
| ASD, 10 | 2.9 | 0.118 | 0.171 | 0.151 | 0.148 | 0.109 | 0.045 | 0.037 | 0.214 |
| ASD, 11 | 1.9 | 0.105 | 0.139 | 0.128 | 0.142 | 0.101 | 0.044 | 0.035 | 0.315 |
| ASD, 12 | 1.1 | 0.146 | 0.210 | 0.195 | 0.219 | 0.186 | 0.047 | 0.049 | 0.145 |
| HAI 21.03, 1 | 0.4 | 0.167 | 0.076 | 0.061 | 0.044 | 0.280 | 0.440 | 0.226 | 0.239 |
| HAI 21.03, 2 | 1.6 | 0.253 | 0.162 | 0.122 | 0.105 | 0.320 | 0.398 | 0.402 | 0.364 |
| HAI 21.03, 3 | 0.7 | 0.099 | 0.099 | 0.099 | 0.101 | 0.454 | 0.547 | 0.255 | 0.278 |
| HAI 21.03, 4 | 0.8 | 0.388 | 0.112 | 0.100 | 0.103 | 0.530 | 0.611 | 0.497 | 0.154 |
| HAI 21.03, 5 | 1.1 | 0.191 | 0.166 | 0.138 | 0.086 | 0.467 | 0.544 | 0.236 | 0.184 |
| HAI 22.04, 1 | 0.5 | 0.016 | 0.025 | 0.022 | 0.018 | 0.034 | 0.066 | 0.015 | 0.024 |
| HAI 22.04, 2 | 1.6 | 0.048 | 0.051 | 0.052 | 0.057 | 0.049 | 0.078 | 0.053 | 0.052 |
| HAI 22.04, 3 | 2.4 | 0.078 | 0.093 | 0.073 | 0.065 | 0.169 | 0.183 | 0.151 | 0.123 |
| HAI 22.04, 4 | 1.9 | 0.068 | 0.068 | 0.068 | 0.061 | 0.138 | 0.178 | 0.099 | 0.101 |

#### Not tested: every series, reading shipped: VUS-PR of trained `pred`, mean of three seeds

| series | anomalous, % | lejepa | lewm | rewm | migreg | apjepa | phasejepa | phasejepa [paper] | PyOD `KNN` |
|---|---|---|---|---|---|---|---|---|---|
| ASD, 1 | 3.4 | 0.049 | 0.059 | 0.055 | 0.076 | 0.049 | 0.037 | 0.041 | 0.092 |
| ASD, 2 | 0.4 | 0.168 | 0.193 | 0.167 | 0.222 | 0.155 | 0.083 | 0.103 | 0.225 |
| ASD, 3 | 1.1 | 0.019 | 0.020 | 0.020 | 0.020 | 0.018 | 0.029 | 0.025 | 0.087 |
| ASD, 4 | 1.2 | 0.063 | 0.091 | 0.076 | 0.108 | 0.067 | 0.088 | 0.081 | 0.093 |
| ASD, 5 | 0.6 | 0.154 | 0.165 | 0.138 | 0.155 | 0.082 | 0.025 | 0.031 | 0.071 |
| ASD, 6 | 1.5 | 0.137 | 0.200 | 0.185 | 0.228 | 0.198 | 0.050 | 0.044 | 0.142 |
| ASD, 7 | 0.7 | 0.072 | 0.161 | 0.143 | 0.211 | 0.156 | 0.157 | 0.152 | 0.060 |
| ASD, 8 | 1.5 | 0.317 | 0.300 | 0.302 | 0.305 | 0.364 | 0.428 | 0.437 | 0.194 |
| ASD, 9 | 2.3 | 0.673 | 0.729 | 0.728 | 0.733 | 0.746 | 0.570 | 0.619 | 0.159 |
| ASD, 10 | 2.9 | 0.148 | 0.220 | 0.205 | 0.195 | 0.144 | 0.063 | 0.057 | 0.214 |
| ASD, 11 | 1.9 | 0.146 | 0.179 | 0.177 | 0.179 | 0.150 | 0.084 | 0.072 | 0.315 |
| ASD, 12 | 1.1 | 0.251 | 0.349 | 0.336 | 0.373 | 0.349 | 0.129 | 0.136 | 0.145 |
| HAI 21.03, 1 | 0.4 | 0.169 | 0.079 | 0.063 | 0.046 | 0.292 | 0.454 | 0.227 | 0.239 |
| HAI 21.03, 2 | 1.6 | 0.255 | 0.165 | 0.124 | 0.107 | 0.322 | 0.401 | 0.404 | 0.364 |
| HAI 21.03, 3 | 0.7 | 0.106 | 0.109 | 0.108 | 0.116 | 0.461 | 0.557 | 0.267 | 0.278 |
| HAI 21.03, 4 | 0.8 | 0.395 | 0.117 | 0.104 | 0.103 | 0.536 | 0.612 | 0.501 | 0.154 |
| HAI 21.03, 5 | 1.1 | 0.195 | 0.171 | 0.143 | 0.094 | 0.471 | 0.550 | 0.241 | 0.184 |
| HAI 22.04, 1 | 0.5 | 0.015 | 0.013 | 0.014 | 0.013 | 0.014 | 0.014 | 0.014 | 0.024 |
| HAI 22.04, 2 | 1.6 | 0.054 | 0.047 | 0.047 | 0.048 | 0.062 | 0.046 | 0.046 | 0.052 |
| HAI 22.04, 3 | 2.4 | 0.134 | 0.083 | 0.152 | 0.137 | 0.164 | 0.070 | 0.070 | 0.123 |
| HAI 22.04, 4 | 1.9 | 0.055 | 0.078 | 0.076 | 0.081 | 0.109 | 0.044 | 0.044 | 0.101 |

#### Not tested: the two readings on every HAI series: VUS-PR of trained `pred`, shipped / unit, mean of three seeds

| series | channels constant in the prefix | lejepa | lewm | rewm | migreg | apjepa | phasejepa | phasejepa [paper] |
|---|---|---|---|---|---|---|---|---|
| HAI 21.03, 1 | 21 | 0.169 / 0.167 | 0.079 / 0.076 | 0.063 / 0.061 | 0.046 / 0.044 | 0.292 / 0.280 | 0.454 / 0.440 | 0.227 / 0.226 |
| HAI 21.03, 2 | 21 | 0.255 / 0.253 | 0.165 / 0.162 | 0.124 / 0.122 | 0.107 / 0.105 | 0.322 / 0.320 | 0.401 / 0.398 | 0.404 / 0.402 |
| HAI 21.03, 3 | 21 | 0.106 / 0.099 | 0.109 / 0.099 | 0.108 / 0.099 | 0.116 / 0.101 | 0.461 / 0.454 | 0.557 / 0.547 | 0.267 / 0.255 |
| HAI 21.03, 4 | 21 | 0.395 / 0.388 | 0.117 / 0.112 | 0.104 / 0.100 | 0.103 / 0.103 | 0.536 / 0.530 | 0.612 / 0.611 | 0.501 / 0.497 |
| HAI 21.03, 5 | 21 | 0.195 / 0.191 | 0.171 / 0.166 | 0.143 / 0.138 | 0.094 / 0.086 | 0.471 / 0.467 | 0.550 / 0.544 | 0.241 / 0.236 |
| HAI 22.04, 1 | 27 | 0.015 / 0.016 | 0.013 / 0.025 | 0.014 / 0.022 | 0.013 / 0.018 | 0.014 / 0.034 | 0.014 / 0.066 | 0.014 / 0.015 |
| HAI 22.04, 2 | 27 | 0.054 / 0.048 | 0.047 / 0.051 | 0.047 / 0.052 | 0.048 / 0.057 | 0.062 / 0.049 | 0.046 / 0.078 | 0.046 / 0.053 |
| HAI 22.04, 3 | 27 | 0.134 / 0.078 | 0.083 / 0.093 | 0.152 / 0.073 | 0.137 / 0.065 | 0.164 / 0.169 | 0.070 / 0.183 | 0.070 / 0.151 |
| HAI 22.04, 4 | 27 | 0.055 / 0.068 | 0.078 / 0.068 | 0.076 / 0.068 | 0.081 / 0.061 | 0.109 / 0.138 | 0.044 / 0.178 | 0.044 / 0.099 |

#### Not tested: seconds to fit and to score one series (mean over the series and the three seeds) and the largest GPU memory, trained runs of the reading unit (shared GPUs and a busy machine, so rough figures)

| version | ASD: fit, s | ASD: score, s | ASD: GPU memory, GB | HAI 21.03: fit, s | HAI 21.03: score, s | HAI 21.03: GPU memory, GB | HAI 22.04: fit, s | HAI 22.04: score, s | HAI 22.04: GPU memory, GB |
|---|---|---|---|---|---|---|---|---|---|
| lejepa | 8.4 | 0.9 | 0.39 | 35.5 | 23.0 | 0.44 | 36.9 | 25.3 | 0.45 |
| lewm | 5.0 | 0.5 | 0.13 | 24.5 | 18.9 | 0.19 | 23.6 | 21.7 | 0.20 |
| rewm | 7.5 | 0.5 | 0.14 | 29.2 | 15.6 | 0.19 | 29.8 | 21.8 | 0.20 |
| migreg | 6.4 | 0.5 | 0.13 | 31.6 | 15.4 | 0.19 | 42.7 | 23.0 | 0.20 |
| apjepa | 4.0 | 0.4 | 0.10 | 19.0 | 15.3 | 0.19 | 20.9 | 22.1 | 0.20 |
| phasejepa | 5.1 | 0.8 | 0.46 | 27.1 | 33.3 | 0.50 | 28.6 | 38.0 | 0.51 |
| phasejepa [paper] | 6.0 | 0.8 | 0.46 | 29.1 | 36.0 | 0.50 | 32.7 | 40.0 | 0.51 |

<!-- REAL:END -->

### 7.27 Three rules for a channel that is constant in the training data

<!-- CONST:BEGIN -->

*Added 2026-12-25.* `TSJEPAOD` divides every channel by its standard deviation in the training data plus 1e-8, as the deep detectors of PyOD do, so a channel that has one value in all of the training data and another value later is multiplied by 1e8. Section 7.9 (finding 8) and Section 7.26 (finding 7) found that this decides results on real multivariate data in both directions. The library now has a setting for such channels, `constant_channels`, and this section tests its three values against each other: **amplify**, the rule of before and still the default; **unit**, which divides such a channel by 1; and **alarm**, which divides it by 1 and raises every scoring window that holds a row in which such a channel has another value than in training by a fixed amount, the spread of the scores of the training data, a timestamp getting the share of the windows over it that were raised.

**Setup.** The plan is `results/const_plan.md`, committed with the setting, the runner and the queue before any detector was run with the setting on a benchmark series (commit de44154); the script that computes the tests was committed before any measure was read (commit dcd9ae5). The series are those of the study on which the three rules can differ: the 71 multivariate series of TSB-AD in which a channel that is constant in the training prefix has another value later (63 of the evaluation list and 8 of the tuning list, from six source datasets; `benchmarks/prepare_const_list.py`), and the 21 series of ASD and HAI of Section 7.26, of which 17 have such a channel. The versions are the default version `lejepa`, `lewm`, `apjepa` and `phasejepa`, trained with the class defaults, seeds 42, 0 and 1: 48 runs. One run fits the detector with `constant_channels='alarm'` and saves the `pred` score of the three rules for that one fitted network (`bench_tsb.py --const-readings`), so the rules are compared on the same weights. The 16 tests are, for each version, alarm against unit and alarm against amplify, on the 71 series and on the 21 series; VUS-PR of `pred`, the value of a series being its mean over the three seeds, two-sided Wilcoxon signed-rank test, one Holm correction.

**This is not a test on new data, and the plan says so.** The form of the alarm was chosen in an exploratory check on stored scores (`benchmarks/diag_const_alarm.py`, `results/const/explore/`), on the 63 series of the evaluation list for the default version and on the 21 series of ASD and HAI. An alarm on the rows in which such a channel has another value was tried first and recovered little of what amplify gains; the alarm on whole windows was tried after that. Only the eight series of the tuning list had no part in it. What this section adds to that check is the rule as the library computes it, four versions and three seeds on TSB-AD, tests fixed before the runs, and a rule, fixed before the runs, for what the result means for the default.

All 48 runs have every series, none failed and no score is outside the finite numbers (16 minutes for the queue). Before the queue, one series of each source was run with a comparison against the class: the saved score with the alarm is the `decision_function` of the class to the last digit.

**Findings.**

1. **The alarm is ahead of dividing by 1 in all eight tests.** On the 71 series of TSB-AD the means are 0.382 against 0.305 for the default version, 0.381 against 0.321 for `lewm`, 0.398 against 0.321 for `apjepa` and 0.391 against 0.322 for `phasejepa`; on the 21 series of ASD and HAI 0.189 against 0.121, 0.168 against 0.108, 0.261 against 0.169 and 0.234 against 0.171 (Holm p at most 0.007). On ASD and HAI the alarm is below unit on no series, for any version. On TSB-AD it is not uniform: for the default version the alarm is better than unit on 39 of the 71 series and worse on 23.
2. **Against the rule of before, the alarm is ahead for two versions on TSB-AD and not separated in the other six tests; it is behind in none.** On the 71 series the default version has 0.382 with the alarm and 0.334 with amplify (better on 43 series, worse on 23, Holm p 0.006), and `apjepa` 0.398 against 0.361 (Holm p 0.013). For both, the bootstrap interval of the difference of the means reaches zero (−0.001 to +0.094 and −0.009 to +0.082): the test is one of ranks, and the difference of the means is carried by a part of the series. `lewm` (0.381 against 0.372) and `phasejepa` (0.391 against 0.386) are not separated. On the 21 series of ASD and HAI no version is separated: +0.019 for the default version (better on 13, worse on 4; p 0.04 before the correction), +0.000 for `lewm`, +0.028 for `apjepa`, +0.020 for `phasejepa`.
3. **On TSB-AD the lead over the rule of before is one source dataset, SMAP** (no tests). On its 21 series the default version has 0.374 with the alarm, 0.224 with amplify and 0.154 with unit; `apjepa` 0.384, 0.280 and 0.179. Without SMAP the alarm is 0.004 above amplify for the default version and for `lewm`, 0.010 above it for `apjepa` and 0.010 below it for `phasejepa`. On MSL the alarm is below amplify for all four versions (0.342 against 0.398 for the default version, 0.363 against 0.452 for `phasejepa`) and above unit (0.287). On SMD the alarm and unit are level and above amplify for all four versions (0.492 and 0.493 against 0.448 for the default version), on OPPORTUNITY for three of them. On Exathlon the three rules give the same scores to three decimals.
4. **The eight series that had no part in the design** (the tuning list; no test). The alarm is above amplify for three versions, 0.427 against 0.389 for the default version, 0.483 against 0.441 for `lewm` and 0.415 against 0.388 for `apjepa`, and below it for `phasejepa`, 0.414 against 0.487. It is above unit for all four.
5. **ASD and HAI, dataset by dataset** (no tests). On ASD the alarm keeps what amplify gains over unit: alarm, amplify and unit have 0.216, 0.183 and 0.103 for the default version and 0.222, 0.222 and 0.118 for `lewm`; for `phasejepa` the alarm keeps most of it (0.122, 0.145 and 0.045). On HAI 21.03 it is above both other rules for `apjepa` (0.509 against 0.416 and 0.410) and `phasejepa` (0.585 against 0.515 and 0.508), on all five recordings; for `lewm` it is 0.003 below amplify, on all five. On HAI 22.04, where such channels have another value in every row, the alarm raises every row after the prefix by the same amount, so it orders those rows as unit does: `phasejepa` has 0.132 (unit 0.126), where amplify leaves 0.044, and the default version has 0.052, where amplify has 0.064 through one recording.
6. **The library computes what the check computed, and the other two readings are the stored runs.** For the default version with seed 42 on the 63 series of the evaluation list, the alarm of the library has 0.372, as in the check; the largest difference of a series is 0.008. On ASD the two agree to 0.0001. The readings amplify and unit of these runs, which come from a network fitted with such channels at zero, have the means of the stored runs of Sections 7.9, 7.12, 7.25 and 7.26, which were fitted with the default rule, to three decimals for every version; the largest difference of a series is 0.007.
7. **Seeds and measures** (no tests). The mean of a rule on the 71 series moves by at most 0.010 between the three seeds, and the order of the three rules is the same for every seed and version there. For the default version the alarm has the highest mean of the three rules on all nine measures of TSB-AD on the 71 series, and on seven of nine on ASD and HAI (VUS-ROC and AUC-ROC are 0.005 and 0.002 below amplify).
8. **The rule of the plan.** The plan fixed four conditions under which the alarm is recommended as the default, and all four hold: for the default version the alarm is ahead of unit and not behind amplify on the 71 series, with a mean above that of amplify; its mean is above that of amplify on ASD and HAI; without any one source dataset its mean on TSB-AD is not more than 0.010 below that of amplify (the smallest difference is +0.004, without SMAP); and for none of the other three versions is it behind amplify in a test.

**What this means.**

* The alarm does what it was built for on these series. Where a change of such a channel marks an anomaly it keeps the gain of the factor 1e8 (ASD) or does better (SMAP, HAI 21.03 for two versions), and where the channel has another value for good it leaves the score of the network as it is (HAI 22.04, SMD, OPPORTUNITY) instead of replacing it. Dividing by 1 alone loses on every group of series.
* By the rule that was fixed before the runs, the alarm is the recommended default for a detector that scores with `pred`; the addendum below reads the rule again with the score `multiscale`, where it does not hold. The default of the library is unchanged: the plan left that out, because a change would move the default score of every version on 71 of the 200 multivariate series of TSB-AD and on 17 of the 21 series of ASD and HAI, so the tables of Sections 7.12 and 7.26 would have to be run again.
* What speaks for waiting with it: the series are those the rule was designed on, except eight; the lead over the rule of before on TSB-AD is SMAP, and without SMAP the two are level; on MSL the rule of before is better for all four versions, and for `phasejepa` it is better on ASD and on the tuning list as well.
* The limits: four of the 47 versions; the default score only, the other scores get the same alarm in the library and were not run; one size of the alarm and one length of its window, neither varied; multivariate series only. For the default version on the whole multivariate evaluation list with seed 42, the mean would be 0.366 with the alarm in place of 0.351 with the rule of before and 0.340 with unit.

**Addendum of 2026-12-25: the same test with the score `multiscale`.** On the day of this test the default score of `TSJEPAOD` in the library's main branch became `multiscale`, the mean of the scores `embed` and `window` after standardising (Sections 7.15 to 7.17); it was `pred`. The alarm was designed on `pred` and tested above with `pred` only, and the library adds the same alarm to every score, with the spread of the training scores of the score that is fitted as its size. The addendum of the plan, committed before any run with the setting and another score than `pred` (commit a6c4c2c; the change of the table script before any of these measures was read, commit 54df501), repeats the test with `multiscale`: the same four versions, three seeds and series, 48 runs that fit `TSJEPAOD(score='multiscale', constant_channels='alarm')` and save the three readings of `multiscale` for the one fitted network, and 16 tests with a Holm correction of their own. Nothing about the alarm was chosen on `multiscale`. All 48 runs have every series, none failed and no score is outside the finite numbers (25 minutes for the queue); in the check before the queue the saved score with the alarm was the `decision_function` of the class.

**Findings of the addendum.**

9. **With `multiscale` the alarm is not separated from the rule of before in any of the eight tests, and on TSB-AD its mean is slightly lower.** On the 71 series the default version has 0.406 with the alarm and 0.412 with amplify (better on 33 series, worse on 36), `lewm` 0.404 and 0.408, `apjepa` 0.403 and 0.406, `phasejepa` 0.411 and 0.423. On the 21 series of ASD and HAI the alarm is 0.025 above amplify for the default version (0.215 against 0.190; p 0.04 before the correction), 0.012 above it for `lewm` and for `apjepa` and 0.002 below it for `phasejepa`. It is behind in no test.
10. **Against dividing by 1 the alarm is ahead for two versions on TSB-AD and not separated in the other six tests.** `lewm` has 0.404 against 0.356 and `apjepa` 0.403 against 0.353 (Holm p 0.010 and 0.012). The default version has 0.406 against 0.375 (p 0.010 before the correction, 0.14 after) and `phasejepa` 0.411 against 0.357. On ASD and HAI the differences are +0.020 to +0.039 and no test separates them: with `multiscale` the alarm is below unit on four to six of the 17 series with such a channel, where with `pred` it was below unit on none.
11. **The lead that the alarm had on SMAP with `pred` is not there with `multiscale`, because amplify is as high** (no tests). For the default version on the 21 series of SMAP, amplify, unit and alarm have 0.483, 0.370 and 0.475; with `pred` they had 0.224, 0.154 and 0.374. On MSL the alarm adds little to unit (0.362 and 0.361 for the default version, at most 0.022 for the others) and amplify is far above both (0.489), for all four versions. On SMD and OPPORTUNITY unit and the alarm are level and above amplify (SMD: 0.451 and 0.450 against 0.379), again for all four. The source datasets pull in opposite directions: without SMD the alarm is 0.034 below amplify for the default version, without MSL 0.030 above it. On the eight series of the tuning list amplify is the highest for all four versions (0.506 against 0.483 with the alarm for the default version).
12. **ASD and HAI** (no tests). On ASD the alarm has the highest mean for all four versions (default version: 0.252 against 0.207 with amplify and 0.192 with unit), though for the default version unit is the best of the three on three of the eight servers with such a channel. On HAI 21.03 the three rules agree to 0.002 for every version: the gain of the alarm for `apjepa` and `phasejepa` with `pred` (finding 5) is a gain of that score. On HAI 22.04 the rule of before does not spoil `multiscale` as it spoils `pred`: the default version has 0.080 with all three rules, and `phasejepa` has 0.141 with amplify against 0.096 with the other two.
13. **The two scores** (no tests). For the default version `multiscale` is above `pred` under each of the three rules, on the 71 series (0.412, 0.375 and 0.406 against 0.334, 0.305 and 0.382 for amplify, unit and alarm) and on ASD and HAI (0.190, 0.181 and 0.215 against 0.170, 0.121 and 0.189). The readings amplify and unit of these runs have the means of the stored runs with `multiscale`, which exist for the default version with seed 42, to three decimals.
14. **The rule of the plan does not hold with `multiscale`.** Two of its four conditions fail for the default version: the alarm is not ahead of unit on the 71 series after the correction, and without SMD its mean is 0.034 below that of amplify, more than the 0.010 the plan allows. So for a detector that scores with `multiscale` the rule of before stays the default.

**What the addendum means.**

* The case for the alarm as the default rule was a case for the score `pred`. With the score the library now has by default, the alarm is level with the rule of before on TSB-AD and no test separates the two anywhere, so the default rule stays `'amplify'`, as the plan's own rule says.
* Dividing by 1 alone is the lowest of the three on TSB-AD with either score.
* The setting stays useful as an option: with `score='pred'` the alarm is the better rule on these series (findings 1 to 8), and on the servers of ASD it has the highest mean with either score.
* The same limits apply: series that the alarm was designed on, four of the 47 versions, one size of the alarm, multivariate series only. The scores `embed`, `window` and `combined` on their own were not tested.

Runs read: 48 of 48; missing: 0; series with an error: 0; score vectors with a value that is not finite: 0.

#### The 16 planned tests: VUS-PR of `pred`, the three rules on the one fitted network, the value of a series being its mean over the seeds 42, 0 and 1; two-sided Wilcoxon signed-rank over series, Holm over the 16

| test | version | A | B | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 16) | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `lejepa` | alarm | unit | the 71 series of TSB-AD-M | 0.382 / 0.305 | +0.077 [+0.039, +0.120] | 39 / 23 | <0.001 | 0.007 | ahead |
| 2 | `lejepa` | alarm | amplify | the 71 series of TSB-AD-M | 0.382 / 0.334 | +0.047 [-0.001, +0.094] | 43 / 23 | <0.001 | 0.006 | ahead |
| 3 | `lewm` | alarm | unit | the 71 series of TSB-AD-M | 0.381 / 0.321 | +0.060 [+0.030, +0.094] | 41 / 25 | <0.001 | 0.005 | ahead |
| 4 | `lewm` | alarm | amplify | the 71 series of TSB-AD-M | 0.381 / 0.372 | +0.009 [-0.045, +0.059] | 44 / 26 | 0.048 | 0.197 | not separated |
| 5 | `apjepa` | alarm | unit | the 71 series of TSB-AD-M | 0.398 / 0.321 | +0.078 [+0.041, +0.119] | 47 / 22 | <0.001 | 0.004 | ahead |
| 6 | `apjepa` | alarm | amplify | the 71 series of TSB-AD-M | 0.398 / 0.361 | +0.038 [-0.009, +0.082] | 48 / 23 | 0.002 | 0.013 | ahead |
| 7 | `phasejepa` | alarm | unit | the 71 series of TSB-AD-M | 0.391 / 0.322 | +0.069 [+0.033, +0.110] | 46 / 18 | <0.001 | <0.001 | ahead |
| 8 | `phasejepa` | alarm | amplify | the 71 series of TSB-AD-M | 0.391 / 0.386 | +0.005 [-0.049, +0.056] | 43 / 26 | 0.078 | 0.235 | not separated |
| 9 | `lejepa` | alarm | unit | the 21 series of ASD and HAI | 0.189 / 0.121 | +0.068 [+0.024, +0.124] | 15 / 1 | <0.001 | 0.006 | ahead |
| 10 | `lejepa` | alarm | amplify | the 21 series of ASD and HAI | 0.189 / 0.170 | +0.019 [+0.002, +0.042] | 13 / 4 | 0.039 | 0.197 | not separated |
| 11 | `lewm` | alarm | unit | the 21 series of ASD and HAI | 0.168 / 0.108 | +0.060 [+0.016, +0.120] | 17 / 0 | <0.001 | 0.004 | ahead |
| 12 | `lewm` | alarm | amplify | the 21 series of ASD and HAI | 0.168 / 0.168 | +0.000 [-0.008, +0.010] | 7 / 10 | 0.831 | 0.831 | not separated |
| 13 | `apjepa` | alarm | unit | the 21 series of ASD and HAI | 0.261 / 0.169 | +0.092 [+0.046, +0.147] | 17 / 0 | <0.001 | 0.004 | ahead |
| 14 | `apjepa` | alarm | amplify | the 21 series of ASD and HAI | 0.261 / 0.234 | +0.028 [+0.002, +0.055] | 13 / 4 | 0.022 | 0.130 | not separated |
| 15 | `phasejepa` | alarm | unit | the 21 series of ASD and HAI | 0.234 / 0.171 | +0.063 [+0.030, +0.103] | 17 / 0 | <0.001 | 0.004 | ahead |
| 16 | `phasejepa` | alarm | amplify | the 21 series of ASD and HAI | 0.234 / 0.214 | +0.020 [-0.011, +0.050] | 11 / 6 | 0.177 | 0.355 | not separated |

#### The rule of the plan for the default: the alarm is recommended only if all four hold

|  | condition | found | holds |
|---|---|---|---|
| 1 | On the 71 series of TSB-AD-M, default version: alarm ahead of unit after the correction, its mean not below that of amplify, not behind amplify after the correction | against unit: ahead (+0.077, Holm p 0.007); against amplify: +0.047, ahead (Holm p 0.006) | yes |
| 2 | On the 21 series of ASD and HAI, default version: mean of alarm not below that of amplify, not behind amplify after the correction | against amplify: +0.019, not separated (Holm p 0.197) | yes |
| 3 | Without any one source dataset of TSB-AD-M, default version: mean of alarm not more than 0.010 below that of amplify | smallest difference +0.004, without SMAP | yes |
| 4 | For none of `lewm`, `apjepa` and `phasejepa` is alarm behind amplify after the correction, on either group of series | behind: none | yes |

All four hold: by the rule of the plan the alarm is recommended as the default.

#### Not tested: mean VUS-PR of `pred`, amplify / unit / alarm, mean of the three seeds

| version | TSB-AD-M, 71 | ASD (12) | HAI 21.03 (5) | HAI 22.04 (4) | ASD and HAI, 21 |
|---|---|---|---|---|---|
| lejepa | 0.334 / 0.305 / 0.382 | 0.183 / 0.103 / 0.216 | 0.224 / 0.220 / 0.235 | 0.064 / 0.052 / 0.052 | 0.170 / 0.121 / 0.189 |
| lewm | 0.372 / 0.321 / 0.381 | 0.222 / 0.118 / 0.222 | 0.128 / 0.123 / 0.125 | 0.055 / 0.059 / 0.059 | 0.168 / 0.108 / 0.168 |
| apjepa | 0.361 / 0.321 / 0.398 | 0.206 / 0.093 / 0.212 | 0.416 / 0.410 / 0.509 | 0.088 / 0.097 / 0.101 | 0.234 / 0.169 / 0.261 |
| phasejepa | 0.386 / 0.322 / 0.391 | 0.145 / 0.045 / 0.122 | 0.515 / 0.508 / 0.585 | 0.044 / 0.126 / 0.132 | 0.214 / 0.171 / 0.234 |

#### Not tested: the differences of the means and the number of series on which a rule is better, and on which it is the best of the three alone

| version | series | alarm − unit | alarm / unit better | alarm − amplify | alarm / amplify better | unit − amplify | unit / amplify better | best alone: amplify / unit / alarm |
|---|---|---|---|---|---|---|---|---|
| lejepa | TSB-AD-M, 71 | +0.077 | 39 / 23 | +0.047 | 43 / 23 | -0.030 | 28 / 37 | 18 / 17 / 27 |
| lejepa | ASD (12) | +0.113 | 8 / 0 | +0.033 | 7 / 1 | -0.080 | 0 / 8 | 1 / 0 / 7 |
| lejepa | HAI 21.03 (5) | +0.015 | 5 / 0 | +0.011 | 4 / 1 | -0.004 | 0 / 5 | 1 / 0 / 4 |
| lejepa | HAI 22.04 (4) | +0.000 | 2 / 1 | -0.012 | 2 / 2 | -0.012 | 2 / 2 | 2 / 0 / 2 |
| lejepa | ASD and HAI, 21 | +0.068 | 15 / 1 | +0.019 | 13 / 4 | -0.049 | 2 / 15 | 4 / 0 / 13 |
| lewm | TSB-AD-M, 71 | +0.060 | 41 / 25 | +0.009 | 44 / 26 | -0.051 | 32 / 37 | 20 / 23 / 23 |
| lewm | ASD (12) | +0.105 | 8 / 0 | +0.000 | 4 / 4 | -0.105 | 0 / 8 | 4 / 0 / 4 |
| lewm | HAI 21.03 (5) | +0.002 | 5 / 0 | -0.003 | 0 / 5 | -0.005 | 0 / 5 | 5 / 0 / 0 |
| lewm | HAI 22.04 (4) | +0.000 | 4 / 0 | +0.004 | 3 / 1 | +0.004 | 3 / 1 | 1 / 0 / 3 |
| lewm | ASD and HAI, 21 | +0.060 | 17 / 0 | +0.000 | 7 / 10 | -0.060 | 3 / 14 | 10 / 0 / 7 |
| apjepa | TSB-AD-M, 71 | +0.078 | 47 / 22 | +0.038 | 48 / 23 | -0.040 | 28 / 35 | 15 / 18 / 35 |
| apjepa | ASD (12) | +0.119 | 8 / 0 | +0.005 | 5 / 3 | -0.114 | 0 / 8 | 3 / 0 / 5 |
| apjepa | HAI 21.03 (5) | +0.099 | 5 / 0 | +0.093 | 5 / 0 | -0.006 | 0 / 5 | 0 / 0 / 5 |
| apjepa | HAI 22.04 (4) | +0.004 | 4 / 0 | +0.014 | 3 / 1 | +0.010 | 3 / 1 | 1 / 0 / 3 |
| apjepa | ASD and HAI, 21 | +0.092 | 17 / 0 | +0.028 | 13 / 4 | -0.065 | 3 / 14 | 4 / 0 / 13 |
| phasejepa | TSB-AD-M, 71 | +0.069 | 46 / 18 | +0.005 | 43 / 26 | -0.064 | 28 / 35 | 20 / 17 / 28 |
| phasejepa | ASD (12) | +0.076 | 8 / 0 | -0.024 | 2 / 6 | -0.100 | 0 / 8 | 6 / 0 / 2 |
| phasejepa | HAI 21.03 (5) | +0.077 | 5 / 0 | +0.070 | 5 / 0 | -0.007 | 0 / 5 | 0 / 0 / 5 |
| phasejepa | HAI 22.04 (4) | +0.006 | 4 / 0 | +0.089 | 4 / 0 | +0.083 | 4 / 0 | 0 / 0 / 4 |
| phasejepa | ASD and HAI, 21 | +0.063 | 17 / 0 | +0.020 | 11 / 6 | -0.043 | 4 / 13 | 6 / 0 / 11 |

#### Not tested: the 71 series of TSB-AD-M by source dataset and by list: mean VUS-PR of `pred`, amplify / unit / alarm

| series | n | lejepa | lewm | apjepa | phasejepa |
|---|---|---|---|---|---|
| Exathlon | 5 | 0.485 / 0.485 / 0.485 | 0.486 / 0.486 / 0.486 | 0.498 / 0.498 / 0.498 | 0.493 / 0.493 / 0.493 |
| MSL | 16 | 0.398 / 0.287 / 0.342 | 0.434 / 0.338 / 0.415 | 0.430 / 0.348 / 0.416 | 0.452 / 0.310 / 0.363 |
| OPPORTUNITY | 8 | 0.128 / 0.158 / 0.158 | 0.132 / 0.177 / 0.177 | 0.122 / 0.111 / 0.112 | 0.127 / 0.153 / 0.153 |
| SMAP | 21 | 0.224 / 0.154 / 0.374 | 0.317 / 0.195 / 0.335 | 0.280 / 0.179 / 0.384 | 0.381 / 0.231 / 0.421 |
| SMD | 19 | 0.448 / 0.493 / 0.492 | 0.454 / 0.470 / 0.474 | 0.458 / 0.493 / 0.497 | 0.417 / 0.454 / 0.455 |
| SWaT | 2 | 0.364 / 0.370 / 0.373 | 0.354 / 0.245 / 0.247 | 0.333 / 0.347 / 0.362 | 0.376 / 0.376 / 0.379 |
| evaluation list | 63 | 0.327 / 0.299 / 0.376 | 0.363 / 0.311 / 0.368 | 0.357 / 0.318 / 0.396 | 0.373 / 0.320 / 0.388 |
| tuning list | 8 | 0.389 / 0.350 / 0.427 | 0.441 / 0.401 / 0.483 | 0.388 / 0.339 / 0.415 | 0.487 / 0.339 / 0.414 |

#### Not tested: the 71 series of TSB-AD-M without one source dataset: mean of alarm minus mean of amplify / minus mean of unit

| without | series left | lejepa | lewm | apjepa | phasejepa |
|---|---|---|---|---|---|
| Exathlon | 66 | +0.051 / +0.083 | +0.009 / +0.064 | +0.041 / +0.083 | +0.005 / +0.074 |
| MSL | 55 | +0.077 / +0.084 | +0.017 / +0.055 | +0.053 / +0.080 | +0.032 / +0.073 |
| OPPORTUNITY | 63 | +0.050 / +0.087 | +0.004 / +0.067 | +0.044 / +0.087 | +0.002 / +0.077 |
| SMAP | 50 | +0.004 / +0.017 | +0.004 / +0.026 | +0.010 / +0.024 | -0.010 / +0.018 |
| SMD | 52 | +0.049 / +0.106 | +0.004 / +0.080 | +0.037 / +0.104 | -0.007 / +0.093 |
| SWaT | 69 | +0.049 / +0.079 | +0.012 / +0.061 | +0.038 / +0.079 | +0.005 / +0.071 |

#### Not tested: the means per seed, amplify / unit / alarm

| version | seed | TSB-AD-M, 71 | ASD and HAI, 21 |
|---|---|---|---|
| lejepa | 42 | 0.335 / 0.303 / 0.378 | 0.173 / 0.122 / 0.191 |
| lejepa | 0 | 0.334 / 0.304 / 0.380 | 0.170 / 0.122 / 0.190 |
| lejepa | 1 | 0.335 / 0.308 / 0.387 | 0.168 / 0.120 / 0.188 |
| lewm | 42 | 0.372 / 0.322 / 0.379 | 0.175 / 0.120 / 0.181 |
| lewm | 0 | 0.371 / 0.321 / 0.387 | 0.167 / 0.099 / 0.160 |
| lewm | 1 | 0.373 / 0.319 / 0.377 | 0.162 / 0.104 / 0.164 |
| apjepa | 42 | 0.362 / 0.323 / 0.399 | 0.235 / 0.169 / 0.262 |
| apjepa | 0 | 0.358 / 0.319 / 0.398 | 0.233 / 0.168 / 0.258 |
| apjepa | 1 | 0.362 / 0.319 / 0.399 | 0.233 / 0.171 / 0.265 |
| phasejepa | 42 | 0.384 / 0.321 / 0.390 | 0.212 / 0.169 / 0.228 |
| phasejepa | 0 | 0.387 / 0.321 / 0.391 | 0.212 / 0.170 / 0.235 |
| phasejepa | 1 | 0.387 / 0.324 / 0.392 | 0.217 / 0.174 / 0.239 |

#### Not tested: the nine measures of TSB-AD for the default version, `pred`, amplify / unit / alarm, mean of the three seeds

| measure | TSB-AD-M, 71 | ASD and HAI, 21 |
|---|---|---|
| VUS-PR | 0.334 / 0.305 / 0.382 | 0.170 / 0.121 / 0.189 |
| VUS-ROC | 0.724 / 0.712 / 0.767 | 0.825 / 0.801 / 0.820 |
| AUC-PR | 0.350 / 0.306 / 0.377 | 0.248 / 0.163 / 0.278 |
| AUC-ROC | 0.711 / 0.692 / 0.765 | 0.838 / 0.816 / 0.836 |
| Standard-F1 | 0.431 / 0.378 / 0.450 | 0.321 / 0.255 / 0.360 |
| PA-F1 | 0.567 / 0.601 / 0.652 | 0.496 / 0.470 / 0.527 |
| Event-based-F1 | 0.495 / 0.445 / 0.551 | 0.362 / 0.304 / 0.386 |
| R-based-F1 | 0.295 / 0.312 / 0.350 | 0.238 / 0.253 / 0.316 |
| Affiliation-F | 0.800 / 0.798 / 0.839 | 0.700 / 0.741 / 0.755 |

#### Not tested: every series of ASD and HAI: VUS-PR of `pred`, amplify / unit / alarm, mean of three seeds

| series | constant channels with another value later | rows after the prefix in a raised window, % | lejepa | lewm | apjepa | phasejepa |
|---|---|---|---|---|---|---|
| 001_ASD_id_1_WebService | 0 | 0.0 | 0.049 / 0.049 / 0.049 | 0.059 / 0.059 / 0.059 | 0.049 / 0.049 / 0.049 | 0.037 / 0.037 / 0.037 |
| 002_ASD_id_2_WebService | 0 | 0.0 | 0.168 / 0.168 / 0.168 | 0.193 / 0.193 / 0.193 | 0.155 / 0.155 / 0.155 | 0.083 / 0.083 / 0.083 |
| 003_ASD_id_3_WebService | 0 | 0.0 | 0.019 / 0.019 / 0.019 | 0.020 / 0.020 / 0.020 | 0.018 / 0.018 / 0.018 | 0.029 / 0.029 / 0.029 |
| 004_ASD_id_4_WebService | 1 | 4.8 | 0.063 / 0.032 / 0.099 | 0.091 / 0.044 / 0.112 | 0.067 / 0.027 / 0.096 | 0.088 / 0.025 / 0.070 |
| 005_ASD_id_5_WebService | 0 | 0.0 | 0.154 / 0.154 / 0.154 | 0.165 / 0.165 / 0.165 | 0.082 / 0.082 / 0.082 | 0.025 / 0.025 / 0.025 |
| 006_ASD_id_6_WebService | 1 | 4.6 | 0.137 / 0.100 / 0.167 | 0.200 / 0.148 / 0.167 | 0.198 / 0.115 / 0.205 | 0.050 / 0.035 / 0.045 |
| 007_ASD_id_7_WebService | 1 | 4.8 | 0.072 / 0.022 / 0.118 | 0.161 / 0.059 / 0.156 | 0.156 / 0.059 / 0.162 | 0.157 / 0.028 / 0.102 |
| 008_ASD_id_8_WebService | 1 | 10.6 | 0.317 / 0.100 / 0.377 | 0.300 / 0.035 / 0.311 | 0.364 / 0.050 / 0.351 | 0.428 / 0.077 / 0.347 |
| 009_ASD_id_9_WebService | 1 | 32.8 | 0.673 / 0.223 / 0.674 | 0.729 / 0.168 / 0.682 | 0.746 / 0.164 / 0.616 | 0.570 / 0.073 / 0.385 |
| 010_ASD_id_10_WebService | 1 | 4.8 | 0.148 / 0.118 / 0.129 | 0.220 / 0.171 / 0.200 | 0.144 / 0.109 / 0.127 | 0.063 / 0.045 / 0.057 |
| 011_ASD_id_11_WebService | 1 | 4.8 | 0.146 / 0.105 / 0.190 | 0.179 / 0.139 / 0.182 | 0.150 / 0.101 / 0.193 | 0.084 / 0.044 / 0.095 |
| 012_ASD_id_12_WebService | 1 | 4.6 | 0.251 / 0.146 / 0.449 | 0.349 / 0.210 / 0.423 | 0.349 / 0.186 / 0.486 | 0.129 / 0.047 / 0.184 |
| 013_HAI21_id_1_Facility | 1 | 0.6 | 0.169 / 0.167 / 0.184 | 0.079 / 0.076 / 0.078 | 0.292 / 0.280 / 0.488 | 0.454 / 0.440 / 0.606 |
| 014_HAI21_id_2_Facility | 3 | 1.0 | 0.255 / 0.253 / 0.288 | 0.165 / 0.162 / 0.164 | 0.322 / 0.320 / 0.369 | 0.401 / 0.398 / 0.445 |
| 015_HAI21_id_3_Facility | 3 | 1.1 | 0.106 / 0.099 / 0.102 | 0.109 / 0.099 / 0.100 | 0.461 / 0.454 / 0.543 | 0.557 / 0.547 / 0.605 |
| 016_HAI21_id_4_Facility | 1 | 0.6 | 0.395 / 0.389 / 0.396 | 0.117 / 0.112 / 0.113 | 0.536 / 0.530 / 0.607 | 0.612 / 0.611 / 0.668 |
| 017_HAI21_id_5_Facility | 3 | 1.3 | 0.195 / 0.191 / 0.205 | 0.171 / 0.166 / 0.168 | 0.471 / 0.467 / 0.538 | 0.550 / 0.544 / 0.599 |
| 018_HAI22_id_1_Facility | 7 | 100.0 | 0.015 / 0.016 / 0.016 | 0.013 / 0.025 / 0.025 | 0.014 / 0.034 / 0.034 | 0.014 / 0.066 / 0.067 |
| 019_HAI22_id_2_Facility | 2 | 100.0 | 0.054 / 0.048 / 0.048 | 0.047 / 0.051 / 0.051 | 0.062 / 0.049 / 0.051 | 0.046 / 0.078 / 0.082 |
| 020_HAI22_id_3_Facility | 2 | 100.0 | 0.134 / 0.078 / 0.078 | 0.083 / 0.093 / 0.093 | 0.164 / 0.169 / 0.180 | 0.070 / 0.183 / 0.196 |
| 021_HAI22_id_4_Facility | 9 | 100.0 | 0.055 / 0.068 / 0.068 | 0.078 / 0.068 / 0.068 | 0.109 / 0.138 / 0.140 | 0.044 / 0.178 / 0.184 |

#### Not tested: the readings of these runs next to the stored runs of Sections 7.9, 7.12, 7.25 and 7.26, which were fitted with the default rule (another fit of the same version and seed; on TSB-AD the stored runs are those of the evaluation and the tuning list)

| version | series | amplify: these runs / stored | amplify: mean and largest absolute difference of a series | unit: these runs / stored | unit: mean and largest absolute difference of a series |
|---|---|---|---|---|---|
| lejepa | TSB-AD-M, 71 | 0.334 / 0.334 | 0.000, 0.000 |  |  |
| lejepa | ASD and HAI, 21 | 0.170 / 0.170 | 0.000, 0.000 | 0.121 / 0.121 | 0.000, 0.001 |
| lewm | TSB-AD-M, 71 | 0.372 / 0.372 | 0.000, 0.007 |  |  |
| lewm | ASD and HAI, 21 | 0.168 / 0.168 | 0.000, 0.000 | 0.108 / 0.108 | 0.000, 0.000 |
| apjepa | TSB-AD-M, 71 | 0.361 / 0.361 | 0.000, 0.004 |  |  |
| apjepa | ASD and HAI, 21 | 0.234 / 0.234 | 0.000, 0.000 | 0.169 / 0.169 | 0.000, 0.000 |
| phasejepa | TSB-AD-M, 71 | 0.386 / 0.386 | 0.000, 0.000 |  |  |
| phasejepa | ASD and HAI, 21 | 0.214 / 0.214 | 0.000, 0.000 | 0.171 / 0.171 | 0.000, 0.000 |

The reading unit of the default version with seed 42 on the 63 series of the evaluation list: 0.298 in these runs, 0.298 in the stored run of Section 7.9 (fitted with the default rule, such channels divided by 1 when scoring); mean absolute difference of a series 0.000, largest 0.000.

#### Not tested: seconds to fit and to score one series (mean over the series and the three seeds; the score is the pass for unit and alarm, the pass for amplify is not in it; shared GPUs, so rough figures)

| version | TSB-AD-M, 71: fit, s | TSB-AD-M, 71: score, s | ASD (12): fit, s | ASD (12): score, s | HAI (9): fit, s | HAI (9): score, s |
|---|---|---|---|---|---|---|
| lejepa | 3.1 | 1.7 | 7.9 | 0.7 | 30.2 | 14.1 |
| lewm | 1.8 | 1.1 | 4.8 | 0.4 | 18.4 | 10.1 |
| apjepa | 1.4 | 1.1 | 3.7 | 0.4 | 14.8 | 9.7 |
| phasejepa | 1.6 | 2.0 | 4.0 | 0.5 | 19.8 | 22.6 |

**The tables below are those of the addendum: the same runs fitted with the score `multiscale`, the three rules read from that score.**

Runs read: 48 of 48; missing: 0; series with an error: 0; score vectors with a value that is not finite: 0.

#### The 16 planned tests: VUS-PR of `multiscale`, the three rules on the one fitted network, the value of a series being its mean over the seeds 42, 0 and 1; two-sided Wilcoxon signed-rank over series, Holm over the 16

| test | version | A | B | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 16) | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `lejepa` | alarm | unit | the 71 series of TSB-AD-M | 0.406 / 0.375 | +0.031 [+0.010, +0.057] | 28 / 17 | 0.010 | 0.143 | not separated |
| 2 | `lejepa` | alarm | amplify | the 71 series of TSB-AD-M | 0.406 / 0.412 | -0.006 [-0.086, +0.076] | 33 / 36 | 0.907 | 1.000 | not separated |
| 3 | `lewm` | alarm | unit | the 71 series of TSB-AD-M | 0.404 / 0.356 | +0.048 [+0.018, +0.083] | 35 / 16 | <0.001 | 0.010 | ahead |
| 4 | `lewm` | alarm | amplify | the 71 series of TSB-AD-M | 0.404 / 0.408 | -0.004 [-0.075, +0.067] | 34 / 30 | 0.925 | 1.000 | not separated |
| 5 | `apjepa` | alarm | unit | the 71 series of TSB-AD-M | 0.403 / 0.353 | +0.050 [+0.020, +0.086] | 34 / 16 | <0.001 | 0.012 | ahead |
| 6 | `apjepa` | alarm | amplify | the 71 series of TSB-AD-M | 0.403 / 0.406 | -0.003 [-0.076, +0.069] | 37 / 32 | 0.898 | 1.000 | not separated |
| 7 | `phasejepa` | alarm | unit | the 71 series of TSB-AD-M | 0.411 / 0.357 | +0.054 [+0.021, +0.093] | 32 / 19 | 0.014 | 0.188 | not separated |
| 8 | `phasejepa` | alarm | amplify | the 71 series of TSB-AD-M | 0.411 / 0.423 | -0.012 [-0.086, +0.062] | 34 / 30 | 0.963 | 1.000 | not separated |
| 9 | `lejepa` | alarm | unit | the 21 series of ASD and HAI | 0.215 / 0.181 | +0.035 [-0.002, +0.085] | 13 / 4 | 0.124 | 1.000 | not separated |
| 10 | `lejepa` | alarm | amplify | the 21 series of ASD and HAI | 0.215 / 0.190 | +0.025 [+0.005, +0.053] | 12 / 5 | 0.044 | 0.531 | not separated |
| 11 | `lewm` | alarm | unit | the 21 series of ASD and HAI | 0.198 / 0.159 | +0.039 [+0.003, +0.085] | 12 / 5 | 0.102 | 1.000 | not separated |
| 12 | `lewm` | alarm | amplify | the 21 series of ASD and HAI | 0.198 / 0.187 | +0.012 [+0.002, +0.024] | 10 / 7 | 0.124 | 1.000 | not separated |
| 13 | `apjepa` | alarm | unit | the 21 series of ASD and HAI | 0.235 / 0.203 | +0.032 [+0.001, +0.071] | 12 / 5 | 0.193 | 1.000 | not separated |
| 14 | `apjepa` | alarm | amplify | the 21 series of ASD and HAI | 0.235 / 0.223 | +0.012 [-0.000, +0.026] | 11 / 6 | 0.102 | 1.000 | not separated |
| 15 | `phasejepa` | alarm | unit | the 21 series of ASD and HAI | 0.286 / 0.266 | +0.020 [+0.000, +0.049] | 11 / 6 | 0.193 | 1.000 | not separated |
| 16 | `phasejepa` | alarm | amplify | the 21 series of ASD and HAI | 0.286 / 0.288 | -0.002 [-0.025, +0.024] | 11 / 6 | 0.981 | 1.000 | not separated |

#### The rule of the plan for the default: the alarm is recommended only if all four hold

|  | condition | found | holds |
|---|---|---|---|
| 1 | On the 71 series of TSB-AD-M, default version: alarm ahead of unit after the correction, its mean not below that of amplify, not behind amplify after the correction | against unit: not separated (+0.031, Holm p 0.143); against amplify: -0.006, not separated (Holm p 1.000) | no |
| 2 | On the 21 series of ASD and HAI, default version: mean of alarm not below that of amplify, not behind amplify after the correction | against amplify: +0.025, not separated (Holm p 0.531) | yes |
| 3 | Without any one source dataset of TSB-AD-M, default version: mean of alarm not more than 0.010 below that of amplify | smallest difference -0.034, without SMD | no |
| 4 | For none of `lewm`, `apjepa` and `phasejepa` is alarm behind amplify after the correction, on either group of series | behind: none | yes |

Not all four hold: by the rule of the plan the default stays, and `alarm` stays an option.

#### Not tested: mean VUS-PR of `multiscale`, amplify / unit / alarm, mean of the three seeds

| version | TSB-AD-M, 71 | ASD (12) | HAI 21.03 (5) | HAI 22.04 (4) | ASD and HAI, 21 |
|---|---|---|---|---|---|
| lejepa | 0.412 / 0.375 / 0.406 | 0.207 / 0.192 / 0.252 | 0.237 / 0.236 / 0.236 | 0.080 / 0.080 / 0.080 | 0.190 / 0.181 / 0.215 |
| lewm | 0.408 / 0.356 / 0.404 | 0.223 / 0.172 / 0.241 | 0.174 / 0.172 / 0.172 | 0.094 / 0.103 / 0.103 | 0.187 / 0.159 / 0.198 |
| apjepa | 0.406 / 0.353 / 0.403 | 0.228 / 0.189 / 0.244 | 0.324 / 0.325 / 0.325 | 0.083 / 0.095 / 0.095 | 0.223 / 0.203 / 0.235 |
| phasejepa | 0.423 / 0.357 / 0.411 | 0.238 / 0.213 / 0.248 | 0.528 / 0.529 / 0.530 | 0.141 / 0.096 / 0.096 | 0.288 / 0.266 / 0.286 |

#### Not tested: the differences of the means and the number of series on which a rule is better, and on which it is the best of the three alone

| version | series | alarm − unit | alarm / unit better | alarm − amplify | alarm / amplify better | unit − amplify | unit / amplify better | best alone: amplify / unit / alarm |
|---|---|---|---|---|---|---|---|---|
| lejepa | TSB-AD-M, 71 | +0.031 | 28 / 17 | -0.006 | 33 / 36 | -0.037 | 32 / 37 | 35 / 14 / 8 |
| lejepa | ASD (12) | +0.060 | 5 / 3 | +0.045 | 7 / 1 | -0.016 | 4 / 4 | 1 / 3 / 4 |
| lejepa | HAI 21.03 (5) | -0.000 | 4 / 1 | -0.001 | 2 / 3 | -0.001 | 2 / 3 | 3 / 1 / 1 |
| lejepa | HAI 22.04 (4) | +0.000 | 4 / 0 | -0.000 | 3 / 1 | -0.000 | 3 / 1 | 1 / 0 / 3 |
| lejepa | ASD and HAI, 21 | +0.035 | 13 / 4 | +0.025 | 12 / 5 | -0.009 | 9 / 8 | 5 / 4 / 8 |
| lewm | TSB-AD-M, 71 | +0.048 | 35 / 16 | -0.004 | 34 / 30 | -0.052 | 32 / 32 | 30 / 14 / 12 |
| lewm | ASD (12) | +0.069 | 5 / 3 | +0.018 | 6 / 2 | -0.051 | 3 / 5 | 2 / 3 / 3 |
| lewm | HAI 21.03 (5) | +0.000 | 3 / 2 | -0.002 | 1 / 4 | -0.002 | 1 / 4 | 4 / 0 / 1 |
| lewm | HAI 22.04 (4) | +0.000 | 4 / 0 | +0.010 | 3 / 1 | +0.010 | 3 / 1 | 1 / 0 / 3 |
| lewm | ASD and HAI, 21 | +0.039 | 12 / 5 | +0.012 | 10 / 7 | -0.028 | 7 / 10 | 7 / 3 / 7 |
| apjepa | TSB-AD-M, 71 | +0.050 | 34 / 16 | -0.003 | 37 / 32 | -0.053 | 36 / 33 | 32 / 12 / 12 |
| apjepa | ASD (12) | +0.056 | 5 / 3 | +0.017 | 6 / 2 | -0.039 | 3 / 5 | 2 / 3 / 3 |
| apjepa | HAI 21.03 (5) | +0.000 | 3 / 2 | +0.001 | 3 / 2 | +0.001 | 3 / 2 | 2 / 2 / 1 |
| apjepa | HAI 22.04 (4) | +0.000 | 4 / 0 | +0.012 | 2 / 2 | +0.012 | 2 / 2 | 2 / 0 / 2 |
| apjepa | ASD and HAI, 21 | +0.032 | 12 / 5 | +0.012 | 11 / 6 | -0.020 | 8 / 9 | 6 / 5 / 6 |
| phasejepa | TSB-AD-M, 71 | +0.054 | 32 / 19 | -0.012 | 34 / 30 | -0.066 | 33 / 31 | 29 / 17 / 10 |
| phasejepa | ASD (12) | +0.035 | 5 / 3 | +0.010 | 6 / 2 | -0.025 | 6 / 2 | 2 / 3 / 3 |
| phasejepa | HAI 21.03 (5) | +0.001 | 3 / 2 | +0.002 | 4 / 1 | +0.002 | 4 / 1 | 1 / 2 / 2 |
| phasejepa | HAI 22.04 (4) | +0.000 | 3 / 1 | -0.045 | 1 / 3 | -0.045 | 1 / 3 | 3 / 0 / 1 |
| phasejepa | ASD and HAI, 21 | +0.020 | 11 / 6 | -0.002 | 11 / 6 | -0.022 | 11 / 6 | 6 / 5 / 6 |

#### Not tested: the 71 series of TSB-AD-M by source dataset and by list: mean VUS-PR of `multiscale`, amplify / unit / alarm

| series | n | lejepa | lewm | apjepa | phasejepa |
|---|---|---|---|---|---|
| Exathlon | 5 | 0.491 / 0.491 / 0.491 | 0.488 / 0.488 / 0.488 | 0.489 / 0.489 / 0.489 | 0.493 / 0.493 / 0.493 |
| MSL | 16 | 0.489 / 0.361 / 0.362 | 0.458 / 0.345 / 0.349 | 0.464 / 0.348 / 0.356 | 0.492 / 0.361 / 0.383 |
| OPPORTUNITY | 8 | 0.113 / 0.162 / 0.162 | 0.116 / 0.166 / 0.166 | 0.113 / 0.157 / 0.157 | 0.115 / 0.143 / 0.143 |
| SMAP | 21 | 0.483 / 0.370 / 0.475 | 0.483 / 0.308 / 0.469 | 0.479 / 0.302 / 0.466 | 0.492 / 0.290 / 0.460 |
| SMD | 19 | 0.379 / 0.451 / 0.450 | 0.390 / 0.468 / 0.467 | 0.382 / 0.459 / 0.458 | 0.404 / 0.482 / 0.479 |
| SWaT | 2 | 0.366 / 0.381 / 0.381 | 0.374 / 0.320 / 0.320 | 0.362 / 0.354 / 0.354 | 0.387 / 0.355 / 0.355 |
| evaluation list | 63 | 0.400 / 0.370 / 0.396 | 0.399 / 0.352 / 0.397 | 0.396 / 0.349 / 0.396 | 0.412 / 0.361 / 0.413 |
| tuning list | 8 | 0.506 / 0.416 / 0.483 | 0.480 / 0.390 / 0.462 | 0.484 / 0.382 / 0.456 | 0.510 / 0.329 / 0.396 |

#### Not tested: the 71 series of TSB-AD-M without one source dataset: mean of alarm minus mean of amplify / minus mean of unit

| without | series left | lejepa | lewm | apjepa | phasejepa |
|---|---|---|---|---|---|
| Exathlon | 66 | -0.006 / +0.034 | -0.004 / +0.052 | -0.003 / +0.054 | -0.013 / +0.058 |
| MSL | 55 | +0.030 / +0.040 | +0.027 / +0.061 | +0.027 / +0.062 | +0.017 / +0.063 |
| OPPORTUNITY | 63 | -0.013 / +0.035 | -0.011 / +0.054 | -0.009 / +0.056 | -0.017 / +0.061 |
| SMAP | 50 | -0.005 / +0.000 | +0.000 / +0.001 | +0.001 / +0.002 | -0.003 / +0.006 |
| SMD | 52 | -0.034 / +0.043 | -0.033 / +0.066 | -0.032 / +0.069 | -0.044 / +0.075 |
| SWaT | 69 | -0.006 / +0.032 | -0.003 / +0.049 | -0.003 / +0.051 | -0.011 / +0.056 |

#### Not tested: the means per seed, amplify / unit / alarm

| version | seed | TSB-AD-M, 71 | ASD and HAI, 21 |
|---|---|---|---|
| lejepa | 42 | 0.411 / 0.375 / 0.406 | 0.199 / 0.191 / 0.224 |
| lejepa | 0 | 0.412 / 0.375 / 0.407 | 0.185 / 0.176 / 0.212 |
| lejepa | 1 | 0.413 / 0.375 / 0.406 | 0.186 / 0.175 / 0.211 |
| lewm | 42 | 0.410 / 0.361 / 0.407 | 0.183 / 0.155 / 0.193 |
| lewm | 0 | 0.407 / 0.350 / 0.401 | 0.185 / 0.164 / 0.204 |
| lewm | 1 | 0.409 / 0.358 / 0.405 | 0.193 / 0.158 / 0.199 |
| apjepa | 42 | 0.406 / 0.351 / 0.402 | 0.234 / 0.215 / 0.247 |
| apjepa | 0 | 0.404 / 0.350 / 0.402 | 0.207 / 0.189 / 0.220 |
| apjepa | 1 | 0.407 / 0.357 / 0.404 | 0.228 / 0.206 / 0.239 |
| phasejepa | 42 | 0.424 / 0.359 / 0.414 | 0.290 / 0.265 / 0.282 |
| phasejepa | 0 | 0.425 / 0.360 / 0.414 | 0.289 / 0.274 / 0.290 |
| phasejepa | 1 | 0.421 / 0.352 / 0.406 | 0.287 / 0.259 / 0.286 |

#### Not tested: the nine measures of TSB-AD for the default version, `multiscale`, amplify / unit / alarm, mean of the three seeds

| measure | TSB-AD-M, 71 | ASD and HAI, 21 |
|---|---|---|
| VUS-PR | 0.412 / 0.375 / 0.406 | 0.190 / 0.181 / 0.215 |
| VUS-ROC | 0.761 / 0.751 / 0.762 | 0.862 / 0.857 / 0.858 |
| AUC-PR | 0.418 / 0.378 / 0.407 | 0.296 / 0.274 / 0.337 |
| AUC-ROC | 0.777 / 0.757 / 0.772 | 0.886 / 0.883 / 0.885 |
| Standard-F1 | 0.497 / 0.435 / 0.463 | 0.379 / 0.365 / 0.413 |
| PA-F1 | 0.557 / 0.554 / 0.590 | 0.456 / 0.493 / 0.512 |
| Event-based-F1 | 0.485 / 0.447 / 0.498 | 0.346 / 0.378 / 0.396 |
| R-based-F1 | 0.390 / 0.394 / 0.420 | 0.316 / 0.318 / 0.362 |
| Affiliation-F | 0.805 / 0.827 / 0.836 | 0.698 / 0.738 / 0.750 |

#### Not tested: every series of ASD and HAI: VUS-PR of `multiscale`, amplify / unit / alarm, mean of three seeds

| series | constant channels with another value later | rows after the prefix in a raised window, % | lejepa | lewm | apjepa | phasejepa |
|---|---|---|---|---|---|---|
| 001_ASD_id_1_WebService | 0 | 0.0 | 0.074 / 0.074 / 0.074 | 0.082 / 0.082 / 0.082 | 0.094 / 0.094 / 0.094 | 0.167 / 0.167 / 0.167 |
| 002_ASD_id_2_WebService | 0 | 0.0 | 0.157 / 0.157 / 0.157 | 0.190 / 0.190 / 0.190 | 0.185 / 0.185 / 0.185 | 0.239 / 0.239 / 0.239 |
| 003_ASD_id_3_WebService | 0 | 0.0 | 0.041 / 0.041 / 0.041 | 0.051 / 0.051 / 0.051 | 0.038 / 0.038 / 0.038 | 0.168 / 0.168 / 0.168 |
| 004_ASD_id_4_WebService | 1 | 4.8 | 0.149 / 0.108 / 0.146 | 0.137 / 0.090 / 0.132 | 0.139 / 0.073 / 0.129 | 0.232 / 0.244 / 0.246 |
| 005_ASD_id_5_WebService | 0 | 0.0 | 0.182 / 0.182 / 0.182 | 0.168 / 0.168 / 0.168 | 0.182 / 0.182 / 0.182 | 0.134 / 0.134 / 0.134 |
| 006_ASD_id_6_WebService | 1 | 4.6 | 0.183 / 0.284 / 0.214 | 0.174 / 0.239 / 0.201 | 0.183 / 0.275 / 0.221 | 0.093 / 0.103 / 0.100 |
| 007_ASD_id_7_WebService | 1 | 4.8 | 0.126 / 0.052 / 0.162 | 0.128 / 0.081 / 0.159 | 0.128 / 0.112 / 0.159 | 0.318 / 0.368 / 0.369 |
| 008_ASD_id_8_WebService | 1 | 10.6 | 0.387 / 0.443 / 0.477 | 0.365 / 0.167 / 0.389 | 0.381 / 0.225 / 0.414 | 0.312 / 0.094 / 0.260 |
| 009_ASD_id_9_WebService | 1 | 32.8 | 0.455 / 0.285 / 0.700 | 0.611 / 0.257 / 0.591 | 0.616 / 0.301 / 0.562 | 0.535 / 0.193 / 0.436 |
| 010_ASD_id_10_WebService | 1 | 4.8 | 0.164 / 0.180 / 0.172 | 0.211 / 0.251 / 0.227 | 0.178 / 0.205 / 0.190 | 0.158 / 0.165 / 0.164 |
| 011_ASD_id_11_WebService | 1 | 4.8 | 0.264 / 0.337 / 0.307 | 0.240 / 0.313 / 0.282 | 0.279 / 0.367 / 0.330 | 0.152 / 0.176 / 0.173 |
| 012_ASD_id_12_WebService | 1 | 4.6 | 0.306 / 0.159 / 0.397 | 0.320 / 0.178 / 0.421 | 0.331 / 0.209 / 0.429 | 0.347 / 0.509 / 0.526 |
| 013_HAI21_id_1_Facility | 1 | 0.6 | 0.235 / 0.231 / 0.231 | 0.179 / 0.174 / 0.174 | 0.235 / 0.230 / 0.230 | 0.385 / 0.364 / 0.368 |
| 014_HAI21_id_2_Facility | 3 | 1.0 | 0.260 / 0.262 / 0.262 | 0.149 / 0.148 / 0.148 | 0.343 / 0.345 / 0.345 | 0.376 / 0.378 / 0.378 |
| 015_HAI21_id_3_Facility | 3 | 1.1 | 0.237 / 0.238 / 0.238 | 0.230 / 0.231 / 0.231 | 0.255 / 0.258 / 0.258 | 0.507 / 0.510 / 0.510 |
| 016_HAI21_id_4_Facility | 1 | 0.6 | 0.263 / 0.261 / 0.261 | 0.142 / 0.141 / 0.141 | 0.520 / 0.519 / 0.519 | 0.859 / 0.867 / 0.867 |
| 017_HAI21_id_5_Facility | 3 | 1.3 | 0.189 / 0.186 / 0.186 | 0.169 / 0.165 / 0.165 | 0.269 / 0.274 / 0.274 | 0.511 / 0.528 / 0.528 |
| 018_HAI22_id_1_Facility | 7 | 100.0 | 0.016 / 0.026 / 0.026 | 0.018 / 0.032 / 0.032 | 0.020 / 0.035 / 0.035 | 0.018 / 0.024 / 0.024 |
| 019_HAI22_id_2_Facility | 2 | 100.0 | 0.050 / 0.052 / 0.052 | 0.060 / 0.062 / 0.062 | 0.066 / 0.053 / 0.053 | 0.077 / 0.058 / 0.058 |
| 020_HAI22_id_3_Facility | 2 | 100.0 | 0.170 / 0.135 / 0.135 | 0.164 / 0.202 / 0.202 | 0.142 / 0.195 / 0.195 | 0.300 / 0.186 / 0.186 |
| 021_HAI22_id_4_Facility | 9 | 100.0 | 0.084 / 0.106 / 0.106 | 0.134 / 0.117 / 0.117 | 0.103 / 0.099 / 0.099 | 0.170 / 0.116 / 0.116 |

#### Not tested: the readings of these runs next to the stored runs with the score `multiscale`, which exist for the default version with seed 42 (Sections 7.16 and 7.26; fitted with the default rule and the score `pred`, the Gaussian of whole windows fitted afterwards)

| series | amplify: these runs / stored | amplify: mean and largest absolute difference of a series | unit: these runs / stored | unit: mean and largest absolute difference of a series |
|---|---|---|---|---|
| TSB-AD-M, 71 | 0.411 / 0.411 | 0.000, 0.001 |  |  |
| ASD and HAI, 21 | 0.199 / 0.199 | 0.000, 0.005 | 0.191 / 0.191 | 0.000, 0.005 |

#### Not tested: the two scores side by side: mean VUS-PR, amplify / unit / alarm, mean of the three seeds

| version | series | `pred` | `multiscale` |
|---|---|---|---|
| lejepa | TSB-AD-M, 71 | 0.334 / 0.305 / 0.382 | 0.412 / 0.375 / 0.406 |
| lejepa | ASD (12) | 0.183 / 0.103 / 0.216 | 0.207 / 0.192 / 0.252 |
| lejepa | HAI 21.03 (5) | 0.224 / 0.220 / 0.235 | 0.237 / 0.236 / 0.236 |
| lejepa | HAI 22.04 (4) | 0.064 / 0.052 / 0.052 | 0.080 / 0.080 / 0.080 |
| lejepa | ASD and HAI, 21 | 0.170 / 0.121 / 0.189 | 0.190 / 0.181 / 0.215 |
| lewm | TSB-AD-M, 71 | 0.372 / 0.321 / 0.381 | 0.408 / 0.356 / 0.404 |
| lewm | ASD (12) | 0.222 / 0.118 / 0.222 | 0.223 / 0.172 / 0.241 |
| lewm | HAI 21.03 (5) | 0.128 / 0.123 / 0.125 | 0.174 / 0.172 / 0.172 |
| lewm | HAI 22.04 (4) | 0.055 / 0.059 / 0.059 | 0.094 / 0.103 / 0.103 |
| lewm | ASD and HAI, 21 | 0.168 / 0.108 / 0.168 | 0.187 / 0.159 / 0.198 |
| apjepa | TSB-AD-M, 71 | 0.361 / 0.321 / 0.398 | 0.406 / 0.353 / 0.403 |
| apjepa | ASD (12) | 0.206 / 0.093 / 0.212 | 0.228 / 0.189 / 0.244 |
| apjepa | HAI 21.03 (5) | 0.416 / 0.410 / 0.509 | 0.324 / 0.325 / 0.325 |
| apjepa | HAI 22.04 (4) | 0.088 / 0.097 / 0.101 | 0.083 / 0.095 / 0.095 |
| apjepa | ASD and HAI, 21 | 0.234 / 0.169 / 0.261 | 0.223 / 0.203 / 0.235 |
| phasejepa | TSB-AD-M, 71 | 0.386 / 0.322 / 0.391 | 0.423 / 0.357 / 0.411 |
| phasejepa | ASD (12) | 0.145 / 0.045 / 0.122 | 0.238 / 0.213 / 0.248 |
| phasejepa | HAI 21.03 (5) | 0.515 / 0.508 / 0.585 | 0.528 / 0.529 / 0.530 |
| phasejepa | HAI 22.04 (4) | 0.044 / 0.126 / 0.132 | 0.141 / 0.096 / 0.096 |
| phasejepa | ASD and HAI, 21 | 0.214 / 0.171 / 0.234 | 0.288 / 0.266 / 0.286 |

#### Not tested: seconds to fit and to score one series (mean over the series and the three seeds; the score is the pass for unit and alarm, the pass for amplify is not in it; shared GPUs, so rough figures)

| version | TSB-AD-M, 71: fit, s | TSB-AD-M, 71: score, s | ASD (12): fit, s | ASD (12): score, s | HAI (9): fit, s | HAI (9): score, s |
|---|---|---|---|---|---|---|
| lejepa | 3.1 | 2.6 | 8.6 | 1.1 | 34.7 | 23.9 |
| lewm | 2.0 | 1.9 | 5.0 | 0.6 | 24.1 | 18.2 |
| apjepa | 1.6 | 1.9 | 4.1 | 0.6 | 20.7 | 17.6 |
| phasejepa | 1.9 | 3.7 | 4.9 | 1.0 | 26.6 | 37.7 |

<!-- CONST:END -->

### 7.28 `pireg`, `atlas`, `l2wm` and `ananke`: all of TSB-AD with three seeds, and the small benchmarks

<!-- ENDDEC:BEGIN -->

*Added 2026-12-31.* The four versions of Section 4.18 were benchmarked like the versions before them, with three seeds from the start. `pireg` is `lejepa` with the Gaussian test moved from the embeddings to the predictions, so the stored runs of `lejepa` are its reference. `atlas` is `lewm` with two things changed, and it is read twice: as the paper has it, and without its relational term (`atlas [wem]`, a second network: `lewm` with WEMReg in place of SIGReg and nothing else). `l2wm` and `ananke` have predictors of their own. Nothing here is a result about predictive isotropy, ATLAS, L2WM or Ananke-WM as their papers use them: there are no actions and no planner, all four were made for images, and several constants are this library's (Section 4.18).

**Setup.** The tests are in the addendum of 2026-12-31 of `results/tsb_more_plan.md`, committed with the code before any benchmark run (commit 53ba348); the script that computes them was committed while the runs were going and before any measure of the versions was read (commit 78d7868). Score `pred`, VUS-PR on TSB-AD, two-sided Wilcoxon signed-rank test over series. The comparisons, for the five readings: (A) each against the default version `lejepa`; (B) each against its run with zero epochs, which for `pireg` is that of `lejepa` and for the two readings of `atlas` that of `lewm`; (C) `atlas`, `atlas [wem]`, `l2wm` and `ananke` against `lewm`, trained; (D) `atlas` against `atlas [wem]`. With seed 42: 75 tests on the five lists and 30 on the two pooled sets (200 multivariate and 870 univariate series), a Holm correction each; the 30 use the same runs and are a second reading. With the seeds 0 and 1, on the pooled sets, a series counting with its mean over the two: 30 tests in four families, as for the versions before. On the three small groups, ROC-AUC, five seeds: 45 tests. Every constant is as committed and nothing was tuned.

More had been seen before the plan than a check that the code runs, and the addendum lists it. While the four were written, ROC-AUC values on series of the generator of the synthetic group were printed. The mixing matrix of `l2wm` and the weight of the regulariser of `pireg` were changed after diagnostics on such series, and for `pireg` the weight chosen also had the highest ROC-AUC of the five tried there (Section 4.18). So the synthetic group is not unseen for these versions. No measure had been computed on TSB-AD, SKAB or NAB.

All 105 runs (the seven runs of a seed on each of the five lists) have every series and none failed; no score is outside the finite numbers in any run. Before the queue every reading was run on one series of each tuning list, trained and with zero epochs, with scores only; three fits with one seed on a GPU returned the same scores to the last digit for each reading and for the default version. The queue took 3.8 hours with up to 28 processes at a time on GPUs shared with other work; fitting and scoring add up to 37.8 hours over the runs.

**Findings.**

1. **`atlas` cannot be told from `lewm`, with or without its relational term.** Against `lewm` the differences on the pooled sets are +0.001 and -0.002 with seed 42 and +0.001 and -0.003 with the seeds 0 and 1; for `atlas [wem]` they are +0.001 and -0.002, and +0.003 and -0.003. No list and no set separates either reading from `lewm`. Replacing SIGReg by WEMReg gives the same detector under this budget, as replacing it by MIGReg did (Section 7.25). Against the default version `atlas` therefore reads as `lewm` does: ahead on the multivariate series (0.393 against 0.352 with seed 42 and 0.391 against 0.352 with the seeds 0 and 1, robust to sources) and on the univariate ones (0.294 against 0.267 and 0.304 against 0.266, significant, not robust). Four of the five lists show it. Training adds 0.022 and 0.030 on the multivariate series (robust with the seeds 0 and 1) and 0.075 and 0.067 on the univariate ones (robust).
2. **The relational term of `atlas` changes nothing that repeats.** The two readings differ by at most 0.001 in the mean on every list and set. With seed 42 `atlas` is ahead of `atlas [wem]` on the univariate set and on the univariate evaluation list, by less than 0.001; with the seeds 0 and 1 the univariate set is not separated and the multivariate one is mixed (the mean 0.001 lower, 120 of the 196 series that differ higher).
3. **`pireg` is behind the default version on the univariate series and level with it on the multivariate ones.** 0.249 against 0.267 with seed 42 and 0.250 against 0.266 with the seeds 0 and 1; both are significant and robust to sources. Of the three univariate lists the 472 further series show it (0.157 against 0.177). With seed 42 the largest losses are on IOPS (0.273 against 0.375) and WSD (0.178 against 0.265). On the multivariate series the two have 0.351 and 0.352 with seed 42, not separated; with the seeds 0 and 1 the test is significant with a mean difference below 0.001 (126 of the 197 series that differ are higher), not robust. Training still helps `pireg` on the univariate series, by 0.014 and 0.012 over the untrained network (robust to sources). The default version gains 0.032 and 0.028 from the same start. So with the Gaussian test on the predictions, training gains less than half of what it gains with the test on the embeddings. The `embed` score is that of the default version (three-seed means 0.355 and 0.450 against 0.355 and 0.445).
4. **`l2wm` is ahead of the default version on both sets, not robust to sources, and on TSB-AD its training does not help.** 0.388 against 0.352 on the multivariate and 0.310 against 0.267 on the univariate series with seed 42; 0.389 against 0.352 and 0.319 against 0.266 with the seeds 0 and 1. All four are significant and none is robust to sources. Of the lists the multivariate evaluation list and the 472 further univariate series show it. Against `lewm` no list and no set separates it. On the multivariate set the 25 GHL series have 0.132 against 0.015 for the default version, and SMD is lower (0.319 against 0.434); without GHL the difference on the other 175 series is +0.024 and +0.022 (not in the plan). On the univariate set the 259 YAHOO series carry most of the lead (0.337 against 0.215); without them the difference on the other 611 series is +0.009 and +0.015 (not in the plan). On the univariate set the trained network is behind its own run with zero epochs: 0.310 against 0.328 with seed 42 and 0.319 against 0.354 with the seeds 0 and 1 (significant, not robust; of the lists the 472 further series show it, 0.250 against 0.302). With seed 42 training loses on YAHOO (0.337 against 0.384), WSD (0.283 against 0.492) and SMAP (0.337 against 0.549), and gains on OPPORTUNITY (0.454 against 0.058), UCR (0.065 against 0.029) and SVDB (0.325 against 0.178). On the multivariate set the trained and the untrained network have the same mean with seed 42 (0.388) and differ by 0.001 with the seeds 0 and 1 (significant, not robust). The untrained predictor returns the present state, so its `pred` score is the change of the embedding of a random encoder over one to five patches. With three seeds that score has 0.346 on the univariate series, which would be the fifth place among the trained runs of all versions (no test). It was known before the benchmark that the predictor of `l2wm` moves little from the identity in ten epochs (Section 4.18); a longer budget was not run.
5. **`ananke` has the third highest `pred` mean of all versions on the univariate series with seed 42, through two source datasets, and it is there without training.** 0.353 against 0.267 for the default version with seed 42 and 0.323 against 0.266 with the seeds 0 and 1 (significant, not robust to sources). Of the three univariate lists only the 472 further series show it (0.330 against 0.177). The 259 YAHOO series rise from 0.215 to 0.415 and the 111 WSD series from 0.265 to 0.510. Without these two sources the difference on the other 500 series is -0.008 with seed 42 and +0.000 with the seeds 0 and 1 (not in the plan): `ananke` is higher on about two thirds of them and loses much on Exathlon (0.474 against 0.923) and OPPORTUNITY (0.439 against 0.804). Its run with zero epochs, in which every point stays where it is, has 0.332 with seed 42, and 0.397 on YAHOO and 0.515 on WSD. Training adds 0.021 with seed 42 (significant, not robust); with the seeds 0 and 1 the reading is mixed (the mean 0.007 lower, 489 of the 859 series that differ higher). As for `apjepa` (Section 7.25) and the untrained `l2wm`, the lead comes with the form of the score, the change of an embedding from one patch to the next.
6. **On the multivariate series `ananke` is behind `lewm` and not separated from the default version.** 0.316 against 0.392 for `lewm` with seed 42 (robust to sources) and 0.327 against 0.390 with the seeds 0 and 1 (significant, not robust). Against the default version (0.352) no list and no set separates it: the mean is lower and more than half of the series are higher. The 27 Exathlon series fall from 0.898 to 0.544, while the untrained network has 0.895 there; without Exathlon the difference to the default version on the other 173 series is +0.014 and +0.019 (not in the plan). Training does not help on this set: not separated with seed 42 (0.316 against 0.343), mixed with the seeds 0 and 1.
7. **`ananke` changes with the seed more than the other versions.** Its three univariate means are 0.353, 0.359 and 0.287. The drop with seed 1 is on YAHOO (0.415, 0.407 and 0.207), where its untrained network is lower too (0.397, 0.443 and 0.267). The default version has 0.267, 0.266 and 0.266, and `lewm` 0.296, 0.319 and 0.295. So `ananke` is third on the univariate series with seed 42 and seventh over the three seeds (0.333).
8. **23 of the 30 readings on the pooled sets repeat** between seed 42 and the seeds 0 and 1. None changes from ahead to behind or from helping to hurting. The seven that differ: `pireg` against the default version and against its untrained network on the multivariate set, and training for `l2wm` there, are not separated with seed 42 and significant with the other two seeds, with mean differences of at most 0.004; training for `ananke` is mixed on both sets with the seeds 0 and 1 (not separated on the multivariate and helping on the univariate set with seed 42); and the two readings of comparison (D) in finding 2.
9. **Against the larger picture** (no tests). Among the 47 versions before them and itself, with the `pred` score: `atlas` is 6th on the multivariate series, next to `lewm` (8th with seed 42, 9th over the three seeds), and 17th and 14th on the univariate ones (`lewm` 13th and 12th). `l2wm` is 12th and 11th on the multivariate and 9th and 10th on the univariate series. `ananke` is 30th and 31st on the multivariate series and 3rd and 7th on the univariate ones (first with seed 42: `apjepa` 0.373; over the three seeds: `adajepa` 0.375). `pireg` is 26th and 25th, and 31st, a few places behind the default version (about 25th and 27th). All five readings stay below PyOD's `TimeSeriesOD` with `KNN` (0.452 and 0.404) and below the default version with `score='window'` (0.472 and 0.459), and on the univariate series below the Gaussian on raw patches without a network (0.508). The `embed` scores of `atlas` and `l2wm` are those of `lewm` to within 0.002 (three-seed means 0.366 to 0.368 on the multivariate and 0.453 to 0.455 on the univariate series); that of `ananke`, on the logarithms of its points, is a little lower (0.352 and 0.443).
10. **Small benchmarks.** On SKAB `pireg` is ahead of the default version (0.846 against 0.825, higher on 14 of the 16 files), the one place where a reading is ahead of it; `l2wm` (0.765) and `ananke` (0.607) are behind, and the two readings of `atlas` (0.767 and 0.766) are not separated after the correction over 45 tests. On the synthetic series, which had been seen, no reading is ahead: `l2wm` is behind (0.849 against 0.941, on all 15 series), and `pireg` (0.873, lower on 11 of 15), `atlas` (0.939) and `ananke` (0.934) are not separated. The loss of `pireg` is on the series with three channels (0.149 lower) and with subsequence anomalies (0.058 lower). On NAB, with seven series, nothing is separated; `pireg` has 0.710 against 0.628 and is higher on six of the seven. Its SKAB mean is the second highest of the detector's `pred` score among the trained runs of all versions, after `apjepa` (0.867), and its NAB mean the highest (not tested). Against `lewm`, which is low on SKAB (0.726), both readings of `atlas` are ahead there, on all 16 files, and on the synthetic series by 0.006 and 0.005; `l2wm` is behind `lewm` on the synthetic series. Training is ahead of zero epochs on the synthetic series for `pireg`, both readings of `atlas` and `ananke`, and on SKAB for `l2wm` (0.765 against 0.490). The `embed` score of `ananke` is low on SKAB (0.624, where the other readings have 0.823 to 0.887).
11. **Cost.** `pireg` fits in 0.87 of the time of the default version, `atlas` in 0.68 (1.2 times `lewm`; without the relational term as `lewm`), `l2wm` in 1.07, which is twice `lewm` although it has no Transformer, because every patch starts a rollout of five steps, and `ananke` in 2.23, four times `lewm`. The largest GPU memory of a run is 0.58 GB for `pireg` and 0.45 GB for the others.

**What this means.**

* None of the four is a reason to leave the default version. `atlas` is ahead of it on both sets, on the multivariate one robustly, but that is the lead of `lewm`, from which it cannot be told. The univariate leads of `l2wm` and `ananke` are, like those of `apjepa`, `adajepa` and `strokejepa`, carried by YAHOO, and for `ananke` by WSD as well, and do not hold when the source datasets are resampled.
* For this detector WEMReg is SIGReg, as MIGReg was: the three tests for a Gaussian cannot be told apart on any list. The relational term of ATLAS, with the hidden layer of the per-patch encoder as its anchor, adds nothing that repeats.
* Moving the Gaussian test from the embeddings to the predictions costs on the univariate series, robustly to sources, and changes nothing on the multivariate ones. SKAB is the exception, where `pireg` is ahead of the default version on 14 of 16 files. SKAB has 16 files of one test rig, and `pireg` is lower on the synthetic series.
* For `l2wm` and `ananke` what the score measures matters more than what training learns. Untrained, both score a patch by how far its embedding is from that of the patches before it, and that alone has a univariate mean near the top of all versions. Training lowers it for `l2wm` and does not reliably raise it for `ananke`. Whether `l2wm` learns more with a longer budget, and whether `ananke` does with the paper's residual embedding on a pretrained encoder, was not tested.
* `ananke` is the version whose result depends most on the seed (0.287 to 0.359 on the univariate series), and it is the slowest of the four.
* The default version and the default score of the detector are unchanged, as the plan says.
* The limits: one training budget of 10 epochs, which is known to be short for `l2wm`; the constants are the papers' and were not varied, except the two that were changed before the plan after diagnostics on synthetic series, and ROC-AUC values of all four on such series had been printed, so the synthetic group is not a clean test here; all five TSB-AD lists had been used by earlier sections, although nothing about these versions was chosen on them; with the seeds 0 and 1 the correction is per family of 2 to 10 tests. Findings 7, 9 and 11, the statements about single source datasets in findings 3 to 6, the place of the untrained `l2wm` in finding 4 and the places on SKAB and NAB in finding 10 are not planned tests, and the differences with source datasets left out were computed after the results were read.

Coverage: the four versions trained, `atlas` without its relational term trained, and `l2wm` and `ananke` with zero epochs, with the seeds 42, 0 and 1 on 5 lists (1070 series), 105 runs; every run has every series; series with an error: 0; fitting and scoring took 37.8 hours in all; largest GPU memory of a run 0.6 GB.

No run has a `pred` score that is not finite.

#### Mean VUS-PR with seed 42, trained / zero epochs, per list and for the two sets pooled; the rows of `lejepa` and `lewm` are the stored runs, the three reference rows are from Sections 7.10, 7.16 and 7.14. The zero-epoch column of `pireg` is that of `lejepa`, and that of the two readings of `atlas` is that of `lewm`: they start from those networks

| version | score | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | M (200) | U (870) |
|---|---|---|---|---|---|---|---|---|
| lejepa (default) | `pred` | 0.351 / 0.347 | 0.363 / 0.353 | 0.378 / 0.346 | 0.337 / 0.304 | 0.177 / 0.146 | 0.352 / 0.347 | 0.267 / 0.235 |
| lejepa (default) | `embed` | 0.353 / 0.352 | 0.373 / 0.375 | 0.461 / 0.467 | 0.449 / 0.459 | 0.432 / 0.435 | 0.355 / 0.355 | 0.445 / 0.449 |
| lejepa (default) | `combined` | 0.352 / 0.351 | 0.368 / 0.368 | 0.455 / 0.458 | 0.443 / 0.447 | 0.401 / 0.403 | 0.354 / 0.353 | 0.425 / 0.427 |
| lewm | `pred` | 0.386 / 0.369 | 0.441 / 0.391 | 0.394 / 0.309 | 0.398 / 0.304 | 0.213 / 0.143 | 0.392 / 0.371 | 0.296 / 0.219 |
| lewm | `embed` | 0.367 / 0.366 | 0.386 / 0.388 | 0.462 / 0.472 | 0.435 / 0.437 | 0.438 / 0.442 | 0.369 / 0.368 | 0.447 / 0.454 |
| lewm | `combined` | 0.385 / 0.373 | 0.414 / 0.396 | 0.482 / 0.473 | 0.454 / 0.439 | 0.442 / 0.436 | 0.388 / 0.376 | 0.459 / 0.451 |
| pireg | `pred` | 0.351 / 0.347 | 0.354 / 0.353 | 0.364 / 0.346 | 0.323 / 0.304 | 0.157 / 0.146 | 0.351 / 0.347 | 0.249 / 0.235 |
| pireg | `embed` | 0.352 / 0.352 | 0.375 / 0.375 | 0.465 / 0.467 | 0.458 / 0.459 | 0.436 / 0.435 | 0.354 / 0.355 | 0.449 / 0.449 |
| pireg | `combined` | 0.352 / 0.351 | 0.369 / 0.368 | 0.461 / 0.458 | 0.448 / 0.447 | 0.405 / 0.403 | 0.354 / 0.353 | 0.430 / 0.427 |
| atlas | `pred` | 0.388 / 0.369 | 0.441 / 0.391 | 0.396 / 0.309 | 0.402 / 0.304 | 0.207 / 0.143 | 0.393 / 0.371 | 0.294 / 0.219 |
| atlas | `embed` | 0.365 / 0.366 | 0.386 / 0.388 | 0.464 / 0.472 | 0.434 / 0.437 | 0.439 / 0.442 | 0.367 / 0.368 | 0.449 / 0.454 |
| atlas | `combined` | 0.384 / 0.373 | 0.411 / 0.396 | 0.484 / 0.473 | 0.454 / 0.439 | 0.443 / 0.436 | 0.387 / 0.376 | 0.460 / 0.451 |
| atlas [wem] | `pred` | 0.388 / 0.369 | 0.440 / 0.391 | 0.395 / 0.309 | 0.402 / 0.304 | 0.207 / 0.143 | 0.393 / 0.371 | 0.294 / 0.219 |
| atlas [wem] | `embed` | 0.365 / 0.366 | 0.386 / 0.388 | 0.467 / 0.472 | 0.434 / 0.437 | 0.439 / 0.442 | 0.367 / 0.368 | 0.450 / 0.454 |
| atlas [wem] | `combined` | 0.384 / 0.373 | 0.411 / 0.396 | 0.484 / 0.473 | 0.454 / 0.439 | 0.443 / 0.436 | 0.387 / 0.376 | 0.460 / 0.451 |
| l2wm | `pred` | 0.382 / 0.384 | 0.443 / 0.427 | 0.383 / 0.359 | 0.353 / 0.359 | 0.250 / 0.302 | 0.388 / 0.388 | 0.310 / 0.328 |
| l2wm | `embed` | 0.364 / 0.366 | 0.386 / 0.388 | 0.469 / 0.472 | 0.435 / 0.437 | 0.439 / 0.442 | 0.367 / 0.368 | 0.451 / 0.454 |
| l2wm | `combined` | 0.380 / 0.391 | 0.442 / 0.407 | 0.479 / 0.487 | 0.418 / 0.448 | 0.434 / 0.444 | 0.386 / 0.393 | 0.451 / 0.462 |
| ananke | `pred` | 0.310 / 0.341 | 0.375 / 0.361 | 0.382 / 0.364 | 0.374 / 0.360 | 0.330 / 0.305 | 0.316 / 0.343 | 0.353 / 0.332 |
| ananke | `embed` | 0.351 / 0.348 | 0.377 / 0.377 | 0.471 / 0.471 | 0.447 / 0.452 | 0.438 / 0.434 | 0.354 / 0.351 | 0.452 / 0.450 |
| ananke | `combined` | 0.342 / 0.347 | 0.366 / 0.383 | 0.480 / 0.476 | 0.452 / 0.461 | 0.441 / 0.434 | 0.345 / 0.351 | 0.457 / 0.452 |
| no network (raw patches) | `embed` | 0.345 | 0.374 | 0.465 | 0.458 | 0.545 | 0.348 | 0.508 |
| default version, score `window` | `window` | 0.465 | 0.537 | 0.585 | 0.535 | 0.357 | 0.472 | 0.459 |
| PyOD `TimeSeriesOD` with `KNN` |  | 0.445 | 0.515 | 0.541 | 0.489 | 0.294 | 0.452 | 0.404 |

#### Seed 42: the readings of the 75 tests of the addendum, per comparison and list (`pred`, VUS-PR; two-sided Wilcoxon signed-rank over series, Holm over the 75)

| version |  | against | M-Eva | M-Tuning | U-Eva | U-Tuning | U-Rest | in all |
|---|---|---|---|---|---|---|---|---|
| `pireg` | A | the default version `lejepa`, trained | not separated | not separated | not separated | not separated | behind | 4 not separated, 1 behind |
| `atlas` | A | the default version `lejepa`, trained | ahead | ahead | ahead | not separated | ahead | 4 ahead, 1 not separated |
| `atlas [wem]` | A | the default version `lejepa`, trained | ahead | ahead | ahead | not separated | ahead | 4 ahead, 1 not separated |
| `l2wm` | A | the default version `lejepa`, trained | ahead | not separated | not separated | not separated | ahead | 3 not separated, 2 ahead |
| `ananke` | A | the default version `lejepa`, trained | not separated | not separated | not separated | not separated | ahead | 4 not separated, 1 ahead |
| `pireg` | B | its zero-epoch control (that of `lejepa`) | not separated | not separated | training helps | training helps | training helps | 3 training helps, 2 not separated |
| `atlas` | B | its zero-epoch control (that of `lewm`) | training helps | not separated | training helps | not separated | training helps | 3 training helps, 2 not separated |
| `atlas [wem]` | B | its zero-epoch control (that of `lewm`) | not separated | not separated | training helps | not separated | training helps | 3 not separated, 2 training helps |
| `l2wm` | B | its zero-epoch control | not separated | not separated | not separated | not separated | training hurts | 4 not separated, 1 training hurts |
| `ananke` | B | its zero-epoch control | not separated | not separated | training helps | not separated | training helps | 3 not separated, 2 training helps |
| `atlas` | C | `lewm`, trained | not separated | not separated | not separated | not separated | not separated | 5 not separated |
| `atlas [wem]` | C | `lewm`, trained | not separated | not separated | not separated | not separated | not separated | 5 not separated |
| `l2wm` | C | `lewm`, trained | not separated | not separated | not separated | not separated | not separated | 5 not separated |
| `ananke` | C | `lewm`, trained | behind | not separated | not separated | not separated | ahead | 3 not separated, 1 behind, 1 ahead |
| `atlas` | D | `atlas [wem]`, trained | not separated | not separated | ahead | not separated | not separated | 4 not separated, 1 ahead |

#### Seed 42: the 75 tests in full (CI: bootstrap over series)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 75) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `pireg` | the default version `lejepa`, trained | M-Eva | 180 | 0.351 / 0.351 | +0.000 [-0.005, +0.005] | 95 / 79 | 0.316 | 1.000 | not separated |
| 2 | A | `pireg` | the default version `lejepa`, trained | M-Tuning | 20 | 0.354 / 0.363 | -0.009 [-0.030, +0.007] | 10 / 10 | 0.812 | 1.000 | not separated |
| 3 | A | `pireg` | the default version `lejepa`, trained | U-Eva | 350 | 0.364 / 0.378 | -0.015 [-0.023, -0.007] | 151 / 190 | 0.032 | 1.000 | not separated |
| 4 | A | `pireg` | the default version `lejepa`, trained | U-Tuning | 48 | 0.323 / 0.337 | -0.013 [-0.032, -0.000] | 21 / 25 | 0.258 | 1.000 | not separated |
| 5 | A | `pireg` | the default version `lejepa`, trained | U-Rest | 472 | 0.157 / 0.177 | -0.021 [-0.027, -0.015] | 152 / 308 | <0.001 | <0.001 | behind |
| 6 | A | `atlas` | the default version `lejepa`, trained | M-Eva | 180 | 0.388 / 0.351 | +0.037 [+0.025, +0.049] | 134 / 46 | <0.001 | <0.001 | ahead |
| 7 | A | `atlas` | the default version `lejepa`, trained | M-Tuning | 20 | 0.441 / 0.363 | +0.078 [+0.034, +0.128] | 17 / 3 | <0.001 | 0.045 | ahead |
| 8 | A | `atlas` | the default version `lejepa`, trained | U-Eva | 350 | 0.396 / 0.378 | +0.017 [-0.004, +0.039] | 204 / 140 | <0.001 | 0.045 | ahead |
| 9 | A | `atlas` | the default version `lejepa`, trained | U-Tuning | 48 | 0.402 / 0.337 | +0.066 [+0.020, +0.117] | 32 / 14 | 0.005 | 0.238 | not separated |
| 10 | A | `atlas` | the default version `lejepa`, trained | U-Rest | 472 | 0.207 / 0.177 | +0.030 [+0.013, +0.048] | 277 / 192 | <0.001 | 0.006 | ahead |
| 11 | A | `atlas [wem]` | the default version `lejepa`, trained | M-Eva | 180 | 0.388 / 0.351 | +0.037 [+0.025, +0.049] | 133 / 47 | <0.001 | <0.001 | ahead |
| 12 | A | `atlas [wem]` | the default version `lejepa`, trained | M-Tuning | 20 | 0.440 / 0.363 | +0.077 [+0.034, +0.127] | 17 / 3 | <0.001 | 0.045 | ahead |
| 13 | A | `atlas [wem]` | the default version `lejepa`, trained | U-Eva | 350 | 0.395 / 0.378 | +0.017 [-0.005, +0.039] | 204 / 140 | <0.001 | 0.045 | ahead |
| 14 | A | `atlas [wem]` | the default version `lejepa`, trained | U-Tuning | 48 | 0.402 / 0.337 | +0.066 [+0.020, +0.117] | 32 / 14 | 0.005 | 0.241 | not separated |
| 15 | A | `atlas [wem]` | the default version `lejepa`, trained | U-Rest | 472 | 0.207 / 0.177 | +0.030 [+0.013, +0.047] | 279 / 190 | <0.001 | 0.006 | ahead |
| 16 | A | `l2wm` | the default version `lejepa`, trained | M-Eva | 180 | 0.382 / 0.351 | +0.031 [+0.005, +0.056] | 109 / 71 | <0.001 | 0.018 | ahead |
| 17 | A | `l2wm` | the default version `lejepa`, trained | M-Tuning | 20 | 0.443 / 0.363 | +0.080 [+0.002, +0.160] | 13 / 7 | 0.053 | 1.000 | not separated |
| 18 | A | `l2wm` | the default version `lejepa`, trained | U-Eva | 350 | 0.383 / 0.378 | +0.005 [-0.023, +0.033] | 181 / 165 | 0.310 | 1.000 | not separated |
| 19 | A | `l2wm` | the default version `lejepa`, trained | U-Tuning | 48 | 0.353 / 0.337 | +0.017 [-0.052, +0.081] | 28 / 20 | 0.412 | 1.000 | not separated |
| 20 | A | `l2wm` | the default version `lejepa`, trained | U-Rest | 472 | 0.250 / 0.177 | +0.073 [+0.047, +0.100] | 261 / 210 | <0.001 | 0.007 | ahead |
| 21 | A | `ananke` | the default version `lejepa`, trained | M-Eva | 180 | 0.310 / 0.351 | -0.041 [-0.074, -0.011] | 101 / 79 | 0.910 | 1.000 | not separated |
| 22 | A | `ananke` | the default version `lejepa`, trained | M-Tuning | 20 | 0.375 / 0.363 | +0.012 [-0.067, +0.088] | 15 / 5 | 0.177 | 1.000 | not separated |
| 23 | A | `ananke` | the default version `lejepa`, trained | U-Eva | 350 | 0.382 / 0.378 | +0.004 [-0.029, +0.036] | 210 / 138 | 0.002 | 0.116 | not separated |
| 24 | A | `ananke` | the default version `lejepa`, trained | U-Tuning | 48 | 0.374 / 0.337 | +0.038 [-0.040, +0.116] | 31 / 16 | 0.063 | 1.000 | not separated |
| 25 | A | `ananke` | the default version `lejepa`, trained | U-Rest | 472 | 0.330 / 0.177 | +0.152 [+0.123, +0.183] | 325 / 146 | <0.001 | <0.001 | ahead |
| 26 | B | `pireg` | its zero-epoch control (that of `lejepa`) | M-Eva | 180 | 0.351 / 0.347 | +0.004 [+0.001, +0.008] | 107 / 68 | 0.006 | 0.261 | not separated |
| 27 | B | `pireg` | its zero-epoch control (that of `lejepa`) | M-Tuning | 20 | 0.354 / 0.353 | +0.001 [-0.020, +0.022] | 10 / 10 | 0.869 | 1.000 | not separated |
| 28 | B | `pireg` | its zero-epoch control (that of `lejepa`) | U-Eva | 350 | 0.364 / 0.346 | +0.018 [+0.012, +0.025] | 248 / 84 | <0.001 | <0.001 | training helps |
| 29 | B | `pireg` | its zero-epoch control (that of `lejepa`) | U-Tuning | 48 | 0.323 / 0.304 | +0.020 [+0.006, +0.040] | 33 / 11 | <0.001 | 0.035 | training helps |
| 30 | B | `pireg` | its zero-epoch control (that of `lejepa`) | U-Rest | 472 | 0.157 / 0.146 | +0.010 [+0.007, +0.014] | 321 / 117 | <0.001 | <0.001 | training helps |
| 31 | B | `atlas` | its zero-epoch control (that of `lewm`) | M-Eva | 180 | 0.388 / 0.369 | +0.019 [+0.008, +0.032] | 114 / 65 | <0.001 | 0.043 | training helps |
| 32 | B | `atlas` | its zero-epoch control (that of `lewm`) | M-Tuning | 20 | 0.441 / 0.391 | +0.050 [+0.004, +0.104] | 15 / 5 | 0.064 | 1.000 | not separated |
| 33 | B | `atlas` | its zero-epoch control (that of `lewm`) | U-Eva | 350 | 0.396 / 0.309 | +0.087 [+0.064, +0.111] | 242 / 102 | <0.001 | <0.001 | training helps |
| 34 | B | `atlas` | its zero-epoch control (that of `lewm`) | U-Tuning | 48 | 0.402 / 0.304 | +0.099 [+0.038, +0.169] | 27 / 20 | 0.016 | 0.633 | not separated |
| 35 | B | `atlas` | its zero-epoch control (that of `lewm`) | U-Rest | 472 | 0.207 / 0.143 | +0.064 [+0.044, +0.084] | 295 / 169 | <0.001 | <0.001 | training helps |
| 36 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | M-Eva | 180 | 0.388 / 0.369 | +0.019 [+0.008, +0.032] | 112 / 67 | 0.001 | 0.067 | not separated |
| 37 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | M-Tuning | 20 | 0.440 / 0.391 | +0.050 [+0.004, +0.103] | 15 / 5 | 0.070 | 1.000 | not separated |
| 38 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | U-Eva | 350 | 0.395 / 0.309 | +0.086 [+0.063, +0.110] | 242 / 102 | <0.001 | <0.001 | training helps |
| 39 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | U-Tuning | 48 | 0.402 / 0.304 | +0.099 [+0.038, +0.169] | 27 / 20 | 0.015 | 0.631 | not separated |
| 40 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | U-Rest | 472 | 0.207 / 0.143 | +0.064 [+0.044, +0.084] | 294 / 170 | <0.001 | <0.001 | training helps |
| 41 | B | `l2wm` | its zero-epoch control | M-Eva | 180 | 0.382 / 0.384 | -0.002 [-0.033, +0.029] | 102 / 78 | 0.103 | 1.000 | not separated |
| 42 | B | `l2wm` | its zero-epoch control | M-Tuning | 20 | 0.443 / 0.427 | +0.017 [-0.091, +0.112] | 12 / 8 | 0.231 | 1.000 | not separated |
| 43 | B | `l2wm` | its zero-epoch control | U-Eva | 350 | 0.383 / 0.359 | +0.024 [+0.002, +0.047] | 187 / 153 | 0.008 | 0.343 | not separated |
| 44 | B | `l2wm` | its zero-epoch control | U-Tuning | 48 | 0.353 / 0.359 | -0.005 [-0.083, +0.072] | 24 / 24 | 0.559 | 1.000 | not separated |
| 45 | B | `l2wm` | its zero-epoch control | U-Rest | 472 | 0.250 / 0.302 | -0.051 [-0.067, -0.036] | 160 / 276 | <0.001 | <0.001 | training hurts |
| 46 | B | `ananke` | its zero-epoch control | M-Eva | 180 | 0.310 / 0.341 | -0.032 [-0.061, -0.004] | 114 / 66 | 0.234 | 1.000 | not separated |
| 47 | B | `ananke` | its zero-epoch control | M-Tuning | 20 | 0.375 / 0.361 | +0.014 [-0.073, +0.104] | 15 / 5 | 0.294 | 1.000 | not separated |
| 48 | B | `ananke` | its zero-epoch control | U-Eva | 350 | 0.382 / 0.364 | +0.017 [-0.009, +0.044] | 218 / 124 | <0.001 | <0.001 | training helps |
| 49 | B | `ananke` | its zero-epoch control | U-Tuning | 48 | 0.374 / 0.360 | +0.014 [-0.038, +0.064] | 28 / 18 | 0.207 | 1.000 | not separated |
| 50 | B | `ananke` | its zero-epoch control | U-Rest | 472 | 0.330 / 0.305 | +0.024 [+0.015, +0.034] | 284 / 178 | <0.001 | <0.001 | training helps |
| 51 | C | `atlas` | `lewm`, trained | M-Eva | 180 | 0.388 / 0.386 | +0.001 [-0.001, +0.004] | 98 / 79 | 0.089 | 1.000 | not separated |
| 52 | C | `atlas` | `lewm`, trained | M-Tuning | 20 | 0.441 / 0.441 | -0.000 [-0.010, +0.010] | 11 / 9 | 0.841 | 1.000 | not separated |
| 53 | C | `atlas` | `lewm`, trained | U-Eva | 350 | 0.396 / 0.394 | +0.001 [-0.004, +0.007] | 191 / 146 | 0.012 | 0.500 | not separated |
| 54 | C | `atlas` | `lewm`, trained | U-Tuning | 48 | 0.402 / 0.398 | +0.004 [-0.005, +0.012] | 32 / 14 | 0.028 | 1.000 | not separated |
| 55 | C | `atlas` | `lewm`, trained | U-Rest | 472 | 0.207 / 0.213 | -0.005 [-0.013, +0.001] | 206 / 239 | 0.470 | 1.000 | not separated |
| 56 | C | `atlas [wem]` | `lewm`, trained | M-Eva | 180 | 0.388 / 0.386 | +0.001 [-0.001, +0.004] | 98 / 79 | 0.163 | 1.000 | not separated |
| 57 | C | `atlas [wem]` | `lewm`, trained | M-Tuning | 20 | 0.440 / 0.441 | -0.001 [-0.010, +0.009] | 11 / 9 | 0.927 | 1.000 | not separated |
| 58 | C | `atlas [wem]` | `lewm`, trained | U-Eva | 350 | 0.395 / 0.394 | +0.001 [-0.004, +0.006] | 192 / 144 | 0.012 | 0.523 | not separated |
| 59 | C | `atlas [wem]` | `lewm`, trained | U-Tuning | 48 | 0.402 / 0.398 | +0.004 [-0.005, +0.012] | 32 / 14 | 0.029 | 1.000 | not separated |
| 60 | C | `atlas [wem]` | `lewm`, trained | U-Rest | 472 | 0.207 / 0.213 | -0.006 [-0.013, +0.001] | 207 / 239 | 0.258 | 1.000 | not separated |
| 61 | C | `l2wm` | `lewm`, trained | M-Eva | 180 | 0.382 / 0.386 | -0.005 [-0.028, +0.018] | 84 / 96 | 0.846 | 1.000 | not separated |
| 62 | C | `l2wm` | `lewm`, trained | M-Tuning | 20 | 0.443 / 0.441 | +0.002 [-0.060, +0.063] | 7 / 13 | 0.812 | 1.000 | not separated |
| 63 | C | `l2wm` | `lewm`, trained | U-Eva | 350 | 0.383 / 0.394 | -0.011 [-0.034, +0.011] | 162 / 184 | 0.163 | 1.000 | not separated |
| 64 | C | `l2wm` | `lewm`, trained | U-Tuning | 48 | 0.353 / 0.398 | -0.045 [-0.097, -0.001] | 19 / 29 | 0.114 | 1.000 | not separated |
| 65 | C | `l2wm` | `lewm`, trained | U-Rest | 472 | 0.250 / 0.213 | +0.038 [+0.013, +0.064] | 223 / 242 | 0.415 | 1.000 | not separated |
| 66 | C | `ananke` | `lewm`, trained | M-Eva | 180 | 0.310 / 0.386 | -0.077 [-0.107, -0.050] | 64 / 116 | <0.001 | <0.001 | behind |
| 67 | C | `ananke` | `lewm`, trained | M-Tuning | 20 | 0.375 / 0.441 | -0.066 [-0.128, -0.015] | 6 / 14 | 0.040 | 1.000 | not separated |
| 68 | C | `ananke` | `lewm`, trained | U-Eva | 350 | 0.382 / 0.394 | -0.013 [-0.039, +0.014] | 169 / 179 | 0.815 | 1.000 | not separated |
| 69 | C | `ananke` | `lewm`, trained | U-Tuning | 48 | 0.374 / 0.398 | -0.024 [-0.085, +0.032] | 20 / 28 | 0.373 | 1.000 | not separated |
| 70 | C | `ananke` | `lewm`, trained | U-Rest | 472 | 0.330 / 0.213 | +0.117 [+0.091, +0.144] | 293 / 176 | <0.001 | <0.001 | ahead |
| 71 | D | `atlas` | `atlas [wem]`, trained | M-Eva | 180 | 0.388 / 0.388 | +0.000 [-0.000, +0.000] | 94 / 77 | 0.033 | 1.000 | not separated |
| 72 | D | `atlas` | `atlas [wem]`, trained | M-Tuning | 20 | 0.441 / 0.440 | +0.001 [+0.000, +0.001] | 13 / 7 | 0.083 | 1.000 | not separated |
| 73 | D | `atlas` | `atlas [wem]`, trained | U-Eva | 350 | 0.396 / 0.395 | +0.000 [+0.000, +0.001] | 184 / 124 | <0.001 | 0.043 | ahead |
| 74 | D | `atlas` | `atlas [wem]`, trained | U-Tuning | 48 | 0.402 / 0.402 | -0.000 [-0.001, +0.000] | 20 / 18 | 0.902 | 1.000 | not separated |
| 75 | D | `atlas` | `atlas [wem]`, trained | U-Rest | 472 | 0.207 / 0.207 | +0.000 [-0.000, +0.001] | 204 / 189 | 0.546 | 1.000 | not separated |

#### Seed 42: the 30 tests on the two pooled sets (`pred`, VUS-PR; Holm over the 30; first CI: bootstrap over series, second: over source datasets and the series within each). The same runs as the 75, so a second reading of them

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, 30) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `pireg` | the default version `lejepa`, trained | M (200) | 200 | 0.351 / 0.352 | -0.001 [-0.005, +0.004] | 105 / 89 | 0.378 | 1.000 | not separated | [-0.009, +0.005] | no |
| 2 | A | `pireg` | the default version `lejepa`, trained | U (870) | 870 | 0.249 / 0.267 | -0.018 [-0.023, -0.013] | 324 / 523 | <0.001 | <0.001 | behind | [-0.048, -0.001] | yes |
| 3 | A | `atlas` | the default version `lejepa`, trained | M (200) | 200 | 0.393 / 0.352 | +0.041 [+0.029, +0.053] | 151 / 49 | <0.001 | <0.001 | ahead | [+0.010, +0.073] | yes |
| 4 | A | `atlas` | the default version `lejepa`, trained | U (870) | 870 | 0.294 / 0.267 | +0.027 [+0.014, +0.040] | 513 / 346 | <0.001 | <0.001 | ahead | [-0.025, +0.084] | no |
| 5 | A | `atlas [wem]` | the default version `lejepa`, trained | M (200) | 200 | 0.393 / 0.352 | +0.041 [+0.029, +0.053] | 150 / 50 | <0.001 | <0.001 | ahead | [+0.010, +0.074] | yes |
| 6 | A | `atlas [wem]` | the default version `lejepa`, trained | U (870) | 870 | 0.294 / 0.267 | +0.027 [+0.014, +0.040] | 515 / 344 | <0.001 | <0.001 | ahead | [-0.024, +0.084] | no |
| 7 | A | `l2wm` | the default version `lejepa`, trained | M (200) | 200 | 0.388 / 0.352 | +0.036 [+0.011, +0.060] | 122 / 78 | <0.001 | <0.001 | ahead | [-0.021, +0.085] | no |
| 8 | A | `l2wm` | the default version `lejepa`, trained | U (870) | 870 | 0.310 / 0.267 | +0.043 [+0.024, +0.061] | 470 / 395 | <0.001 | 0.003 | ahead | [-0.042, +0.096] | no |
| 9 | A | `ananke` | the default version `lejepa`, trained | M (200) | 200 | 0.316 / 0.352 | -0.036 [-0.066, -0.008] | 116 / 84 | 0.597 | 1.000 | not separated | [-0.148, +0.053] | no |
| 10 | A | `ananke` | the default version `lejepa`, trained | U (870) | 870 | 0.353 / 0.267 | +0.086 [+0.065, +0.108] | 566 / 300 | <0.001 | <0.001 | ahead | [-0.059, +0.165] | no |
| 11 | B | `pireg` | its zero-epoch control (that of `lejepa`) | M (200) | 200 | 0.351 / 0.347 | +0.004 [+0.000, +0.008] | 117 / 78 | 0.007 | 0.085 | not separated | [-0.004, +0.012] | no |
| 12 | B | `pireg` | its zero-epoch control (that of `lejepa`) | U (870) | 870 | 0.249 / 0.235 | +0.014 [+0.011, +0.017] | 602 / 212 | <0.001 | <0.001 | training helps | [+0.006, +0.031] | yes |
| 13 | B | `atlas` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.393 / 0.371 | +0.022 [+0.011, +0.035] | 129 / 70 | <0.001 | 0.003 | training helps | [-0.005, +0.061] | no |
| 14 | B | `atlas` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.294 / 0.219 | +0.075 [+0.060, +0.090] | 564 / 291 | <0.001 | <0.001 | training helps | [+0.003, +0.204] | yes |
| 15 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.393 / 0.371 | +0.022 [+0.010, +0.035] | 127 / 72 | <0.001 | 0.004 | training helps | [-0.005, +0.061] | no |
| 16 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.294 / 0.219 | +0.075 [+0.060, +0.089] | 563 / 292 | <0.001 | <0.001 | training helps | [+0.003, +0.203] | yes |
| 17 | B | `l2wm` | its zero-epoch control | M (200) | 200 | 0.388 / 0.388 | +0.000 [-0.030, +0.030] | 114 / 86 | 0.044 | 0.437 | not separated | [-0.076, +0.065] | no |
| 18 | B | `l2wm` | its zero-epoch control | U (870) | 870 | 0.310 / 0.328 | -0.018 [-0.032, -0.005] | 371 / 453 | <0.001 | 0.012 | training hurts | [-0.093, +0.061] | no |
| 19 | B | `ananke` | its zero-epoch control | M (200) | 200 | 0.316 / 0.343 | -0.027 [-0.056, -0.001] | 129 / 71 | 0.139 | 0.833 | not separated | [-0.139, +0.061] | no |
| 20 | B | `ananke` | its zero-epoch control | U (870) | 870 | 0.353 / 0.332 | +0.021 [+0.009, +0.033] | 530 / 320 | <0.001 | <0.001 | training helps | [-0.034, +0.059] | no |
| 21 | C | `atlas` | `lewm`, trained | M (200) | 200 | 0.393 / 0.392 | +0.001 [-0.001, +0.003] | 109 / 88 | 0.098 | 0.780 | not separated | [-0.003, +0.005] | no |
| 22 | C | `atlas` | `lewm`, trained | U (870) | 870 | 0.294 / 0.296 | -0.002 [-0.007, +0.002] | 429 / 399 | 0.062 | 0.556 | not separated | [-0.010, +0.010] | no |
| 23 | C | `atlas [wem]` | `lewm`, trained | M (200) | 200 | 0.393 / 0.392 | +0.001 [-0.001, +0.003] | 109 / 88 | 0.170 | 0.848 | not separated | [-0.003, +0.005] | no |
| 24 | C | `atlas [wem]` | `lewm`, trained | U (870) | 870 | 0.294 / 0.296 | -0.002 [-0.007, +0.002] | 431 / 397 | 0.118 | 0.828 | not separated | [-0.010, +0.010] | no |
| 25 | C | `l2wm` | `lewm`, trained | M (200) | 200 | 0.388 / 0.392 | -0.004 [-0.026, +0.017] | 91 / 109 | 0.894 | 1.000 | not separated | [-0.049, +0.042] | no |
| 26 | C | `l2wm` | `lewm`, trained | U (870) | 870 | 0.310 / 0.296 | +0.014 [-0.003, +0.030] | 404 / 455 | 0.546 | 1.000 | not separated | [-0.063, +0.083] | no |
| 27 | C | `ananke` | `lewm`, trained | M (200) | 200 | 0.316 / 0.392 | -0.076 [-0.103, -0.051] | 70 / 130 | <0.001 | <0.001 | behind | [-0.170, -0.005] | yes |
| 28 | C | `ananke` | `lewm`, trained | U (870) | 870 | 0.353 / 0.296 | +0.057 [+0.039, +0.076] | 482 / 383 | <0.001 | <0.001 | ahead | [-0.067, +0.142] | no |
| 29 | D | `atlas` | `atlas [wem]`, trained | M (200) | 200 | 0.393 / 0.393 | +0.000 [-0.000, +0.000] | 107 / 84 | 0.011 | 0.126 | not separated | [-0.000, +0.000] | no |
| 30 | D | `atlas` | `atlas [wem]`, trained | U (870) | 870 | 0.294 / 0.294 | +0.000 [-0.000, +0.001] | 408 / 331 | 0.003 | 0.045 | ahead | [-0.000, +0.001] | no |

#### The seeds 0 and 1: the 30 tests on the two pooled sets, a series counting with its mean over the two seeds (`pred`, VUS-PR; (A2), (B2), (C2) and (D2) are families of their own with a Holm correction each; intervals as above)

| test |  | A | B | where | series | VUS-PR A / B | A − B [95 % CI] | A / B better | p | p (Holm, per family) | reading | over sources [95 % CI] | robust to sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A2 | `pireg` | the default version `lejepa`, trained | M (200) | 200 | 0.353 / 0.352 | +0.000 [-0.005, +0.005] | 126 / 71 | 0.003 | 0.005 | ahead | [-0.008, +0.006] | no |
| 2 | A2 | `pireg` | the default version `lejepa`, trained | U (870) | 870 | 0.250 / 0.266 | -0.016 [-0.021, -0.012] | 343 / 504 | <0.001 | <0.001 | behind | [-0.041, -0.002] | yes |
| 3 | A2 | `atlas` | the default version `lejepa`, trained | M (200) | 200 | 0.391 / 0.352 | +0.039 [+0.027, +0.051] | 142 / 58 | <0.001 | <0.001 | ahead | [+0.008, +0.071] | yes |
| 4 | A2 | `atlas` | the default version `lejepa`, trained | U (870) | 870 | 0.304 / 0.266 | +0.038 [+0.028, +0.049] | 556 / 308 | <0.001 | <0.001 | ahead | [-0.003, +0.097] | no |
| 5 | A2 | `atlas [wem]` | the default version `lejepa`, trained | M (200) | 200 | 0.392 / 0.352 | +0.040 [+0.028, +0.052] | 142 / 58 | <0.001 | <0.001 | ahead | [+0.008, +0.074] | yes |
| 6 | A2 | `atlas [wem]` | the default version `lejepa`, trained | U (870) | 870 | 0.304 / 0.266 | +0.038 [+0.028, +0.048] | 555 / 308 | <0.001 | <0.001 | ahead | [-0.003, +0.096] | no |
| 7 | A2 | `l2wm` | the default version `lejepa`, trained | M (200) | 200 | 0.389 / 0.352 | +0.036 [+0.010, +0.061] | 127 / 73 | <0.001 | <0.001 | ahead | [-0.028, +0.091] | no |
| 8 | A2 | `l2wm` | the default version `lejepa`, trained | U (870) | 870 | 0.319 / 0.266 | +0.053 [+0.035, +0.070] | 509 / 359 | <0.001 | <0.001 | ahead | [-0.030, +0.108] | no |
| 9 | A2 | `ananke` | the default version `lejepa`, trained | M (200) | 200 | 0.327 / 0.352 | -0.025 [-0.057, +0.004] | 121 / 79 | 0.075 | 0.075 | not separated | [-0.131, +0.060] | no |
| 10 | A2 | `ananke` | the default version `lejepa`, trained | U (870) | 870 | 0.323 / 0.266 | +0.057 [+0.039, +0.075] | 569 / 296 | <0.001 | <0.001 | ahead | [-0.049, +0.120] | no |
| 11 | B2 | `pireg` | its zero-epoch control (that of `lejepa`) | M (200) | 200 | 0.353 / 0.348 | +0.004 [+0.000, +0.009] | 125 / 72 | 0.001 | 0.006 | training helps | [-0.004, +0.013] | no |
| 12 | B2 | `pireg` | its zero-epoch control (that of `lejepa`) | U (870) | 870 | 0.250 / 0.238 | +0.012 [+0.010, +0.015] | 610 / 222 | <0.001 | <0.001 | training helps | [+0.004, +0.027] | yes |
| 13 | B2 | `atlas` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.391 / 0.361 | +0.030 [+0.019, +0.042] | 142 / 56 | <0.001 | <0.001 | training helps | [+0.005, +0.065] | yes |
| 14 | B2 | `atlas` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.304 / 0.238 | +0.067 [+0.055, +0.079] | 594 / 267 | <0.001 | <0.001 | training helps | [+0.016, +0.151] | yes |
| 15 | B2 | `atlas [wem]` | its zero-epoch control (that of `lewm`) | M (200) | 200 | 0.392 / 0.361 | +0.031 [+0.020, +0.044] | 140 / 58 | <0.001 | <0.001 | training helps | [+0.006, +0.067] | yes |
| 16 | B2 | `atlas [wem]` | its zero-epoch control (that of `lewm`) | U (870) | 870 | 0.304 / 0.238 | +0.067 [+0.055, +0.079] | 593 / 268 | <0.001 | <0.001 | training helps | [+0.016, +0.151] | yes |
| 17 | B2 | `l2wm` | its zero-epoch control | M (200) | 200 | 0.389 / 0.387 | +0.001 [-0.029, +0.031] | 114 / 86 | 0.022 | 0.033 | training helps | [-0.079, +0.075] | no |
| 18 | B2 | `l2wm` | its zero-epoch control | U (870) | 870 | 0.319 / 0.354 | -0.035 [-0.051, -0.020] | 386 / 463 | <0.001 | <0.001 | training hurts | [-0.121, +0.068] | no |
| 19 | B2 | `ananke` | its zero-epoch control | M (200) | 200 | 0.327 / 0.339 | -0.012 [-0.042, +0.015] | 127 / 73 | 0.011 | 0.033 | mixed | [-0.115, +0.069] | no |
| 20 | B2 | `ananke` | its zero-epoch control | U (870) | 870 | 0.323 / 0.330 | -0.007 [-0.020, +0.006] | 489 / 370 | 0.015 | 0.033 | mixed | [-0.066, +0.058] | no |
| 21 | C2 | `atlas` | `lewm`, trained | M (200) | 200 | 0.391 / 0.390 | +0.001 [-0.001, +0.004] | 116 / 82 | 0.128 | 0.770 | not separated | [-0.004, +0.007] | no |
| 22 | C2 | `atlas` | `lewm`, trained | U (870) | 870 | 0.304 / 0.307 | -0.003 [-0.005, -0.001] | 408 / 433 | 0.373 | 1.000 | not separated | [-0.008, +0.004] | no |
| 23 | C2 | `atlas [wem]` | `lewm`, trained | M (200) | 200 | 0.392 / 0.390 | +0.003 [-0.001, +0.007] | 117 / 81 | 0.135 | 0.770 | not separated | [-0.003, +0.009] | no |
| 24 | C2 | `atlas [wem]` | `lewm`, trained | U (870) | 870 | 0.304 / 0.307 | -0.003 [-0.005, -0.001] | 409 / 431 | 0.442 | 1.000 | not separated | [-0.009, +0.004] | no |
| 25 | C2 | `l2wm` | `lewm`, trained | M (200) | 200 | 0.389 / 0.390 | -0.001 [-0.024, +0.021] | 100 / 100 | 0.535 | 1.000 | not separated | [-0.055, +0.051] | no |
| 26 | C2 | `l2wm` | `lewm`, trained | U (870) | 870 | 0.319 / 0.307 | +0.012 [-0.005, +0.029] | 405 / 460 | 0.450 | 1.000 | not separated | [-0.085, +0.092] | no |
| 27 | C2 | `ananke` | `lewm`, trained | M (200) | 200 | 0.327 / 0.390 | -0.063 [-0.092, -0.036] | 84 / 116 | 0.003 | 0.025 | behind | [-0.152, +0.003] | no |
| 28 | C2 | `ananke` | `lewm`, trained | U (870) | 870 | 0.323 / 0.307 | +0.016 [+0.002, +0.030] | 455 / 408 | 0.005 | 0.032 | ahead | [-0.076, +0.064] | no |
| 29 | D2 | `atlas` | `atlas [wem]`, trained | M (200) | 200 | 0.391 / 0.392 | -0.001 [-0.005, +0.000] | 120 / 76 | 0.003 | 0.006 | mixed | [-0.007, +0.000] | no |
| 30 | D2 | `atlas` | `atlas [wem]`, trained | U (870) | 870 | 0.304 / 0.304 | +0.000 [-0.000, +0.000] | 384 / 367 | 0.795 | 0.795 | not separated | [-0.000, +0.000] | no |

#### Not tested: the readings on the pooled sets with seed 42 and with the seeds 0 and 1 (23 of 30 repeated)

| comparison | version | against | where | reading with seed 42 | reading with the seeds 0 and 1 | repeated |
|---|---|---|---|---|---|---|
| A | `pireg` | the default version `lejepa`, trained | M (200) | not separated | ahead | no |
| A | `pireg` | the default version `lejepa`, trained | U (870) | behind | behind | yes |
| A | `atlas` | the default version `lejepa`, trained | M (200) | ahead | ahead | yes |
| A | `atlas` | the default version `lejepa`, trained | U (870) | ahead | ahead | yes |
| A | `atlas [wem]` | the default version `lejepa`, trained | M (200) | ahead | ahead | yes |
| A | `atlas [wem]` | the default version `lejepa`, trained | U (870) | ahead | ahead | yes |
| A | `l2wm` | the default version `lejepa`, trained | M (200) | ahead | ahead | yes |
| A | `l2wm` | the default version `lejepa`, trained | U (870) | ahead | ahead | yes |
| A | `ananke` | the default version `lejepa`, trained | M (200) | not separated | not separated | yes |
| A | `ananke` | the default version `lejepa`, trained | U (870) | ahead | ahead | yes |
| B | `pireg` | its zero-epoch control (that of `lejepa`) | M (200) | not separated | training helps | no |
| B | `pireg` | its zero-epoch control (that of `lejepa`) | U (870) | training helps | training helps | yes |
| B | `atlas` | its zero-epoch control (that of `lewm`) | M (200) | training helps | training helps | yes |
| B | `atlas` | its zero-epoch control (that of `lewm`) | U (870) | training helps | training helps | yes |
| B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | M (200) | training helps | training helps | yes |
| B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | U (870) | training helps | training helps | yes |
| B | `l2wm` | its zero-epoch control | M (200) | not separated | training helps | no |
| B | `l2wm` | its zero-epoch control | U (870) | training hurts | training hurts | yes |
| B | `ananke` | its zero-epoch control | M (200) | not separated | mixed | no |
| B | `ananke` | its zero-epoch control | U (870) | training helps | mixed | no |
| C | `atlas` | `lewm`, trained | M (200) | not separated | not separated | yes |
| C | `atlas` | `lewm`, trained | U (870) | not separated | not separated | yes |
| C | `atlas [wem]` | `lewm`, trained | M (200) | not separated | not separated | yes |
| C | `atlas [wem]` | `lewm`, trained | U (870) | not separated | not separated | yes |
| C | `l2wm` | `lewm`, trained | M (200) | not separated | not separated | yes |
| C | `l2wm` | `lewm`, trained | U (870) | not separated | not separated | yes |
| C | `ananke` | `lewm`, trained | M (200) | behind | behind | yes |
| C | `ananke` | `lewm`, trained | U (870) | ahead | ahead | yes |
| D | `atlas` | `atlas [wem]`, trained | M (200) | not separated | mixed | no |
| D | `atlas` | `atlas [wem]`, trained | U (870) | ahead | not separated | no |

#### Not tested: mean VUS-PR of `pred` on the two pooled sets with each seed

| version | run | M (200), seed 42 | M (200), seed 0 | M (200), seed 1 | M (200), mean of three | U (870), seed 42 | U (870), seed 0 | U (870), seed 1 | U (870), mean of three |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | trained | 0.352 | 0.353 | 0.352 | 0.352 | 0.267 | 0.266 | 0.266 | 0.266 |
| lejepa (default) | zero epochs | 0.347 | 0.348 | 0.348 | 0.348 | 0.235 | 0.236 | 0.239 | 0.237 |
| lewm | trained | 0.392 | 0.389 | 0.391 | 0.391 | 0.296 | 0.319 | 0.295 | 0.304 |
| lewm | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| pireg | trained | 0.351 | 0.353 | 0.352 | 0.352 | 0.249 | 0.249 | 0.251 | 0.250 |
| pireg | zero epochs | 0.347 | 0.348 | 0.348 | 0.348 | 0.235 | 0.236 | 0.239 | 0.237 |
| atlas | trained | 0.393 | 0.391 | 0.392 | 0.392 | 0.294 | 0.317 | 0.291 | 0.301 |
| atlas | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| atlas [wem] | trained | 0.393 | 0.390 | 0.395 | 0.393 | 0.294 | 0.317 | 0.291 | 0.301 |
| atlas [wem] | zero epochs | 0.371 | 0.360 | 0.363 | 0.364 | 0.219 | 0.245 | 0.230 | 0.231 |
| l2wm | trained | 0.388 | 0.389 | 0.389 | 0.388 | 0.310 | 0.323 | 0.315 | 0.316 |
| l2wm | zero epochs | 0.388 | 0.384 | 0.390 | 0.387 | 0.328 | 0.359 | 0.350 | 0.346 |
| ananke | trained | 0.316 | 0.331 | 0.323 | 0.323 | 0.353 | 0.359 | 0.287 | 0.333 |
| ananke | zero epochs | 0.343 | 0.338 | 0.340 | 0.340 | 0.332 | 0.351 | 0.309 | 0.331 |

#### Not tested: place of each reading among the 47 trained versions before it and itself, score `pred`, the two pooled sets (mean VUS-PR, place)

| version | by | M (200) | U (870) |
|---|---|---|---|
| `pireg` | seed 42 | 0.351, 26 of 48 (first: straight 0.429; `lejepa` 24., `lewm` 7.) | 0.249, 31 of 48 (first: apjepa 0.373; `lejepa` 26., `lewm` 13.) |
| `atlas` | seed 42 | 0.393, 6 of 48 (first: straight 0.429; `lejepa` 25., `lewm` 8.) | 0.294, 17 of 48 (first: apjepa 0.373; `lejepa` 27., `lewm` 13.) |
| `atlas [wem]` | seed 42 | 0.393, 6 of 48 (first: straight 0.429; `lejepa` 25., `lewm` 8.) | 0.294, 17 of 48 (first: apjepa 0.373; `lejepa` 27., `lewm` 13.) |
| `l2wm` | seed 42 | 0.388, 12 of 48 (first: straight 0.429; `lejepa` 25., `lewm` 7.) | 0.310, 9 of 48 (first: apjepa 0.373; `lejepa` 27., `lewm` 14.) |
| `ananke` | seed 42 | 0.316, 30 of 48 (first: straight 0.429; `lejepa` 24., `lewm` 7.) | 0.353, 3 of 48 (first: apjepa 0.373; `lejepa` 27., `lewm` 14.) |
| `pireg` | mean of the seeds 42, 0 and 1 | 0.352, 25 of 48 (first: straight 0.426; `lejepa` 24., `lewm` 8.) | 0.250, 31 of 48 (first: adajepa 0.375; `lejepa` 27., `lewm` 12.) |
| `atlas` | mean of the seeds 42, 0 and 1 | 0.392, 6 of 48 (first: straight 0.426; `lejepa` 25., `lewm` 9.) | 0.301, 14 of 48 (first: adajepa 0.375; `lejepa` 28., `lewm` 12.) |
| `atlas [wem]` | mean of the seeds 42, 0 and 1 | 0.393, 5 of 48 (first: straight 0.426; `lejepa` 25., `lewm` 9.) | 0.301, 14 of 48 (first: adajepa 0.375; `lejepa` 28., `lewm` 12.) |
| `l2wm` | mean of the seeds 42, 0 and 1 | 0.388, 11 of 48 (first: straight 0.426; `lejepa` 25., `lewm` 8.) | 0.316, 10 of 48 (first: adajepa 0.375; `lejepa` 28., `lewm` 13.) |
| `ananke` | mean of the seeds 42, 0 and 1 | 0.323, 31 of 48 (first: straight 0.426; `lejepa` 24., `lewm` 8.) | 0.333, 7 of 48 (first: adajepa 0.375; `lejepa` 28., `lewm` 13.) |

#### Not tested: time to fit and to score the trained runs with seed 42 on all five lists (shared GPUs, so rough figures)

| version | series | fitting, hours | seconds per series | scoring, hours | largest GPU memory, GB | relative to lejepa |
|---|---|---|---|---|---|---|
| `lejepa` | 1070 | 1.87 | 6.3 | 0.74 | 0.58 | 1.00 |
| `lewm` | 1070 | 1.03 | 3.5 | 0.33 | 0.45 | 0.55 |
| `pireg` | 1070 | 1.62 | 5.4 | 0.70 | 0.58 | 0.87 |
| `atlas` | 1070 | 1.28 | 4.3 | 0.30 | 0.45 | 0.68 |
| `atlas [wem]` | 1070 | 1.05 | 3.5 | 0.29 | 0.45 | 0.56 |
| `l2wm` | 1070 | 2.01 | 6.8 | 0.30 | 0.45 | 1.07 |
| `ananke` | 1070 | 4.17 | 14.0 | 0.33 | 0.45 | 2.23 |

#### Not tested: mean VUS-PR of trained `pred` per source dataset, seed 42, all 200 multivariate series (the lists pooled)

| dataset | series | lejepa | lewm | pireg | atlas | atlas [wem] | l2wm | ananke | highest |
|---|---|---|---|---|---|---|---|---|---|
| SVDB | 31 | 0.168 | 0.270 | 0.174 | 0.277 | 0.276 | 0.279 | 0.289 | ananke |
| Exathlon | 27 | 0.898 | 0.901 | 0.898 | 0.901 | 0.901 | 0.891 | 0.544 | lewm |
| SMAP | 27 | 0.286 | 0.376 | 0.289 | 0.378 | 0.378 | 0.350 | 0.346 | atlas |
| GHL | 25 | 0.015 | 0.014 | 0.013 | 0.015 | 0.015 | 0.132 | 0.016 | l2wm |
| SMD | 22 | 0.434 | 0.436 | 0.436 | 0.428 | 0.427 | 0.319 | 0.359 | lewm |
| MSL | 16 | 0.399 | 0.438 | 0.398 | 0.441 | 0.440 | 0.387 | 0.261 | atlas |
| MITDB | 13 | 0.074 | 0.121 | 0.085 | 0.115 | 0.115 | 0.124 | 0.099 | l2wm |
| TAO | 13 | 0.841 | 0.870 | 0.840 | 0.870 | 0.870 | 0.870 | 0.859 | l2wm |
| OPPORTUNITY | 8 | 0.128 | 0.134 | 0.127 | 0.124 | 0.127 | 0.153 | 0.104 | l2wm |
| CATSv2 | 6 | 0.161 | 0.171 | 0.087 | 0.172 | 0.171 | 0.125 | 0.143 | atlas |
| LTDB | 5 | 0.295 | 0.409 | 0.296 | 0.422 | 0.421 | 0.442 | 0.440 | l2wm |
| SWaT | 2 | 0.357 | 0.338 | 0.354 | 0.345 | 0.345 | 0.348 | 0.226 | lejepa |
| CreditCard | 1 | 0.123 | 0.092 | 0.122 | 0.093 | 0.093 | 0.077 | 0.083 | lejepa |
| PSM | 1 | 0.197 | 0.207 | 0.151 | 0.242 | 0.243 | 0.232 | 0.253 | ananke |
| Genesis | 1 | 0.030 | 0.211 | 0.013 | 0.278 | 0.294 | 0.342 | 0.215 | l2wm |
| GECCO | 1 | 0.039 | 0.035 | 0.034 | 0.036 | 0.036 | 0.036 | 0.026 | lejepa |
| Daphnet | 1 | 0.438 | 0.334 | 0.432 | 0.363 | 0.365 | 0.420 | 0.380 | lejepa |
| all | 200 | 0.352 | 0.392 | 0.351 | 0.393 | 0.393 | 0.388 | 0.316 | atlas |

#### Not tested: mean VUS-PR of trained `pred` per source dataset, seed 42, all 870 univariate series (the lists pooled)

| dataset | series | lejepa | lewm | pireg | atlas | atlas [wem] | l2wm | ananke | highest |
|---|---|---|---|---|---|---|---|---|---|
| YAHOO | 259 | 0.215 | 0.208 | 0.205 | 0.202 | 0.201 | 0.337 | 0.415 | ananke |
| UCR | 228 | 0.036 | 0.089 | 0.037 | 0.078 | 0.078 | 0.065 | 0.087 | lewm |
| WSD | 111 | 0.265 | 0.383 | 0.178 | 0.398 | 0.399 | 0.283 | 0.510 | ananke |
| SMD | 38 | 0.506 | 0.689 | 0.455 | 0.701 | 0.701 | 0.731 | 0.595 | l2wm |
| Exathlon | 32 | 0.923 | 0.787 | 0.922 | 0.755 | 0.754 | 0.778 | 0.474 | lejepa |
| OPPORTUNITY | 29 | 0.804 | 0.568 | 0.804 | 0.556 | 0.553 | 0.454 | 0.439 | pireg |
| NAB | 28 | 0.276 | 0.289 | 0.275 | 0.291 | 0.291 | 0.337 | 0.294 | l2wm |
| Stock | 20 | 0.719 | 0.694 | 0.717 | 0.695 | 0.695 | 0.685 | 0.671 | lejepa |
| SVDB | 20 | 0.128 | 0.299 | 0.164 | 0.305 | 0.306 | 0.325 | 0.324 | l2wm |
| SMAP | 19 | 0.448 | 0.488 | 0.440 | 0.492 | 0.491 | 0.337 | 0.386 | atlas |
| IOPS | 17 | 0.375 | 0.328 | 0.273 | 0.394 | 0.393 | 0.323 | 0.392 | atlas |
| TODS | 15 | 0.487 | 0.488 | 0.485 | 0.491 | 0.491 | 0.462 | 0.619 | ananke |
| NEK | 9 | 0.947 | 0.932 | 0.946 | 0.932 | 0.932 | 0.853 | 0.902 | lejepa |
| MSL | 9 | 0.388 | 0.410 | 0.334 | 0.410 | 0.410 | 0.456 | 0.394 | l2wm |
| MGAB | 9 | 0.008 | 0.182 | 0.011 | 0.175 | 0.177 | 0.009 | 0.058 | lewm |
| LTDB | 9 | 0.316 | 0.413 | 0.330 | 0.428 | 0.425 | 0.451 | 0.429 | l2wm |
| MITDB | 8 | 0.101 | 0.168 | 0.107 | 0.155 | 0.156 | 0.175 | 0.156 | l2wm |
| SED | 3 | 0.048 | 0.067 | 0.051 | 0.064 | 0.064 | 0.046 | 0.055 | lewm |
| TAO | 3 | 0.911 | 0.889 | 0.911 | 0.889 | 0.889 | 0.880 | 0.855 | lejepa |
| CATSv2 | 1 | 0.259 | 0.339 | 0.342 | 0.338 | 0.335 | 0.409 | 0.317 | l2wm |
| SWaT | 1 | 0.428 | 0.413 | 0.406 | 0.334 | 0.334 | 0.340 | 0.475 | ananke |
| Daphnet | 1 | 0.462 | 0.424 | 0.467 | 0.432 | 0.432 | 0.468 | 0.477 | ananke |
| Power | 1 | 0.074 | 0.077 | 0.087 | 0.089 | 0.089 | 0.093 | 0.120 | ananke |
| all | 870 | 0.267 | 0.296 | 0.249 | 0.294 | 0.294 | 0.310 | 0.353 | ananke |

#### Small benchmarks (protocol of Section 7.8, 5 seeds): mean ROC-AUC, trained / zero-epoch control

| version | synthetic `pred` | synthetic `embed` | synthetic `combined` | SKAB `pred` | SKAB `embed` | SKAB `combined` | NAB `pred` | NAB `embed` | NAB `combined` |
|---|---|---|---|---|---|---|---|---|---|
| lejepa (default) | 0.941 / 0.798 | 0.928 / 0.932 | 0.936 / 0.877 | 0.825 / 0.831 | 0.825 / 0.828 | 0.825 / 0.829 | 0.628 / 0.671 | 0.627 / 0.619 | 0.629 / 0.658 |
| lewm | 0.933 / 0.799 | 0.940 / 0.943 | 0.948 / 0.888 | 0.726 / 0.810 | 0.879 / 0.873 | 0.846 / 0.868 | 0.622 / 0.661 | 0.643 / 0.642 | 0.656 / 0.662 |
| pireg | 0.873 / 0.798 | 0.930 / 0.932 | 0.904 / 0.877 | 0.846 / 0.831 | 0.823 / 0.828 | 0.831 / 0.829 | 0.710 / 0.671 | 0.633 / 0.619 | 0.668 / 0.658 |
| atlas | 0.939 / 0.799 | 0.940 / 0.943 | 0.950 / 0.888 | 0.767 / 0.810 | 0.885 / 0.873 | 0.842 / 0.868 | 0.594 / 0.661 | 0.641 / 0.642 | 0.647 / 0.662 |
| atlas [wem] | 0.939 / 0.799 | 0.940 / 0.943 | 0.950 / 0.888 | 0.766 / 0.810 | 0.887 / 0.873 | 0.844 / 0.868 | 0.594 / 0.661 | 0.641 / 0.642 | 0.647 / 0.662 |
| l2wm | 0.849 / 0.795 | 0.941 / 0.943 | 0.897 / 0.884 | 0.765 / 0.490 | 0.873 / 0.873 | 0.765 / 0.867 | 0.593 / 0.577 | 0.642 / 0.642 | 0.648 / 0.636 |
| ananke | 0.934 / 0.872 | 0.932 / 0.939 | 0.939 / 0.918 | 0.607 / 0.591 | 0.624 / 0.569 | 0.608 / 0.594 | 0.602 / 0.556 | 0.640 / 0.644 | 0.636 / 0.618 |

#### Small benchmarks: the readings of the 45 tests of the addendum (`block[pred]`, ROC-AUC; Holm over the 45)

| version |  | against | synthetic | SKAB | NAB | in all |
|---|---|---|---|---|---|---|
| `pireg` | A | the default version `lejepa`, trained | not separated | ahead | not separated | 2 not separated, 1 ahead |
| `atlas` | A | the default version `lejepa`, trained | not separated | not separated | not separated | 3 not separated |
| `atlas [wem]` | A | the default version `lejepa`, trained | not separated | not separated | not separated | 3 not separated |
| `l2wm` | A | the default version `lejepa`, trained | behind | behind | not separated | 2 behind, 1 not separated |
| `ananke` | A | the default version `lejepa`, trained | not separated | behind | not separated | 2 not separated, 1 behind |
| `pireg` | B | its zero-epoch control (that of `lejepa`) | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `atlas` | B | its zero-epoch control (that of `lewm`) | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `atlas [wem]` | B | its zero-epoch control (that of `lewm`) | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `l2wm` | B | its zero-epoch control | not separated | training helps | not separated | 2 not separated, 1 training helps |
| `ananke` | B | its zero-epoch control | training helps | not separated | not separated | 2 not separated, 1 training helps |
| `atlas` | C | `lewm`, trained | ahead | ahead | not separated | 2 ahead, 1 not separated |
| `atlas [wem]` | C | `lewm`, trained | ahead | ahead | not separated | 2 ahead, 1 not separated |
| `l2wm` | C | `lewm`, trained | behind | not separated | not separated | 2 not separated, 1 behind |
| `ananke` | C | `lewm`, trained | not separated | not separated | not separated | 3 not separated |
| `atlas` | D | `atlas [wem]`, trained | ahead | not separated | not separated | 2 not separated, 1 ahead |

#### Small benchmarks: the 45 tests in full

| test |  | A | B | where | series | ROC-AUC A / B | A − B [95 % CI] | A / B better | p | p (Holm, 45) | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `pireg` | the default version `lejepa`, trained | synthetic | 15 | 0.873 / 0.941 | -0.069 [-0.104, -0.035] | 4 / 11 | 0.005 | 0.161 | not separated |
| 2 | A | `pireg` | the default version `lejepa`, trained | SKAB | 16 | 0.846 / 0.825 | +0.021 [+0.011, +0.033] | 14 / 2 | <0.001 | 0.009 | ahead |
| 3 | A | `pireg` | the default version `lejepa`, trained | NAB | 7 | 0.710 / 0.628 | +0.081 [+0.031, +0.140] | 6 / 1 | 0.047 | 1.000 | not separated |
| 4 | A | `atlas` | the default version `lejepa`, trained | synthetic | 15 | 0.939 / 0.941 | -0.002 [-0.015, +0.009] | 8 / 7 | 0.978 | 1.000 | not separated |
| 5 | A | `atlas` | the default version `lejepa`, trained | SKAB | 16 | 0.767 / 0.825 | -0.058 [-0.092, -0.024] | 5 / 11 | 0.016 | 0.419 | not separated |
| 6 | A | `atlas` | the default version `lejepa`, trained | NAB | 7 | 0.594 / 0.628 | -0.034 [-0.107, +0.041] | 3 / 4 | 0.469 | 1.000 | not separated |
| 7 | A | `atlas [wem]` | the default version `lejepa`, trained | synthetic | 15 | 0.939 / 0.941 | -0.003 [-0.015, +0.009] | 8 / 7 | 0.978 | 1.000 | not separated |
| 8 | A | `atlas [wem]` | the default version `lejepa`, trained | SKAB | 16 | 0.766 / 0.825 | -0.059 [-0.093, -0.024] | 5 / 11 | 0.016 | 0.419 | not separated |
| 9 | A | `atlas [wem]` | the default version `lejepa`, trained | NAB | 7 | 0.594 / 0.628 | -0.035 [-0.107, +0.041] | 3 / 4 | 0.469 | 1.000 | not separated |
| 10 | A | `l2wm` | the default version `lejepa`, trained | synthetic | 15 | 0.849 / 0.941 | -0.092 [-0.136, -0.053] | 0 / 15 | <0.001 | 0.003 | behind |
| 11 | A | `l2wm` | the default version `lejepa`, trained | SKAB | 16 | 0.765 / 0.825 | -0.059 [-0.083, -0.040] | 1 / 15 | <0.001 | 0.003 | behind |
| 12 | A | `l2wm` | the default version `lejepa`, trained | NAB | 7 | 0.593 / 0.628 | -0.035 [-0.100, +0.039] | 2 / 5 | 0.469 | 1.000 | not separated |
| 13 | A | `ananke` | the default version `lejepa`, trained | synthetic | 15 | 0.934 / 0.941 | -0.008 [-0.020, +0.004] | 5 / 10 | 0.188 | 1.000 | not separated |
| 14 | A | `ananke` | the default version `lejepa`, trained | SKAB | 16 | 0.607 / 0.825 | -0.218 [-0.274, -0.163] | 1 / 15 | <0.001 | 0.003 | behind |
| 15 | A | `ananke` | the default version `lejepa`, trained | NAB | 7 | 0.602 / 0.628 | -0.027 [-0.094, +0.043] | 2 / 5 | 0.688 | 1.000 | not separated |
| 16 | B | `pireg` | its zero-epoch control (that of `lejepa`) | synthetic | 15 | 0.873 / 0.798 | +0.075 [+0.042, +0.111] | 15 / 0 | <0.001 | 0.003 | training helps |
| 17 | B | `pireg` | its zero-epoch control (that of `lejepa`) | SKAB | 16 | 0.846 / 0.831 | +0.015 [+0.006, +0.025] | 12 / 4 | 0.008 | 0.221 | not separated |
| 18 | B | `pireg` | its zero-epoch control (that of `lejepa`) | NAB | 7 | 0.710 / 0.671 | +0.039 [-0.013, +0.091] | 5 / 2 | 0.297 | 1.000 | not separated |
| 19 | B | `atlas` | its zero-epoch control (that of `lewm`) | synthetic | 15 | 0.939 / 0.799 | +0.140 [+0.088, +0.195] | 15 / 0 | <0.001 | 0.003 | training helps |
| 20 | B | `atlas` | its zero-epoch control (that of `lewm`) | SKAB | 16 | 0.767 / 0.810 | -0.043 [-0.098, +0.015] | 6 / 10 | 0.175 | 1.000 | not separated |
| 21 | B | `atlas` | its zero-epoch control (that of `lewm`) | NAB | 7 | 0.594 / 0.661 | -0.067 [-0.172, +0.041] | 3 / 4 | 0.375 | 1.000 | not separated |
| 22 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | synthetic | 15 | 0.939 / 0.799 | +0.140 [+0.088, +0.195] | 15 / 0 | <0.001 | 0.003 | training helps |
| 23 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | SKAB | 16 | 0.766 / 0.810 | -0.044 [-0.100, +0.014] | 6 / 10 | 0.175 | 1.000 | not separated |
| 24 | B | `atlas [wem]` | its zero-epoch control (that of `lewm`) | NAB | 7 | 0.594 / 0.661 | -0.067 [-0.172, +0.041] | 3 / 4 | 0.375 | 1.000 | not separated |
| 25 | B | `l2wm` | its zero-epoch control | synthetic | 15 | 0.849 / 0.795 | +0.054 [+0.020, +0.094] | 12 / 3 | 0.008 | 0.234 | not separated |
| 26 | B | `l2wm` | its zero-epoch control | SKAB | 16 | 0.765 / 0.490 | +0.275 [+0.228, +0.324] | 16 / 0 | <0.001 | 0.001 | training helps |
| 27 | B | `l2wm` | its zero-epoch control | NAB | 7 | 0.593 / 0.577 | +0.016 [-0.054, +0.096] | 3 / 4 | 1.000 | 1.000 | not separated |
| 28 | B | `ananke` | its zero-epoch control | synthetic | 15 | 0.934 / 0.872 | +0.061 [+0.043, +0.081] | 14 / 1 | <0.001 | 0.004 | training helps |
| 29 | B | `ananke` | its zero-epoch control | SKAB | 16 | 0.607 / 0.591 | +0.016 [-0.050, +0.081] | 7 / 9 | 0.744 | 1.000 | not separated |
| 30 | B | `ananke` | its zero-epoch control | NAB | 7 | 0.602 / 0.556 | +0.045 [-0.026, +0.112] | 4 / 3 | 0.375 | 1.000 | not separated |
| 31 | C | `atlas` | `lewm`, trained | synthetic | 15 | 0.939 / 0.933 | +0.006 [+0.004, +0.008] | 14 / 1 | <0.001 | 0.004 | ahead |
| 32 | C | `atlas` | `lewm`, trained | SKAB | 16 | 0.767 / 0.726 | +0.041 [+0.027, +0.056] | 16 / 0 | <0.001 | 0.001 | ahead |
| 33 | C | `atlas` | `lewm`, trained | NAB | 7 | 0.594 / 0.622 | -0.028 [-0.078, -0.001] | 2 / 5 | 0.156 | 1.000 | not separated |
| 34 | C | `atlas [wem]` | `lewm`, trained | synthetic | 15 | 0.939 / 0.933 | +0.005 [+0.003, +0.007] | 14 / 1 | <0.001 | 0.006 | ahead |
| 35 | C | `atlas [wem]` | `lewm`, trained | SKAB | 16 | 0.766 / 0.726 | +0.040 [+0.026, +0.055] | 16 / 0 | <0.001 | 0.001 | ahead |
| 36 | C | `atlas [wem]` | `lewm`, trained | NAB | 7 | 0.594 / 0.622 | -0.029 [-0.079, -0.001] | 2 / 5 | 0.156 | 1.000 | not separated |
| 37 | C | `l2wm` | `lewm`, trained | synthetic | 15 | 0.849 / 0.933 | -0.084 [-0.132, -0.041] | 0 / 15 | <0.001 | 0.003 | behind |
| 38 | C | `l2wm` | `lewm`, trained | SKAB | 16 | 0.765 / 0.726 | +0.039 [-0.014, +0.092] | 10 / 6 | 0.231 | 1.000 | not separated |
| 39 | C | `l2wm` | `lewm`, trained | NAB | 7 | 0.593 / 0.622 | -0.029 [-0.094, +0.038] | 2 / 5 | 0.375 | 1.000 | not separated |
| 40 | C | `ananke` | `lewm`, trained | synthetic | 15 | 0.934 / 0.933 | +0.000 [-0.008, +0.010] | 7 / 8 | 0.978 | 1.000 | not separated |
| 41 | C | `ananke` | `lewm`, trained | SKAB | 16 | 0.607 / 0.726 | -0.119 [-0.211, -0.030] | 5 / 11 | 0.029 | 0.725 | not separated |
| 42 | C | `ananke` | `lewm`, trained | NAB | 7 | 0.602 / 0.622 | -0.021 [-0.076, +0.026] | 3 / 4 | 0.688 | 1.000 | not separated |
| 43 | D | `atlas` | `atlas [wem]`, trained | synthetic | 15 | 0.939 / 0.939 | +0.000 [+0.000, +0.000] | 15 / 0 | <0.001 | 0.003 | ahead |
| 44 | D | `atlas` | `atlas [wem]`, trained | SKAB | 16 | 0.767 / 0.766 | +0.001 [+0.000, +0.002] | 11 / 5 | 0.058 | 1.000 | not separated |
| 45 | D | `atlas` | `atlas [wem]`, trained | NAB | 7 | 0.594 / 0.594 | +0.000 [-0.000, +0.001] | 4 / 3 | 0.688 | 1.000 | not separated |

<!-- ENDDEC:END -->

## 8. Limitations and next steps

* **Training has no demonstrated benefit on tabular data.** On all 47 ADBench datasets the zero-epoch controls score at least as high as the trained detectors (Section 7.6). For time series, training helps the default score on synthetic series only. One training budget was tested; a claim that JEPA training helps outlier detection under another budget needs the same control.
* **The JEPA versions of `TSJEPAOD` share the detector's masking, sizes and budget.** They are re-implementations of each paper's network, target mechanism and loss, not of its full training setup (Section 4.8), so Sections 7.7 and 7.8 compare recipes inside this detector and say nothing about the papers' own results. The repair of `tjepa` by `encoder_norm=False` was checked on SKAB only. For the twelve versions of Section 4.9 some constants and steps are not fixed by the papers and were set here (the pooling of CF-JEPA's predictions, the weights of `sjepa` and `lambdajepa`, the two mask draws of `cjepa`); `lewm` runs LeWorldModel's objective without the action input its paper always uses, and `lenepa` has 10 to 12 patches per window where its paper has 200. Each version was run at one setting, and the best of twelve (`kerjepa`) has not been confirmed on other series.
* **The T-JEPA comparison is a re-implementation at a small budget.** `TJEPAOD` uses the released code's default architecture and `JEPAOD`'s training budget, not the authors' code or their per-dataset tuned configurations, and T-JEPA itself has no outlier score. τ-JEPA was not read and is not implemented.
* **The time-series benchmarks are modest** (7 NAB series, SKAB valve1, synthetic series). The tabular side now covers the 47 ADBench classical datasets (Section 7.6). TSB-AD with VUS-PR has since been run (Sections 7.9 and 7.10), with one seed for fifteen of the sixteen versions, without tuning, and against published numbers that were not re-run, except PCA and Sub-PCA in Section 7.10; PyOD's own time-series detectors were not run on it, and TSB-AD's best multivariate detectors (CNN, OmniAnomaly) were not re-run on the series outside its evaluation list. The ablations of Section 7.3, including the SIGReg-against-EMA comparison, were run on small subsets only.
* **Transductive contamination.** Like every unsupervised deep detector, training outliers are Gaussianised along with inliers by SIGReg. The `embed` score is more sensitive to this than `pred`.
* **Hyper-parameters** were fixed at LeJEPA / I-JEPA defaults; LeJEPA's observation that the training loss tracks downstream quality could give label-free model selection for OD and deserves a test.
* **Categorical features** are treated as numeric; a per-token embedding table would be the natural extension.
* **Pre-training / transfer**: MTS-JEPA shows cross-domain pre-training transfers; a pre-trained TS-JEPA encoder with a frozen Gaussian head would make `TSJEPAOD` fit in milliseconds.
* **Selection on the evaluation series.** Section 7.9 reports 96 cells per list (sixteen versions, three scores, trained and untrained) on TSB-AD's evaluation series, and its tuning series were not used. The tests fixed in advance concern the `pred` score only; the best cell (`cfjepa`, `embed`) and the remarks on the default version and score are selections after the fact. Section 7.10 is the run on other series: the version comparison holds there, the best cell does not hold as a general choice, and the comparison of score types was again not among the tests fixed in advance. The multivariate part of that confirmation has 20 series.
* **The ten versions of Section 7.11 are further from their papers than the earlier ones.** Several papers fix fewer constants, and the image, speech and EEG recipes needed counterparts for a series (Section 4.10); `variational` is mostly ours. They exist in the prototype only. One seed on TSB-AD, three for `straight`; all five lists had been used for the sixteen earlier versions, so none is a held-out list in the sense of Section 7.10, although nothing about the ten was chosen on them. The reading of `straight` on GHL rests on one series.
* **`intact-4od-jepa` (Section 7.23) is not INTACT.** INTACT is trained on recorded actions. The version trains its operator on the change of the series instead, a choice that was made once and not varied, and it differs from `lewm` in the weight of SIGReg as well as in the operator, which were not varied apart. The lead of its score `action` on univariate series is not robust to sources, and in the planned runs that score was not finite on 11 multivariate series.
* **`adajepa` (Section 7.24) is not AdaJEPA, and its effect is two source datasets.** The paper adapts a world model for at most 30 steps of a controller; the version takes the same update after every patch of a series of any length, with the paper's rates and nothing varied. Its gain over `straight` on the univariate series is YAHOO and its loss on the multivariate series is GHL; neither is robust to sources. The fits ran on GPUs and the updates on a CPU, and the class on a GPU gives slightly different scores. Why the adaptation turns the order of the scores around on SKAB was not looked into.
* **`scjepa` (Section 7.13) is the paper's objective inside this detector, not the paper's method.** Its two consecutive windows became the two halves of one window, its sizes and budget are much smaller, and its scores are ours. One seed.
* **The comparison with PyOD's own detectors (Section 7.14) is class defaults against class defaults, with one seed.** Nothing was tuned on either side, and three detectors of the wrapper (`OCSVM`, `MCD`, `CBLOF`) were left out for their cost. `MatrixProfile` did not finish 50 series in four hours and returns non-finite scores on many multivariate series. Why PyOD's classes are so far above TSB-AD's published numbers for the same algorithms was not separated into its possible causes (the training prefix, the windows of 50 timestamps, the standardised input). The JEPA scores are those of the earlier GPU runs; the PyOD detectors ran on CPU threads, `AnomalyTransformer` on a GPU.
* **Section 7.16 tested choices that Section 7.15 had made on the same series.** For 326 of the 1070 series the tested scores had been seen before the plan; the comparisons on the 744 other series are reported next to every test and agree on the univariate series, while the 91 multivariate series among them (none an ECG recording) do not show the multivariate gain on their own. One seed, the default version only, and the new scores were not run on the small benchmarks of Section 7.2. The default `score` was not changed.
* **Section 7.17 reads the small benchmarks by point-wise ROC-AUC and TSB-AD by VUS-PR**, as every earlier section did, so the two verdicts on the window scores are not in one measure. It has one JEPA version, seven NAB series that decide nothing, three NAB series on which `window` scores below chance for a reason that was not looked for, and its comparison with a Gaussian on raw patches is outside its plan.
* **The seven versions of Section 7.18 are the papers' objectives inside this detector.** Constants that a paper leaves open were set once before the runs (Section 4.12); `madjepa` uses score weights that its paper sets per dataset with labels and a generator of pseudo-anomalies of our own, the paper of `hitsjepa` leaves more open than any other, and `lindjepa` and `svreg` run without the action input of their papers, as `lewm` does. One seed on TSB-AD; all five lists had been used by earlier sections. Why `sadl` falls below chance on SKAB after training was not looked for, and the reading that `lindjepa` and `svreg` gain on YAHOO because their predictors start from "no change" was not tested.
* **Section 7.20 varies the seed and nothing else.** All 37 versions now have three seeds on TSB-AD (the scores of whole windows, PyOD's detectors and the controls without a network still have one). The series, the constants and the training budget are those of the earlier sections, so the section says nothing new about selection on lists that had been used, about source datasets that carry a mean, or about another budget. Its planned tests use the mean of two seeds and are compared with tests on one seed; three seeds are too few for an interval of the seed's effect, and on the univariate set that effect is mostly on the 259 YAHOO series, which was found after the fact.
* **Section 7.15 is exploratory.** Its comparisons were chosen after results were seen, the part inside the detector is a stratified sample of 326 series with one seed, its estimates for the whole sets rest on 60 series per kind, and every series of TSB-AD has now been looked at. Whether a score of whole windows or a longer patch should become a default needs a run with the comparisons fixed first.
* **The five F measures of Section 7.12 use the labels for the threshold**, as TSB-AD reports them, so they bound what a detector could reach. TSB-AD publishes per-series numbers for VUS-PR only; `jepa_od.metrics` was compared with TSB-AD's code on series of up to 40,000 timestamps.
* **Not evaluated**: MPS throughput, very long windows (>1 000 steps), streaming updates. GPU throughput was measured on one H100 (Section 7.9): at the class defaults the GPU is slower than 8 CPU threads.

---

## 9. References

* LeCun, Y. (2022). *A Path Towards Autonomous Machine Intelligence.* OpenReview.
* Assran, M. et al. (2023). *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA).* CVPR.
* Bardes, A. et al. (2024/2025). *V-JEPA / V-JEPA 2.* Meta AI. V-JEPA: arXiv:2404.08471. https://arxiv.org/abs/2404.08471
* *V-JEPA 2.1* (2026). Meta FAIR. arXiv:2603.14482. https://arxiv.org/abs/2603.14482
* Mo, S., Tong, S. (2024). *Connecting Joint-Embedding Predictive Architecture with Contrastive Self-supervised Learning (C-JEPA).* arXiv:2410.19560. https://arxiv.org/abs/2410.19560
* Li, X. et al. (2025). *Rethinking JEPA: Compute-Efficient Video SSL with Frozen Teachers (SALT).* arXiv:2509.24317. https://arxiv.org/abs/2509.24317
* Terver, B. et al. (2026). *A Lightweight Library for Energy-Based Joint-Embedding Predictive Architectures (EB-JEPA).* arXiv:2602.03604. https://arxiv.org/abs/2602.03604
* Zimmermann, E. et al. (2025). *KerJEPA: Kernel Discrepancies for Euclidean Self-Supervised Learning.* arXiv:2512.19605. https://arxiv.org/abs/2512.19605
* Kuang, Y. et al. (2026). *Rectified LpJEPA: Joint-Embedding Predictive Architectures with Sparse and Maximum-Entropy Representations.* ICML 2026. arXiv:2602.01456. https://arxiv.org/abs/2602.01456
* Demirel, B. et al. (2026). *lambda-JEPA: Spectral Anti-Collapse Regularization for Self-Supervised Learning.* arXiv:2609.35288. https://arxiv.org/abs/2609.35288
* Chemeris, A., Jin, M., Balestriero, R. (2026). *LeNEPA: No-Augmentation Next-Latent Prediction for Time-Series Representation Learning.* MiLeTS workshop at KDD 2026. arXiv:2607.00958. https://arxiv.org/abs/2607.00958
* Maes, L. et al. (2026). *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels.* arXiv:2603.19312. https://arxiv.org/abs/2603.19312
* Giakoumoglou, N., Giakoumoglou, P., Stathaki, T. (2026). *A Stochastic Latent Variable Generalization of Joint-Embedding Predictive Architectures.* arXiv:2611.09302. https://arxiv.org/abs/2611.09302
* Balestriero, R., LeCun, Y. (2025). *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics.* arXiv:2511.08544. https://arxiv.org/abs/2511.08544
* Ennadir, S., Golkar, S., Sarra, L. (2025). *Joint Embeddings Go Temporal (TS-JEPA).* arXiv:2509.25449. https://arxiv.org/abs/2509.25449
* Thimonier, H., De Melo Costa, J. L., Popineau, F., Rimmel, A., Doan, B.-L. (2025). *T-JEPA: Augmentation-Free Self-Supervised Learning for Tabular Data.* ICLR 2025. arXiv:2410.05016. https://arxiv.org/abs/2410.05016. Code: https://github.com/jose-melo/t-jepa
* *τ-JEPA* (working paper, indexed title "self-supervised learning for fraud detection in tabular data"; authors not visible to us). https://callforpapers.institutlouisbachelier.org/Papers/45d23018-3e36-4042-9c53-c905c84b8f5f.pdf (login required; not read in full)
* He, Y., Wen, Y., Wang, X., Ma, T. (2026). *MTS-JEPA: Multi-Resolution Joint-Embedding Predictive Architecture for Time-Series Anomaly Prediction*; second version: *SC-JEPA: Stabilizing Latent Predictive Learning for Time-Series Anomaly Prediction.* arXiv:2602.04643. https://arxiv.org/abs/2602.04643
* Stoian, S. et al. (2026). *MADJEPA: Enhanced Multi-Stage Joint-Embedding Predictive Architecture for Medical Anomaly Detection.* arXiv:2611.25194. https://arxiv.org/abs/2611.25194
* *T-SAR-JEPA: Self-Supervised Temporal Anomaly Detection in SAR Amplitude Stacks via Latent Prediction* (2026). arXiv:2606.05700. https://arxiv.org/abs/2606.05700
* *Online Monitoring Framework for Automotive Time Series Data using JEPA Embeddings* (2026). arXiv:2602.09985. https://arxiv.org/abs/2602.09985
* Lee, J., Sim, S. (2026). *CF-JEPA: Mask-free forward prediction with asymmetric encoder utilization for time-series representation learning.* arXiv:2606.07031. https://arxiv.org/abs/2606.07031
* Segal, R., Svechinsky, Y., Fekete, T. (2026). *STST-JEPA: Shallow-Target Spatio-Temporal Joint Embedding Prediction Architecture For EEG Self-Supervised Learning.* arXiv:2607.06629. https://arxiv.org/abs/2607.06629
* Petersen, J., Lombardi, G.-A., Maggioni, R., Mazzoleni, C. et al. (2026). *HEPA: A Self-Supervised Horizon-Conditioned Event Predictive Architecture for Time Series.* arXiv:2605.11130. https://arxiv.org/abs/2605.11130
* Zhao, K., Nie, D., Lin, Y., Luo, Z. et al. (2026). *Sub-JEPA: Subspace Gaussian Regularization for Stable End-to-End World Models.* arXiv:2605.09241. https://arxiv.org/abs/2605.09241
* Wang, Y., Bounou, O., Zhou, G., Balestriero, R. et al. (2026). *Temporal Straightening for Latent Planning.* arXiv:2603.12231. https://arxiv.org/abs/2603.12231
* Karmann, M., Li, S., Internò, C., Andreis, B. et al. (2026). *MotionJEPA: Preventing Temporal Feature Collapse by Capturing Visual Changes in Latent Space.* arXiv:2609.23881. https://arxiv.org/abs/2609.23881
* Qiu, Y., Zhu, R., Chen, Y.-C. (2025). *Improving Joint Embedding Predictive Architecture with Diffusion Noise (N-JEPA).* arXiv:2507.15216. https://arxiv.org/abs/2507.15216
* Ioannides, G., Kieback, A., Goldfeder, J., Pang, L. et al. (2026). *Soft Clustering Anchors for Self-Supervised Speech Representation Learning in Joint Embedding Prediction Architectures (GMM-anchored JEPA).* arXiv:2602.09040. https://arxiv.org/abs/2602.09040
* Huang, Y. (2026). *VJEPA: Variational Joint Embedding Predictive Architectures as Probabilistic World Models.* arXiv:2601.14354. https://arxiv.org/abs/2601.14354
* Yamada, M., Tsai, Y.-H. H. (2026). *PhiJEPA: Denoising Latent Predictions for Visual Representation Learning.* arXiv:2611.27516. https://arxiv.org/abs/2611.27516
* Mohd Noor, M. H., Baraka, A. M. A. (2026). *Joint-Embedding Predictive Architecture for Sensor-based Activity Recognition (HAR-JEPA).* arXiv:2607.16350. https://arxiv.org/abs/2607.16350
* Balestriero, R., Ballas, N., Rabbat, M., LeCun, Y. (2025). *Gaussian Embeddings: How JEPAs Secretly Learn Your Data Density.* arXiv:2510.05949. https://arxiv.org/abs/2510.05949
* *Joint Embedding Predictive Architecture for autonomous vehicle safety and security: A comprehensive survey* (2026). Computers in Industry. https://www.sciencedirect.com/science/article/abs/pii/S1474034626002909
* Zhao, Y. et al. (2019). *PyOD: A Python Toolbox for Scalable Outlier Detection.* JMLR. Chen, S. et al. (2024). *PyOD 2.* arXiv:2412.12154.
* Liu, Q., Paparrizos, J. (2024). *The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark (TSB-AD).* NeurIPS D&B.
* Paparrizos, J. et al. (2022). *Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection.* PVLDB. Boniol, P. et al. (2025). *VUS: Effective and Efficient Accuracy Measures for Time-Series Anomaly Detection.* arXiv:2502.13318.
* Tatbul, N. et al. (2018). *Precision and Recall for Time Series.* NeurIPS (range-based F1). Huet, A., Navarro, J. M., Rossi, D. (2022). *Local Evaluation of Time Series Anomaly Detection Algorithms.* KDD (affiliation F1).
* Xu, H. et al. *DeepOD: Deep Learning-based Outlier and Anomaly Detection.* https://github.com/xuhongzuo/DeepOD
* Shenkar, T., Wolf, L. (2022). *Anomaly Detection for Tabular Data with Internal Contrastive Learning (ICL).* ICLR.
* Han, S. et al. (2022). *ADBench: Anomaly Detection Benchmark.* NeurIPS D&B. Datasets: https://github.com/Minqi824/ADBench
* NAB: https://github.com/numenta/NAB ; SKAB: https://github.com/waico/SKAB
