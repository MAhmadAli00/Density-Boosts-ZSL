# Frozen experimental specification: V9 + EMA semantic consistency

Status: executable exploratory candidate, version 1. This is not a declaration of a new state-of-the-art algorithm or a validated semantic dictionary. The user requested five seeds; the previous three-seed suggestion is superseded.

## 1. Evidence and bounded literature decision

Liu et al., **A Robust Generalized Zero-Shot Learning Method with Attribute Prototype and Discriminative Attention Mechanism**, Electronics 13(18), 3751 (2024), DOI [10.3390/electronics13183751](https://www.mdpi.com/2079-9292/13/18/3751), uses a teacher–student consistency mechanism and EMA coefficient 0.995 in a visual attribute setting. Its ResNet/CBAM image architecture is not transplanted into the count-feature table. Here, deterministic teacher semantic predictions regularize a dropout-enabled student on seen inputs. The inference model here is the EMA teacher; the cited paper describes student inference. This is an adaptation, not a reproduction. The EMA coefficient is literature motivated; the cosine consistency loss, coefficient 0.1, five-epoch ramp and copying BatchNorm buffers are explicit engineering choices, not empirically validated optima or claimed settings from that paper.

Alowaidi and Cansever, **Dual-Channel Mamba-Based Semantic–Behavioral Feature Learning with Prototype-Guided Zero-Shot Inference for Zero-Day Malware Detection**, Applied Sciences 16(11), 5326 (2026), DOI [10.3390/app16115326](https://www.mdpi.com/2076-3417/16/11/5326), describes static/dynamic channels and API-sequence modeling. Section 2.7, Equation 31 and Algorithm 3 reject samples as unknown when similarity to known prototypes is low. That decision differs from selecting a named unseen category using its semantic descriptor. Its reported accuracy is therefore not a matched numerical comparator for our 2/2 strict-ZSL task. The current 470 aggregate features do not provide the sequence inputs needed to reproduce those encoders. No Mamba block, unknown-rejection threshold or claimed cross-paper performance gain is added.

These are the two recent studies requested in the conversation. This bounded implementation review is not an exhaustive search of every published study. EMA/consistency is established prior art; novelty cannot be inferred merely from combining it with V9. The experimental question is whether semantic prediction consistency adds benefit beyond ordinary EMA in this constrained malware-category transfer setting.

Implementation setup follows [TensorFlow's official pip installation guidance](https://www.tensorflow.org/install/pip): isolated environment, Linux CUDA extra for GPU, explicit GPU validation. Core versions are pinned to the tested requirements files rather than installed as unconstrained latest versions.

## 2. Dataset, identities and splits

Input SHA-256: `f345df28987fe6e3fb54cc711317dd1057a249b71ceb55f9a16cfadaee23f59d`.

Input shape: 11,598 rows, 470 nonnegative feature columns and `Class`. Counts: Adware 1,253; Banking 2,100; SMS 3,904; Riskware 2,546; Benign 1,795. Benign is excluded from every model, training/validation split and test metric. These are broad dataset categories, not individual malware families. The CSV byte checksum, shape, labels and values must match before training.

| Split | Seen labels | Unseen candidates |
|---|---|---|
| S01 | 1 Adware, 2 Banking | 3 SMS, 4 Riskware |
| S02 | 1 Adware, 3 SMS | 2 Banking, 4 Riskware |
| S03 | 1 Adware, 4 Riskware | 2 Banking, 3 SMS |
| S04 | 2 Banking, 3 SMS | 1 Adware, 4 Riskware |
| S05 | 2 Banking, 4 Riskware | 1 Adware, 3 SMS |
| S06 | 3 SMS, 4 Riskware | 1 Adware, 2 Banking |

Seeds: 42, 43, 44, 45, 46. Per split/seed, remove feature-identical conflicting-label rows from the seen pool and retain one copy of each remaining exact seen feature vector. The legacy curation uses pandas feature hashes to identify conflicts. Unseen data are not used to curate seen data, and unseen rows are retained for the primary evaluation. This is feature-level duplicate handling; without APK identities it does not prove malware-instance independence or remove near duplicates.

Curated seen data are stratified approximately 64% training / 16% validation / 20% seen holdout, with integer rounding as implemented by `train_test_split`. The unused seen holdout is retained to preserve the V9 split recipe; it is not used for GZSL or tuning. First holdout seed is `seed + 7000`; train/validation seed is `seed`.

Fit `StandardScaler(log1p(X))` on original seen training rows only. Retain all 470 features. Fit SMOTE only on transformed seen training data, with up to five neighbors, using the fixed seed. Density pools use original seen training data, before SMOTE.

## 3. Historical semantic descriptors

The ten fixed coordinates are:

`displays_ads`, `revenue_focused`, `user_tracking`, `network_heavy`, `encryption`, `file_modification`, `privilege_escalation`, `stealth_behavior`, `data_exfiltration`, `remote_control`.

| Class ID | Historical vector |
|---|---|
| 1 | [1, 1, 0.9, 0.8, 0, 0.2, 0.2, 0.3, 0.4, 0] |
| 2 | [0, 1, 0.7, 0.9, 0.4, 0.4, 0.7, 0.8, 1, 0.5] |
| 3 | [0, 0.8, 0.5, 0.8, 0.1, 0.2, 0.5, 0.7, 0.7, 0.2] |
| 4 | [0.4, 0.6, 0.6, 0.7, 0.2, 0.5, 0.6, 0.5, 0.5, 0.3] |

Provenance/status: `historical_unvalidated_V7V8`. They are preserved for the requested V9 reproduction. They are not measured sample attributes, verified category frequencies, source-backed continuous probabilities, or attributes automatically recovered from syscall names. This run cannot repair that evidence gap.

Only descriptors for the two seen labels enter training and model selection. Unseen class descriptors enter frozen inference. With two seen prototype rows, their centered matrix has rank at most one; the ten-dimensional semantic mapping is underconstrained. EMA can smooth predictions but does not create missing semantic supervision. No transfer-error estimator or semantic-reliability claim is introduced.

## 4. Shared network and objective

Backbone: Dense 512/ReLU → BatchNorm → Dropout 0.25 → Dense 256/ReLU → BatchNorm → Dropout 0.30 → Dense 128/ReLU → BatchNorm → Dropout 0.20 → Dense 64/ReLU. Two heads: seen softmax (2 classes), and linear semantic vector (10 dimensions). Every Dense kernel has L2 coefficient 0.001, as in executed V9. Biases and BatchNorm parameters do not receive that kernel penalty.

Let student semantic prediction be zθ(x), seen class descriptor a_y, and seen softmax output pθ(y|x). Let ℓcos(a,b)=1−cos(a,b), implemented with TensorFlow L2 normalization and numerical safeguards. The baseline batch loss is:

L_base = mean CE(y,pθ(x)) + 0.5 mean ℓcos(a_y,zθ(x)) + 0.001 Σ_Dense ||W||².

The implementation averages the data losses over the doubled effective batch. Every baseline arm pairs an original batch of at most 32 rows with a second batch: an identical copy for NoDB, or a density-augmented copy for DB. This preserves the original fair factorial batch construction; it does not make synthetic observations independent.

Density augmentation follows the legacy rule: class-specific k=5 nearest-neighbor density, low-density 30th-percentile pool, and replacement of 15% of feature coordinates using same-class pool values. This remains an experimental numerical augmentation. It is not proven to preserve malware behavior or to produce executable malware samples.

## 5. EMA-only and consistency comparison

Maintain a teacher initialized from the student. After each optimizer step:

θ̄_t = 0.995 θ̄_(t−1) + 0.005 θ_t.

This EMA applies to all learned weights, including BatchNorm gamma/beta. Copy student BatchNorm moving mean/variance directly after the step. Teacher evaluation uses inference mode (no dropout); no gradient is applied to the teacher. Targets for a step are computed using the pre-update teacher. The teacher and student receive the same seen input; stochasticity comes from the student's dropout and training-mode BatchNorm, not a claim of independently valid behavioral perturbations.

For the consistency candidate only:

L_cons = mean ℓcos(stopgrad(zθ̄(x)), zθ(x)).

L = L_base + λ_e L_cons, with λ_e = 0.1 min(e/5, 1), e starting at 1.

The coefficient/ramp are frozen engineering choices; no unseen labels select them. The main candidate uses the `SMOTE_NoDB` arm. This keeps the consistency comparison independent of the unvalidated density feature substitutions, while retaining the four old density/SMOTE arms as explicit baselines. It is not chosen by the new run's test scores.

EMA-only and baseline student predictions come from the **same training job** with λ=0. The consistency candidate is a separate job with identical initial student weights, training data, seed, optimizer, batches and selection rule, differing in λ. A unit test confirms λ=0 produces matched weights and histories. Initial weight hashes are also checked at run completion. The baseline now has compiled TensorFlow steps and a passive EMA teacher, so historical bit-for-bit numeric equality is not claimed across library versions or devices. All comparisons are rerun in the same environment.

Adam learning rate 0.001; maximum 50 epochs; reduce LR by half after 5 unimproved validation epochs down to 1e−6; stop after 10 unimproved epochs. An improvement requires more than 1e−6 decrease. Validation objective is **student CE + 0.5 semantic cosine loss + Dense L2**, with no consistency term. Select the student by that seen-validation objective, and take its teacher from the same epoch. The teacher is not selected independently by test accuracy. Seen validation is not a proxy proof of unseen transfer.

## 6. Frozen inference and evaluation inventory

Primary scorer: cosine of predicted semantic vector and each of the two unseen descriptors, then argmax. A tie chooses the first label in the fixed candidate order. No threshold, seen candidate, clustering of unseen data, test-time fitting or transductive update is used.

SCST is a secondary legacy scorer. Normalize seen-validation predictions and corresponding seen descriptors; estimate coordinate-wise residual MSE. Let c_j be the range of the two normalized seen prototype values. Compute w_j ∝ c_j² / (MSE_j + 0.01), set zero-contrast weights to zero, normalize the sum, and use a uniform fallback if needed. Weighted cosine multiplies both vectors by sqrt(w). This is a seen-fit coordinate weighting, **not independently validated semantic reliability**. Unseen descriptors and test values do not enter its fitted weights; an intervention test verifies that separation.

Per split/seed:

| Models | Scorers | Evaluations |
|---|---|---:|
| Legacy Ridge, legacy ESZSL, linear pairwise hinge | Their native score | 3 |
| Four V9 neural students: NoSMOTE/SMOTE × NoDB/DB | Cosine + SCST | 8 |
| EMA teacher from the SMOTE_NoDB baseline training | Cosine + SCST | 2 |
| EMA teacher from SMOTE_NoDB + consistency training | Cosine + SCST | 2 |
| Total | | 15 |

Legacy ESZSL uses the V9 one-hot target convention; the linear ranking baseline is labeled `DEVISE_Linear` in code and is a transparent pairwise-hinge adaptation. They are not claims of full original-paper reproductions. SJE/ALE names are omitted because their legacy objectives collapse to the same pairwise case with two seen labels. Ridge is alpha=1 with intercept; ESZSL gamma=lambda=1; ranking uses its preserved seen-validation stopping rule and fixed legacy settings.

Every prediction is scored on (1) the original unseen test rows, the primary result, and (2) the subset excluding exact feature-hash matches to seen training, a sensitivity result. The latter is an evaluation diagnostic, not retraining or a test-conditioned model choice. If that subset loses a candidate class, the program reports an issue rather than fabricating a two-class recall.

## 7. Reporting and interpretation

Unseen macro recall for a split/seed is the arithmetic mean of recall for its two unseen categories. Also report macro F1, ordinary accuracy, per-class precision/recall/F1, worst-class recall, MCC, prediction collapse and confusion matrices. All CSV metric values are fractions; the readable table uses percentages.

First average each metric equally over all six splits within each seed. Then report mean ± sample standard deviation across the five seed means. Also retain all 30 split/seed values and per-split means. The splits overlap and seeds reuse observations; no independence-based p-value or confidence claim is automatically produced.

The predeclared main contrast is **consistency teacher Cosine − EMA-only teacher Cosine**, with **EMA-only teacher Cosine − baseline student Cosine** as the smoothing control. Density and SCST comparisons are secondary. Do not choose a scorer, seed or subset after inspecting which one wins and present that as a preselected result.

All six pairs have previous project exposure. This run is exploratory even though its fit path is inductive and the current settings are frozen. A complete run supplies a reproducible result, including a negative one; it does not establish novelty or semantic validity. Any manuscript must distinguish an empirical application/ablation contribution from a claim of a novel general-purpose learning mechanism. A 65% target is not an acceptance gate or tuning rule.

## 8. Earlier primary references and implementation distinctions

- [Tarvainen and Valpola, Mean Teacher, NeurIPS 2017](https://papers.neurips.cc/paper/2017/hash/68053af2923e00204c3ca7c6a3150cf7-Abstract.html), Section 2: EMA teacher targets and consistency optimization predate this project. Its semi-supervised image experiments do not establish benefit for supervised seen-only malware-category transfer. Our cosine semantic loss is a specific adaptation of that idea.
- [Romera-Paredes and Torr, ESZSL, ICML 2015](https://proceedings.mlr.press/v37/romera-paredes15.html), Section 3: the paper defines targets in {−1,+1}; V9 retains {0,1} one-hot targets. Preserve that distinction in baseline labels and avoid describing the legacy variant as an exact original-code reproduction.
- [Frome et al., DeViSE, NeurIPS 2013](https://proceedings.neurips.cc/paper_files/paper/2013/hash/7cce53cf90577442771720a370c3c723-Abstract.html), Section 3.3: its deep image/text system uses a hinge-ranking objective. The present fixed-descriptor linear hinge comparator omits that original image/text training pipeline and uses V9's fixed settings.
- [Xian, Schiele and Akata, CVPR 2017](https://arxiv.org/abs/1703.04394), protocol and evaluation criteria: per-class averaged top-1 accuracy avoids privileging larger classes. Their validation-class guidance also highlights a limit here: there are only two seen categories. Our seen-sample early stopping does not substitute for a separate class-disjoint ZSL validation benchmark. Hyperparameters are therefore frozen rather than tuned using unseen test labels.

BibTeX entries are supplied in `references.bib`. The references justify the established components, task distinctions and reporting choices. They do not validate the historical malware attribute numbers or prove that this particular combination is novel.
