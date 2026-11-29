# Spatial nearest-neighbor extension: frozen protocol

Protocol declared before computing extension test results, 29 November 2026.
This is an exploratory follow-up: original benchmark results and example errors have already been
observed. It is not a new untouched confirmatory test or a test-selected replacement for the
predeclared ResNet18+kNN core candidate. The four core experiments, thresholds and results are retained.
No extension settings or thresholds will be changed to make particular test examples pass.

- Full original MVTec AD, all 15 categories, same official test split and saved normal fit/calibration/audit roles.
- Frozen local ImageNet ResNet18. RGB/ImageNet preprocessing and 224-square full-image resize remain shared.
- Extract layer2 (128 x 28 x 28) and layer3 (256 x 14 x 14); average pool each with 3x3/stride1/padding1.
  Bilinearly align layer3 to 28x28; concatenate 384 channels.
- Apply a fixed seed-42 Gaussian projection to 96 dimensions, scaled by sqrt(96). No test-fitted transform.
  No per-image vector normalization or label-fitted scaler.
- Normal reference bank: at most 4,096 descriptors, sampled approximately equally from every fit-normal
  image using seed 42. This is stratified random sampling, not PatchCore's greedy coreset.
- Patch anomaly score: Euclidean distance to the nearest normal reference, computed in bounded chunks.
- Image score: mean of the largest ceil(0.01 x 784)=8 patch scores. No ground truth enters scoring.
- Image threshold: same normal-only split-conformal calibration rule with alpha=0.10.
- Heatmap: bilinear interpolation from the actual 28-square patch distance map to the image dimensions.
  Color scale is fixed per category using the 99.5th percentile of normal-calibration patch distances;
  no per-image min/max stretching. The scale is visualization, not a confidence or pixel safety guarantee.
- Audit: empirical false positives on independent normal audit images.
- Evaluation: all original test images, six image-level metrics and pixel AUROC/AP per category and macro.
  Pixel evaluation uses maps and nearest-neighbor resized binary ground truth at 224 x 224, including
  normal test images with zero masks. Report this resolution explicitly. Do not claim original-resolution metrics.
- Enable UI only after all 15 model artifacts and actual pixel/image evaluation are complete and match hashes.
- Keep bank, projection, backbone fingerprint, roles and thresholds serialized; no training/download at startup.

Inspired by normal patch-reference methods including Roth et al., *Towards Total Recall in Industrial
Anomaly Detection*, CVPR 2022, https://arxiv.org/abs/2106.08265 . This compact ResNet18/random-bank
implementation is **not** a reproduction of full PatchCore; paper performance is not our performance.
