# Methodology and academic interpretation

## Problem and data

Given a product category and an RGB image, assign a continuous anomaly score and flag images whose
score exceeds a normal-data threshold. This is unsupervised/one-class **image-level anomaly detection**.
We do not learn scratch/crack classes, and a flagged image does not establish the physical defect cause.
All 15 categories of the original MVTec AD must be included. Ground truth masks are preserved but unused
by the core image-level detector. Training contains only normal images; official test normals and defects
remain untouched until final reporting.

## Preprocessing and representations

Pillow decodes images, applies EXIF orientation and converts to RGB. The full image is resized bilinearly:
128×128 for HOG, 224×224 for ResNet18. This direct resize may distort aspect ratio but is identical across
training/test/inference, and preserves the full field of view. No augmentation is applied to test images.

HOG uses OpenCV grayscale and first-order Sobel gradients. Magnitude votes into nine unsigned orientation
bins over [0,180°), interpolating adjacent orientation bins. Cells are 16×16 pixels; overlapping blocks
contain 2×2 cells. L2 normalization, clipping at 0.2, then L2 renormalization gives L2-Hys descriptors:
7×7×2×2×9 = **1,764 features**. This documented implementation uses NumPy/OpenCV and is not claimed
to be bit-identical to scikit-image or OpenCV HOGDescriptor defaults. It captures edges and texture,
but grayscale HOG loses color and can miss small/local defects.

ResNet18 uses torchvision `ResNet18_Weights.IMAGENET1K_V1`. RGB floats are divided by 255, then normalized
by mean [0.485,0.456,0.406], std [0.229,0.224,0.225]. We explicitly use direct 224×224 resize, rather than
the weight enum's center-crop recipe, to preserve the product field of view. The classification head is
replaced with Identity, yielding **512 pooled features**. We freeze all weights, set eval mode and use
inference_mode. BatchNorm statistics never adapt to test images. Batches default to 16; CUDA is automatic
when available. Inference loads local weights only, with no downloads.

Feature caches are keyed by ordered relative image paths, image SHA256 hashes, extractor version,
feature family, relevant NumPy/Pillow/OpenCV or torch/torchvision versions, and ResNet backbone file hash.
They store the complete category features, paths and actual extraction timing. The weights
are fixed to the specified ImageNet checkpoint; artifact checksums are saved with the registry. Delete
caches and retrain after any deliberate feature/weight change, and increment FEATURE_VERSION when modifying
the representation. Caching features of test images is allowed: feature extraction has no fitting step and
the pretrained network remains frozen. Test features are never used to fit scalers or estimators.

## Split and validation strategy (declared before test results)

Within each category, seeded permutation (NumPy default_rng, seed 42) assigns `ceil(0.2*N)` normal images
to calibration, another `ceil(0.2*N)` to independent audit, and the rest to fit. Every official training
image contributes to one role; no training normal is silently discarded. Split membership is saved.
The small toothbrush category gives only 36 fit, 12 calibration and 12 audit normals. That limits
statistical precision and reference diversity, and must be acknowledged.

StandardScaler sees **fit normals only** for each category/feature/model. The model fits those transformed
fit normals. Calibration normals determine its threshold. The audit partition reports out-of-calibration
normal false positives. Do not refit on all training normals after calibration: that changes score
distributions and invalidates the threshold. No test label is used in this process.

For calibration scores s with size n, alpha=0.10, sort them and choose order statistic
`k = ceil((n+1)*(1-alpha))`; threshold = sorted_scores[k-1]. Flag **score > threshold**. If k>n, the code
rejects an insufficient calibration set. Under exchangeable normal images and an independent fitted model,
this split-conformal rule controls marginal normal false-positive probability at approximately alpha
(discrete conservatism/ties may reduce it). It provides no guarantee for shifted production images or
defect sensitivity. The observed audit FPR need not be exactly 10%, especially for small n.

**Final deployment candidate is predeclared as ResNet18+kNN**, for its fixed pretrained representation,
simple normal-reference interpretation and modest CPU model size. Validation is normal-only: report
the independent audit FPR for each experiment/category and review operating suitability, but do not
infer which model detects defects best. We deliberately do not claim that normal-only data can validate
AUROC/defect recall. Hyperparameters are fixed, with no search. All four approaches are evaluated fairly
on the same unchanged official test set after models/thresholds are frozen. The highest test score is
descriptive, not a new selected model. A future tuned selection needs a separately collected labeled
validation set, followed by a genuinely untouched external test set.

## Algorithms

| Experiment | Algorithm and fixed parameters | Anomaly score |
|---|---|---|
| hog_iforest | HOG; StandardScaler; IsolationForest, 200 trees, max_samples=auto, contamination=auto, seed 42 | negative score_samples |
| hog_ocsvm | HOG; StandardScaler; OneClassSVM, RBF, gamma=scale, nu=0.05 | negative score_samples |
| resnet_iforest | frozen ResNet18; StandardScaler; same IsolationForest | negative score_samples |
| resnet_knn | frozen ResNet18; StandardScaler; five Euclidean nearest fit-normal neighbors | mean neighbor distance |

Isolation Forest isolates sparse/unusual observations with random partitions. One-Class SVM learns a
boundary around normal feature vectors. kNN compares a new point with normal references. All scores
increase with abnormality. kNN uses training-standardized vectors without L2 normalization, retaining
feature-magnitude differences. IF contamination and SVM nu do **not** set the final operating threshold;
the external normal calibration does. Model anomaly scores are not directly comparable across categories
or algorithms, and they are not confidence percentages.

## Evaluation and timing

Positive label is defect=1. Image AUROC compares score ranking across normal/defective pairs and avoids
dependence on one threshold; it can obscure false positives at a useful operating point. Average precision
summarizes the precision-recall curve and shows the positive-class retrieval tradeoff; its baseline depends
on defect prevalence. MVTec test defects are more prevalent than normal images, unlike many factories.
Neither metric transfers unchanged to a different production distribution.

Accuracy, precision, recall and F1 use only the already-frozen threshold. Zero predicted positives produce
precision/F1=0 using zero_division=0, not a crash. Each category has a 2×2 confusion matrix in normal/defect
order. Report all per-category metrics and equal-weight category macro means, rather than pooling raw
scores across category-specific models whose scales differ. No unqualified overall accuracy claim.

Time measurements use perf_counter: full category feature extraction (cached original timing), estimator
fit, threshold calibration, fresh test-only feature extraction, and estimator test scoring. Test inference
ms/image includes actual fresh batched feature extraction + scoring / number of test images. The same
feature time is shared by experiments using that feature family; do not sum it as independent work.
It excludes model load/cold startup, UI overhead and upload. The app separately reports its measured
image-processing time including feature extraction, plus total inspection time including any cold model
load. CPU/GPU hardware and batch size affect comparisons.

Results are written only after all 60 evaluations succeed. Registry checksums tie reports to a completed
training run. Charts are generated from those actual CSV/JSON values. Never use synthetic unit-test
metrics in the benchmark report.

## Limitations and optional extension

ImageNet is not an industrial defect dataset. Global pooled features can miss tiny spatial anomalies;
HOG is sensitive to alignment/lighting. Per-category models require correct manual category selection.
There is no open-set category rejection, calibrated defect probability, production safety guarantee or
defect-type classifier. A balanced training/calibration tradeoff reduces fit data for small categories.

The separately implemented `patch_nn` extension extracts frozen layer2/layer3 spatial CNN features,
projects them to 96 dimensions and samples a normal-fit reference bank with at most 4,096 patches.
Patch nearest-neighbor distances form genuine anomaly maps. The mean top 1% patch distance is the image
score, calibrated with independent normal images. The display scale is a fixed category-specific 99.5th
normal-calibration patch percentile, not per-image min/max stretching. This is a random-bank compact
extension, not a reproduction of full PatchCore. Complete image and pixel AUROC/AP evaluation across
all 15 categories is required before the UI enables it; pixel reporting uses 224 x 224 maps/masks.
See `localization_protocol.md` for the frozen design and `localization_results.md` after completion.

This extension was developed after core benchmark errors had already been observed. Its reporting on
the same official test split is exploratory, not a new untouched confirmation. Core thresholds and the
predeclared candidate are retained. Test labels/masks never fit references, calibrate thresholds or
change settings to make demos pass. Future tuned comparisons need independent validation and testing.
