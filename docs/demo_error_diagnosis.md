# Diagnosis of the cable and leather demonstration failures

The unchanged core ResNet18+kNN detector reproduces both reported errors. The full audit is
`results/demo_audit.csv` / `.json`, covering every original/derivative fixed example and all four
core methods. This is diagnostic evidence, not a replacement benchmark or threshold-tuning set.

| Category/input | Variant | Score | Fixed threshold | Prediction | Known reference |
|---|---|---:|---:|---|---|
| Cable good/000 | Original | 26.1321 | 27.2649 | Normal | Normal |
| Cable bent_wire/000 | Original | 24.7271 | 27.2649 | Normal | Defective |
| Cable bent_wire_000 | Packaged derivative | 24.9135 | 27.2649 | Normal | Defective |
| Leather good/000 | Original | 46.9674 | 34.8394 | Potentially defective | Normal |
| Leather good_000 | Packaged derivative | 56.6074 | 34.8394 | Potentially defective | Normal |

The mistakes exist before demonstration resizing. Resizing changes the values, especially for leather,
but is not the underlying cause. In the cable pair, the normal image actually scores higher than the
defective image. No single cutoff can correctly separate that pair with this score direction; lowering
the threshold to catch this bent wire would also flag that normal cable. This is a representation/ranking
limitation, not a mislabeled UI button that can be repaired by moving a cutoff.

On the full original test split, this core detector misses 31/92 cable defects and flags 9/32 normal
leather images. Its macro AUROC is 0.8337 and macro F1 is 0.7566; these are not perfect detection claims.
The fixed 30-derivative demo set contains 10 wrong decisions for this core model. These examples were
selected by original ordering, not prediction success. Engineering and score-consistency tests can pass
while a detector makes real statistical errors.

Changes:

- Preserve all four core detectors, thresholds and published metrics.
- Show known dataset reference labels separately from inference and warn about demo mismatches.
  Arbitrary uploaded filenames never provide labels or alter scores.
- Add a separately trained spatial nearest-normal-patch method, `patch_nn`, with genuine feature-distance
  maps and actual image/pixel evaluation before UI activation. See `localization_protocol.md`.
- Treat the new method's results as exploratory: the existing benchmark errors had already been observed.
  Do not claim a new untouched confirmation or select a replacement based on these same test labels.

The extension can still miss defects or raise false alarms. Its actual results, including all fixed
demo predictions, must be reported rather than promising that every example will become correct.


## Actual spatial follow-up outcomes

The new fixed-protocol method predicts the packaged bent cable as potentially defective (3.0190 > 2.5070), and packaged good leather as normal (1.1413 < 1.1535). It gets 26/30 fixed packaged demos correct; this diagnostic fraction is not a general accuracy estimate. The original-resolution leather good/000 remains a false alarm (1.1589 > 1.1535), showing near-threshold sensitivity and remaining limits. No threshold was adjusted to fix that test example.

Spatial macro image AUROC is 0.9234, F1 0.8308; 224-square pixel AUROC is 0.9662 and AP 0.4989. See all category results and all demo outcomes under results/localization.
