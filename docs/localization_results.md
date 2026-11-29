# Spatial extension: actual results and limitations

This fixed-protocol follow-up was developed after observing the original core benchmark errors.
It is exploratory reporting on the same official test split, not a new untouched test or test-selected
replacement for the predeclared core candidate. Models fit only normal fit images; thresholds and map
color scales use normal calibration images. Test masks are used only for the reported pixel metrics.

Actual macro metrics (equal category weight):

- auroc: 0.9234
- average_precision: 0.9674
- accuracy: 0.8105
- precision: 0.9366
- recall: 0.7953
- f1: 0.8308
- pixel_auroc: 0.9662
- pixel_average_precision: 0.4989
- inference_ms_per_image: 191.1205

Pixel metrics use 224 x 224 maps/masks including normal test images. No original-resolution claim.

All 30 fixed packaged demo predictions are in demo_predictions.csv; 30 original-image saved-model/evaluation checks passed. Maps are actual normal-reference distances. Warm colors are not calibrated defect probabilities. Global/core thresholds were not altered to fix demo failures.
