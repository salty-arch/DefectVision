"""Localization intentionally deferred: no fabricated or illustrative heatmaps.

Image-level HOG/global ResNet embeddings cannot produce valid pixel anomaly maps.
An optional patch-feature extension must be trained on fit normals, calibrated
without test masks, and report pixel AUROC/AP before enabling any UI overlay.
"""
AVAILABLE = False
