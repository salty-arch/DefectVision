# Inspection default after the localization request

The user requested real spatial maps after observing core model failures. Before any extension test
results are computed, choose `patch_nn` as the Product Inspection default when its complete evaluated
artifacts are available, because it supplies the requested spatial output. The original four methods
remain selectable, with the original predeclared ResNet18+kNN core candidate and its results unchanged.

This is a feature-driven UI choice, not selection of a test-performance winner. The new study remains
exploratory because the existing benchmark errors had already been observed. No core threshold, spatial
setting or decision is tuned to the reported test examples. The actual decision timestamp and state of
extension evaluation are recorded in results/spatial_ui_choice.json.
