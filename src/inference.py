"""Trusted local artifacts only. Never download or train during web inference."""
import json
import time
from pathlib import Path
import joblib
import numpy as np
from src.config import CATEGORIES, EXPERIMENTS, ROOT, FEATURE_VERSION
from src.dataset import sha256_file
from src.features import hog_feature, ResNetExtractor


def read_registry(model_dir=ROOT/'models', allow_baseline=False):
    path = Path(model_dir)/'registry.json'
    if not path.exists():
        return None
    registry = json.loads(path.read_text(encoding='utf-8'))
    baseline = allow_baseline and registry.get('status') == 'baseline_complete'
    if (registry.get('status') != 'complete' and not baseline) or registry.get('feature_version') != FEATURE_VERSION:
        raise ValueError('Incomplete or incompatible model registry; rerun training')
    names = ('hog_iforest', 'hog_ocsvm') if baseline else EXPERIMENTS
    expected = {f'{experiment}/{category}' for experiment in names for category in CATEGORIES}
    if set(registry['artifacts']) != expected:
        raise ValueError('Registry must contain every category for its explicitly declared experiment scope')
    return registry


class Inspector:
    def __init__(self, category, experiment, model_dir=ROOT/'models', allow_baseline=False):
        if category not in CATEGORIES or experiment not in EXPERIMENTS:
            raise ValueError('Unknown category or experiment')
        model_dir = Path(model_dir)
        registry = read_registry(model_dir, allow_baseline=allow_baseline)
        if not registry:
            raise FileNotFoundError('No completed training run. Follow README to prepare and train MVTec AD.')
        info = registry['artifacts'][f'{experiment}/{category}']
        artifact = model_dir/info['path']
        if sha256_file(artifact) != info['sha256']:
            raise ValueError('Artifact checksum failed; do not load this model')
        self.model = joblib.load(artifact)
        if (self.model.category != category or self.model.feature_kind != EXPERIMENTS[experiment][0]
                or self.model.algorithm != EXPERIMENTS[experiment][1]):
            raise ValueError('Artifact identity mismatch')
        self.category, self.experiment = category, experiment
        self.extractor = None
        if self.model.feature_kind == 'resnet':
            weights = model_dir/registry['weights']['path']
            if sha256_file(weights) != registry['weights']['sha256']:
                raise ValueError('ResNet weights checksum mismatch')
            self.extractor = ResNetExtractor(weights, device='cpu')

    def inspect(self, image):
        begin = time.perf_counter()
        features = self.extractor.extract([image]) if self.extractor else hog_feature(image)[None, :]
        score = float(self.model.scores(features)[0])
        if not np.isfinite(score):
            raise ValueError('Nonfinite anomaly score')
        defective = score > self.model.threshold
        return dict(category=self.category, experiment=self.experiment, anomaly_score=score,
                    threshold=self.model.threshold, prediction='Potentially defective' if defective else 'Normal',
                    defective=defective, inference_ms=1000*(time.perf_counter()-begin),
                    recommendation='Hold for manual quality inspection.' if defective else
                    'No anomaly detected. Continue routine quality checks; this is not a safety certification.')
