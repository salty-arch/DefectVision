"""Category-specific one-class estimators and normal-only conformal calibration."""
import math
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from src.config import SEED, ALPHA


def normal_partitions(count, seed=SEED):
    if count < 50:
        raise ValueError('At least 50 training normals required for fit/calibration/audit')
    order = np.random.default_rng(seed).permutation(count)
    n_hold = int(math.ceil(.2*count))
    return order[2*n_hold:], order[:n_hold], order[n_hold:2*n_hold]


def calibration_threshold(scores, alpha=ALPHA):
    """Split-conformal order statistic; defect iff score strictly exceeds threshold."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Calibration needs a nonempty finite score vector')
    if not 0 < alpha < 1:
        raise ValueError('alpha must be between 0 and 1')
    rank = math.ceil((len(values)+1)*(1-alpha))
    if rank > len(values):
        raise ValueError(f'Insufficient calibration samples for alpha={alpha}')
    return float(np.sort(values)[rank-1])


class AnomalyModel:
    def __init__(self, algorithm, feature_kind, category, seed=SEED):
        if algorithm not in {'iforest', 'ocsvm', 'knn'}:
            raise ValueError(algorithm)
        self.algorithm, self.feature_kind, self.category = algorithm, feature_kind, category
        self.seed = seed
        self.scaler = StandardScaler()

    def transform(self, features):
        return self.scaler.transform(features)

    def fit(self, normal_features):
        values = self.scaler.fit_transform(normal_features)
        if self.algorithm == 'iforest':
            self.estimator = IsolationForest(n_estimators=200, max_samples='auto',
                                              contamination='auto', random_state=self.seed,
                                              n_jobs=1)
        elif self.algorithm == 'ocsvm':
            self.estimator = OneClassSVM(kernel='rbf', gamma='scale', nu=.05, cache_size=128)
        else:
            self.estimator = NearestNeighbors(n_neighbors=min(5, len(values)), metric='euclidean',
                                              algorithm='brute', n_jobs=1)
        self.estimator.fit(values)
        self.fit_count = len(values)
        return self

    def scores(self, features):
        values = self.transform(features)
        if self.algorithm == 'knn':
            return self.estimator.kneighbors(values, return_distance=True)[0].mean(axis=1)
        return -self.estimator.score_samples(values)

    def calibrate(self, normal_features, alpha=ALPHA):
        self.threshold = calibration_threshold(self.scores(normal_features), alpha)
        self.alpha = alpha
        return self

    def predict(self, features):
        return (self.scores(features) > self.threshold).astype(int)
