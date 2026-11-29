from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ('bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut',
              'leather', 'metal_nut', 'pill', 'screw', 'tile', 'toothbrush',
              'transistor', 'wood', 'zipper')
# Original MVTec AD: normal train, normal test, defective test.
EXPECTED = dict(zip(CATEGORIES, [
    (209, 20, 63), (224, 58, 92), (219, 23, 109), (280, 28, 89),
    (264, 21, 57), (391, 40, 70), (245, 32, 92), (220, 22, 93),
    (267, 26, 141), (320, 41, 119), (230, 33, 84), (60, 12, 30),
    (213, 60, 40), (247, 19, 60), (240, 32, 119)]))
EXPERIMENTS = {'hog_iforest': ('hog', 'iforest'), 'hog_ocsvm': ('hog', 'ocsvm'),
               'resnet_iforest': ('resnet', 'iforest'), 'resnet_knn': ('resnet', 'knn')}
SEED = 42
ALPHA = 0.10
FINAL_MODEL = 'resnet_knn'
FEATURE_VERSION = 'v1-rgb-sobelhog128-9-16-2-l2hys-resnet18-imagenet1kv1-224'
DATASET_URL = ('https://www.mydrive.ch/shares/163178/c8212c2166a9e4dfe22dd1bed476a345/'
               'download/420938113-1629960298/mvtec_anomaly_detection.tar.xz')
DATASET_SHA256 = 'cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d'
