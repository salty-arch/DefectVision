"""Fixed HOG and frozen ImageNet ResNet18; content-addressed feature caches."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from PIL import __version__ as pillow_version
from src.config import FEATURE_VERSION, SEED
from src.dataset import sha256_file
from src.preprocessing import resized_rgb, imagenet_array


def hog_feature(source):
    import cv2
    gray = cv2.cvtColor(resized_rgb(source, 128), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    magnitude = np.hypot(gx, gy)
    angle = np.mod(np.degrees(np.arctan2(gy, gx)), 180.) / 20.
    lower = np.floor(angle).astype(int)
    fraction = angle - lower
    # 8x8 cells, nine unsigned bins, linear interpolation between orientation bins.
    yy, xx = np.indices(gray.shape)
    cells = (yy // 16) * 8 + xx // 16
    hist = np.zeros((64, 9), dtype=np.float32)
    np.add.at(hist, (cells.ravel(), (lower % 9).ravel()), (magnitude*(1-fraction)).ravel())
    np.add.at(hist, (cells.ravel(), ((lower+1) % 9).ravel()), (magnitude*fraction).ravel())
    hist = hist.reshape(8, 8, 9)
    blocks = []
    # Overlapping 2x2-cell blocks; L2-Hys normalization with clipping at 0.2.
    for row in range(7):
        for col in range(7):
            block = hist[row:row+2, col:col+2].reshape(-1).copy()
            block /= np.sqrt(np.dot(block, block)+1e-10)
            block = np.minimum(block, .2)
            block /= np.sqrt(np.dot(block, block)+1e-10)
            blocks.append(block)
    return np.concatenate(blocks).astype(np.float32)


class ResNetExtractor:
    def __init__(self, weights_path, allow_download=False, device=None):
        import os
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        import torch
        from torchvision.models import resnet18, ResNet18_Weights
        torch.manual_seed(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        weights_path = Path(weights_path)
        if weights_path.is_file():
            network = resnet18(weights=None)
            network.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
        elif allow_download:
            network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            weights_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(network.state_dict(), weights_path)
        else:
            raise FileNotFoundError(f'Missing local ImageNet weights: {weights_path}. Run training first.')
        network.fc = torch.nn.Identity()
        network.requires_grad_(False)
        self.network = network.eval().to(self.device)
        self.weights_sha256 = sha256_file(weights_path)

    def extract(self, sources, batch_size=16):
        blocks = []
        with self.torch.inference_mode():
            for start in range(0, len(sources), batch_size):
                arrays = np.stack([imagenet_array(p) for p in sources[start:start+batch_size]])
                tensor = self.torch.from_numpy(arrays).to(self.device)
                blocks.append(self.network(tensor).cpu().numpy().astype(np.float32))
        return np.concatenate(blocks, axis=0)


def cache_features(rows, root, kind, cache_dir, extractor=None, batch_size=16):
    identity = {'version': FEATURE_VERSION, 'kind': kind,
                'numpy_version': np.__version__, 'pillow_version': pillow_version,
                'images': [(r['path'], r['sha256']) for r in rows]}
    if kind == 'resnet':
        if extractor is None:
            raise ValueError('ResNet cache requires the matching backbone extractor')
        identity['weights_sha256'] = extractor.weights_sha256
        identity['torch_version'] = extractor.torch.__version__
        import importlib.metadata
        identity['torchvision_version'] = importlib.metadata.version('torchvision')
    elif kind == 'hog':
        import cv2
        identity['opencv_version'] = cv2.__version__
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    destination = Path(cache_dir)/f'{rows[0]["category"]}_{kind}_{key[:20]}.npz'
    if destination.exists():
        with np.load(destination, allow_pickle=False) as cached:
            if str(cached['fingerprint']) != key:
                raise ValueError(f'Cache fingerprint mismatch: {destination}')
            return cached['features'], float(cached['extraction_seconds'])
    paths = [Path(root)/r['path'] for r in rows]
    begin = time.perf_counter()
    if kind == 'hog':
        features = np.stack([hog_feature(p) for p in paths])
    elif kind == 'resnet' and extractor:
        features = extractor.extract(paths, batch_size)
    else:
        raise ValueError(f'Unsupported/missing extractor: {kind}')
    elapsed = time.perf_counter() - begin
    if not np.isfinite(features).all():
        raise ValueError('Feature extractor produced nonfinite values')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, features=features, fingerprint=key,
                        extraction_seconds=elapsed, paths=np.asarray([r['path'] for r in rows]))
    temporary.replace(destination)
    return features, elapsed
