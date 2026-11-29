"""Normal-patch nearest neighbors: genuine maps, independently calibrated scores.

Compact exploratory extension; not a reproduction of full PatchCore. Core global
detectors and their predeclared selection are unchanged. See the frozen protocol.
"""
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
from src.config import ROOT, CATEGORIES, SEED
from src.dataset import sha256_file
from src.features import ResNetExtractor
from src.preprocessing import imagenet_array, load_rgb
from src.models import calibration_threshold

SPATIAL_VERSION = 'patchnn-v1-resnet18-l2l3-avg3-grid28-gauss96-bank4096-top1pct'
EXPERIMENT = 'patch_nn'
DIMENSIONS = 96
BANK_SIZE = 4096
GRID = 28


def fixed_projection():
    return np.random.default_rng(SEED).standard_normal((384,DIMENSIONS),dtype=np.float32)/np.sqrt(np.float32(DIMENSIONS))


class PatchExtractor:
    def __init__(self,weights,projection=None,device=None):
        self.backbone = ResNetExtractor(weights,device=device)
        self.projection = fixed_projection() if projection is None else np.asarray(projection,dtype=np.float32)
        if self.projection.shape!=(384,DIMENSIONS):
            raise ValueError('Incompatible spatial projection')
        self.torch = self.backbone.torch
        self.project = self.torch.from_numpy(self.projection).to(self.backbone.device)

    def extract(self,sources,batch_size=16,verbose=False):
        import torch.nn.functional as F
        blocks = []
        net = self.backbone.network
        with self.torch.inference_mode():
            for start in range(0,len(sources),batch_size):
                x = self.torch.from_numpy(np.stack([imagenet_array(p) for p in sources[start:start+batch_size]])).to(self.backbone.device)
                x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
                x = net.layer1(x)
                a = net.layer2(x)
                b = net.layer3(a)
                a = F.avg_pool2d(a,3,stride=1,padding=1)
                b = F.avg_pool2d(b,3,stride=1,padding=1)
                b = F.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False)
                patches = self.torch.cat([a,b],dim=1).permute(0,2,3,1).reshape(len(x),GRID*GRID,384)
                blocks.append((patches@self.project).cpu().numpy().astype(np.float32))
                if verbose:
                    print(f'    spatial descriptors {min(start+batch_size,len(sources))}/{len(sources)}',flush=True)
        return np.concatenate(blocks,axis=0)


def cache_patches(rows,data_root,extractor,batch_size=16):
    identity = dict(version=SPATIAL_VERSION,weights=extractor.backbone.weights_sha256,
        torch=str(extractor.torch.__version__),numpy=np.__version__,projection=hashlib.sha256(extractor.projection.tobytes()).hexdigest(),
        images=[(r['path'],r['sha256']) for r in rows])
    from PIL import __version__ as pillow_version
    import importlib.metadata
    identity.update(pillow=pillow_version,torchvision=importlib.metadata.version('torchvision'))
    fingerprint = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    path = ROOT/'data/processed/spatial_features'/f'{rows[0]["category"]}_{fingerprint[:20]}.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as cache:
            if str(cache['fingerprint'])!=fingerprint:raise ValueError('Spatial cache identity mismatch')
            return cache['features'],float(cache['seconds'])
    paths = [Path(data_root)/r['path'] for r in rows]
    begin = time.perf_counter()
    features = extractor.extract(paths,batch_size,verbose=True)
    seconds = time.perf_counter()-begin
    if not np.isfinite(features).all():raise ValueError('Nonfinite spatial descriptors')
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary,features=features,seconds=seconds,fingerprint=fingerprint)
    temporary.replace(path)
    return features,seconds


class PatchModel:
    def __init__(self,category,projection=None):
        self.category = category
        self.version = SPATIAL_VERSION
        self.projection = fixed_projection() if projection is None else np.asarray(projection,dtype=np.float32)

    def fit(self,fit_normal_patches):
        patches = np.asarray(fit_normal_patches,dtype=np.float32)
        if patches.ndim!=3 or patches.shape[1:]!=(GRID*GRID,DIMENSIONS) or not len(patches):
            raise ValueError('Expected nonempty fit-normal N x 784 x 96 descriptors')
        rng = np.random.default_rng(SEED)
        # Every fit image contributes; sampling does not depend on test data or labels.
        budget = min(BANK_SIZE,len(patches)*patches.shape[1])
        base,extra = divmod(budget,len(patches))
        samples = [p[rng.choice(len(p),base+(i<extra),replace=False)] for i,p in enumerate(patches)]
        self.bank = np.ascontiguousarray(np.concatenate(samples),dtype=np.float32)
        self.fit_count = len(patches)
        return self

    def patch_scores(self,patches):
        import torch
        values = np.asarray(patches,dtype=np.float32)
        if values.shape[-2:]!=(GRID*GRID,DIMENSIONS) or not np.isfinite(values).all():
            raise ValueError('Invalid query patch descriptors')
        flat = values.reshape(-1,DIMENSIONS)
        bank = torch.from_numpy(self.bank)
        norms = (bank*bank).sum(dim=1)[None,:]
        result = []
        with torch.inference_mode():
            for start in range(0,len(flat),256):
                query = torch.from_numpy(np.ascontiguousarray(flat[start:start+256]))
                squared = (query*query).sum(dim=1)[:,None]+norms-2*(query@bank.T)
                indices = squared.argmin(dim=1)
                # Recompute selected distances directly to avoid cancellation at self matches.
                distances = torch.linalg.vector_norm(query-bank[indices],dim=1)
                result.append(distances.numpy())
        return np.concatenate(result).reshape(values.shape[:-1])

    @staticmethod
    def image_scores(patch_scores):
        values = np.asarray(patch_scores)
        k = math.ceil(values.shape[-1]*.01)
        return np.partition(values,-k,axis=-1)[...,-k:].mean(axis=-1)

    def calibrate(self,normal_calibration_patches):
        scores = self.patch_scores(normal_calibration_patches)
        self.threshold = calibration_threshold(self.image_scores(scores))
        self.map_scale = float(np.quantile(scores,.995))
        if self.map_scale<=0:raise ValueError('Invalid calibration map scale')
        self.alpha = .10
        return self


def read_spatial_registry(model_root=ROOT/'models',result_root=ROOT/'results',require_evaluation=True):
    path = Path(model_root)/'localization/registry.json'
    if not path.exists():return None
    registry = json.loads(path.read_text(encoding='utf-8'))
    if registry.get('status')!='complete' or registry.get('version')!=SPATIAL_VERSION or set(registry.get('artifacts',{}))!=set(CATEGORIES):
        raise ValueError('Incomplete/incompatible spatial registry')
    if require_evaluation:
        result_path = Path(result_root)/'localization/metrics.json'
        if not result_path.exists():return None
        results = json.loads(result_path.read_text(encoding='utf-8'))
        if (results.get('status')!='complete' or results.get('registry_sha256')!=sha256_file(path)
                or len(results.get('metrics',[]))!=15 or {r['category'] for r in results['metrics']}!=set(CATEGORIES)
                or any(not np.isfinite(r.get('pixel_auroc',np.nan)) or not np.isfinite(r.get('pixel_average_precision',np.nan)) for r in results['metrics'])):
            return None
    return registry


class SpatialInspector:
    def __init__(self,category,model_root=ROOT/'models',result_root=ROOT/'results'):
        import joblib
        registry = read_spatial_registry(model_root,result_root)
        if registry is None:raise FileNotFoundError('Complete evaluated spatial models are required')
        record = registry['artifacts'][category]
        artifact = Path(model_root)/record['path']
        if sha256_file(artifact)!=record['sha256']:raise ValueError('Spatial artifact checksum failed')
        self.model = joblib.load(artifact)
        if self.model.category!=category or self.model.version!=SPATIAL_VERSION:raise ValueError('Spatial model identity mismatch')
        weights = Path(model_root)/registry['weights']['path']
        if sha256_file(weights)!=registry['weights']['sha256']:raise ValueError('Spatial backbone fingerprint failed')
        self.extractor = PatchExtractor(weights,self.model.projection,device='cpu')

    def inspect_with_map(self,source):
        begin = time.perf_counter()
        patches = self.extractor.extract([source])
        distances = self.model.patch_scores(patches)
        score = float(self.model.image_scores(distances)[0])
        defective = score>self.model.threshold
        report = dict(category=self.model.category,experiment=EXPERIMENT,anomaly_score=score,
            threshold=self.model.threshold,prediction='Potentially defective' if defective else 'Normal',
            defective=defective,inference_ms=1000*(time.perf_counter()-begin),map_scale=self.model.map_scale,
            recommendation='Hold for manual quality inspection.' if defective else
                'No anomaly detected by this model. Continue manual quality checks.',
            scope='Exploratory spatial extension; not the predeclared core detector')
        return report,distances[0].reshape(GRID,GRID)

    def inspect(self,source):return self.inspect_with_map(source)[0]


def resized_map(raw_map,size=(224,224)):
    import cv2
    return cv2.resize(np.asarray(raw_map,dtype=np.float32),size,interpolation=cv2.INTER_LINEAR)


def anomaly_overlay(source,raw_map,normal_scale):
    """Actual patch distances, using a fixed normal-calibration color scale."""
    import cv2
    original = np.asarray(load_rgb(source))
    scores = resized_map(raw_map,(original.shape[1],original.shape[0]))
    normalized = np.clip(scores/max(float(normal_scale),1e-8),0,1)
    color = cv2.cvtColor(cv2.applyColorMap(np.round(normalized*255).astype(np.uint8),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)
    alpha = (.45*normalized**1.3)[...,None]
    overlay = np.clip((1-alpha)*original+alpha*color,0,255).astype(np.uint8)
    return overlay,color
