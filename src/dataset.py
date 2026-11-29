"""Strict MVTec AD validation; safe archive extraction; portable manifest."""
import csv
import hashlib
import json
import shutil
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

from PIL import Image
from src.config import CATEGORIES, EXPECTED


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def safe_destination(root, name):
    # Reject Windows drive paths, backslashes and traversal even on Linux/Colab.
    name = str(name)
    if name in ('.', './'):
        return Path(root).resolve()
    parts = PurePosixPath(name).parts
    if not parts or '\\' in name or ':' in name or '..' in parts or name.startswith('/'):
        raise ValueError(f'Unsafe archive member: {name}')
    root = Path(root).resolve()
    dest = root.joinpath(*parts).resolve()
    if dest != root and root not in dest.parents:
        raise ValueError(f'Archive member escapes root: {name}')
    return dest


def extract_archive(archive, destination):
    """No extractall: validate every member first; reject links/devices/overwrites."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                safe_destination(destination, item.filename)
                if (item.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError('Symbolic links are forbidden')
            for item in z.infolist():
                dest = safe_destination(destination, item.filename)
                if item.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(item) as src, dest.open('xb') as out:
                        shutil.copyfileobj(src, out)
    else:
        with tarfile.open(archive, 'r:*') as tar:
            members = tar.getmembers()
            for item in members:
                safe_destination(destination, item.name)
                if not (item.isfile() or item.isdir()):
                    raise ValueError(f'Links/devices forbidden: {item.name}')
            for item in members:
                dest = safe_destination(destination, item.name)
                if item.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(item) as src, dest.open('xb') as out:
                        shutil.copyfileobj(src, out)


def locate_root(path):
    path = Path(path).resolve()
    candidates = [path] + sorted(p for p in path.glob('*') if p.is_dir())
    roots = [p for p in candidates if all((p / c / 'train' / 'good').is_dir() for c in CATEGORIES)]
    if len(roots) != 1:
        raise ValueError(f'Expected one root containing all 15 categories in {path}; found {len(roots)}')
    return roots[0]


def validate_dataset(root, output=None):
    """Decode every image and mask; enforce exact original category split counts."""
    root = locate_root(root)
    rows, distributions = [], {}
    for category in CATEGORIES:
        cat_rows = []
        for split in ('train', 'test'):
            base = root / category / split
            if not base.is_dir():
                raise ValueError(f'Missing split: {base}')
            for image in sorted(base.rglob('*.png')):
                rel = image.relative_to(root)
                if len(rel.parts) != 4:
                    raise ValueError(f'Unexpected image layout: {rel}')
                defect = image.parent.name
                label = int(defect != 'good')
                if split == 'train' and label:
                    raise ValueError(f'Defective training image forbidden: {rel}')
                with Image.open(image) as img:
                    img.load()
                    width, height = img.size
                mask_rel = ''
                if label:
                    mask = root / category / 'ground_truth' / defect / f'{image.stem}_mask.png'
                    if not mask.is_file():
                        raise ValueError(f'Missing mask: {mask}')
                    with Image.open(mask) as img:
                        img.load()
                        if img.size != (width, height):
                            raise ValueError(f'Mask dimensions differ: {mask}')
                        histogram = img.convert('L').histogram()
                        if not histogram[255]:
                            raise ValueError(f'Expected nonempty binary mask: {mask}')
                        if any(histogram[1:255]):
                            raise ValueError(f'Nonbinary mask: {mask}')
                    mask_rel = mask.relative_to(root).as_posix()
                cat_rows.append(dict(path=rel.as_posix(), category=category, split=split,
                                     defect_type=defect, label=label, mask_path=mask_rel,
                                     width=width, height=height, sha256=sha256_file(image)))
        counts = (sum(r['split'] == 'train' for r in cat_rows),
                  sum(r['split'] == 'test' and r['label'] == 0 for r in cat_rows),
                  sum(r['split'] == 'test' and r['label'] == 1 for r in cat_rows))
        if counts != EXPECTED[category]:
            raise ValueError(f'{category}: expected train/test-good/test-defect {EXPECTED[category]}, got {counts}')
        expected_masks = {r['mask_path'] for r in cat_rows if r['label']}
        actual_masks = {p.relative_to(root).as_posix() for p in (root/category/'ground_truth').rglob('*.png')}
        if actual_masks != expected_masks:
            raise ValueError(f'Unexpected/missing ground truth files: {category}')
        distributions[category] = dict(zip(('train_normal', 'test_normal', 'test_defective'), counts))
        print(f'Validated {category:12s} {counts}', flush=True)
        rows.extend(cat_rows)
    if len(rows) != 5354:
        raise ValueError(f'Expected 5354 images; got {len(rows)}')
    train_hashes = {r['sha256'] for r in rows if r['split'] == 'train'}
    if any(r['sha256'] in train_hashes for r in rows if r['split'] == 'test'):
        raise ValueError('Identical image content in official train and test; investigate leakage')
    summary = dict(validated=True, total_images=len(rows), categories=distributions,
                   train_normal=3629, test_normal=467, test_defective=1258,
                   dataset='MVTec AD original', license='CC BY-NC-SA 4.0')
    if output:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        with (output/'manifest.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary['manifest_sha256'] = sha256_file(output/'manifest.csv')
        (output/'dataset_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        (output/'dataset_location.json').write_text(json.dumps({'root': str(root)}), encoding='utf-8')
    return rows, summary
