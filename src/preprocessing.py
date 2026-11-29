"""One deterministic image path for cache extraction and uploaded-image inference."""
import numpy as np
from PIL import Image, ImageOps


def load_rgb(source):
    if isinstance(source, Image.Image):
        if source.width * source.height > 16_000_000:
            raise ValueError('Image exceeds the 16 megapixel inspection limit')
        image = source.copy()
    else:
        with Image.open(source) as opened:
            if opened.width * opened.height > 16_000_000:
                raise ValueError('Image exceeds the 16 megapixel inspection limit')
            opened.load()
            image = opened.copy()
    return ImageOps.exif_transpose(image).convert('RGB')


def resized_rgb(source, size=224):
    return np.asarray(load_rgb(source).resize((size, size), Image.Resampling.BILINEAR))


def imagenet_array(source):
    pixels = resized_rgb(source, 224).astype(np.float32) / 255.0
    pixels = (pixels - np.array([.485, .456, .406], dtype=np.float32)) / np.array(
        [.229, .224, .225], dtype=np.float32)
    return np.transpose(pixels, (2, 0, 1)).copy()
