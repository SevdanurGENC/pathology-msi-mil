"""Reinhard-style colour normalisation in CIELAB-like space, applied to tissue pixels."""
import numpy as np
from skimage.color import lab2rgb, rgb2lab


def reinhard(rgb, target_mean, target_std, white=0.9):
    """Match mean and standard deviation of tissue pixels to a target; keep background."""
    x = np.asarray(rgb, float) / 255
    tissue = x.min(-1) < white
    if tissue.sum() < 10:
        return np.asarray(rgb).copy()
    lab = rgb2lab(x)
    mu, sd = lab[tissue].mean(0), lab[tissue].std(0) + 1e-6
    lab[tissue] = (lab[tissue] - mu) / sd * target_std + target_mean
    out = np.clip(lab2rgb(lab), 0, 1)
    out[~tissue] = x[~tissue]
    return (out * 255).round().astype(np.uint8)
