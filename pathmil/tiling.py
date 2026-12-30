"""Read whole-slide images and yield tissue tiles at a fixed physical resolution."""
import numpy as np
import openslide
from PIL import Image


def slide_mpp(slide, default=None):
    """Microns per pixel at level 0. Raises when unknown and no default is given."""
    value = slide.properties.get(openslide.PROPERTY_NAME_MPP_X)
    if value is None:
        if default is None:
            raise ValueError("slide has no resolution metadata; pass default_mpp")
        return float(default)
    return float(value)


def tissue_mask(slide, max_side=2048, sat_thresh=15):
    """Boolean tissue mask from a thumbnail: saturated, not almost black (pen, border)."""
    thumb = slide.get_thumbnail((max_side, max_side)).convert("RGB")
    hsv = np.asarray(thumb.convert("HSV"))
    return (hsv[..., 1] > sat_thresh) & (hsv[..., 2] > 40)


def tile_coordinates(slide, tile_px=224, target_mpp=0.5, min_tissue=0.5, default_mpp=None):
    """Level-0 (x, y) corners of tiles with enough tissue, and the tile side at level 0."""
    side = int(round(tile_px * target_mpp / slide_mpp(slide, default_mpp)))
    w, h = slide.dimensions
    mask = tissue_mask(slide)
    sy, sx = mask.shape[0] / h, mask.shape[1] / w
    coords = []
    for y in range(0, h - side + 1, side):
        for x in range(0, w - side + 1, side):
            box = mask[int(y * sy):max(int(y * sy) + 1, int((y + side) * sy)),
                       int(x * sx):max(int(x * sx) + 1, int((x + side) * sx))]
            if box.size and box.mean() >= min_tissue:
                coords.append((x, y))
    return np.array(coords, dtype=np.int64).reshape(-1, 2), side


def read_tile(slide, x, y, side, tile_px=224):
    """Read one tile from the best pyramid level and resize it to tile_px."""
    level = slide.get_best_level_for_downsample(side / tile_px)
    size = max(1, int(round(side / slide.level_downsamples[level])))
    rgba = slide.read_region((int(x), int(y)), level, (size, size))
    rgb = Image.new("RGB", rgba.size, (255, 255, 255))
    rgb.paste(rgba, mask=rgba.split()[-1])
    return rgb if size == tile_px else rgb.resize((tile_px, tile_px), Image.BILINEAR)
