"""ZEISS CZI slides through pylibCZIrw, with the few OpenSlide calls that tiling uses.

OpenSlide 4 does not read CZI files compressed with JPEG XR, as SurGen's are.
"""
import numpy as np
import openslide
from PIL import Image


class CziSlide:
    """One CZI file. Areas outside the scan are returned as white."""

    def __init__(self, path):
        from pylibCZIrw import czi
        self._ctx = czi.open_czi(str(path))
        self._doc = self._ctx.__enter__()
        box = self._doc.total_bounding_rectangle
        self._x0, self._y0, self.dimensions = box.x, box.y, (box.w, box.h)
        self.level_downsamples = tuple(float(2 ** k) for k in range(8))
        self.properties = {}
        try:
            items = self._doc.metadata["ImageDocument"]["Metadata"]["Scaling"]["Items"]["Distance"]
            for d in items if isinstance(items, list) else [items]:
                if d["@Id"] == "X" and float(d["Value"]) > 0:
                    self.properties[openslide.PROPERTY_NAME_MPP_X] = float(d["Value"]) * 1e6   # metres to microns
        except (KeyError, TypeError):
            pass

    def _read(self, x, y, w, h, zoom):
        bgr = self._doc.read(roi=(self._x0 + x, self._y0 + y, w, h), zoom=zoom, background_pixel=(1.0, 1.0, 1.0),
                             pixel_type="Bgr24")
        return Image.fromarray(np.ascontiguousarray(bgr[..., ::-1]))

    def get_best_level_for_downsample(self, factor):
        return max(i for i, d in enumerate(self.level_downsamples) if d <= max(1.0, factor))

    def read_region(self, location, level, size):
        d = int(self.level_downsamples[level])
        rgb = self._read(int(location[0]), int(location[1]), size[0] * d, size[1] * d, 1.0 / d)
        return (rgb if rgb.size == tuple(size) else rgb.resize(size, Image.BILINEAR)).convert("RGBA")

    def get_thumbnail(self, size):
        w, h = self.dimensions
        zoom = min(1.0, size[0] / w, size[1] / h)
        return self._read(0, 0, w, h, zoom)

    def close(self):
        if self._ctx is not None:
            self._ctx.__exit__(None, None, None); self._ctx = None


def open_slide(path):
    """OpenSlide for every format except CZI."""
    return CziSlide(path) if str(path).lower().endswith(".czi") else openslide.OpenSlide(str(path))
