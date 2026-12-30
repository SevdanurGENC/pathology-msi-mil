"""Frozen-encoder feature extraction. Tiles are read on the fly; only features are stored."""
import time
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .czi import open_slide
from .tiling import read_tile, tile_coordinates

# Gated models: request access on Hugging Face yourself and accept the licence there.
ENCODERS = {
    "resnet50": dict(name="resnet50", kwargs={}),
    "dinov2_vitl14": dict(name="vit_large_patch14_dinov2.lvd142m", kwargs=dict(img_size=224)),
    "uni": dict(name="hf-hub:MahmoodLab/uni", kwargs=dict(init_values=1e-5, dynamic_img_size=True)),
}


def load_encoder(key, pretrained=True):
    """Return (model, transform). The transform uses the model's own normalisation."""
    import timm
    from timm.data import create_transform, resolve_data_config
    spec = ENCODERS[key]
    model = timm.create_model(spec["name"], pretrained=pretrained, num_classes=0, **spec["kwargs"])
    # Tiles are already 224 px: no further resizing or cropping, only the model's normalisation.
    cfg = resolve_data_config({"input_size": (3, 224, 224), "crop_pct": 1.0}, pretrained_cfg=model.pretrained_cfg)
    return model.eval(), create_transform(**cfg)


class SlideTiles(Dataset):
    def __init__(self, path, transform, tile_px=224, target_mpp=0.5, default_mpp=None):
        self.path, self.transform, self.tile_px = str(path), transform, tile_px
        s = open_slide(self.path)
        try:
            self.coords, self.side = tile_coordinates(s, tile_px, target_mpp, default_mpp=default_mpp)
        finally:
            s.close()
        self._slide = None  # opened once per worker

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        if self._slide is None:
            self._slide = open_slide(self.path)
        x, y = self.coords[i]
        return self.transform(read_tile(self._slide, x, y, self.side, self.tile_px))


@torch.inference_mode()
def extract(path, model, transform, out, batch=64, workers=4, device="cpu", **tiling):
    """Write features and coordinates of one slide to HDF5; return tiles and seconds."""
    data = SlideTiles(path, transform, **tiling)
    if len(data) == 0:
        raise ValueError(f"no tissue tiles found in {path}")
    model = model.to(device)
    amp = torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda")
    t0, feats = time.perf_counter(), []
    with amp:
        for x in DataLoader(data, batch_size=batch, num_workers=workers, pin_memory=device == "cuda"):
            feats.append(model(x.to(device, non_blocking=True)).float().cpu().numpy())
    feats = np.concatenate(feats)
    seconds = time.perf_counter() - t0
    with h5py.File(out, "w") as f:
        f["features"], f["coords"] = feats.astype(np.float16), data.coords
        f.attrs["side_level0"] = data.side
    return len(feats), seconds
